"""
跨源一致性：把「跨视角语义-几何一致性」翻译成「跨源物理一致性」。

出处：UniformFusion_code_submission/core/models/modules/cross_view_consistency.py

三部分：
  1. 训练期 loss 缓存（push/pop）—— 原样保留，这是把模块内部 loss 汇总到
     总损失里的轻量范式，与领域无关。
  2. CrossSourceConsistency —— 原 CrossViewGeoSemanticAlign 的去医学化版本：
     坐标编码 + 双向 cross-attention + 门控残差 + 语义/几何一致性。
  3. IntegralConservationLoss —— **新增的领域翻译**：卫星像元积分守恒。
     粗分辨率像元的值必须等于其内部细网格的面积加权平均。这是把
     "跨视角一致性" 变成 "物理约束" 的关键落地方式，也是大气审稿人最认的约束。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# 1) 训练期一致性 loss 缓存（原实现原样保留，仅把 key 名泛化）
# ---------------------------------------------------------------------------
_CACHE: dict[str, list] = {"semantic": [], "geometry": [], "physics": []}


def reset_consistency_cache() -> None:
    for v in _CACHE.values():
        v.clear()


def push_consistency(semantic_loss=None, geometry_loss=None, physics_loss=None) -> None:
    if semantic_loss is not None:
        _CACHE["semantic"].append(semantic_loss)
    if geometry_loss is not None:
        _CACHE["geometry"].append(geometry_loss)
    if physics_loss is not None:
        _CACHE["physics"].append(physics_loss)


def pop_consistency(lambda_sem: float = 0.0, lambda_geo: float = 0.0,
                    lambda_phy: float = 0.0):
    """把本 step 累积的各项一致性 loss 加权汇总成一个标量并清空缓存。"""
    total = None
    for key, lam in (("semantic", lambda_sem), ("geometry", lambda_geo), ("physics", lambda_phy)):
        vals = _CACHE[key]
        if lam > 0 and vals:
            term = lam * (sum(vals) / len(vals))
            total = term if total is None else total + term
    reset_consistency_cache()
    return 0.0 if total is None else total


# ---------------------------------------------------------------------------
# 2) 跨源一致性对齐模块
#    出处：cross_view_consistency.py::CrossViewGeoSemanticAlign（结构逐行保持）
#    改名原因：输入不再是"两个视角"，而是"两个观测源"（如 TROPOMI 与 OMI）
# ---------------------------------------------------------------------------
class CrossSourceConsistency(nn.Module):
    """让两个观测源在语义与空间响应上互相校准。

    输入：f1, f2  -> [B,C,H,W]（两源在同一网格上的特征）
    输出：f1_out, f2_out（对齐后的特征）

    训练模式下会 push semantic_loss (1 - cos) 与 geometry_loss (MSE)。
    """

    def __init__(self, channels, reduction=4, spatial_reduction=2, init_scale=1e-3):
        super().__init__()
        self.channels = int(channels)
        self.spatial_reduction = int(spatial_reduction)
        hidden = max(self.channels // reduction, 32)

        # 坐标编码：让网络知道每个格点的 (lon, lat) 位置，跨源对齐时需要
        self.coord_proj = nn.Sequential(
            nn.Conv2d(2, self.channels, 1, bias=False),
            nn.BatchNorm2d(self.channels),
            nn.GELU(),
        )
        self.q = nn.Conv2d(self.channels, hidden, 1, bias=False)
        self.k = nn.Conv2d(self.channels, hidden, 1, bias=False)
        self.v = nn.Conv2d(self.channels, self.channels, 1, bias=False)

        self.gate1 = nn.Sequential(
            nn.Conv2d(self.channels * 4, self.channels, 1, bias=False),
            nn.BatchNorm2d(self.channels), nn.GELU(),
            nn.Conv2d(self.channels, self.channels, 1, bias=True), nn.Sigmoid(),
        )
        self.gate2 = nn.Sequential(
            nn.Conv2d(self.channels * 4, self.channels, 1, bias=False),
            nn.BatchNorm2d(self.channels), nn.GELU(),
            nn.Conv2d(self.channels, self.channels, 1, bias=True), nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, 1, bias=False),
            nn.BatchNorm2d(self.channels),
        )

        geo_hidden = max(self.channels // 8, 16)
        self.geo_head = nn.Sequential(
            nn.Conv2d(self.channels, geo_hidden, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(geo_hidden, 1, 1, bias=True),
        )
        self.gamma = nn.Parameter(torch.tensor(float(init_scale)))

    def _coord(self, x):
        b, c, h, w = x.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        return torch.stack([xx, yy], dim=0).unsqueeze(0).expand(b, -1, -1, -1)

    def _pool(self, x):
        if self.spatial_reduction <= 1:
            return x
        return F.avg_pool2d(x, self.spatial_reduction, self.spatial_reduction)

    def _cross_attn(self, query_feat, key_value_feat, out_size):
        b, c, h, w = query_feat.shape
        qf, kvf = self._pool(query_feat), self._pool(key_value_feat)
        q = self.q(qf).flatten(2).transpose(1, 2)     # [B,N,d]
        k = self.k(kvf).flatten(2)                    # [B,d,N]
        v = self.v(kvf).flatten(2).transpose(1, 2)    # [B,N,C]
        attn = torch.softmax(torch.matmul(q, k) / math.sqrt(max(q.size(-1), 1)), dim=-1)
        aligned = torch.matmul(attn, v)
        hp, wp = qf.shape[-2:]
        aligned = aligned.transpose(1, 2).reshape(b, c, hp, wp)
        if aligned.shape[-2:] != out_size:
            aligned = F.interpolate(aligned, size=out_size, mode="bilinear", align_corners=False)
        return aligned

    def _semantic_loss(self, f1, f2):
        z1 = F.normalize(F.adaptive_avg_pool2d(f1, 1).flatten(1), dim=-1)
        z2 = F.normalize(F.adaptive_avg_pool2d(f2, 1).flatten(1), dim=-1)
        return 1.0 - (z1 * z2).sum(dim=-1).mean()

    def _geometry_loss(self, f1, f2):
        g1 = torch.softmax(self.geo_head(f1).flatten(2), dim=-1)
        g2 = torch.softmax(self.geo_head(f2).flatten(2), dim=-1)
        return F.mse_loss(g1, g2)

    def forward(self, f1, f2):
        b, c, h, w = f1.shape
        f1c = f1 + self.coord_proj(self._coord(f1))
        f2c = f2 + self.coord_proj(self._coord(f2))

        a12 = self._cross_attn(f1c, f2c, out_size=(h, w))
        a21 = self._cross_attn(f2c, f1c, out_size=(h, w))

        gate1 = self.gate1(torch.cat([f1, a12, (f1 - a12).abs(), f1 * a12], dim=1))
        gate2 = self.gate2(torch.cat([f2, a21, (f2 - a21).abs(), f2 * a21], dim=1))

        f1_out = f1 + self.gamma * gate1 * self.out_proj(a12 - f1)
        f2_out = f2 + self.gamma * gate2 * self.out_proj(a21 - f2)

        if self.training:
            push_consistency(semantic_loss=self._semantic_loss(f1_out, f2_out),
                             geometry_loss=self._geometry_loss(f1_out, f2_out))
        return f1_out, f2_out


# ---------------------------------------------------------------------------
# 3) 【新增】卫星像元积分守恒约束
#
#    物理含义：卫星每个像元测的是"该像元覆盖面积内的平均柱量"。
#    因此 任意粗网格格点的值 必须等于 其内部细网格值的 面积加权平均。
#    这是一个严格成立、不依赖任何模式/清单的硬约束，审稿人无法反驳。
#
#    用途：
#      - 超分/降尺度：防止模型凭空造出守恒律不允许的值
#      - 多源融合：把粗分辨率源(TROPOMI)与细分辨率源(OMI/模式)约束到同一积分水平
# ---------------------------------------------------------------------------
class IntegralConservationLoss(nn.Module):
    """粗网格 = 细网格的面积加权平均（覆盖守恒）。

    Parameters
    ----------
    scale : int
        细化倍数。要求 coarse 的空间尺寸 = fine 的 1/scale（高宽均整除）。
    lat_weight : bool
        是否按纬度余弦做面积加权（等经纬度网格必须开启，否则高纬会虚高）。
    """

    def __init__(self, scale: int = 2, lat_weight: bool = True):
        super().__init__()
        assert scale >= 1, "scale must be >= 1"
        self.scale = int(scale)
        self.lat_weight = bool(lat_weight)

    def _lat_weights(self, lat: torch.Tensor, size: int) -> torch.Tensor:
        """lat: [size] 或 [B,size]，返回归一化的行权重 [size] 或 [B,size]."""
        w = torch.cos(torch.deg2rad(lat))
        w = w.clamp_min(1e-6)
        return w / w.mean(dim=-1, keepdim=True)

    def forward(self, coarse: torch.Tensor, fine: torch.Tensor,
                lat: torch.Tensor | None = None) -> torch.Tensor:
        """
        coarse : [B,1,h,w] 或 [B,h,w]
        fine   : [B,1,H,W] 或 [B,H,W]，H = h*scale, W = w*scale
        lat    : 可选，细网格的纬度向量 [H]，用于面积加权
        """
        if coarse.dim() == 3:
            coarse = coarse.unsqueeze(1)
        if fine.dim() == 3:
            fine = fine.unsqueeze(1)

        s = self.scale
        b, c, h, w = coarse.shape
        fb, fc, fh, fw = fine.shape
        if (fh, fw) != (h * s, w * s):
            raise ValueError(
                f"尺寸不匹配：coarse=({h},{w}) 需要 fine=({h*s},{w*s})，实际 fine=({fh},{fw})"
            )

        # 有效性掩码因分辨率不同，必须分别在各自网格上构造：
        #   valid_f 作用于细网格（用于算格点均值）
        #   valid_c 作用于粗网格（只对有效粗格点计损失）
        valid_f = torch.isfinite(fine).to(fine.dtype)
        valid_c = torch.isfinite(coarse)
        fine_safe = torch.nan_to_num(fine, nan=0.0, posinf=0.0, neginf=0.0)

        row_w = None
        if self.lat_weight and lat is not None:
            row_w = self._lat_weights(lat.to(fine.dtype), fh).view(1, 1, fh, 1)

        # 分子/分母都做一次块内求和（avg_pool2d * s*s == sum），避免手写 unfold
        if row_w is None:
            num = F.avg_pool2d(fine_safe * valid_f, kernel_size=s, stride=s) * (s * s)
            den = F.avg_pool2d(valid_f, kernel_size=s, stride=s) * (s * s)
        else:
            wgt = row_w.expand_as(fine)
            num = F.avg_pool2d(fine_safe * valid_f * wgt, kernel_size=s, stride=s) * (s * s)
            den = F.avg_pool2d(valid_f * wgt, kernel_size=s, stride=s) * (s * s)

        pred = num / den.clamp_min(1e-6)
        loss_mask = valid_c & (den > 0)
        if not loss_mask.any():
            return fine_safe.sum() * 0.0
        # Boolean indexing avoids NaN * 0 contaminating partially valid grids.
        return (pred[loss_mask] - coarse[loss_mask]).abs().mean()
