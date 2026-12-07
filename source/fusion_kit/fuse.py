"""
多源融合算子（领域无关）。

出处：UniformFusion_code_submission/core/models/modules/fusions.py
      (GatedFuse @L12, ClasswiseRegionComplementFuse @L37,
       InterventionStableFuse @L152, XAttnFuse @L169)

迁移说明（医学 -> 大气）：
    输入张量语义从 [B,C,H,W] 的「双视角 X 光特征」改成「双源卫星/模式的二维场特征」。
    张量形状与运算完全不变，因此融合算子本身无需修改。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv1x1(nn.Module):
    """1x1 卷积 + BN + 激活。

    出处：原仓库 core/models/modules/common.py::Conv1x1（逐行保持一致）
      conv = Conv2d(in_ch, out_ch, 1, bias=False);  bn = BatchNorm2d(out_ch)

    注意（迁移时必须知道）：因为含 BatchNorm，该算子对 batch 内的统计敏感。
    做单样本推理（如逐日/逐格点实验）时请务必先 .eval()，否则结果会随 batch 组成漂移。
    """

    def __init__(self, in_ch: int, out_ch: int, act: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU() if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# 1) 门控融合：concat -> 1x1 投影 -> SE 门控
#    出处：fusions.py::GatedFuse（数学形式与默认值保持一致）
# ---------------------------------------------------------------------------
class GatedFuse(nn.Module):
    """最轻量的通道门控融合，适合作为多源融合的 baseline。

    注意：原实现的 return 是 `y * w + y * (1 - w) * 0.0`，数学上等价于 `y * w`。
    这里保留原式以便与论文数字对齐，但加了注释说明它是冗余的。
    """

    def __init__(self, in_ch: int, out_ch: int, r: int = 8):
        super().__init__()
        hid = max(out_ch // r, 1)
        self.reduce = Conv1x1(in_ch, out_ch, act=True)  # 2C -> C
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(out_ch, hid, 1, bias=True)
        self.fc2 = nn.Conv2d(hid, out_ch, 1, bias=True)
        self.act = nn.GELU()
        self.sig = nn.Sigmoid()

    def forward(self, xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        x = torch.cat([xa, xb], dim=1)      # [B,2C,H,W]
        y = self.reduce(x)                  # [B,C,H,W]
        w = self.avg(y)                     # [B,C,1,1]
        w = self.fc2(self.act(self.fc1(w)))
        w = self.sig(w)
        return y * w + y * (1 - w) * 0.0    # 等价于 y * w


# ---------------------------------------------------------------------------
# 2) 双向交叉注意力融合（降采样省显存）
#    出处：fusions.py::XAttnFuse（逐行保持）
# ---------------------------------------------------------------------------
class XAttnFuse(nn.Module):
    """A<->B 双向 cross-attention，残差回加。比 GatedFuse 表达力强、显存开销可控。"""

    def __init__(self, channels: int, num_heads: int = 4, reduction: int = 4):
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.reduction = max(int(reduction), 1)

        self.mha_ab = nn.MultiheadAttention(self.channels, self.num_heads, batch_first=False)
        self.mha_ba = nn.MultiheadAttention(self.channels, self.num_heads, batch_first=False)

        self.norm_q = nn.LayerNorm(self.channels)
        self.norm_kv = nn.LayerNorm(self.channels)
        self.proj = nn.Conv2d(self.channels, self.channels, 1, bias=False)

    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        if self.reduction <= 1:
            return x
        return F.avg_pool2d(x, kernel_size=self.reduction, stride=self.reduction, ceil_mode=False)

    def _upsample(self, x: torch.Tensor, size_hw) -> torch.Tensor:
        if self.reduction <= 1:
            return x
        return F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)

    def _to_seq(self, x: torch.Tensor):
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)   # [B,HW,C]
        x = self.norm_q(x)
        return x.transpose(0, 1), (h, w)   # [HW,B,C]

    def _to_seq_kv(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm_kv(x)
        return x.transpose(0, 1)

    def forward(self, xa: torch.Tensor, xb: torch.Tensor) -> torch.Tensor:
        b, c, h, w = xa.shape
        xa_ds, xb_ds = self._downsample(xa), self._downsample(xb)
        hh, ww = xa_ds.shape[-2], xa_ds.shape[-1]

        qa, _ = self._to_seq(xa_ds)
        kab = self._to_seq_kv(xb_ds)
        qb, _ = self._to_seq(xb_ds)
        kba = self._to_seq_kv(xa_ds)

        y_ab, _ = self.mha_ab(qa, kab, kab, need_weights=False)   # A <- B
        y_ba, _ = self.mha_ba(qb, kba, kba, need_weights=False)   # B <- A

        y_ab = y_ab.transpose(0, 1).transpose(1, 2).reshape(b, c, hh, ww)
        y_ba = y_ba.transpose(0, 1).transpose(1, 2).reshape(b, c, hh, ww)
        y_ab = self._upsample(y_ab, (h, w))
        y_ba = self._upsample(y_ba, (h, w))

        y = self.proj(0.5 * (y_ab + y_ba))
        return xa + 0.5 * y


# ---------------------------------------------------------------------------
# 3) 可靠性门控融合（初始化等价于特征相加，训练初期不破坏预训练特征）
#    出处：fusions.py::InterventionStableFuse
#    迁移点：gate 由「两源池化上下文 + 二者差异」决定，天然适配观测质量不等的两源
# ---------------------------------------------------------------------------
class InterventionStableFuse(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        channels = int(channels)
        hidden = max(32, min(128, channels // max(int(reduction), 1)))
        self.gate = nn.Sequential(
            nn.Conv2d(3 * channels, hidden, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )
        # 零初始化 -> 初始 gate_a = sigmoid(0) = 0.5 -> fused = 2*(0.5*xa + 0.5*xb) = xa + xb
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, xa: torch.Tensor, xb: torch.Tensor):
        if xa.shape != xb.shape:
            raise ValueError("IS-CVF expects same-shape features")
        pa = F.adaptive_avg_pool2d(xa, 1)
        pb = F.adaptive_avg_pool2d(xb, 1)
        context = torch.cat([pa, pb, (pa - pb).abs()], dim=1)
        gate_a = torch.sigmoid(self.gate(context))
        fused = 2.0 * (gate_a * xa + (1.0 - gate_a) * xb)
        return fused, gate_a.mean()


# ---------------------------------------------------------------------------
# 4) 区域证据融合（原 DV-CRE 的去医学化版本）—— 最值得迁移的一块
#    出处：fusions.py::ClasswiseRegionComplementFuse
#
#    做了什么改造：
#      - 把 "num_classes" 泛化成 "num_queries"：既可以是有意义的类别（电厂/钢铁/船舶），
#        也可以是无监督的 "热点查询"（此时把它当可学习的槽位用）。
#      - 去掉对分类损失的结构性依赖，只保留「证据池化 + 置信度 + 门控 + 有界残差」。
#      - 保留 Top-K 软注意力与熵置信度：这是把「区域证据」变成可解释热图的关键。
# ---------------------------------------------------------------------------
class RegionEvidenceFuse(nn.Module):
    """按查询（query）在特征图上找 Top-K 证据区域，再按置信度互补融合两源。

    返回：
        fused : [B,C,H,W]
        aux   : dict，含证据掩码 (mask_a/mask_b)、门控、置信度、残差尺度
                其中 mask_* 尺寸为 [B,1,H,W]，可直接叠到经纬度网格上当热图用。
    """

    def __init__(
        self,
        channels: int,
        num_queries: int,
        projection_dim: int = 64,
        topk_ratio: float = 0.25,
        temperature: float = 0.2,
        residual_init: float = 0.05,
        residual_max: float = 0.2,
    ):
        super().__init__()
        channels = int(channels)
        num_queries = int(num_queries)
        projection_dim = max(16, int(projection_dim))
        if num_queries <= 0:
            raise ValueError("num_queries must be positive")
        if not 0.0 < float(topk_ratio) <= 1.0:
            raise ValueError("topk_ratio must be in (0, 1]")
        if float(temperature) <= 0.0:
            raise ValueError("temperature must be positive")

        self.num_queries = num_queries
        self.projection_dim = projection_dim
        self.topk_ratio = float(topk_ratio)
        self.temperature = float(temperature)
        self.residual_max = max(float(residual_max), 1e-6)

        self.projection = nn.Sequential(
            nn.Conv2d(channels, projection_dim, 1, bias=False),
            nn.GroupNorm(1, projection_dim),
            nn.GELU(),
        )
        self.query_map = nn.Conv2d(projection_dim, num_queries, 1, bias=True)
        gate_in_dim = 4 * projection_dim + 2
        self.region_gate = nn.Sequential(
            nn.Linear(gate_in_dim, projection_dim),
            nn.GELU(),
            nn.Linear(projection_dim, 1),
        )
        nn.init.zeros_(self.region_gate[-1].weight)
        nn.init.zeros_(self.region_gate[-1].bias)

        self.residual = nn.Sequential(
            nn.Conv2d(3 * projection_dim, projection_dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(projection_dim, channels, 1, bias=True),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

        init_ratio = min(max(float(residual_init) / self.residual_max, 1e-4), 1.0 - 1e-4)
        self.residual_logit = nn.Parameter(
            torch.tensor(math.log(init_ratio / (1.0 - init_ratio)))
        )

    # -- Top-K 软注意力（保留原实现，含熵置信度）-----------------------------
    def _region_attention(self, scores: torch.Tensor):
        batch, queries, height, width = scores.shape
        flat = scores.flatten(2).float() / self.temperature
        token_count = flat.shape[-1]
        keep = max(1, min(token_count, int(round(token_count * self.topk_ratio))))
        if keep < token_count:
            values, indices = flat.topk(keep, dim=-1)
            selected = torch.full_like(flat, torch.finfo(flat.dtype).min)
            selected.scatter_(-1, indices, values)
            flat = selected
        attention = flat.softmax(dim=-1)
        if keep > 1:
            entropy = -(attention * attention.clamp_min(1e-8).log()).sum(dim=-1) / math.log(float(keep))
            confidence = (1.0 - entropy).clamp(0.0, 1.0)
        else:
            confidence = attention.new_ones(batch, queries)
        return attention.to(dtype=scores.dtype), confidence.to(dtype=scores.dtype)

    @staticmethod
    def _pool_regions(features: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        tokens = features.flatten(2).transpose(1, 2)          # [B,N,d]
        return torch.einsum("bkn,bnd->bkd", attention, tokens)  # [B,K,d]

    @staticmethod
    def _support_mask(attention: torch.Tensor, weights: torch.Tensor,
                      height: int, width: int) -> torch.Tensor:
        support = attention / attention.amax(dim=-1, keepdim=True).clamp_min(1e-6)
        weighted = support * weights.unsqueeze(-1)
        mask = weighted.sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return mask.reshape(mask.shape[0], 1, height, width)

    @staticmethod
    def _top_regions(attention: torch.Tensor, height: int, width: int, top_n: int = 5):
        """返回每个 query 的 Top-K 证据位置，便于解释热点所在和优先级。"""
        flat = attention.reshape(attention.shape[0], attention.shape[1], -1)
        k = min(max(int(top_n), 1), flat.shape[-1])
        values, indices = flat.topk(k=k, dim=-1)
        rows = indices.div(width, rounding_mode="floor")
        cols = indices.remainder(width)
        return {
            "value": values,
            "row": rows,
            "col": cols,
            "pixel_index": indices,
            "top_n": k,
            "height": height,
            "width": width,
        }

    def forward(self, xa: torch.Tensor, xb: torch.Tensor):
        if xa.shape != xb.shape:
            raise ValueError("RegionEvidenceFuse expects same-shape features")
        _, _, height, width = xa.shape

        pa, pb = self.projection(xa), self.projection(xb)
        attn_a, conf_a = self._region_attention(self.query_map(pa))
        attn_b, conf_b = self._region_attention(self.query_map(pb))
        region_a = self._pool_regions(pa, attn_a)
        region_b = self._pool_regions(pb, attn_b)

        gate_input = torch.cat(
            [region_a, region_b, (region_a - region_b).abs(), region_a * region_b,
             conf_a.unsqueeze(-1), conf_b.unsqueeze(-1)],
            dim=-1,
        )
        gate_a = torch.sigmoid(self.region_gate(gate_input))          # [B,K,1]

        weight_a = gate_a.squeeze(-1) * (0.5 + 0.5 * conf_a)
        weight_b = (1.0 - gate_a.squeeze(-1)) * (0.5 + 0.5 * conf_b)
        mask_a = self._support_mask(attn_a, weight_a, height, width)
        mask_b = self._support_mask(attn_b, weight_b, height, width)

        query_weight_a = weight_a / weight_a.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        query_weight_b = weight_b / weight_b.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        dominant_a = query_weight_a.argmax(dim=-1)
        dominant_b = query_weight_b.argmax(dim=-1)
        hotspots_a = self._top_regions(attn_a, height, width, top_n=3)
        hotspots_b = self._top_regions(attn_b, height, width, top_n=3)

        disagreement = (pa - pb).abs() * (0.5 * (mask_a + mask_b))
        correction = self.residual(torch.cat([pa * mask_a, pb * mask_b, disagreement], dim=1))
        residual_scale = self.residual_max * torch.sigmoid(self.residual_logit)

        fused = xa + xb + residual_scale * correction   # 有界残差：初值≈相加，不会一上来就炸
        aux = {
            "mask_a": mask_a,
            "mask_b": mask_b,
            "gate_a_mean": gate_a.mean(),
            "confidence": 0.5 * (conf_a.mean() + conf_b.mean()),
            "residual_scale": residual_scale,
            "query_weight_a": query_weight_a,
            "query_weight_b": query_weight_b,
            "dominant_query_a": dominant_a,
            "dominant_query_b": dominant_b,
            "hotspots_a": hotspots_a,
            "hotspots_b": hotspots_b,
            "mean_mask_a": mask_a.mean(dim=(1, 2, 3)),
            "mean_mask_b": mask_b.mean(dim=(1, 2, 3)),
            "max_mask_a": mask_a.amax(dim=(1, 2, 3)),
            "max_mask_b": mask_b.amax(dim=(1, 2, 3)),
        }
        return fused, aux
