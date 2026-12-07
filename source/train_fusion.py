"""Legacy fusion runner, repaired under protocol v2.

Without --omi-nc, the coarse input is generated from the complete target and
represents an ORACLE synthetic experiment, never TROPOMI-only gap filling.
Use `python -m research_v2.benchmark` for the target-isolated benchmark.

Predictions and reconstruction errors are in log10 space. Coarse constraints
and coarse errors are evaluated in linear units (1e15 molecules/cm2).
Prior v1 results used different masks, misaligned patches and log constraints;
they are not numerically comparable. Archived source: RESEARCH/_HISTORY/.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr
from research_v2.protocol import (random_block_mask, linear_area_mean,
                                  project_log_to_linear_mean, aligned_origin,
                                  blend_linear_observations)

PROTOCOL_VERSION = "v2-linear-aligned-maskfix"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fusion_kit import (  # noqa: E402
    GatedFuse,
    InterventionStableFuse,
    RegionEvidenceFuse,
    IntegralConservationLoss,
)

MOL_M2_TO_MOLEC_CM2 = 6.02214e19
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def load_monthly(nc_path: str, var: str = "no2_total_column"):
    """返回 (field [T,H,W] 单位 1e15 molec/cm2, count [T,H,W], lat [H], lon [W])。"""
    with xr.open_dataset(nc_path) as ds:
        raw = np.asarray(ds[var].values, dtype="float64")
        cnt = np.asarray(ds["count"].values, dtype="float64")
        lat = np.asarray(ds["lat"].values, dtype="float64")
        lon = np.asarray(ds["lon"].values, dtype="float64")
        months = np.asarray(ds["month"].values).astype(str) if "month" in ds else None
    if raw.ndim == 2:                      # 兼容年场
        raw, cnt = raw[None], cnt[None]
    # mol/m2 -> 1e15 molec/cm2
    field = raw * MOL_M2_TO_MOLEC_CM2 / 1e15
    return field, cnt, lat, lon, months


def area_pool_nan(x: torch.Tensor, s: int) -> torch.Tensor:
    """NaN 感知的 sxs 面积平均 -> [B,C,H/s,W/s]；全 NaN 的块返回 NaN。"""
    v = torch.isfinite(x).to(x.dtype)
    xs = torch.nan_to_num(x, nan=0.0)
    num = F.avg_pool2d(xs * v, s) * s * s
    den = F.avg_pool2d(v, s) * s * s
    out = num / den.clamp_min(1e-6)
    return torch.where(den > 0, out, torch.full_like(out, float("nan")))


def make_tensors(field_e15: np.ndarray, lat: np.ndarray, scale: int,
                 coarse_noise: float = 0.0, rng: np.random.Generator | None = None,
                 omi_coarse: np.ndarray | None = None):
    """把物理场转成模型输入。

    返回 dict:
      xa [1,2,H,W]  细观测（log10 值 + 有效性掩码），缺测处 log10 填 0
      xb [1,2,H,W]  粗场上采样（log10 值 + 常数 1）
      y  [1,1,H,W]  真值 log10（NaN 处为 0）
      valid_nat [1,1,H,W]  天然有效掩码
      coarse [1,1,h,w]     粗观测（log10）
      coarse_true [1,1,h,w] 无噪声粗场（仅用于诊断「总量恢复」）

    omi_coarse: [h,w] 真实独立粗观测（1e15 molec/cm2）。给定时代替
    「由真值做面积平均」的合成粗源；缺测处保留 NaN，禁止目标回填。

    coarse_noise > 0 时给（合成）粗源注入相对高斯噪声，消除「粗源是真值的无噪声
    面积平均」这一过度理想化设定。真实粗分卫星（OMI 本身）不需要再加。
    """
    x = torch.as_tensor(field_e15, dtype=torch.float32)
    valid = torch.isfinite(x)
    logx = torch.where(valid, torch.log10(x.clamp_min(1e-6)), torch.zeros_like(x))

    # 粗观测：由真值做面积平均（模拟低分源观测的是真实大气）
    coarse_lin = linear_area_mean(x.unsqueeze(0).unsqueeze(0), scale, lat)
    # ⚠️ 真值粗场必须在 OMI 替换**之前**计算，否则它就变成 OMI 自己了
    coarse_true = torch.log10(coarse_lin.clamp_min(1e-6))
    if omi_coarse is not None:
        # Missing OMI must never fall back to hidden TROPOMI targets.
        o = torch.as_tensor(omi_coarse, dtype=coarse_lin.dtype).unsqueeze(0).unsqueeze(0)
        ok_o = torch.isfinite(o) & (o > 0)
        coarse_lin = torch.where(ok_o, o, torch.full_like(o, float("nan")))
    if coarse_noise > 0.0 and omi_coarse is None:
        if rng is None:
            rng = np.random.default_rng(0)
        n = torch.as_tensor(rng.normal(0.0, coarse_noise, size=tuple(coarse_lin.shape)),
                            dtype=coarse_lin.dtype)
        coarse_lin = coarse_lin * (1.0 + n)
    coarse = torch.log10(coarse_lin.clamp_min(1e-6))
    coarse_up = F.interpolate(torch.nan_to_num(coarse, nan=0.0),
                              size=x.shape, mode="nearest")[0, 0]       # [H,W]

    lat_t = torch.as_tensor(lat, dtype=torch.float32)
    return {
        "xa": torch.stack([logx, valid.float()]).unsqueeze(0),
        "xb": torch.stack([coarse_up, F.interpolate(torch.isfinite(coarse).float(),
                              size=x.shape, mode="nearest")[0, 0]]).unsqueeze(0),
        "y": logx.unsqueeze(0).unsqueeze(0),
        "valid_nat": valid.float().unsqueeze(0).unsqueeze(0),
        "coarse": coarse,
        "coarse_true": coarse_true,
        "lat": lat_t,
    }


# --------------------------------------------------------------------------
# 训练
# --------------------------------------------------------------------------
def build_model(kind: str, c_in: int, c_out: int) -> nn.Module:
    """四种融合/修补算子：
      gated    —— 全局通道门控（fusion_kit 自称的 baseline，无空间自适应）
      evidence —— 区域证据融合：空间 Top-K 注意力 + 有界残差（我们的方法）
      evidence3—— 同上，但把全部 1x1 卷积换成 3x3（因果诊断用消融）
      isf      —— 可靠性门控，初始化等价于相加
      unet     —— ordinary U-Net baseline, NOT a PCNN reproduction

    为什么有 evidence3：诊断发现 gated/isf/evidence 三个算子
    **没有任何 kernel>1 的卷积**，但注意力池化和归一化仍可引入全局依赖。
    而本任务的全部难点是 0.05~0.25 度尺度的局部细结构。
    evidence3 保留完全相同的 Top-K 区域证据机制，只补上 3x3 局部卷积——
    若它能追上 U-Net，就证明根因是「缺局部归纳偏置」而不是「注意力思路不对」。
    """
    if kind == "gated":
        return GatedFuse(in_ch=2 * c_in, out_ch=c_out)
    if kind == "evidence":
        return RegionEvidenceFuse(channels=c_in, num_queries=8)
    if kind == "evidence3":
        net = RegionEvidenceFuse(channels=c_in, num_queries=8)
        pd = net.projection_dim
        # 投影层 1x1 -> 3x3
        net.projection[0] = nn.Conv2d(c_in, pd, 3, padding=1, bias=False)
        # 残差头 1x1 -> 3x3（入通道保持 3*pd 不变）
        net.residual[0] = nn.Conv2d(3 * pd, pd, 3, padding=1, bias=False)
        # 不能用零初始化：3x3 卷积需要非零核才能卷积；改成小方差，起点仍贴近 base
        nn.init.normal_(net.projection[0].weight, std=0.02)
        nn.init.normal_(net.residual[0].weight, std=0.02)
        return net
    if kind == "isf":
        return InterventionStableFuse(channels=c_in)
    if kind == "unet":
        return SmallUNet(c_in, c_out)
    raise ValueError(kind)


class Wrapper(nn.Module):
    """统一接口 —— **残差修正式**设计，让消融对照干净。

        F = base + δ
        base  = 粗观测上采样（两个实验臂完全相同）
        δ     = head(融合特征)，head 零初始化 => 训练起点 F ≡ base

    两个实验臂**只差一件事**：
        cons_mode = construct : linear-column area-mean projection
        cons_mode = penalty   : δ 自由（不保证守恒）

    这样 G1/G2 那种"输出直接相加导致 2 倍"的架构混淆就消除了。
    """

    def __init__(self, kind: str = "evidence", c_in: int = 2, c_out: int = 2,
                 cons_mode: str = "construct", scale: int = 5):
        super().__init__()
        self.kind = kind
        self.cons_mode = cons_mode
        self.scale = int(scale)
        self.net = build_model(kind, c_in, c_out)
        self.head = nn.Conv2d(c_out, 1, 1, bias=True)
        nn.init.zeros_(self.head.weight)      # 零初始化：起点严格等于 base
        nn.init.zeros_(self.head.bias)

    def forward(self, xa, xb, lat=None):
        out = self.net(xa, xb)
        if isinstance(out, tuple):
            out = out[0]
        delta = self.head(out)
        pred = xb[:, 0:1] + delta
        if self.cons_mode == "construct":
            linear_target = torch.where(xb[:, 1:2] > 0.5, torch.pow(10.0, xb[:, 0:1]),
                                        torch.full_like(pred, float("nan")))
            target = linear_area_mean(linear_target, self.scale, lat)
            pred = project_log_to_linear_mean(pred, target, self.scale, lat)
        return pred


def masked_l1(pred, target, mask):
    if mask.sum() < 1:
        return pred.sum() * 0.0
    return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp_min(1)


class PeakWeightedL1(nn.Module):
    """把 MCB-DW 的「难度感知加权」从**类别维**搬到**空间维**。

    动机（实测）：所有方法都系统性低估热点（偏差 −0.04 ~ −0.07），
    因为 RMSE/MAE 类损失会奖励"把峰抹平"。而点源恰恰住在那 1% 的像素上。

    机制与 MCB-DW 完全一致，只是把「类级预测离散度」换成「像素级目标偏离度」：
        难度 d = |target - batch中位|
        w = softmax(d / tau)  ->  clamp(w_min)  ->  归一化
        EMA 平滑 + detach（当步当常量，保持凸性）
    """

    def __init__(self, tau: float = 0.3, momentum: float = 0.9, w_min: float = 1e-4):
        super().__init__()
        self.tau, self.momentum, self.w_min = tau, momentum, w_min
        self.register_buffer("ema_w", torch.empty(0))

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask > 0.5
        if int(m.sum()) < 8:
            return masked_l1(pred, target, mask)
        dev = (target - target[m].median()).abs()
        w = torch.softmax((dev / max(self.tau, 1e-6))[m], dim=0)
        w = torch.clamp(w, min=self.w_min)
        w = w / w.sum()
        if self.ema_w.numel() != w.numel():
            self.ema_w = w.detach().clone()
        else:
            self.ema_w.mul_(self.momentum).add_(w.detach(), alpha=1.0 - self.momentum)
        ww = self.ema_w.detach()
        err = (torch.abs(pred - target)[m] * ww).sum() / ww.sum().clamp_min(1e-8)
        return err


def run_experiment(args) -> None:
    print(f"protocol = {PROTOCOL_VERSION}; do not compare directly with historical v1 numbers")
    if not args.omi_nc:
        print("SCENARIO: synthetic oracle coarse input; NOT a TROPOMI-only gap-fill experiment")
    print(f"device = {DEV}")
    field, cnt, lat, lon, months = load_monthly(args.nc)
    T, H, W = field.shape
    print(f"[数据] {T} 个月 x {H}x{W} 格点; 月份: {list(months) if months is not None else '-'}")

    scale = args.scale
    Hc, Wc = H - H % scale, W - W % scale
    field, lat = field[:, :Hc, :Wc], lat[:Hc]
    H, W = Hc, Wc
    print(f"[数据] 裁剪到 {H}x{W}（{scale}x 粗化后 {H // scale}x{W // scale}）")

    # 按月份划分训练/验证（每 4 个月抽 1 个验证）
    val_idx = list(range(3, T, 4))
    tr_idx = [i for i in range(T) if i not in val_idx]
    print(f"[划分] 训练 {len(tr_idx)} 个月, 验证 {len(val_idx)} 个月")

    cons = IntegralConservationLoss(scale=scale, lat_weight=True).to(DEV)

    rng = np.random.default_rng(0)

    # ---- 可选：真实 OMI 粗源（独立传感器，替代合成粗源）----
    omi = None
    if getattr(args, "omi_nc", ""):
        from netCDF4 import Dataset as NCDS
        with NCDS(args.omi_nc) as ds:
            omi_f = np.asarray(ds["omi_coarse_no2"][:], dtype="float64")   # [24,21,19]
        if omi_f.shape[0] != T:
            raise ValueError(f"OMI 月数 {omi_f.shape[0]} 与 TROPOMI {T} 不一致")
        omi = omi_f
        print(f"[粗源] 真实 OMI: {args.omi_nc}  {omi.shape}，"
              f"中位 {np.nanmedian(omi):.2f} e15")

    cache = {}
    for i in range(T):
        t = make_tensors(field[i], lat, scale, coarse_noise=args.coarse_noise,
                         rng=np.random.default_rng(1000 + i),
                         omi_coarse=omi[i] if omi is not None else None)
        cache[i] = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in t.items()}

    def make_batch(idx, frac, gen):
        """从若干个月里随机取 patch，做同样的挖洞。"""
        xs_a, xs_b, ys, ms, cs, lats = [], [], [], [], [], []
        for i in idx:
            d = cache[i]
            hh = d["xa"].shape[-2] - args.patch
            ww = d["xa"].shape[-1] - args.patch
            i0 = aligned_origin(d["xa"].shape[-2], args.patch, scale, gen)
            j0 = aligned_origin(d["xa"].shape[-1], args.patch, scale, gen)
            sl = (slice(i0, i0 + args.patch), slice(j0, j0 + args.patch))
            vis = random_block_mask(args.patch, args.patch, frac, gen)
            v_t = torch.as_tensor(vis, device=DEV)
            xa = d["xa"][:, :, sl[0], sl[1]].clone()
            xb = d["xb"][:, :, sl[0], sl[1]].clone()
            y = d["y"][:, :, sl[0], sl[1]].clone()
            nat = d["valid_nat"][:, :, sl[0], sl[1]]
            keep = (v_t.view(1, 1, *v_t.shape) & (nat > 0.5))
            # 细观测只保留"看得见"的部分
            xa[:, 0:1] = torch.where(keep, xa[:, 0:1], torch.zeros_like(xa[:, 0:1]))
            xa[:, 1:2] = keep.float()
            if args.base in ("nn", "kn", "kn3", "idw", "rbf"):  # 底座 = 插值填充，模型只学修正
                with torch.no_grad():
                    if args.base == "nn":
                        base = nn_fill(xa)
                    elif args.base == "idw":
                        base = idw_knn_fill(xa, k=8, power=2.0)
                    elif args.base == "rbf":
                        base = rbf_patch_fill(xa, neighbors=24)
                    else:
                        base = kn_fill(xa, k=1 if args.base == "kn" else 3)
                xa = torch.cat([base, xa[:, 1:2]], dim=1)
            # 粗观测：patch 内平均（保证与 patch 一致）
            c_small = area_pool_nan(d["coarse"][:, :, i0 // scale:(i0 + args.patch) // scale,
                                                j0 // scale:(j0 + args.patch) // scale], 1)

            # ---- 守恒目标选择（--cons-blend） ----
            # 动机：噪声扫描证实，构造性守恒会把粗观测的噪声**原样锁进**细场，
            # 噪声 0.15 时点精度损失 26%。但“精确守恒”本身不是错的——
            # 错的是把它守恒到**未处理的含噪观测**上。
            # 细观测虽然空间上有洞，但它本身就是同一块区域的观测样本；
            # 块内（5x5 个 0.05° 像元）通常还剩十几个观测，
            # 求均值可得到块均值的一个无偏且方差更小的估计。
            # 按权重 w 融合两者：w=0 退化为原行为（向后兼容）。
            c_use = c_small
            if args.cons_blend > 0:
                fine_lin = torch.pow(10.0, xa[:, 0:1])          # log10 -> 线性量
                masked = torch.where(keep, fine_lin,
                                     torch.full_like(fine_lin, float("nan")))
                c_fine_lin = linear_area_mean(masked, scale, d["lat"][i0:i0 + args.patch])
                obs_lin = torch.pow(10.0, c_small)
                ok = torch.isfinite(c_fine_lin)
                w = float(args.cons_blend)
                blended = blend_linear_observations(obs_lin, c_fine_lin, w)
                c_use = torch.log10(blended.clamp_min(1e-6))
                # 用更好的粗估计替换网络看到的粗场通道
                xb[:, 0:1] = F.interpolate(torch.nan_to_num(c_use, nan=0.0), size=(args.patch, args.patch),
                                           mode="nearest")
                xb[:, 1:2] = F.interpolate(torch.isfinite(c_use).float(), size=(args.patch, args.patch), mode="nearest")

            # ---- 额外特征：显式告诉网络「哪些格子相对周围异常」与「底座填出的细结构」----
            if args.extra_feats:
                feature_coarse = torch.nan_to_num(c_use, nan=0.0)
                sm = F.avg_pool2d(feature_coarse, 3, stride=1, padding=1)
                anom = feature_coarse - sm
                anom_up = F.interpolate(anom, size=(args.patch, args.patch), mode="nearest")
                hp_nn = highpass(xa[:, 0:1], args.scale)              # 底座填出的细结构
                xa = torch.cat([xa, hp_nn, anom_up], dim=1)
                xb = torch.cat([xb, hp_nn, anom_up], dim=1)
            xs_a.append(xa); xs_b.append(xb); ys.append(y)
            ms.append(((~keep) & (nat > 0.5)).float())
            cs.append(c_use)
            lats.append(d["lat"][i0:i0 + args.patch])
        return (torch.cat(xs_a), torch.cat(xs_b), torch.cat(ys),
                torch.cat(ms), torch.cat(cs), torch.stack(lats))

    # ---------------- 训练 ----------------
    gen = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = Wrapper(args.model, c_in=4 if args.extra_feats else 2,
                    c_out=4 if args.extra_feats else 2,
                    cons_mode=args.cons_mode, scale=scale).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    peak_loss = PeakWeightedL1(tau=args.peak_tau).to(DEV) if args.peak_w > 0 else None
    n_param = sum(p.numel() for p in model.parameters())
    print(f"[模型] {args.model}, 参数量 {n_param:,}, 守恒权重 {args.lam_cons}, "
          f"峰值权重 {args.peak_w}")
    # 完整配置行：以后汇总对照表时不用靠记忆，直接从日志就能追溯每次运行的配置
    run_key = (f"protocol={PROTOCOL_VERSION}|noise={args.coarse_noise}|blend={args.cons_blend}|lam={args.lam_cons}|"
               f"{args.model}|base={args.base}|xf={int(bool(args.extra_feats))}|"
               f"{args.cons_mode}|pw={args.peak_w}|seed={args.seed}"
               f"{'|omi' if omi is not None else ''}")
    print(f"[配置] {run_key}")

    for ep in range(1, args.epochs + 1):
        model.train()
        tot = tot_rec = tot_cons = 0.0
        for _ in range(args.steps_per_epoch):
            xa, xb, y, m, c, lats = make_batch(
                [tr_idx[int(gen.integers(0, len(tr_idx)))] for _ in range(args.batch)],
                args.mask_frac, gen)
            pred = model(xa, xb, lat=lats)
            l_rec = masked_l1(pred, y, m)                       # 补缺测
            if peak_loss is not None:                           # 峰值加权（MCB-DW 空间版）
                l_rec = l_rec + args.peak_w * peak_loss(pred, y, m)
            l_obs = masked_l1(pred, y, (xa[:, 1:2] > 0.5).float())  # 保持观测处
            # 物理约束：pred 聚合回粗像元 == 粗观测（逐样本算，纬度不同）
            l_c = pred.new_zeros(())
            for b in range(args.batch):
                l_c = l_c + cons(torch.pow(10.0, c[b:b + 1]), torch.pow(10.0, pred[b:b + 1]), lat=lats[b])
            l_c = l_c / args.batch
            loss = l_rec + 0.5 * l_obs + args.lam_cons * l_c
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss); tot_rec += float(l_rec); tot_cons += float(l_c)
        if ep % max(1, args.epochs // 10) == 0 or ep == 1:
            print(f"  ep {ep:4d}/{args.epochs}  loss={tot / args.steps_per_epoch:.4f} "
                  f"rec={tot_rec / args.steps_per_epoch:.4f} "
                  f"cons={tot_cons / args.steps_per_epoch:.4e}")

    # ---------------- 评估 ----------------
    model.eval()
    metrics = {}
    with torch.no_grad():
        for i in val_idx:
            d = cache[i]
            xa, xb, y = d["xa"], d["xb"].clone(), d["y"]
            nat = d["valid_nat"]
            # 人工挖洞（固定比例）
            vis = torch.as_tensor(random_block_mask(H, W, args.mask_frac,
                                                    np.random.default_rng(1234)),
                                  device=DEV).view(1, 1, H, W)
            keep = vis.bool() & (nat > 0.5)
            print(f"[mask] month={i} requested={args.mask_frac:.3f} realized={float((~vis).float().mean()):.6f}")
            xa_m = xa.clone()
            xa_m[:, 0:1] = torch.where(keep, xa[:, 0:1], torch.zeros_like(xa[:, 0:1]))
            xa_m[:, 1:2] = keep.float()
            if args.base in ("nn", "kn", "kn3", "idw", "rbf"):
                with torch.no_grad():
                    if args.base == "nn":
                        base_full = nn_fill(xa_m)
                    elif args.base == "idw":
                        base_full = idw_knn_fill(xa_m, k=8, power=2.0)
                    elif args.base == "rbf":
                        base_full = rbf_patch_fill(xa_m, neighbors=24)
                    else:
                        base_full = kn_fill(xa_m, k=1 if args.base == "kn" else 3)
                xa_m = torch.cat([base_full, xa_m[:, 1:2]], dim=1)

            # ---- 守恒目标：必须与 make_batch 里的逻辑**逐字一致** ----
            # 否则评测用的守恒目标与训练时不同，指标会与训练脱节。
            # 先固定住**原始含噪粗场**作为不随参数变化的对照基线，
            # 否则 cons-blend 一改，“粗场”基线的数值也跟着变，跨配置就不可比了。
            coarse_raw_up = xb[:, 0:1].clone()
            c_full = d["coarse"]
            if args.cons_blend > 0:
                fine_lin = torch.pow(10.0, xa_m[:, 0:1])
                masked = torch.where(keep, fine_lin,
                                     torch.full_like(fine_lin, float("nan")))
                c_fine_lin = linear_area_mean(masked, scale, d["lat"])
                obs_lin = torch.pow(10.0, c_full)
                ok = torch.isfinite(c_fine_lin)
                w = float(args.cons_blend)
                blended = blend_linear_observations(obs_lin, c_fine_lin, w)
                c_full = torch.log10(blended.clamp_min(1e-6))
                xb[:, 0:1] = F.interpolate(torch.nan_to_num(c_full, nan=0.0), size=(H, W), mode="nearest")
                xb[:, 1:2] = F.interpolate(torch.isfinite(c_full).float(), size=(H, W), mode="nearest")

            if args.extra_feats:
                feature_coarse = torch.nan_to_num(c_full, nan=0.0)
                sm = F.avg_pool2d(feature_coarse, 3, stride=1, padding=1)
                anom_up = F.interpolate(feature_coarse - sm, size=(H, W), mode="nearest")
                hp_nn = highpass(xa_m[:, 0:1], scale)
                xa_m = torch.cat([xa_m, hp_nn, anom_up], dim=1)
                xb = torch.cat([xb, hp_nn, anom_up], dim=1)
            miss = ((~keep) & (nat > 0.5)).float()          # 只在真实有效的像素上评

            pred = model(xa_m, xb, lat=d["lat"].unsqueeze(0))
            # 基线
            filled_nn = nn_fill(xa_m)                        # 最近邻填补
            coarse_only = coarse_raw_up                      # 固定为原始含噪粗场
            base_mean = 0.5 * (filled_nn + coarse_only)

            # 热点指标：只看真值最高的 5% 像素（源就在这些像素上）
            valid_all = (nat > 0.5)
            if int(valid_all.sum()) > 100:
                thr = torch.quantile(y[valid_all], 0.95)
                hot = valid_all & (y >= thr) & (miss > 0.5)
            else:
                hot = miss > 0.5
            n_hot = float(hot.sum().clamp_min(1))

            for name, p in (("NN填充", filled_nn), ("粗场", coarse_only),
                            ("平均", base_mean), ("我们的方法", pred)):
                mae = masked_l1(p, y, miss).item()
                rmse = float(torch.sqrt(((p - y) ** 2 * miss).sum() / miss.sum().clamp_min(1)))
                hot_mae = float((torch.abs(p - y) * hot.float()).sum() / n_hot)
                peak_bias = float(((p - y) * hot.float()).sum() / n_hot)   # 热门处系统性高/低估
                # 高通（细尺度）指标：直接看“细结构学对了没有”
                ev = miss > 0.5
                hp_p = highpass(p, scale)[ev]
                hp_y = highpass(y, scale)[ev]
                if hp_p.numel() > 10 and float(hp_p.std()) > 1e-8 and float(hp_y.std()) > 1e-8:
                    corr = float(torch.corrcoef(torch.stack([hp_p, hp_y]))[0, 1])
                else:
                    corr = float("nan")
                hp_mae = float((hp_p - hp_y).abs().mean()) if hp_p.numel() else float("nan")
                metrics.setdefault(name, []).append((mae, rmse, hot_mae, peak_bias, corr, hp_mae))
            # 守恒残差：对**含噪粗观测**（运行时真正能约束的量）
            res = float(cons(torch.pow(10.0, d["coarse"]), torch.pow(10.0, pred), lat=d["lat"]))
            # 总量恢复误差：对**无噪真值粗场**（物理上真正有意义的量）
            res_true = float(cons(torch.pow(10.0, d["coarse_true"]), torch.pow(10.0, pred), lat=d["lat"]))
            metrics.setdefault("守恒残差", []).append((res, res, res_true))

    print("\n=== 验证集结果（对数空间，越小越好；corr 越大越好）===")
    print(f"{'方法':<14}{'MAE全场':>10}{'RMSE':>10}{'MAE热门':>10}{'热门偏差':>10}"
          f"{'细结构corr':>11}{'细结构MAE':>11}")
    cons_row = metrics.pop("守恒残差", None)
    agg: dict[str, tuple] = {}
    for name, vals in metrics.items():
        mae = np.mean([v[0] for v in vals])
        rmse = np.mean([v[1] for v in vals])
        hot = np.mean([v[2] for v in vals])
        bias = np.mean([v[3] for v in vals])
        corr = np.nanmean([v[4] for v in vals])
        hp = np.nanmean([v[5] for v in vals])
        agg[name] = (mae, rmse, hot, bias, corr, hp)
        print(f"{name:<14}{mae:>10.4f}{rmse:>10.4f}{hot:>10.4f}{bias:>+10.4f}"
              f"{corr:>11.3f}{hp:>11.4f}")
    cons_res = float("nan")
    cons_res_true = float("nan")
    if cons_row:
        cons_res = float(np.mean([v[0] for v in cons_row]))
        cons_res_true = float(np.mean([v[2] for v in cons_row]))
        print(f"\nLinear coarse consistency [1e15 molecules/cm2] = {cons_res:.3e}")
        print(f"Linear coarse recovery [1e15 molecules/cm2] = {cons_res_true:.3e}")

    # ---- 写入 CSV（追加模式，多次运行累积成一张总表）----
    if args.out_csv:
        import csv
        import os
        new_file = not os.path.exists(args.out_csv)
        with open(args.out_csv, "a", newline="", encoding="utf-8-sig") as f:
            wr = csv.writer(f)
            if new_file:
                wr.writerow(["运行配置", "方法", "MAE全场", "RMSE", "MAE热门",
                             "热门偏差", "细结构corr", "细结构MAE",
                             "守恒残差(对含噪粗观测)", "总量恢复误差(对真值粗场)"])
            for name, m in agg.items():
                # 只有「我们的方法」的守恒残差是实测的；基线按构造另算
                cr = cons_res if name == "我们的方法" else ""
                ct = cons_res_true if name == "我们的方法" else ""
                wr.writerow([run_key, name] + [f"{x:.4f}" for x in m[:4]] +
                            [f"{m[4]:.3f}", f"{m[5]:.4f}",
                             (f"{cr:.2e}" if cr != "" else ""),
                             (f"{ct:.2e}" if ct != "" else "")])
        print(f"已追加写入 {args.out_csv}")


def highpass(x: torch.Tensor, s: int) -> torch.Tensor:
    """去掉自身的粗尺度分量，只留细结构。"""
    pooled = F.avg_pool2d(x, s)
    return x - F.interpolate(pooled, size=x.shape[-2:], mode="nearest")


def kn_fill(xa: torch.Tensor, k: int = 1) -> torch.Tensor:
    """k 近邻填充（尖锐、保留真实细结构）。比 nn_fill 的扩散平滑更接近 RBF 式的形状保真。"""
    from scipy.spatial import cKDTree
    val = xa[:, 0].detach().cpu().numpy()            # (B, H, W)
    msk = xa[:, 1].detach().cpu().numpy() > 0.5      # (B, H, W)
    out = val.copy()
    for b in range(val.shape[0]):
        ok = msk[b]
        m = int(ok.sum())
        if m == 0 or m == ok.size:                   # 全空或全满，无需填充
            continue
        rows, cols = np.nonzero(ok)                  # 有效观测坐标
        hr, hc = np.nonzero(~ok)                     # 待填空洞坐标
        tree = cKDTree(np.column_stack([rows, cols]))
        kk = int(min(k, m))
        _, nn_i = tree.query(np.column_stack([hr, hc]), k=kk)
        # 统一成 (N, kk)；k=1 时 scipy 返回 (N,)，reshape 可兜住
        nn_i = np.asarray(nn_i).reshape(len(hr), kk)
        v = val[b][rows[nn_i], cols[nn_i]]           # (N, kk) 邻居值
        out[b][hr, hc] = v.mean(axis=1)              # (N,) 写入
    return torch.as_tensor(out, device=xa.device, dtype=xa.dtype).unsqueeze(1)


def idw_knn_fill(xa: torch.Tensor, k: int = 8, power: float = 2.0) -> torch.Tensor:
    """距离加权 k 近邻填充（Shepard 插值）。

    为什么需要它：J1 实验证明「把底座变尖锐」（k=1 最近邻）不但没带来形状优势，
    反而全面略差。这说明 RBF 在细结构 corr 上领先（0.392 vs 0.279）靠的**不是尖锐**，
    而是「按距离加权、多邻居平滑插值」这一点。所以这里补上同一机制的底座。

    与 kn_fill 的唯一区别：不做简单平均，而是用 1/d^p 加权。
    """
    from scipy.spatial import cKDTree
    val = xa[:, 0].detach().cpu().numpy()            # (B, H, W)
    msk = xa[:, 1].detach().cpu().numpy() > 0.5
    out = val.copy()
    for b in range(val.shape[0]):
        ok = msk[b]
        m = int(ok.sum())
        if m == 0 or m == ok.size:
            continue
        rows, cols = np.nonzero(ok)
        hr, hc = np.nonzero(~ok)
        pts = np.column_stack([rows, cols]).astype(np.float64)
        tree = cKDTree(pts)
        kk = int(min(k, m))
        dist, nn_i = tree.query(np.column_stack([hr, hc]), k=kk)
        nn_i = np.asarray(nn_i).reshape(len(hr), kk)
        dist = np.asarray(dist).reshape(len(hr), kk)
        w = 1.0 / np.maximum(dist, 1e-3) ** power
        v = val[b][rows[nn_i], cols[nn_i]]           # (N, kk)
        out[b][hr, hc] = (w * v).sum(axis=1) / w.sum(axis=1)
    return torch.as_tensor(out, device=xa.device, dtype=xa.dtype).unsqueeze(1)


def rbf_patch_fill(xa: torch.Tensor, neighbors: int = 24,
                   kernel: str = "linear", smoothing: float = 1e-2) -> torch.Tensor:
    """局部 RBF 插值填充（真正的地统计族方法，与 baselines_published.rbf_fill 同族）。

    用 ``RBFInterpolator`` 的 ``neighbors`` 参数做局部化，避免全局稠密求解（O(n^3)）。
    这样训练时每个 patch 都能承受。
    """
    from scipy.interpolate import RBFInterpolator
    val = xa[:, 0].detach().cpu().numpy()
    msk = xa[:, 1].detach().cpu().numpy() > 0.5
    out = val.copy()
    for b in range(val.shape[0]):
        ok = msk[b]
        m = int(ok.sum())
        if m < 12 or m == ok.size:                   # 局部 RBF 至少需要若干点
            continue
        rows, cols = np.nonzero(ok)
        hr, hc = np.nonzero(~ok)
        pts = np.column_stack([rows, cols]).astype(np.float64)
        dat = val[b][rows, cols].astype(np.float64)
        nb = int(min(neighbors, m - 1))
        try:
            itp = RBFInterpolator(pts, dat, neighbors=nb,
                                  kernel=kernel, smoothing=smoothing)
            out[b][hr, hc] = itp(np.column_stack([hr, hc]).astype(np.float64))
        except Exception:
            # 局部邻域奇异时回退到距离加权均值，保证不中断训练
            from scipy.spatial import cKDTree
            tree = cKDTree(pts)
            kk = int(min(8, m))
            dist, nn_i = tree.query(np.column_stack([hr, hc]), k=kk)
            nn_i = np.asarray(nn_i).reshape(len(hr), kk)
            dist = np.asarray(dist).reshape(len(hr), kk)
            w = 1.0 / np.maximum(dist, 1e-3) ** 2.0
            v = val[b][rows[nn_i], cols[nn_i]]
            out[b][hr, hc] = (w * v).sum(axis=1) / w.sum(axis=1)
    return torch.as_tensor(out, device=xa.device, dtype=xa.dtype).unsqueeze(1)


class SmallUNet(nn.Module):
    """Ordinary U-Net with mask inputs; NOT a partial-convolution reproduction."""

    def __init__(self, c_in: int, c_out: int, base: int = 24, depth: int = 3):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(1, o), nn.GELU(),
                nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(1, o), nn.GELU())

        self.enc = nn.ModuleList()
        chans, c = [], 2 * c_in
        for d in range(depth):
            o = base * (2 ** d)
            self.enc.append(blk(c, o)); chans.append(o); c = o
        self.pool = nn.MaxPool2d(2)
        self.dec = nn.ModuleList()
        for d in reversed(range(depth)):
            o = base * (2 ** d)
            self.dec.append(blk(c + chans[d], o)); c = o
        self.out = nn.Conv2d(c, c_out, 1)

    def forward(self, xa, xb):
        x = torch.cat([xa, xb], dim=1)
        feats = []
        for e in self.enc:
            x = e(x); feats.append(x); x = self.pool(x)
        for d, dec in enumerate(self.dec):
            skip = feats[-1 - d]
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = dec(torch.cat([x, skip], dim=1))
        return self.out(x)


def nn_fill(xa_masked: torch.Tensor) -> torch.Tensor:
    """最简单的基线：把缺测用 3x3 邻域均值反复填补。"""
    v = xa_masked[:, 1:2]
    x = xa_masked[:, 0:1] * v
    k = torch.ones(1, 1, 3, 3, device=x.device) / 9.0
    for _ in range(8):
        num = F.conv2d(x, k, padding=1)
        den = F.conv2d(v, k, padding=1)
        est = num / den.clamp_min(1e-6)
        newly = (v < 0.5) & (den > 0)
        x = torch.where(newly, est, x)
        v = torch.where(newly, torch.ones_like(v), v)
    return x / v.clamp_min(1e-6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", default="anhui_2024_2025_monthly_0.05deg.nc")
    ap.add_argument("--model", default="evidence",
                    choices=["gated", "evidence", "evidence3", "isf", "unet"])
    ap.add_argument("--cons-mode", default="construct", choices=["penalty", "construct"],
                    help="construct = 构造性守恒（精确成立）；penalty = 罚项")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--steps-per-epoch", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mask-frac", type=float, default=0.35, help="人为挖洞比例")
    ap.add_argument("--lam-cons", type=float, default=1.0, help="守恒损失权重（0 = 消融）")
    ap.add_argument("--peak-w", type=float, default=0.0,
                    help="峰值加权损失权重（MCB-DW 空间版，>0 时启用）")
    ap.add_argument("--peak-tau", type=float, default=0.3, help="峰值加权的温度参数")
    ap.add_argument("--base", default="zero",
                    choices=["zero", "nn", "kn", "kn3", "idw", "rbf"],
                    help="缺测处填充：zero=0；nn=扩散填充；kn=最近邻；kn3=3近邻；"
                         "idw=距离加权k近邻；rbf=局部径向基")
    ap.add_argument("--extra-feats", action="store_true",
                    help="额外输入通道：NN填充的细结构 + 格内总量异常")
    ap.add_argument("--coarse-noise", type=float, default=0.0,
                    help="粗源相对高斯噪声 std（0=理想无噪声，0.15≈OMI 量级）")
    ap.add_argument("--omi-nc", default="",
                    help="真实 OMI 粗源 NetCDF（anhui_omi_coarse_2024_2025.nc）。"
                         "给定后粗源换成独立传感器 OMI，不再从真值聚合")
    ap.add_argument("--cons-blend", type=float, default=0.0,
                    help="守恒目标中细观测块均值的权重 w∈[0,1]。"
                         "0=直接用粗观测（原行为）；1=尽可能用细观测块均值；"
                         "中间值=线性融合。目的：避免把含噪粗观测锁进细场")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-csv", default="fusion_metrics_v2.csv")
    args = ap.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
