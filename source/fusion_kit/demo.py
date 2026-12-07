#!/usr/bin/env python3
"""
fusion_kit 自检 demo —— 全部用合成数据，不依赖任何医学/卫星数据。

运行：
    /home/hfuu/miniforge3/envs/ldxray_det/bin/python fusion_kit/demo.py

会逐项校验并打印 PASS/FAIL，重点验证几条「可证伪的性质」：
    P1  GatedFuse / XAttnFuse 输出形状正确、数值有限
    P2  InterventionStableFuse 在初始化时严格等于 xa + xb（零初始化门控的性质）
    P3  RegionEvidenceFuse 的残差尺度在初始化时远小于 1（不会一上来就破坏特征）
    P4  CrossSourceConsistency 训练态会 push 出语义/几何 loss，且能被 pop
    P5  IntegralConservationLoss 在「守恒构造」下 ≈ 0，在「人为破坏」下显著 > 0
    P6  MCBDWLoss 的类权重和归一化，且能写入 SignalBus
"""

from __future__ import annotations

import sys
import torch

sys.path.insert(0, ".")

from fusion_kit import (  # noqa: E402
    GatedFuse, XAttnFuse, InterventionStableFuse, RegionEvidenceFuse,
    CrossSourceConsistency, IntegralConservationLoss,
    push_consistency, pop_consistency, reset_consistency_cache,
    MCBDWLoss, SignalBus,
)

torch.manual_seed(0)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
B, C, H, W = 2, 32, 24, 24

results: list[tuple[str, bool, str]] = []


def check(tag: str, ok: bool, msg: str = "") -> None:
    results.append((tag, bool(ok), msg))
    print(f"  [{'PASS' if ok else 'FAIL'}] {tag}  {msg}")


print(f"device = {DEV}")
xa = torch.randn(B, C, H, W, device=DEV)
xb = torch.randn(B, C, H, W, device=DEV) * 1.5

print("\n=== P1 基础融合算子 ===")
for name, mod in [
    # 注意 GatedFuse 的 in_ch 是「拼接后」的通道数（原仓库调用为 in_ch=2*C, out_ch=C）
    ("GatedFuse", GatedFuse(2 * C, C)),
    ("XAttnFuse", XAttnFuse(C, num_heads=4, reduction=2)),
]:
    mod = mod.to(DEV).eval()
    with torch.no_grad():
        y = mod(xa, xb)
    check(f"{name}.shape", tuple(y.shape) == (B, C, H, W), f"out={tuple(y.shape)}")
    check(f"{name}.finite", bool(torch.isfinite(y).all()), f"mean={y.mean().item():.4f}")

print("\n=== P2 IS-CVF 初始化 == 相加 ===")
is_cvf = InterventionStableFuse(C).to(DEV).eval()
with torch.no_grad():
    y_is, gate = is_cvf(xa, xb)
err = (y_is - (xa + xb)).abs().max().item()
check("IS-CVF@init == xa+xb", err < 1e-5, f"max|diff|={err:.2e}, gate={gate.item():.4f}")
check("IS-CVF@init gate==0.5", abs(gate.item() - 0.5) < 1e-4, f"gate={gate.item():.4f}")

print("\n=== P3 区域证据融合 ===")
ref = RegionEvidenceFuse(C, num_queries=6, projection_dim=32, topk_ratio=0.25).to(DEV).eval()
with torch.no_grad():
    y_ref, aux = ref(xa, xb)
check("RegionEvidenceFuse.shape", tuple(y_ref.shape) == (B, C, H, W), f"out={tuple(y_ref.shape)}")
check("RegionEvidenceFuse.finite", bool(torch.isfinite(y_ref).all()))
check("mask_a.shape", tuple(aux["mask_a"].shape) == (B, 1, H, W), f"{tuple(aux['mask_a'].shape)}")
check("初始化残差尺度远小于 1", aux["residual_scale"].item() < 0.1,
      f"residual_scale={aux['residual_scale'].item():.4f}")
m = aux["mask_a"][0, 0]
check("证据掩码在 [0,1]", bool((m >= -1e-6).all() and (m <= 1 + 1e-6).all()),
      f"min={m.min().item():.3f} max={m.max().item():.3f}")

print("\n=== P4 跨源一致性 ===")
reset_consistency_cache()
csc = CrossSourceConsistency(C, reduction=4, spatial_reduction=2).to(DEV).train()
f1o, f2o = csc(xa, xb)
total = pop_consistency(lambda_sem=1.0, lambda_geo=1.0)
check("CrossSourceConsistency.shape", tuple(f1o.shape) == (B, C, H, W))
# 注意：pop 返回的是 tensor（保留反向图），不是 python float
check("pop 出一致性 loss", torch.is_tensor(total) and total.numel() == 1 and total.detach().item() >= 0.0,
      f"loss={total.detach().item():.6f} type={type(total).__name__}")
check("loss 可反传（保留计算图）", total.requires_grad, f"requires_grad={total.requires_grad}")
check("pop 后缓存被清空", pop_consistency(lambda_sem=1.0, lambda_geo=1.0) == 0.0)

print("\n=== P5 像元积分守恒（核心物理约束）===")
# 细网格 -> 粗网格（s=4），保证严格守恒
s = 4
lat = torch.linspace(15, 60, H, device=DEV)
fine = torch.rand(B, 1, H, W, device=DEV) * 1e16     # 模拟 NO2 柱量 molec/cm2
coarse = torch.nn.functional.avg_pool2d(fine, s, s)  # 粗格点 = 细格点均值
ic = IntegralConservationLoss(scale=s, lat_weight=False).to(DEV)
l_ok = ic(coarse, fine).item()
check("守恒构造 loss ~ 0", l_ok < 1e-8, f"loss={l_ok:.3e}")

# 面积加权版本：必须用「同样加权」构造的 coarse 去比，否则不是同一个约束
# （无权重的 coarse ≠ 加权平均，直接比较会得到非零值，这是测试用例的错误，不是实现错误）
ic_w = IntegralConservationLoss(scale=s, lat_weight=True).to(DEV)
w_row = torch.cos(torch.deg2rad(lat)).clamp_min(1e-6)
w_row = (w_row / w_row.mean()).view(1, 1, H, 1)
num = torch.nn.functional.avg_pool2d(fine * w_row, s, s) * (s * s)
den = torch.nn.functional.avg_pool2d(w_row.expand_as(fine), s, s) * (s * s)
coarse_w = num / den.clamp_min(1e-6)
l_w = ic_w(coarse_w, fine, lat=lat).item()
check("面积加权版（同样加权构造）~ 0", l_w < 1e-6, f"loss={l_w:.3e}")
# 并验证：无权重 coarse 在加权约束下确实不满足（反向对照，证明该约束真的起作用）
l_w_mismatch = ic_w(coarse, fine, lat=lat).item()
check("无权 coarse 在加权约束下不通过（对照）", l_w_mismatch > 0.0,
      f"loss={l_w_mismatch:.3e}（预期 > 0）")

# 人为破坏：把粗网格整体抬升 5%
bad = coarse * 1.05
l_bad = ic(bad, fine).item()
check("破坏守恒后 loss 显著 > 0", l_bad > 0.01 * coarse.mean().item(),
      f"loss={l_bad:.3e} vs coarse_mean={coarse.mean().item():.3e}")

# 缺测（NaN）应被安全忽略
fine_nan = fine.clone()
fine_nan[:, :, :4, :] = float("nan")
l_nan = ic(coarse, fine_nan).item()
check("含 NaN 不产生 NaN", l_nan == l_nan, f"loss={l_nan:.3e}")

print("\n=== P6 MCB-DW 长尾损失 + 信号总线 ===")
logits = torch.randn(16, 5, device=DEV)
targets = (torch.rand(16, 5, device=DEV) > 0.7).float()
bus = SignalBus(momentum=0.9)          # 独立实例，避免污染全局单例
mcb = MCBDWLoss(tau=1.0, w_min=1e-3, momentum=0.9).to(DEV)
loss1 = mcb(logits, targets)
loss2 = mcb(logits, targets)           # 第二次走 EMA 路径
w = mcb.ema_w
check("MCBDWLoss finite", bool(torch.isfinite(loss1) and torch.isfinite(loss2)),
      f"loss1={loss1.item():.4f} loss2={loss2.item():.4f}")
check("类权重归一化", abs(w.sum().item() - 1.0) < 1e-4, f"sum={w.sum().item():.6f}")
check("类权重下界生效", bool((w >= 1e-3 * 0.99).all()), f"min={w.min().item():.5f}")
bus.update_mcb_weights(w)
check("SignalBus 收到权重", bus.w_mcb is not None and bus.w_mcb.shape == (5,),
      f"w_mcb={bus.w_mcb.cpu().numpy().round(4) if bus.w_mcb is not None else None}")

print("\n" + "=" * 64)
n_ok = sum(1 for _, ok, _ in results if ok)
print(f"总计 {len(results)} 项，通过 {n_ok} 项，失败 {len(results) - n_ok} 项")
if n_ok != len(results):
    print("失败项：", [t for t, ok, _ in results if not ok])
    sys.exit(1)
print("全部通过 ✅  —— fusion_kit 已可脱离医学代码独立运行")
