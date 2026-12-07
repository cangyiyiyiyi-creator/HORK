"""
损失侧组件（原文逐行保留，仅补注释）。

出处：MCB-U-Xray/models/modules/custom_losses/{mcb_loss.py, signals.py}

迁移说明（医学 -> 大气）：
    MCBDW 的机制是「类级预测离散度 -> 软最大化 -> 自适应类权重 -> EMA + detach」。
    它与图像语义完全无关，任何"类别严重长尾"的问题都能用，例如：
      - 排放源类型极不平衡（少数超级源 vs 海量小源）
      - 排放强度分级任务的极不平衡标签
      - 热点/非热点二分类在空间上的极端不平衡
    唯一需要替换的是 `targets` 的含义（医学多标签 -> 源类别 / 强度等级）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_tensor(x, device=None):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach()
    return torch.as_tensor(x, dtype=torch.float32, device=device).detach()


class SignalBus(nn.Module):
    """「损失侧 -> 注意力侧」的轻量信号总线（EMA 平滑 + detach）。

    训练态：每个 step 由 loss/引擎更新；注意力层读取上一次的 EMA 值（更稳）。
    推理态：固定为最后一次 EMA。

    迁移价值：这是把一个全局训练统计量（如类权重、难度）安全地传给网络中间层
    的通用范式，可用来做「用区域偏差统计驱动空间注意力」，而无需改动反向图。
    """

    def __init__(self, momentum: float = 0.9):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("w_mcb", None)
        self.register_buffer("g_strength", None)
        self.register_buffer("difficulty", torch.tensor(0.0))
        self.register_buffer("dv_disagree", torch.tensor(0.0))

    def _ema(self, old, new):
        if new is None:
            return old
        m = self.momentum
        return new.clone() if old is None else old * m + new * (1.0 - m)

    @torch.no_grad()
    def update_mcb_weights(self, w):
        w = _to_tensor(w)
        if w is not None:
            self.w_mcb = self._ema(self.w_mcb, w)

    @torch.no_grad()
    def update_ge_strength(self, g_vec):
        g_vec = _to_tensor(g_vec)
        if g_vec is not None:
            self.g_strength = self._ema(self.g_strength, g_vec)

    @torch.no_grad()
    def update_difficulty(self, d_scalar):
        d_scalar = _to_tensor(d_scalar)
        if d_scalar is not None:
            self.difficulty = self._ema(self.difficulty, d_scalar)

    @torch.no_grad()
    def update_source_disagreement(self, logits_a, logits_b):
        """原 update_dv_disagree_scalar：两源预测分歧的标量 EMA。
        在大气场景里可直接用作「两源不一致程度」的监控量或空间门控信号。"""
        if logits_a is None or logits_b is None:
            return
        pa = logits_a.detach().sigmoid()
        pb = logits_b.detach().sigmoid()
        self.dv_disagree = self._ema(self.dv_disagree, torch.mean(torch.abs(pa - pb)))


# 全局单例：与原实现的用法一致（loss 里 update，attention 里读）
signal_bus = SignalBus()


class MCBDWLoss(nn.Module):
    """MCB-DW：用「类级预测标准差」当难度/不确定性代理，反推出自适应类权重。

    出处：mcb_loss.py::MCBDWLoss（逐行保持，含 EMA buffer 与 stop-gradient）
    公式：
        s_c      = Std_b(sigmoid(z_{:,c}))                 # 类 c 的预测离散度
        w        = softmax(s / tau);  w = clamp(w, w_min);  w /= w.sum()
        w_ema   <- momentum * w_ema + (1-momentum) * stopgrad(w)
        L        = mean_{b,c} w_ema[c] * BCE(z_{b,c}, t_{b,c})
    """

    def __init__(self, tau: float = 1.0, w_min: float = 1e-3,
                 momentum: float = 0.9, reduction: str = "mean"):
        super().__init__()
        self.tau = float(tau)
        self.w_min = float(w_min)
        self.momentum = float(momentum)
        self.reduction = reduction
        self.register_buffer("ema_w", torch.empty(0))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        b, c = logits.shape
        p = torch.sigmoid(logits)                        # [B,C]
        cls_std = p.std(dim=0, unbiased=False)           # [C]
        w = torch.softmax(cls_std / max(self.tau, 1e-8), dim=0)
        w = torch.clamp(w, min=self.w_min)
        w = w / w.sum()                                  # 归一化，防尺度漂移

        signal_bus.update_mcb_weights(w)                 # 传给注意力侧

        if self.ema_w.numel() != c:
            self.ema_w = w.detach().clone()
        else:
            self.ema_w.mul_(self.momentum).add_(w.detach(), alpha=1.0 - self.momentum)

        class_weights = self.ema_w.detach()              # 当步视作常量（保持凸性）
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        loss_mat = bce * class_weights.unsqueeze(0)
        return loss_mat.mean() if self.reduction == "mean" else loss_mat.sum()
