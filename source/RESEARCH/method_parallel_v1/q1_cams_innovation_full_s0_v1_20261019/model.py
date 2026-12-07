import torch
from torch import nn
import common
from research_v3.q1_method import InputUNet, SPATIAL_CHANNELS, TEMPORAL_CHANNELS, SEASON_CHANNELS

class Reconstruction(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in common.ARMS: raise ValueError(arm)
        self.arm = arm
        self.backbone = InputUNet(SPATIAL_CHANNELS + TEMPORAL_CHANNELS + SEASON_CHANNELS + 3,
                                  24, base=24, depth=3)
        self.residual = nn.Conv2d(24, 1, 1)
        self.gate = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.residual.weight); nn.init.zeros_(self.residual.bias)
        nn.init.zeros_(self.gate.weight); nn.init.constant_(self.gate.bias, -2)

    def forward(self, xs, xt, xc, extra):
        if self.arm == 'unet': extra = torch.zeros_like(extra)
        f = self.backbone(torch.cat((xs, xt, xc, extra), 1))
        base = xs[:, :1]
        anchor = base
        if self.arm in ('innovation', 'innovation_climate'):
            anchor = base + torch.sigmoid(self.gate(f)) * (extra[:, 1:2] - base)
        elif self.arm == 'innovation_fixed':
            anchor = (base + extra[:, 1:2]) * .5
        prediction = anchor + self.residual(f)
        return torch.where(xs[:, 1:2] > .5, base, prediction)
