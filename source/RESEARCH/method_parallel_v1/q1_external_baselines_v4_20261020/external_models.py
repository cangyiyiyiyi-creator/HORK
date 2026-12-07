"""Explicit NO2 adaptations, not verbatim reproductions of SST products.

4DVarNet equations: Beauchamp et al., GMD 2023, doi:10.5194/gmd-16-2119-2023;
bilinear/ConvLSTM branch in maxbeauchamp/4dvarnet-sst, commit
1df2e422907195b3443675a65afb10349c33ce0c, contrib/solver.py.
See METHOD_MAPPING.md for changes (including the absence of the VAE branch).
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree


class BilinearPrior(nn.Module):
    def __init__(self, context=48, width=64):
        super().__init__()
        self.enc = nn.Conv2d(context + 1, width, 3, padding=1)
        self.hidden = nn.Conv2d(width, width, 3, padding=1)
        self.linear = nn.Conv2d(width, width, 3, padding=1)
        self.left = nn.Conv2d(width, width, 3, padding=1)
        self.right = nn.Conv2d(width, width, 3, padding=1)
        self.out = nn.Conv2d(2 * width, 1, 3, padding=1)

    def forward(self, state, context):
        z = self.hidden(F.relu(self.enc(torch.cat((state, context), 1))))
        return self.out(torch.cat((self.linear(z), self.left(z) * self.right(z)), 1))


class GradientLSTM(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.width = width
        self.gates = nn.Conv2d(width + 1, width * 4, 3, padding=1)
        self.out = nn.Conv2d(width, 1, 3, padding=1)
        self.dropout = nn.Dropout(.1)

    def forward(self, gradient, hidden, cell):
        gates = self.gates(torch.cat((self.dropout(gradient), hidden), 1))
        i, f, o, g = gates.chunk(4, 1)
        cell = torch.sigmoid(f) * cell + torch.sigmoid(i) * torch.tanh(g)
        hidden = torch.sigmoid(o) * torch.tanh(cell)
        return self.out(hidden), hidden, cell


class VarNetNO2(nn.Module):
    """Current-day anomaly state, frozen historical inputs as 48-channel context.

    Inner objective = prior consistency + observed anomaly MSE. Labels and
    hidden scoring masks are deliberately absent from this interface.
    """
    def __init__(self, steps=15, lr_grad=.2):
        super().__init__()
        self.prior = BilinearPrior()
        self.update = GradientLSTM()
        self.steps, self.lr_grad = steps, lr_grad

    def forward(self, xs, xt, xc, extra):
        context = torch.cat((xs, xt, xc, extra), 1)
        if context.shape[1] != 48:
            raise ValueError('Expected exactly the strong U-Net 48 input channels')
        keep = xs[:, 1:2] > .5
        background = extra[:, :1]
        observed = xs[:, :1] - background
        with torch.enable_grad():
            state = torch.where(keep, observed, torch.zeros_like(observed)).detach().requires_grad_(True)
            hidden = torch.zeros((len(xs), self.update.width, *xs.shape[-2:]), device=xs.device, dtype=xs.dtype)
            cell = torch.zeros_like(hidden)
            norm = None
            for step in range(self.steps):
                residual = state - self.prior(state, context)
                cost = residual.square().mean()
                # Empty observations must give zero observation cost, not NaN.
                cost = cost + ((state - observed).square() * keep).sum() / keep.sum().clamp_min(1)
                gradient = torch.autograd.grad(cost, state, create_graph=self.training)[0]
                if norm is None:
                    norm = gradient.square().mean().sqrt().clamp_min(1e-8)
                update, hidden, cell = self.update(gradient / norm, hidden, cell)
                state = state - update / (step + 1) - self.lr_grad * (step + 1) / self.steps * gradient
                if not self.training:
                    state = state.detach().requires_grad_(True)
                    hidden, cell = hidden.detach(), cell.detach()
            result = background + state
        return torch.where(keep, xs[:, :1], result) if self.training else torch.where(keep, xs[:, :1], result).detach()


def optimal_interpolation(background, observed, keep, coordinates, length, noise,
                          neighbors=32, query_indices=None, batch=128):
    """Local simple kriging / OI with Gaussian covariance, unit signal variance.

    Coordinates are km in a local equirectangular projection; length is km;
    noise is observation/background variance ratio, not a standard deviation.
    No observations -> background. No hard radius cut or hidden-label input.
    """
    background, observed = np.asarray(background, float), np.asarray(observed, float)
    keep = np.asarray(keep, bool)
    xy = np.asarray(coordinates, float).reshape(-1, 2)
    if length <= 0 or noise <= 0 or neighbors < 1:
        raise ValueError('Invalid OI hyperparameters')
    if xy.shape[0] != background.size or observed.shape != background.shape or keep.shape != background.shape:
        raise ValueError('OI shape mismatch')
    q = np.arange(background.size) if query_indices is None else np.asarray(query_indices, dtype=int)
    result = background.ravel()[q].copy()
    ids = np.flatnonzero(keep.ravel())
    if not len(ids):
        return result.reshape(background.shape) if query_indices is None else result
    if not np.isfinite(observed.ravel()[ids]).all() or not np.isfinite(background).all() or not np.isfinite(xy).all():
        raise FloatingPointError('OI nonfinite input')
    obs_xy = xy[ids]
    innovation = (observed - background).ravel()[ids]
    tree = cKDTree(obs_xy)
    k = min(neighbors, len(ids))
    for start in range(0, len(q), batch):
        idx = q[start:start + batch]
        dist, near = tree.query(xy[idx], k=k, workers=1)
        dist, near = dist.reshape(-1, k), near.reshape(-1, k)
        points = obs_xy[near]
        d2 = ((points[:, :, None] - points[:, None, :]) ** 2).sum(-1)
        covariance = np.exp(-.5 * d2 / length ** 2)
        covariance[:, np.arange(k), np.arange(k)] += noise + 1e-8
        weights = np.linalg.solve(covariance, innovation[near][..., None])[..., 0]
        result[start:start + len(idx)] += (np.exp(-.5 * dist ** 2 / length ** 2) * weights).sum(1)
    result = np.where(keep.ravel()[q], observed.ravel()[q], result)
    if not np.isfinite(result).all():
        raise FloatingPointError('OI prediction')
    return result.reshape(background.shape) if query_indices is None else result
