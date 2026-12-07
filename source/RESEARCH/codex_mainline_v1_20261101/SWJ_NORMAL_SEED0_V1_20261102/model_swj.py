import torch
import torch.nn.functional as F

from models import HOKRHier, HOKRGlobal


class HOKRSWJ(HOKRHier):
    """Joint Gaussian-window coefficient field; optionally checkerboard shuffled."""

    def __init__(self, arm, stats, latent_stats, shuffled=False):
        super().__init__(arm, stats, latent_stats)
        self.shuffled = bool(shuffled)

    @staticmethod
    def _windows(h, w, device, dtype):
        yy = (torch.arange(h, device=device, dtype=dtype) + .5) / h
        xx = (torch.arange(w, device=device, dtype=dtype) + .5) / w
        centres = torch.tensor([.125, .375, .625, .875], device=device, dtype=dtype)
        wy = torch.exp(-.5 * ((yy[None] - centres[:, None]) / .2) ** 2)
        wx = torch.exp(-.5 * ((xx[None] - centres[:, None]) / .2) ** 2)
        b = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(16, h * w)
        return b / b.sum(0, keepdim=True)

    @staticmethod
    def _shuffle(b, h, w):
        yy = torch.arange(h, device=b.device)[:, None] * 4 // h
        xx = torch.arange(w, device=b.device)[None, :] * 4 // w
        odd = ((yy + xx) % 2 == 1).reshape(-1)
        rolled = torch.roll(b, shifts=8, dims=0)
        # The fixed permutation is spatial, data-independent and preserves the
        # per-pixel multiset of window values.
        return torch.where(odd[None, :], rolled, b)

    def analyse(self, kernel_base, prior, observed, keep):
        pred, score, leave = HOKRGlobal.analyse(self, kernel_base, prior, observed, keep)
        n, _, h, w = prior.shape
        x = torch.cat((kernel_base, (prior - kernel_base[:, 4:5] * .3) / .1), 1)
        phi = self.kernel(x).flatten(2).transpose(1, 2)
        phi = torch.cat((torch.ones_like(phi[:, :, :1]), phi), 2)

        b0 = self._windows(h, w, x.device, x.dtype)
        b = self._shuffle(b0, h, w) if self.shuffled else b0
        keep_flat = keep.flatten(1).float()
        # Matched objective: shuffled basis also determines mass and precision.
        b_keep = b[None] * keep_flat[:, None, :]
        mass = b_keep.sum(2)
        mass_cl = mass.clamp_min(1)
        local_weight = b_keep / mass_cl[:, :, None]
        s = local_weight.sum(1)
        a = (observed - pred).flatten(1) * keep_flat

        psi = torch.einsum('nmh,nhd->nhmd', b[None].expand(n, -1, -1), phi)
        psi = psi.reshape(n, h * w, 16 * 9)
        A = torch.einsum('nh,nhi,nhj->nij', s, psi, psi)
        d = (F.softplus(self.local_log_ridge) + .01)[None, None]
        d = d * (1.0 + 20.0 / mass_cl)[:, :, None]
        d = d.reshape(n, -1)
        A = A + torch.diag_embed(d)
        A = .5 * (A + A.transpose(-1, -2))
        rhs = torch.einsum('nh,nhi,nh->ni', s, psi, a)
        try:
            theta = torch.linalg.solve(A.double(), rhs.double().unsqueeze(-1)).squeeze(-1).float()
        except RuntimeError:
            eps = 1e-8 * torch.clamp(
                A.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True), min=1.0)
            A = A + torch.diag_embed(eps.expand(-1, A.shape[-1]))
            theta = torch.linalg.solve(A.double(), rhs.double().unsqueeze(-1)).squeeze(-1).float()
        c = torch.einsum('nhi,ni->nh', psi, theta).reshape(n, 1, h, w)
        if getattr(self, 'capture_diagnostics', False):
            self.last_diagnostics = {
                'condition_max':float(torch.linalg.cond(A.detach().double()).max()),
                'relative_solve_residual':float(((A.detach().double() @ theta.detach().double().unsqueeze(-1)).squeeze(-1)-rhs.detach().double()).norm()/rhs.detach().double().norm().clamp_min(1e-20)),
                'correction_abs_mean':float(c.detach().abs().mean()),
                'coefficient_window_variance':float(theta.detach().reshape(n,16,9).var(1).mean())}
        return pred + self.local_gain * c, score, leave
