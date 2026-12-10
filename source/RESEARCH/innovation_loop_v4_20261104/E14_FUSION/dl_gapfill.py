"""DINCAE-style mask-aware gap-filling baselines for the HOKR evaluation protocol.

Two variants, identical architecture and information, different objectives:
  * l1  : masked L1 (deterministic reconstruction)
  * nll : Gaussian negative log-likelihood with a predicted log-variance (DINCAE-style)

These are adaptations, not reproductions of the published models. They use the
same information as the main workflow (features, climate pair, prior, retained
observations, latent), the same training cases, the same 2400x4 budget, and the
same evaluation cases and metric.

Writes into this directory only; the frozen SWJ harness is read-only.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import fcntl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

P = Path(__file__).resolve().parent
ROOT = next(x for x in P.parents if (x / 'research_v3').is_dir())
SWJ = ROOT / 'RESEARCH/codex_mainline_v1_20261101/SWJ_NORMAL_SEED0_V1_20261102'
sys.path.insert(0, str(P))
import gapfill_cache as cache  # noqa: E402

STEPS = 2400
BATCH = 4
IN_CHANNELS = 10 + 2 + 1 + 1 + 1 + 24


def status(payload):
    payload['utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    (P / 'RUN_STATUS.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(payload), flush=True)


def block(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(4, out_ch), nn.SiLU(),
                         nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(4, out_ch), nn.SiLU())


class MaskedUNet(nn.Module):
    def __init__(self, base=24, depth=3, nll=False):
        super().__init__()
        channels = [base * (2 ** i) for i in range(depth + 1)]
        self.stem = nn.Conv2d(IN_CHANNELS, base, 3, padding=1)
        self.enc = nn.ModuleList([block(channels[i], channels[i + 1]) for i in range(depth)])
        self.pool = nn.MaxPool2d(2)
        self.dec = nn.ModuleList([block(channels[i + 1] + channels[i], channels[i])
                                  for i in reversed(range(depth))])
        self.head = nn.Conv2d(channels[0], 2 if nll else 1, 1)

    def forward(self, x):
        h = self.stem(x)
        skips = [h]
        for layer in self.enc:
            h = layer(h)
            skips.append(h)
            h = self.pool(h)
        for layer, skip in zip(self.dec, reversed(skips[:-1])):
            h = F.interpolate(h, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            h = layer(torch.cat([h, skip], 1))
        return self.head(h)


def make_inputs(batch):
    return torch.cat([batch['features'], batch['climate_pair'],
                      batch['p0'].float(), batch['keep'].float(), batch['observed'].float(),
                      batch['latent']], 1)


def build(nll):
    return MaskedUNet(nll=nll).cuda()


def train_one(seed, store, train, loss_kind, steps=STEPS):
    cache.setup()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(loss_kind == 'nll')
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = np.random.default_rng(seed)
    groups = [g for g in ([[r for r in train if r['region'] == region] for region in cache.old.REGIONS]) if g]
    started = time.monotonic()
    for step in range(1, steps + 1):
        group = groups[int(rng.integers(len(groups)))]
        rows = [group[int(rng.integers(len(group)))] for _ in range(BATCH)]
        batch = cache.batch(store, rows)
        miss = batch['miss'].bool()
        out = model(make_inputs(batch))
        pred = torch.where(batch['keep'].bool(), batch['observed'], out[:, :1])
        if loss_kind == 'nll':
            logvar = torch.clamp(out[:, 1:2], -8.0, 8.0)
            target = batch['y']
            nll = 0.5 * (logvar + (pred - target) ** 2 * torch.exp(-logvar))
            loss = nll[miss].mean()
        else:
            loss = (pred - batch['y']).abs()[miss].mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 400 == 0:
            status({'state': 'training', 'arm': loss_kind, 'step': step,
                    'loss': float(loss.detach()), 'seconds': time.monotonic() - started})
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
               P / f'{loss_kind}_seed{seed}_st{steps}_last.pt')
    return model, time.monotonic() - started


def support(case):
    keep = case['keep'].astype(bool)
    h, w = keep.shape[-2:]
    with torch.no_grad():
        basis = cache.gaussian_windows(h, w, 'cuda', torch.float32)
        mass = (basis * torch.from_numpy(keep.reshape(-1)).cuda()[None]).sum(1)
        return (basis * mass[:, None]).sum(0).reshape(1, h, w).cpu().numpy()


def evaluate(tag, model, store, dev, threshold):
    rows = []
    predictions = {}
    model.eval()
    with torch.no_grad():
        for i, record in enumerate(dev):
            case = store.get(record)
            batch = cache.batch(store, [record])
            out = model(make_inputs(batch))
            pred = torch.where(batch['keep'].bool(), batch['observed'], out[:, :1])[0].cpu().numpy()
            keep = case['keep'].astype(bool)
            miss = case['miss'].astype(bool)
            y = case['y']
            assert np.array_equal(pred[keep], case['observed'][keep])
            high = miss & (y > threshold)
            sup = support(case)
            cut = float(np.quantile(sup[miss], .25))
            low = miss & (sup <= cut)
            err = np.abs(pred - y)
            rows.append({'region': record['region'], 'date': record['date'], 'donor': record['donor'],
                         'file': record['file'], 'overall': float(err[miss].mean()),
                         'high': float(err[high].mean()) if high.any() else None,
                         'low_support': float(err[low].mean()) if low.any() else None,
                         'n_query': int(miss.sum()), 'n_high': int(high.sum())})
            predictions['p' + str(i)] = pred[miss].astype(np.float32)
            if out.shape[1] == 2:
                # E14 addition: keep the predicted log-variance so the fusion can
                # weight the two parents by precision.  Only the mean was stored
                # in the original baseline script.  `out` is (1, 2, H, W) and
                # `miss` is (1, H, W), so index the squeezed mask.
                variance = out[:, 1][0].detach().cpu().numpy()[miss[0]]
                predictions['v' + str(i)] = variance.astype(np.float32)
    np.savez_compressed(P / f'{tag}_predictions.npz', **predictions)
    (P / f'{tag}_metrics.json').write_text(json.dumps(rows, ensure_ascii=False))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--loss', choices=['l1', 'nll'], required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--train-fraction', type=float, default=1.0)
    parser.add_argument('--steps', type=int, default=STEPS)
    args = parser.parse_args()

    selection = json.loads((SWJ / 'SELECTION.json').read_text())['records']
    train = [r for r in selection if r['split'] == 'train']
    dev = [r for r in selection if r['split'] == 'dev']
    if args.train_fraction < 1.0:
        rng = np.random.default_rng(0)
        order = rng.permutation(len(train))
        train = [train[i] for i in order[:int(len(train) * args.train_fraction)]]
    threshold = json.loads((SWJ / 'TRAIN_STATISTICS.json').read_text())['high_threshold']
    store = cache.Store()

    lock = open(ROOT / 'RESEARCH' / '_codex_neural_gpu.lock', 'a+')
    status({'state': 'waiting_gpu_lock', 'pid': os.getpid(), 'arm': args.loss})
    fcntl.flock(lock, fcntl.LOCK_EX)

    tag = f'{args.loss}_s{args.seed}_st{args.steps}'
    assert not (P / f'{tag}_metrics.json').exists(), f'{tag} already evaluated'
    model, seconds = train_one(args.seed, store, train, args.loss, args.steps)
    rows = evaluate(tag, model, store, dev, threshold)
    result = {'arm': tag, 'train_cases': len(train), 'dev_cases': len(rows), 'seconds': seconds,
              'overall': float(np.mean([r['overall'] for r in rows])),
              'high': float(np.mean([r['high'] for r in rows if r['high'] is not None])),
              'low_support': float(np.mean([r['low_support'] for r in rows if r['low_support'] is not None]))}
    (P / f'{tag}_RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    status({'state': 'complete', **result})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status({'state': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)[:400]})
        raise
