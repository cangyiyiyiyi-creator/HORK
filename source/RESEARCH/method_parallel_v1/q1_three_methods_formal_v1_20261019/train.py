import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import math
import random
import time
import numpy as np
import torch

from common import (
    BACKBONE_STEPS, BASE_CACHE, CONTINUE_STEPS, CORRECTOR_STEPS, COKR_ARMS,
    CORRECTOR_ARMS, HOKR_ARMS, OSLR_ARMS, REGIONS, ROOT, RUNS, STRONG_STEPS,
    VALIDATION_EVERY, run_dir, seed_cache, sha, verify_freeze, write,
)
from data import (
    BaseCases, SeedCases, StrongCases, build_seed_cache, macro,
)
from models import Reconstruction, StrongReconstruction, build_corrector
from research_v2.train_multiyear_fusion import sample_patch


ARCHIVED_SEED0 = {
    'satellite_coarse': 'q1_cams_coarse_satellite_coarse_s0_v1',
    'cams_fit': 'q1_ccl_cams_insample_s0_v1',
    'climate_fit': 'q1_cka_paired_climate_fit_s0_v1',
    'cams_hidden': 'q1_hierarchical_kernel_cams_noaux_s0_v1',
    'climate_hidden': 'q1_hokr_hidden_climate_hidden_s0_v1',
}


class EarlyStopping:
    def __init__(self, patience=4):
        self.patience = patience
        self.best = float('inf')
        self.best_step = None
        self.bad = 0

    def update(self, value, step):
        if not math.isfinite(value):
            raise FloatingPointError('nonfinite validation')
        improved = value < self.best
        if improved:
            self.best = value
            self.best_step = step
            self.bad = 0
        elif step > 0:
            self.bad += 1
        return improved, self.bad >= self.patience


def setup(seed):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    return torch.device('cuda')


def unet_starts(size, patch):
    if size < patch:
        raise ValueError('field smaller than patch')
    return sorted(set(list(range(0, size - patch + 1, patch // 2)) + [size - patch]))


@torch.no_grad()
def evaluate_unet(model, cases, device):
    rows = []
    model.eval()
    for idx in range(len(cases)):
        case = cases[idx]
        h, w = case['y'].shape[-2:]
        p = 40
        total = np.zeros((h, w))
        den = np.zeros_like(total)
        edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, p)))
        weight = edge[:, None] * edge[None, :]
        positions = [(i, j) for i in unet_starts(h, p) for j in unet_starts(w, p)]
        for start in range(0, len(positions), 12):
            crops = positions[start:start + 12]
            inputs = [torch.stack([case[k][:, i:i + p, j:j + p] for i, j in crops]).to(device)
                      for k in ('xs', 'xt', 'xc', 'extra')]
            pred = model(*inputs)[:, 0].cpu().numpy()
            if not np.isfinite(pred).all():
                raise FloatingPointError('prediction')
            for (i, j), a in zip(crops, pred):
                total[i:i + p, j:j + p] += a * weight
                den[i:i + p, j:j + p] += weight
        pred = total / den
        mask = case['miss'][0].numpy().astype(bool)
        y = case['y'][0].numpy()
        rows.append({
            'region': case['region'], 'date': case['date'], 'donor': case['donor'],
            'mae': float(np.abs(pred[mask] - y[mask]).mean()),
            'n_hidden': int(mask.sum())})
    return rows


def stack(cases, keys, device):
    return [torch.stack([c[k] for c in cases]).to(device) for k in keys]


@torch.no_grad()
def evaluate_corrector(model, cases, device, keys):
    rows = {}
    model.eval()
    for region in REGIONS:
        ids = [i for i, r in enumerate(cases.records) if r['region'] == region]
        for start in range(0, len(ids), 8):
            batch = [cases[i] for i in ids[start:start + 8]]
            prediction = model(*stack(batch, keys, device)).cpu().numpy()
            for c, p in zip(batch, prediction):
                mask = c['miss'][0].numpy().astype(bool)
                y = c['y'][0].numpy()
                if not np.isfinite(p).all():
                    raise FloatingPointError('prediction')
                rows[c['file']] = {
                    'region': c['region'], 'date': c['date'], 'donor': c['donor'],
                    'mae': float(np.abs(p[0][mask] - y[mask]).mean()),
                    'n_hidden': int(mask.sum())}
    return [rows[c['file']] for c in cases.records]


def regions_dict(rows):
    return {r: float(np.mean([
        np.mean([x['mae'] for x in rows if x['region'] == r and x['date'][5:7] == f'{m:02d}'])
        for m in range(1, 13)])) for r in REGIONS}


def compare_rows(rows, reference, label, require_step=None, reference_step=None):
    key = lambda r: (r['region'], r['date'], r['donor'])
    ref = {key(r): r for r in reference}
    if set(ref) != set(map(key, rows)):
        raise RuntimeError(label + ': case sets differ')
    delta = max(abs(r['mae'] - ref[key(r)]['mae']) for r in rows)
    if delta > 1e-10:
        raise RuntimeError(label + f': case MAE replay differs ({delta})')
    if require_step is not None and reference_step is not None and require_step != reference_step:
        raise RuntimeError(label + ': selected step differs')
    print(json.dumps({'archive_replay': label, 'max_case_mae_difference': delta}), flush=True)


def prepared_out(kind, seed, arm=None):
    out = run_dir(kind, seed, arm)
    if (out / 'manifest.json').exists():
        return out, json.loads((out / 'manifest.json').read_text())
    if out.exists():
        raise RuntimeError('partial run exists without manifest: ' + str(out))
    return out, None


def reuse_backbone_0():
    frozen = verify_freeze()
    out = run_dir('backbone', 0)
    source = ROOT / 'RESEARCH/runs/q1_cams_full_unet_s0_v1'
    if (out / 'manifest.json').exists():
        old = json.loads((out / 'manifest.json').read_text())
        if old.get('reused_from') != str(source.relative_to(ROOT)):
            raise RuntimeError('existing seed-0 backbone wrapper differs')
        return
    if out.exists():
        raise RuntimeError('partial seed-0 backbone wrapper')
    out.mkdir(exist_ok=False)
    os.symlink(source / 'selected.pt', out / 'selected.pt')
    os.symlink(source / 'selected_dev.json', out / 'selected_dev.json')
    old = json.loads((source / 'manifest.json').read_text())
    result = {
        'arm': 'unet', 'seed': 0, 'max_steps': old['max_steps'],
        'actual_steps': old['actual_steps'], 'selected_step': old['selected_step'],
        'macro_mae': old['macro_mae'], 'last_macro_mae': old['last_macro_mae'],
        'regions': old['regions'], 'parameters': old['parameters'],
        'seconds': old['seconds'], 'train_cases': old['train_cases'],
        'dev_cases': old['dev_cases'],
        'checkpoint_sha256': sha(source / 'selected.pt'),
        'reused_from': str(source.relative_to(ROOT)),
        'reuse_note': 'verified archive seed-0 backbone; exact replay, not retrained',
        'freeze_sha256': frozen, 'no_2025': True}
    write(out / 'manifest.json', result)
    print(json.dumps({'reused_seed0_backbone': result['checkpoint_sha256']}), flush=True)


def reuse_strong_0():
    frozen = verify_freeze()
    out = run_dir('strong', 0)
    source = ROOT / 'RESEARCH/runs/q1_unet_same_information_unet_coords_s0_v2'
    if (out / 'manifest.json').exists():
        old = json.loads((out / 'manifest.json').read_text())
        if old.get('reused_from') != str(source.relative_to(ROOT)):
            raise RuntimeError('existing seed-0 strong wrapper differs')
        return
    if out.exists():
        raise RuntimeError('partial seed-0 strong wrapper')
    out.mkdir(exist_ok=False)
    os.symlink(source / 'selected.pt', out / 'selected.pt')
    os.symlink(source / 'selected_dev.json', out / 'selected_dev.json')
    old = json.loads((source / 'manifest.json').read_text())
    result = {
        'arm': 'unet_coords', 'seed': 0, 'max_steps': old['max_steps'],
        'actual_steps': old['actual_steps'], 'selected_step': old['selected_step'],
        'macro_mae': old['macro_mae'], 'last_macro_mae': old['last_macro_mae'],
        'regions': old['regions'], 'parameters': old['parameters'],
        'seconds': old['seconds'], 'train_cases': old.get('train_cases', 1861),
        'dev_cases': old.get('dev_cases', 903),
        'checkpoint_sha256': sha(source / 'selected.pt'),
        'reused_from': str(source.relative_to(ROOT)),
        'reuse_note': 'verified archive seed-0 strong U-Net; exact replay, not retrained',
        'freeze_sha256': frozen, 'no_2025': True}
    write(out / 'manifest.json', result)
    print(json.dumps({'reused_seed0_strong': result['checkpoint_sha256']}), flush=True)


def reuse_corrector_0(arm):
    frozen = verify_freeze()
    source = RUNS / ARCHIVED_SEED0[arm]
    out = run_dir('corrector', 0, arm)
    if (out / 'manifest.json').exists():
        old = json.loads((out / 'manifest.json').read_text())
        if old.get('reused_from') != str(source.relative_to(ROOT)):
            raise RuntimeError('existing seed-0 corrector wrapper differs')
        return
    if out.exists():
        raise RuntimeError('partial seed-0 corrector wrapper')
    out.mkdir(exist_ok=False)
    os.symlink(source / 'selected.pt', out / 'selected.pt')
    os.symlink(source / 'selected_dev.json', out / 'selected_dev.json')
    old = json.loads((source / 'manifest.json').read_text())
    cache_manifest = seed_cache(0) / 'manifest.json'
    seed_manifest = json.loads(cache_manifest.read_text())
    params = old.get('parameters_trainable', old.get('parameters'))
    effective = old.get('parameters_effectively_active', params)
    result = {
        'arm': arm, 'seed': 0,
        'max_steps': old.get('max_steps', CORRECTOR_STEPS),
        'actual_steps': old.get('actual_steps', CORRECTOR_STEPS),
        'selected_step': old['selected_step'],
        'macro_mae': old['macro_mae'], 'last_macro_mae': old.get('last_macro_mae'),
        'regions': old['regions'],
        'parameters_trainable': params,
        'parameters_effectively_active': effective,
        'teacher_frozen': True,
        'teacher_sha256': old.get('teacher_sha256', seed_manifest['teacher_sha256']),
        'seed_cache_sha256': sha(cache_manifest),
        'checkpoint_sha256': sha(source / 'selected.pt'),
        'last_checkpoint_sha256': sha(source / 'last.pt') if (source / 'last.pt').exists()
        else sha(source / 'selected.pt'),
        'source_freeze': frozen,
        'reused_from': str(source.relative_to(ROOT)),
        'reuse_note': 'verified archive seed-0 corrector on the exact seed-0 cache',
        'loss': ('hidden+insample' if arm in COKR_ARMS and arm != 'cams_no_aux'
                 else 'hidden'),
        'seconds': old.get('seconds', 0.),
        'no_2025': True}
    write(out / 'manifest.json', result)
    print(json.dumps({'reused_seed0_corrector': arm,
                      'checkpoint_sha256': result['checkpoint_sha256']}), flush=True)


def run_backbone(seed):
    if seed == 0:
        return reuse_backbone_0()
    frozen = verify_freeze()
    manifest = json.loads((BASE_CACHE / 'manifest.json').read_text())
    out, old = prepared_out('backbone', seed)
    if old is not None:
        if old['freeze_sha256'] != frozen:
            raise RuntimeError('completed backbone differs from current freeze')
        return
    out.mkdir(exist_ok=False)
    device = setup(seed)
    train = BaseCases([r for r in manifest['records'] if r['split'] == 'train'])
    dev = BaseCases([r for r in manifest['records'] if r['split'] == 'dev'])
    model = Reconstruction('unet').to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    groups = [[i for i, r in enumerate(train.records) if r['region'] == region]
              for region in REGIONS]
    if any(not g for g in groups):
        raise RuntimeError('empty train region')
    history = []
    losses = []
    best_rows = None
    stopping = EarlyStopping(4)
    t0 = time.monotonic()
    first_would_stop = None
    for step in range(BACKBONE_STEPS + 1):
        if step:
            selected = []
            crops = []
            for _ in range(4):
                group = groups[int(rng.integers(3))]
                case = train[group[int(rng.integers(len(group)))]]
                selected.append(case)
                crops.append(sample_patch(case, 40, rng))
            stack_fn = lambda k: torch.stack(
                [c[k][:, i:i + 40, j:j + 40] for c, (i, j) in zip(selected, crops)]).to(device)
            model.train()
            pred = model(*(stack_fn(k) for k in ('xs', 'xt', 'xc', 'extra')))
            mask = stack_fn('miss').bool()
            target = stack_fn('y')
            if not mask.any():
                raise RuntimeError('empty hidden batch')
            loss = (pred - target).abs()[mask].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append({'step': step, 'loss': float(loss.detach().cpu())})
            if step % 100 == 0:
                write(out / 'losses.json', losses)
                write(out / 'progress.json', {'arm': 'unet', 'step': step,
                                              'cap': BACKBONE_STEPS,
                                              'elapsed_seconds': time.monotonic() - t0})
        if step % VALIDATION_EVERY == 0:
            rows = evaluate_unet(model, dev, device)
            value = macro(rows)
            improved, stop = stopping.update(value, step)
            if stop and first_would_stop is None:
                first_would_stop = step
            history.append({
                'step': step, 'macro_mae': value, 'bad_checks': stopping.bad,
                'mean_recent_train_loss': float(np.mean([x['loss'] for x in losses[-200:]]))
                if losses else None,
                'elapsed_seconds': time.monotonic() - t0})
            write(out / f'dev_step{step:04d}.json', rows)
            write(out / 'history.json', history)
            if improved:
                best_rows = rows
                torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                           out / 'selected.pt')
            print(json.dumps({'task': 'backbone', 'seed': seed, **history[-1]}), flush=True)
    actual_step = step
    if actual_step != BACKBONE_STEPS or len(history) != BACKBONE_STEPS // VALIDATION_EVERY + 1:
        raise RuntimeError('backbone fixed budget violated')
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
               out / 'last.pt')
    write(out / 'losses.json', losses)
    write(out / 'selected_dev.json', best_rows)
    result = {
        'arm': 'unet', 'seed': seed, 'max_steps': BACKBONE_STEPS, 'actual_steps': actual_step,
        'selected_step': stopping.best_step, 'first_would_early_stop': first_would_stop,
        'early_stopping': False, 'stop_reason': 'fixed_budget_cap',
        'validation_opportunities': len(history),
        'macro_mae': stopping.best, 'last_macro_mae': history[-1]['macro_mae'],
        'regions': regions_dict(best_rows),
        'parameters': sum(p.numel() for p in model.parameters()),
        'seconds': time.monotonic() - t0, 'freeze_sha256': frozen,
        'checkpoint_sha256': sha(out / 'selected.pt'),
        'last_checkpoint_sha256': sha(out / 'last.pt'),
        'base_cache_sha256': sha(BASE_CACHE / 'manifest.json'),
        'train_cases': len(train), 'dev_cases': len(dev), 'no_2025': True}
    verify_freeze()
    write(out / 'manifest.json', result)
    if seed == 0:
        archive = ROOT / 'RESEARCH/runs/q1_cams_full_unet_s0_v1'
        old_manifest = json.loads((archive / 'manifest.json').read_text())
        if abs(stopping.best - old_manifest['macro_mae']) > 1e-10:
            raise RuntimeError('seed 0 backbone does not replay archived macro')
        if stopping.best_step != old_manifest['selected_step']:
            raise RuntimeError('seed 0 backbone does not replay archived selected step')
        compare_rows(best_rows, json.loads((archive / 'selected_dev.json').read_text()),
                     'backbone_seed0_archive', stopping.best_step, old_manifest['selected_step'])
        print(json.dumps({'archive_replay': 'backbone_seed0', 'macro_mae': stopping.best}),
              flush=True)


def run_strong(seed):
    if seed == 0:
        return reuse_strong_0()
    frozen = verify_freeze()
    manifest = json.loads((BASE_CACHE / 'manifest.json').read_text())
    out, old = prepared_out('strong', seed)
    if old is not None:
        if old['freeze_sha256'] != frozen:
            raise RuntimeError('completed strong U-Net differs from current freeze')
        return
    out.mkdir(exist_ok=False)
    device = setup(seed)
    train = StrongCases([r for r in manifest['records'] if r['split'] == 'train'])
    dev = StrongCases([r for r in manifest['records'] if r['split'] == 'dev'])
    model = StrongReconstruction('unet_coords').to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    groups = [[i for i, r in enumerate(train.records) if r['region'] == region]
              for region in REGIONS]
    history = []
    losses = []
    best_rows = None
    stopping = EarlyStopping(4)
    t0 = time.monotonic()
    for step in range(STRONG_STEPS + 1):
        if step:
            selected = []
            crops = []
            for _ in range(4):
                group = groups[int(rng.integers(3))]
                case = train[group[int(rng.integers(len(group)))]]
                selected.append(case)
                crops.append(sample_patch(case, 40, rng))
            stack_fn = lambda k: torch.stack(
                [c[k][:, i:i + 40, j:j + 40] for c, (i, j) in zip(selected, crops)]).to(device)
            model.train()
            pred = model(*(stack_fn(k) for k in ('xs', 'xt', 'xc', 'extra')))
            mask = stack_fn('miss').bool()
            target = stack_fn('y')
            if not mask.any():
                raise RuntimeError('empty hidden batch')
            loss = (pred - target).abs()[mask].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append({'step': step, 'loss': float(loss.detach().cpu())})
            if step % 100 == 0:
                write(out / 'losses.json', losses)
                write(out / 'progress.json', {'arm': 'unet_coords', 'step': step,
                                              'cap': STRONG_STEPS,
                                              'elapsed_seconds': time.monotonic() - t0})
        if step % VALIDATION_EVERY == 0:
            rows = evaluate_unet(model, dev, device)
            value = macro(rows)
            improved, stop = stopping.update(value, step)
            history.append({
                'step': step, 'macro_mae': value, 'bad_checks': stopping.bad,
                'mean_recent_train_loss': float(np.mean([x['loss'] for x in losses[-200:]]))
                if losses else None,
                'elapsed_seconds': time.monotonic() - t0})
            write(out / f'dev_step{step:04d}.json', rows)
            write(out / 'history.json', history)
            if improved:
                best_rows = rows
                torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                           out / 'selected.pt')
            print(json.dumps({'task': 'strong', 'seed': seed, **history[-1]}), flush=True)
    actual_step = step
    if actual_step != STRONG_STEPS or len(history) != STRONG_STEPS // VALIDATION_EVERY + 1:
        raise RuntimeError('strong fixed budget violated')
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
               out / 'last.pt')
    write(out / 'losses.json', losses)
    write(out / 'selected_dev.json', best_rows)
    result = {
        'arm': 'unet_coords', 'seed': seed, 'max_steps': STRONG_STEPS,
        'actual_steps': actual_step, 'selected_step': stopping.best_step,
        'early_stopping': False, 'stop_reason': 'fixed_budget_cap',
        'validation_opportunities': len(history),
        'macro_mae': stopping.best, 'last_macro_mae': history[-1]['macro_mae'],
        'regions': regions_dict(best_rows),
        'parameters': sum(p.numel() for p in model.parameters()),
        'seconds': time.monotonic() - t0, 'freeze_sha256': frozen,
        'checkpoint_sha256': sha(out / 'selected.pt'),
        'last_checkpoint_sha256': sha(out / 'last.pt'),
        'base_cache_sha256': sha(BASE_CACHE / 'manifest.json'),
        'train_cases': len(train), 'dev_cases': len(dev), 'no_2025': True}
    verify_freeze()
    write(out / 'manifest.json', result)
    if seed == 0:
        archive = ROOT / 'RESEARCH/runs/q1_unet_same_information_unet_coords_s0_v2'
        old_manifest = json.loads((archive / 'manifest.json').read_text())
        if abs(stopping.best - old_manifest['macro_mae']) > 1e-10:
            raise RuntimeError('seed 0 strong U-Net does not replay archived macro')
        if stopping.best_step != old_manifest['selected_step']:
            raise RuntimeError('seed 0 strong U-Net does not replay archived selected step')
        compare_rows(best_rows, json.loads((archive / 'selected_dev.json').read_text()),
                     'strong_seed0_archive', stopping.best_step, old_manifest['selected_step'])
        print(json.dumps({'archive_replay': 'strong_seed0', 'macro_mae': stopping.best}),
              flush=True)


def run_continue(seed):
    frozen = verify_freeze()
    manifest = json.loads((BASE_CACHE / 'manifest.json').read_text())
    base = run_dir('backbone', seed)
    if not (base / 'manifest.json').exists():
        raise RuntimeError('backbone run missing for continuation')
    base_manifest = json.loads((base / 'manifest.json').read_text())
    out, old = prepared_out('continue', seed)
    if old is not None:
        if old['freeze_sha256'] != frozen:
            raise RuntimeError('completed continuation differs from current freeze')
        return
    out.mkdir(exist_ok=False)
    device = setup(seed)
    train = BaseCases([r for r in manifest['records'] if r['split'] == 'train'])
    dev = BaseCases([r for r in manifest['records'] if r['split'] == 'dev'])
    model = Reconstruction('unet')
    model.load_state_dict(torch.load(base / 'selected.pt', map_location='cpu', weights_only=True))
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    groups = [[i for i, r in enumerate(train.records) if r['region'] == region]
              for region in REGIONS]
    history = []
    losses = []
    best_rows = None
    stopping = EarlyStopping(4)
    t0 = time.monotonic()
    for step in range(CONTINUE_STEPS + 1):
        if step:
            selected = []
            crops = []
            for _ in range(4):
                group = groups[int(rng.integers(3))]
                case = train[group[int(rng.integers(len(group)))]]
                selected.append(case)
                crops.append(sample_patch(case, 40, rng))
            stack_fn = lambda k: torch.stack(
                [c[k][:, i:i + 40, j:j + 40] for c, (i, j) in zip(selected, crops)]).to(device)
            model.train()
            pred = model(*(stack_fn(k) for k in ('xs', 'xt', 'xc', 'extra')))
            mask = stack_fn('miss').bool()
            target = stack_fn('y')
            loss = (pred - target).abs()[mask].mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append({'step': step, 'loss': float(loss.detach().cpu())})
            if step % 100 == 0:
                write(out / 'losses.json', losses)
                write(out / 'progress.json', {'arm': 'unet_continue', 'step': step,
                                              'cap': CONTINUE_STEPS,
                                              'elapsed_seconds': time.monotonic() - t0})
        if step % VALIDATION_EVERY == 0:
            rows = evaluate_unet(model, dev, device)
            value = macro(rows)
            improved, stop = stopping.update(value, step)
            history.append({
                'step': step, 'macro_mae': value, 'bad_checks': stopping.bad,
                'mean_recent_train_loss': float(np.mean([x['loss'] for x in losses[-200:]]))
                if losses else None,
                'elapsed_seconds': time.monotonic() - t0})
            write(out / f'dev_step{step:04d}.json', rows)
            write(out / 'history.json', history)
            if improved:
                best_rows = rows
                torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                           out / 'selected.pt')
            print(json.dumps({'task': 'continue', 'seed': seed, **history[-1]}), flush=True)
    actual_step = step
    if actual_step != CONTINUE_STEPS or len(history) != CONTINUE_STEPS // VALIDATION_EVERY + 1:
        raise RuntimeError('continuation fixed budget violated')
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
               out / 'last.pt')
    write(out / 'losses.json', losses)
    write(out / 'selected_dev.json', best_rows)
    result = {
        'arm': 'unet_continue', 'seed': seed, 'max_steps': CONTINUE_STEPS,
        'actual_steps': actual_step, 'selected_step': stopping.best_step,
        'early_stopping': False, 'stop_reason': 'fixed_budget_cap',
        'validation_opportunities': len(history),
        'macro_mae': stopping.best, 'last_macro_mae': history[-1]['macro_mae'],
        'regions': regions_dict(best_rows),
        'parameters': sum(p.numel() for p in model.parameters()),
        'seconds': time.monotonic() - t0, 'freeze_sha256': frozen,
        'checkpoint_sha256': sha(out / 'selected.pt'),
        'last_checkpoint_sha256': sha(out / 'last.pt'),
        'base_checkpoint_sha256': base_manifest['checkpoint_sha256'],
        'base_selected_step': base_manifest['selected_step'],
        'base_macro_mae': base_manifest['macro_mae'],
        'total_optimization_budget': BACKBONE_STEPS + CONTINUE_STEPS,
        'train_cases': len(train), 'dev_cases': len(dev), 'no_2025': True}
    verify_freeze()
    write(out / 'manifest.json', result)


CORRECTOR_KEYS = {
    'oslr': ('features', 'climate_pair', 'p0', 'keep', 'observed'),
    'meta': ('features', 'climate_pair', 'p0', 'keep', 'observed', 'latent',
             'kernel_base', 'prior_cams', 'prior_climate'),
}


def run_corrector(seed, arm):
    if seed == 0 and arm in ARCHIVED_SEED0:
        return reuse_corrector_0(arm)
    frozen = verify_freeze()
    cache = seed_cache(seed)
    manifest_path = cache / 'manifest.json'
    if not manifest_path.exists():
        raise RuntimeError('seed cache missing: ' + str(cache))
    manifest = json.loads(manifest_path.read_text())
    backbone = run_dir('backbone', seed)
    backbone_manifest = json.loads((backbone / 'manifest.json').read_text())
    if manifest['teacher_sha256'] != backbone_manifest['checkpoint_sha256']:
        raise RuntimeError('seed cache is not bound to this backbone')
    out, old = prepared_out('corrector', seed, arm)
    if old is not None:
        if old['source_freeze'] != frozen:
            raise RuntimeError('completed corrector differs from current freeze')
        return
    out.mkdir(exist_ok=False)
    device = setup(seed)
    with_kernel = arm not in OSLR_ARMS
    train = SeedCases([r for r in manifest['records'] if r['split'] == 'train'], with_kernel)
    dev = SeedCases([r for r in manifest['records'] if r['split'] == 'dev'], with_kernel)
    train.bind(cache)
    dev.bind(cache)
    model = build_corrector(arm, manifest['statistics'], manifest['latent_statistics']).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    groups = [[i for i, r in enumerate(train.records) if r['region'] == region]
              for region in REGIONS]
    keys = CORRECTOR_KEYS['oslr'] if arm in OSLR_ARMS else CORRECTOR_KEYS['meta']
    history = []
    losses = []
    best_rows = None
    stopping = EarlyStopping(4)
    t0 = time.monotonic()
    for step in range(CORRECTOR_STEPS + 1):
        if step:
            group = groups[int(rng.integers(3))]
            batch = [train[group[int(rng.integers(len(group)))]] for _ in range(4)]
            model.train()
            if arm in OSLR_ARMS:
                pred = model(*stack(batch, keys, device))
                crossfit = torch.zeros(())
                insample = torch.zeros(())
            else:
                pred, crossfit, insample = model(
                    *stack(batch, keys, device), return_aux=True)
            y, mask = stack(batch, ('y', 'miss'), device)
            mask = mask.bool()
            hidden = (pred - y).abs()[mask].mean()
            if arm in OSLR_ARMS or arm in HOKR_ARMS or arm == 'cams_no_aux':
                loss = hidden
            else:
                loss = hidden + insample
            if not torch.isfinite(loss):
                raise FloatingPointError('loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append({'step': step, 'loss': float(loss.detach().cpu()),
                           'hidden': float(hidden.detach().cpu()),
                           'crossfit': float(crossfit.detach().cpu()),
                           'insample': float(insample.detach().cpu())})
            if step % 100 == 0:
                write(out / 'losses.json', losses)
                write(out / 'progress.json', {'arm': arm, 'seed': seed, 'step': step,
                                              'cap': CORRECTOR_STEPS,
                                              'elapsed_seconds': time.monotonic() - t0})
        if step % VALIDATION_EVERY == 0:
            rows = evaluate_corrector(model, dev, device, keys)
            value = macro(rows)
            if step == 0:
                baseline = json.loads((cache / 'teacher_dev.json').read_text())
                compare_rows(rows, baseline, f'{arm}_seed{seed}_zero_adapter')
            improved, stop = stopping.update(value, step)
            history.append({
                'step': step, 'macro_mae': value, 'bad_checks': stopping.bad,
                'mean_recent_train_loss': float(np.mean([x['loss'] for x in losses[-200:]]))
                if losses else None,
                'elapsed_seconds': time.monotonic() - t0})
            write(out / f'dev_step{step:04d}.json', rows)
            write(out / 'history.json', history)
            if improved:
                best_rows = rows
                torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                           out / 'selected.pt')
            print(json.dumps({'task': 'corrector', 'arm': arm, 'seed': seed,
                              **history[-1]}), flush=True)
    actual_step = step
    if actual_step != CORRECTOR_STEPS or len(history) != CORRECTOR_STEPS // VALIDATION_EVERY + 1:
        raise RuntimeError('corrector fixed budget violated')
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
               out / 'last.pt')
    write(out / 'losses.json', losses)
    write(out / 'selected_dev.json', best_rows)
    effective = sum(p.numel() for p in model.parameters())
    if arm == 'cams_unconditioned':
        effective -= 321
    result = {
        'arm': arm, 'seed': seed, 'max_steps': CORRECTOR_STEPS,
        'actual_steps': actual_step, 'selected_step': stopping.best_step,
        'early_stopping': False, 'stop_reason': 'fixed_budget_cap',
        'validation_opportunities': len(history),
        'macro_mae': stopping.best, 'last_macro_mae': history[-1]['macro_mae'],
        'regions': regions_dict(best_rows),
        'parameters_trainable': sum(p.numel() for p in model.parameters()),
        'parameters_effectively_active': effective,
        'teacher_frozen': True, 'teacher_sha256': manifest['teacher_sha256'],
        'seed_cache_sha256': sha(manifest_path),
        'checkpoint_sha256': sha(out / 'selected.pt'),
        'last_checkpoint_sha256': sha(out / 'last.pt'),
        'source_freeze': frozen,
        'seconds': time.monotonic() - t0,
        'base_checkpoint_sha256': backbone_manifest['checkpoint_sha256'],
        'loss': ('hidden+insample' if arm in COKR_ARMS and arm != 'cams_no_aux'
                 else 'hidden'),
        'train_cases': len(train), 'dev_cases': len(dev), 'no_2025': True}
    verify_freeze()
    write(out / 'manifest.json', result)

    if seed == 0 and arm in ('satellite_coarse', 'cams_fit', 'climate_fit',
                             'cams_hidden', 'climate_hidden'):
        archive_names = {
            'satellite_coarse': 'q1_cams_coarse_satellite_coarse_s0_v1',
            'cams_fit': 'q1_ccl_cams_insample_s0_v1',
            'climate_fit': 'q1_cka_paired_climate_fit_s0_v1',
            'cams_hidden': 'q1_hierarchical_kernel_cams_noaux_s0_v1',
            'climate_hidden': 'q1_hokr_hidden_climate_hidden_s0_v1',
        }
        archive = RUNS / archive_names[arm]
        if (archive / 'manifest.json').exists() and (archive / 'selected_dev.json').exists():
            old_manifest = json.loads((archive / 'manifest.json').read_text())
            old_rows = json.loads((archive / 'selected_dev.json').read_text())
            if abs(stopping.best - old_manifest['macro_mae']) > 1e-10:
                raise RuntimeError(arm + ': seed 0 does not replay archived macro')
            if 'selected_step' in old_manifest and stopping.best_step != old_manifest['selected_step']:
                raise RuntimeError(arm + ': seed 0 does not replay archived selected step')
            compare_rows(best_rows, old_rows, arm + '_seed0_archive',
                         stopping.best_step, old_manifest.get('selected_step'))
            print(json.dumps({'archive_replay': arm + '_seed0',
                              'macro_mae': stopping.best}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=('backbone', 'strong', 'continue', 'cache', 'corrector'),
                        required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), required=True)
    parser.add_argument('--arm', choices=CORRECTOR_ARMS)
    args = parser.parse_args()
    if args.task == 'corrector':
        if not args.arm:
            parser.error('--arm is required for corrector')
        run_corrector(args.seed, args.arm)
    elif args.task == 'cache':
        build_seed_cache(args.seed)
    elif args.task == 'backbone':
        run_backbone(args.seed)
    elif args.task == 'strong':
        run_strong(args.seed)
    elif args.task == 'continue':
        run_continue(args.seed)
