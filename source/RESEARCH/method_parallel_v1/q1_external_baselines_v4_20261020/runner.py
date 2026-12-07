"""Run only by explicit CLI. No work is performed on import."""
import argparse
import math
import time
from pathlib import Path
import numpy as np
import torch
from external_models import VarNetNO2, optimal_interpolation
from bridge import (HERE, ROOT, FORMAL, ARMS, IMPORTED_SOURCE_SHA, Cases, expected_runs, fc, input_batch,
                    load, macro, run_dir, sample_patch, score_row, setup, sha,
                    snapshot_paths, verify, verify_selected, write)

MAX_GRAD_NORM = 0.5
STEPS, EVAL_EVERY = 7200, 200  # Frozen protocol constants; not command-line knobs.


def save_torch(path, obj):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)

def checked_update(model, opt):
    """One outer norm clip per optimizer step, fail closed instead of skipping."""
    parameters = list(model.parameters())
    norm = torch.nn.utils.clip_grad_norm_(parameters, MAX_GRAD_NORM,
                                         norm_type=2., error_if_nonfinite=True)
    opt.step()
    if not all(torch.isfinite(p).all() for p in parameters):
        raise FloatingPointError('Nonfinite parameter after Adam')
    if not all(torch.isfinite(v).all() for state in opt.state.values()
               for v in state.values() if torch.is_tensor(v)):
        raise FloatingPointError('Nonfinite optimizer state after Adam')
    return float(norm.detach())


def predict_neural(model, case, device, batch_size=4):
    """Same 40/20 overlap, taper and float64 accumulation as strong U-Net."""
    h, w = case['y'].shape[-2:]
    starts = lambda n: sorted(set(list(range(0, n - 40 + 1, 20)) + [n - 40]))
    positions = [(i, j) for i in starts(h) for j in starts(w)]
    total, den = np.zeros((h, w)), np.zeros((h, w))
    edge = np.maximum(.1, 1 - np.abs(np.linspace(-1, 1, 40)))
    weight = edge[:, None] * edge[None, :]
    model.eval()
    for begin in range(0, len(positions), batch_size):
        crops = positions[begin:begin + batch_size]
        # VarNet needs first derivatives even at evaluation: NOT inference_mode.
        pred = model(*input_batch([case] * len(crops), crops, device)).detach().cpu().numpy()
        if not np.isfinite(pred).all():
            raise FloatingPointError(f'Nonfinite full-field inference: {case.get("file")} crops={crops}')
        for (i, j), value in zip(crops, pred[:, 0]):
            total[i:i+40, j:j+40] += value * weight
            den[i:i+40, j:j+40] += weight
    if not (den > 0).all():
        raise RuntimeError('Tiling holes')
    return total / den


def evaluate_neural(model, cases, device):
    rows = []
    for i in range(len(cases)):
        case = cases[i]
        rows.append(score_row(case, predict_neural(model, case, device)))
        if (i + 1) % 100 == 0:
            print({'evaluated': i + 1, 'total': len(cases)}, flush=True)
    return rows


def validate_complete(out, source_sha):
    p = out / 'manifest.json'
    if not p.exists():
        return False
    m = load(p)
    allowed = (source_sha, IMPORTED_SOURCE_SHA) if m.get('arm') in ('oi_cams', 'oi_backbone') else (source_sha,)
    if m['source_sha256'] not in allowed:
        raise RuntimeError('Completed run belongs to a different source freeze')
    if m.get('arm') == 'varnet_bilin_no2':
        if (m.get('actual_updates') != STEPS or m.get('actual_steps') != STEPS
                or m.get('validation_points') != STEPS // EVAL_EVERY + 1
                or m.get('rejected_steps') != 0 or m.get('gradient_clip_norm') != MAX_GRAD_NORM):
            raise RuntimeError('Incomplete or inconsistent v4 VarNet budget')
    for name, h in m['artifacts'].items():
        if sha(out / name) != h:
            raise RuntimeError('Completed run artifact changed: ' + name)
    return True


def train(seed, device):
    digest = verify()
    out = run_dir('varnet_bilin_no2', seed)
    if validate_complete(out, digest):
        print('Verified complete; skipping', out, flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'FAILURE.json').exists():
        raise RuntimeError('Recorded failure; inspect before any restart, no automatic retry')
    device = setup(seed, device)
    model = VarNetNO2().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    train_cases, dev_cases = Cases('train'), Cases('dev')
    groups = [[i for i, r in enumerate(train_cases.records) if r['region'] == reg] for reg in fc.REGIONS]
    history, losses, best, best_step, best_model, best_rows = [], [], math.inf, None, None, None
    start, elapsed = 0, 0.
    resume = out / 'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=False)
        if state['source_sha256'] != digest:
            raise RuntimeError('Resume freeze mismatch')
        model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['rng']
        torch.set_rng_state(state['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        history, losses = state['history'], state['losses']
        best, best_step, best_model, best_rows = state['best'], state['best_step'], state['best_model'], state['best_rows']
        rejected = state.get('rejected', [])
        start, elapsed = state['step'] + 1, state['seconds']
    elif any(out.iterdir()):
        raise RuntimeError('Incomplete run without resume checkpoint; inspect and archive, do not overwrite')
    begun = time.monotonic()
    if not resume.exists():
        rejected = []
    for step in range(start, STEPS + 1):
        if step:
            selected, crops = [], []
            for _ in range(4):
                group = groups[int(rng.integers(3))]
                case = train_cases[group[int(rng.integers(len(group)))]]
                selected.append(case); crops.append(sample_patch(case, 40, rng))
            model.train()
            pred = model(*input_batch(selected, crops, device))
            target, mask = [torch.stack([c[k][:, i:i+40, j:j+40] for c, (i, j) in zip(selected, crops)]).to(device)
                            for k in ('y', 'miss')]
            mask = mask.bool()
            if not mask.any():
                raise RuntimeError('Empty hidden batch')
            loss = (pred - target).abs()[mask].mean()
            opt.zero_grad(set_to_none=True)
            try:
                if not torch.isfinite(pred).all() or not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training prediction/loss')
                loss.backward()
                grad_norm = checked_update(model, opt)
                losses.append({'step': step, 'loss': float(loss.detach()),
                               'grad_norm_before_clip': grad_norm,
                               'gradient_clipped': grad_norm > MAX_GRAD_NORM})
            except (FloatingPointError, RuntimeError) as exc:
                save_torch(out / 'failure_state.pt', dict(model=model.state_dict(), optimizer=opt.state_dict()))
                write(out / 'FAILURE.json', dict(step=step, phase='train', exception=str(exc),
                    source_sha256=digest, files=[c['file'] for c in selected], crops=crops))
                raise
        if step % EVAL_EVERY == 0:
            try:
                rows = evaluate_neural(model, dev_cases, device)
            except (FloatingPointError, RuntimeError) as exc:
                save_torch(out / 'failure_state.pt', dict(model=model.state_dict(), optimizer=opt.state_dict()))
                write(out / 'FAILURE.json', dict(step=step, phase='dev', exception=str(exc), source_sha256=digest))
                raise
            value = macro(rows)
            history.append({'step': step, 'macro_mae': value})
            if value < best:
                best, best_step, best_rows = value, step, rows
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            state = dict(source_sha256=digest, step=step, model=model.state_dict(), optimizer=opt.state_dict(),
                         rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                         history=history, losses=losses, best=best, best_step=best_step, rejected=rejected,
                         best_model=best_model, best_rows=best_rows, seconds=elapsed + time.monotonic() - begun)
            save_torch(resume, state)
            save_torch(out / 'selected.pt', best_model)
            write(out / 'selected_dev.json', best_rows)
            write(out / f'dev_step{step:04d}.json', rows)
            write(out / 'history.json', history)
            write(out / 'losses.json', losses)
            write(out / 'rejected_steps.json', rejected)
            print({'seed': seed, 'step': step, 'dev_mae': value, 'best_step': best_step}, flush=True)
        if step % 50 == 0:
            write(out / 'progress.json', {'step': step, 'max_steps': STEPS, 'best_step': best_step,
                                         'seconds': elapsed + time.monotonic() - begun})
    # Regenerate selected artifacts from durable resume state even if interruption
    # occurred after the step-7200 resume save but before selected.pt was replaced.
    save_torch(out / 'selected.pt', best_model)
    write(out / 'selected_dev.json', best_rows)
    write(out / 'history.json', history)
    write(out / 'losses.json', losses)
    write(out / 'rejected_steps.json', rejected)
    save_torch(out / 'last.pt', model.state_dict())
    write(out / 'manifest.json', dict(arm='varnet_bilin_no2', seed=seed, source_sha256=digest,
        actual_steps=STEPS, selected_step=best_step, validation_points=len(history), macro_mae=best,
        rejected_steps=len(rejected), rejected_detail=rejected,
        actual_updates=len(losses), gradient_clip_norm=MAX_GRAD_NORM,
        clipped_updates=sum(r['gradient_clipped'] for r in losses),
        parameters=sum(p.numel() for p in model.parameters()), seconds=elapsed + time.monotonic() - begun,
        artifacts={n: sha(out / n) for n in ('selected.pt', 'last.pt', 'selected_dev.json', 'history.json', 'losses.json', 'rejected_steps.json')}))


def oi_prediction(arm, case, config, query=None):
    background = case['extra'][0].numpy() if arm == 'oi_cams' else case['raw_backbone']
    return optimal_interpolation(background, case['xs'][0].numpy(), case['xs'][1].numpy() > .5,
        case['coordinates_km'], config['length_km'], config['noise_ratio'], query_indices=query)


def oi(arm, seed):
    digest = verify()
    out = run_dir(arm, seed)
    if validate_complete(out, digest):
        print('Verified complete; skipping', out, flush=True); return
    out.mkdir(parents=True, exist_ok=True)
    train_cases = Cases('train', seed, arm == 'oi_backbone')
    # One earliest legal target per year/region/month; geometry-only choice.
    chosen = {}
    for i in sorted(range(len(train_cases)), key=lambda i: (train_cases.records[i]['date'], train_cases.records[i]['donor'])):
        r = train_cases.records[i]
        chosen.setdefault((r['region'], r['date'][:7]), i)
    if len(chosen) != 72:
        raise RuntimeError('OI calibration must cover all 72 year/region/month cells')
    calibration = []
    for i in chosen.values():
        case = train_cases[i]
        ids = np.flatnonzero(case['miss'][0].numpy().ravel())
        rng = np.random.default_rng(int(sha_text(case['file'])[:8], 16))
        q = np.sort(rng.choice(ids, min(256, len(ids)), replace=False))
        calibration.append((case, q))
    saved = out / 'config.json'
    if saved.exists():
        config = load(saved)
        if config['source_sha256'] != digest:
            raise RuntimeError('OI config freeze mismatch')
    else:
        calibration_start = time.monotonic()
        trials = []
        for length in (10., 30., 100., 300.):
            for noise in (.01, .1, 1.):
                cfg = {'length_km': length, 'noise_ratio': noise}
                rows = [score_row(c, oi_prediction(arm, c, cfg, q), q) for c, q in calibration]
                # Equal year/region/month cells (72), not pooled pixel errors.
                value = float(np.mean([r['mae'] for r in rows]))
                trials.append(dict(cfg, calibration_mae=value))
                print({'arm': arm, 'seed': seed, **trials[-1]}, flush=True)
        best = min(trials, key=lambda x: x['calibration_mae'])
        config = dict(best, source_sha256=digest, calibration_cases=len(calibration),
                      trials=trials, calibration_seconds=time.monotonic()-calibration_start,
                      calibration_files=[c['file'] for c, _ in calibration])
        write(saved, config)
    begun = time.monotonic()
    cases = Cases('dev', seed, arm == 'oi_backbone')
    rows = []; evaluation_seconds = 0.
    # Durable per-case resume: no need to repeat a whole OI year after interruption.
    per_case = out / 'dev_cases'; per_case.mkdir(exist_ok=True)
    for i in range(len(cases)):
        r = cases.records[i]; p = per_case / (r['file'] + '.json')
        binding = sha(saved)
        if p.exists():
            obj = load(p)
            if obj['config_sha256'] != binding:
                raise RuntimeError('Partial OI results/config mismatch')
            row = obj['row']
        else:
            case_started = time.monotonic()
            c = cases[i]; q = np.flatnonzero(c['miss'][0].numpy().ravel())
            row = score_row(c, oi_prediction(arm, c, config, q), q)
            write(p, dict(config_sha256=binding, row=row, seconds=time.monotonic()-case_started))
        evaluation_seconds += load(p)['seconds']
        rows.append(row)
        if (i + 1) % 50 == 0:
            write(out / 'progress.json', {'completed': i+1, 'total': len(cases)})
            print({'arm': arm, 'completed': i+1, 'total': len(cases)}, flush=True)
    write(out / 'selected_dev.json', rows)
    write(out / 'manifest.json', dict(arm=arm, seed=seed, source_sha256=digest, macro_mae=macro(rows),
        parameters=0, background_parameters=525818 if arm == 'oi_backbone' else 0,
        calibration_seconds=config['calibration_seconds'], evaluation_seconds=evaluation_seconds,
        seconds_this_invocation=time.monotonic()-begun,
        artifacts={n: sha(out / n) for n in ('config.json', 'selected_dev.json')}))


def sha_text(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()


def freeze_selected():
    digest = verify(); files = {}
    for arm, seed in expected_runs():
        out = run_dir(arm, seed)
        if not validate_complete(out, digest):
            raise RuntimeError('Missing completed run: ' + str(out))
        manifest = load(out / 'manifest.json')
        for name in ('manifest.json', *manifest['artifacts']):
            p = out / name; files[str(p.relative_to(ROOT))] = sha(p)
    obj = dict(source_sha256=digest, files=files, scope='2025 supplementary; no new blind-test claim')
    p = HERE / 'SELECTED_FREEZE.json'
    if p.exists() and load(p) != obj:
        raise RuntimeError('Selected freeze already exists and differs')
    write(p, obj)


def evaluate_2025(arm, seed, device):
    verify_selected()
    out = run_dir(arm, seed)
    binding = sha(HERE / 'SELECTED_FREEZE.json')
    final = out / 'evaluation_2025.json'
    if final.exists():
        old = load(final)
        if old['selected_freeze_sha256'] != binding:
            raise RuntimeError('2025 binding mismatch')
        print('Already evaluated', arm, seed, flush=True); return
    cases = Cases('2025', seed, arm == 'oi_backbone')
    if arm == 'varnet_bilin_no2':
        device = setup(seed, device); model = VarNetNO2().to(device)
        model.load_state_dict(torch.load(out / 'selected.pt', map_location=device, weights_only=True))
    else:
        config = load(out / 'config.json')
    rows = []; seconds = 0.; folder = out / 'cases_2025'; folder.mkdir(exist_ok=True)
    for i in range(len(cases)):
        c = cases[i]; p = folder / (c['file'] + '.json')
        if p.exists():
            obj = load(p)
            if obj['selected_freeze_sha256'] != binding:
                raise RuntimeError('2025 partial binding mismatch')
            row = obj['row']
        else:
            case_started = time.monotonic()
            if arm == 'varnet_bilin_no2':
                row = score_row(c, predict_neural(model, c, device))
            else:
                q = np.flatnonzero(c['miss'][0].numpy().ravel())
                row = score_row(c, oi_prediction(arm, c, config, q), q)
            write(p, dict(selected_freeze_sha256=binding, row=row, seconds=time.monotonic()-case_started))
        seconds += load(p)['seconds']
        rows.append(row)
        if (i + 1) % 50 == 0:
            print({'2025': arm, 'seed': seed, 'completed': i+1, 'total': len(cases)}, flush=True)
    write(final, dict(selected_freeze_sha256=binding, rows=rows, macro_mae=macro(rows), seconds=seconds,
                      scope='posthoc temporal supplementary evaluation'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=('freeze', 'verify', 'train', 'oi', 'freeze-selected', '2025'))
    parser.add_argument('--arm', choices=ARMS, default='varnet_bilin_no2')
    parser.add_argument('--seed', type=int, choices=(0,1,2), default=0)
    parser.add_argument('--device', default='cuda')
    a = parser.parse_args()
    if a.task == 'freeze':
        fc.verify_freeze()
        obj = {str(p.relative_to(ROOT)): sha(p) for p in snapshot_paths()}
        p = HERE / 'FREEZE.json'
        if p.exists() and load(p) != obj:
            raise RuntimeError('Source freeze exists; use new version')
        write(p, obj); print('Frozen', len(obj), 'files')
    elif a.task == 'verify': print('Verified', verify())
    elif a.task == 'train': train(a.seed, a.device)
    elif a.task == 'oi':
        if a.arm not in ('oi_cams', 'oi_backbone'): parser.error('oi requires an OI arm')
        oi(a.arm, a.seed)
    elif a.task == 'freeze-selected': freeze_selected()
    elif a.task == '2025': evaluate_2025(a.arm, a.seed, a.device)


if __name__ == '__main__':
    main()
