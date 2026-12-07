"""Synthetic checks + training-year-only execution smoke. No development scoring."""
import argparse
import ast
import copy
import io
import time
import numpy as np
import torch
from external_models import VarNetNO2, BilinearPrior, GradientLSTM, optimal_interpolation
from bridge import HERE, Cases, input_batch, load, sample_patch, setup, write
from runner import predict_neural, checked_update
from external_report import daily_contributions, paired, holm


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--device',default='cpu')
    device=setup(20261020,parser.parse_args().device)
    checks={}; begun=time.monotonic()
    rng=np.random.default_rng(3)
    # Execute only the two selected class definitions, not author's imports or code.
    tree=ast.parse((HERE/'references/author_solver.py.txt').read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in
           ('BilinAEPriorCost_wgeo','ConvLstmGradModel')]
    assert len(nodes)==2
    scope={'torch':torch,'nn':torch.nn,'F':torch.nn.functional}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'author_selected_classes','exec'),scope)
    ours=BilinearPrior(context=48,width=64).to(device).eval()
    author=scope['BilinAEPriorCost_wgeo'](dim_in=1,dim_hidden=64,n_covs=48,bilin_quad=False).to(device).eval()
    mapping={'enc':'conv_in','hidden':'conv_hidden','linear':'bilin_1','left':'bilin_21','right':'bilin_22','out':'conv_out'}
    author.load_state_dict({mapping[k.split('.')[0]]+'.'+k.split('.')[1]:v for k,v in ours.state_dict().items()})
    s=torch.randn(2,1,12,12,device=device); ctx=torch.randn(2,48,12,12,device=device)
    torch.testing.assert_close(ours(s,ctx),author.forward_ae((s,ctx)),atol=0,rtol=0)
    ours_g=GradientLSTM().to(device).eval(); author_g=scope['ConvLstmGradModel'](1,96).to(device).eval()
    author_g.load_state_dict({k.replace('out.','conv_out.'):v for k,v in ours_g.state_dict().items()})
    author_g.reset_state(s); h=torch.zeros(2,96,12,12,device=device); c=torch.zeros_like(h)
    norm=s.square().mean().sqrt()
    for grad in (s,s*.7,s*1.2):
        a,h,c=ours_g(grad/norm,h,c); b=author_g(grad)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    checks['author_prior_and_recurrent_update_exact_parity']=True
    # One-observation OI has a closed-form posterior; checks sign, distance and noise.
    bg=np.zeros((3,3)); obs=bg.copy(); obs[1,1]=2
    keep=bg.astype(bool); keep[1,1]=True
    yy,xx=np.indices(bg.shape); coords=np.stack((yy,xx),-1)
    result=optimal_interpolation(bg,obs,keep,coords,2,.5)
    expected=2*np.exp(-.5*((yy-1)**2+(xx-1)**2)/4)/(1.5+1e-8); expected[1,1]=2
    np.testing.assert_allclose(result,expected,atol=1e-12)
    checks['oi_analytic']=True
    np.testing.assert_array_equal(optimal_interpolation(bg,obs,np.zeros_like(keep),coords,2,.5),bg)
    checks['oi_empty_fallback']=True
    obs2=obs.copy(); obs2[~keep]=1e8
    np.testing.assert_array_equal(result,optimal_interpolation(bg,obs2,keep,coords,2,.5))
    checks['oi_hidden_values_ignored']=True
    obs3=np.zeros((3,3)); obs3[1,1]=-2
    np.testing.assert_allclose(optimal_interpolation(bg,obs3,keep,coords,2,.5),-result)
    checks['oi_signed_innovation']=True
    q=np.array([0,3,7]); np.testing.assert_allclose(result.ravel()[q],optimal_interpolation(bg,obs,keep,coords,2,.5,query_indices=q))
    checks['oi_subset_full_identity']=True

    # Macro contribution/paired ratio verification on a complete synthetic calendar.
    rows=[]
    for region in ('ncp','yrd','scb'):
        for month in range(1,13):
            rows.append(dict(region=region,date=f'2024-{month:02d}-10',donor=f'2024-{month:02d}-11',
                             mae=.1+month*.001,n_hidden=100))
    reference=[dict(r,mae=r['mae']*.9) for r in rows]
    assert abs(daily_contributions(rows,2024).sum()-np.mean([r['mae'] for r in rows]))<1e-12
    stat=paired([reference]*3,[rows]*3,2024,reps=200)
    assert abs(stat['gain_percent']-10)<1e-10
    np.testing.assert_allclose(stat['ci95_percent'],[10,10],atol=1e-10)
    assert holm([.01,.03,.2])==[.03,.06,.2]
    checks['calendar_macro_paired_bootstrap_holm']=True

    cases=Cases('train',0,True)
    ids=[next(i for i,r in enumerate(cases.records) if r['region']==reg) for reg in ('ncp','yrd','scb')]
    selected=[cases[i] for i in ids]+[cases[ids[0]]]
    crops=[sample_patch(c,40,rng) for c in selected]
    for c in selected[:3]:
        assert c['date'][:4] in ('2022','2023')
        keep=c['xs'][1].numpy()>.5; miss=c['miss'][0].numpy().astype(bool)
        assert not (keep & miss).any()
        with np.load(cases.seed_root/c['file'],allow_pickle=False) as z:
            np.testing.assert_allclose((c['xs'][0].numpy()-c['raw_backbone'])[keep],z['features'][4][keep],atol=1e-12)
        assert c['coordinates_km'].shape==(*c['y'].shape[-2:],2)
    checks['three_region_input_hash_mask_raw_recovery']=True
    batch=input_batch(selected,crops,device)
    assert sum(x.shape[1] for x in batch)==48
    model=VarNetNO2().to(device); model.eval()
    p=model(*batch)
    assert p.shape==(4,1,40,40) and torch.isfinite(p).all()
    keep=batch[0][:,1:2]>.5
    assert torch.equal(p[keep],batch[0][:,:1][keep])
    checks['neural_forward_observation_copy']=True
    # y is not an input. Perturb hidden truth in copied cases before recropping.
    changed=[]
    for c in selected:
        z=dict(c); z['y']=c['y'].clone()+1000; changed.append(z)
    p2=model(*input_batch(changed,crops,device))
    torch.testing.assert_close(p,p2,atol=0,rtol=0)
    checks['label_interface_invariance']=True
    empty=[x.clone() for x in batch]; empty[0][:,1]=0
    assert torch.isfinite(model(*empty)).all()
    checks['neural_no_observation_finite']=True
    # One real training batch, no checkpoint or dataset score retained.
    target, mask=[torch.stack([c[k][:,i:i+40,j:j+40] for c,(i,j) in zip(selected,crops)]).to(device)
                  for k in ('y','miss')]
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    def update():
        model.train(); opt.zero_grad(set_to_none=True)
        pred=model(*batch); loss=(pred-target).abs()[mask.bool()].mean(); loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        checked_update(model,opt)
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    t=time.monotonic(); update()
    if device.type=='cuda': torch.cuda.synchronize()
    step_seconds=time.monotonic()-t
    checks['full_15_iterations_real_batch_backward_adam']=True
    # Exact optimizer + dropout RNG round-trip (not merely load_state_dict).
    saved=io.BytesIO(); torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else []),saved)
    update(); expected={k:v.detach().clone() for k,v in model.state_dict().items()}
    saved.seek(0); state=torch.load(saved,map_location='cpu',weights_only=False)
    model.load_state_dict(state['model']); opt.load_state_dict(state['opt']); torch.set_rng_state(state['rng'])
    if device.type=='cuda': torch.cuda.set_rng_state_all(state['cuda'])
    update()
    for k,v in model.state_dict().items(): torch.testing.assert_close(v,expected[k],atol=0,rtol=0)
    checks['optimizer_rng_exact_resume']=True
    t=time.monotonic(); full=predict_neural(model,selected[0],device)
    assert full.shape==selected[0]['y'].shape[-2:] and np.isfinite(full).all()
    keep_full=selected[0]['xs'][1].numpy()>.5
    np.testing.assert_allclose(full[keep_full],selected[0]['xs'][0].numpy()[keep_full],atol=1e-12)
    checks['full_field_tiling_finite_copy']=True
    elapsed=time.monotonic()-t
    from test_runner_io import check_runner_recovery
    # Suppress toy-data "dev" logs so these are not confused with real metrics.
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        checks['runner_final_commit_crash_recovery_and_idempotency']=check_runner_recovery()
    report=dict(pass_all=all(checks.values()),checks=checks,device=str(device),torch=torch.__version__,
        parameters=sum(p.numel() for p in model.parameters()),train_batch_seconds=step_seconds,
        one_training_field_inference_seconds=elapsed,total_seconds=time.monotonic()-begun,
        peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None,
        scope='synthetic and training-year smoke only; no dev/2025 scores or trained checkpoint kept')
    write(HERE/'SELFTEST.json',report); print(report,flush=True)


if __name__=='__main__': main()
