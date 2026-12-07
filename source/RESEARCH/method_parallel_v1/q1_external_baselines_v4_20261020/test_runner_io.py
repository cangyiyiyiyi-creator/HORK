"""Fault injection for real runner lifecycle, using only synthetic toy data."""
import contextlib
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import runner as R
from bridge import HERE, load, sha


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=torch.nn.Conv2d(48,1,1)
        self.dropout=torch.nn.Dropout(.1)
    def forward(self,xs,xt,xc,extra):
        return self.conv(self.dropout(torch.cat((xs,xt,xc,extra),1)))


class ToyCases:
    def __init__(self,split,*args):
        self.records=[dict(region=r,date=f'2022-{m:02d}-10',donor=f'2022-{m:02d}-11',file=f'{r}_{m}')
                      for r in ('ncp','yrd','scb') for m in range(1,13)]
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        rng=np.random.default_rng(i)
        d={k:torch.from_numpy(rng.normal(size=(n,40,40)).astype('float32'))
           for k,n in (('xs',10),('xt',26),('xc',9),('extra',3))}
        d['xs'][1]=0
        d.update(self.records[i]); d['base']=np.zeros((40,40))
        d['y']=torch.full((1,40,40),.1); d['miss']=torch.ones((1,40,40),dtype=torch.bool)
        return d


def check_runner_recovery():
    # All temporary run artifacts remain under RESEARCH and are removed afterwards.
    with tempfile.TemporaryDirectory(prefix='_synthetic_runner_',dir=HERE) as tmp:
        clean=Path(tmp)/'clean'; interrupted=Path(tmp)/'interrupted'
        saved_setup=R.setup; saved_save=R.save_torch
        common=[patch.object(R,'STEPS',2),patch.object(R,'EVAL_EVERY',1),
                patch.object(R,'Cases',ToyCases),patch.object(R,'VarNetNO2',ToyModel),
                patch.object(R,'verify',lambda:'synthetic-only'),
                patch.object(R,'setup',lambda seed,device:saved_setup(seed,'cpu'))]
        with contextlib.ExitStack() as stack:
            for p in common: stack.enter_context(p)
            with patch.object(R,'run_dir',lambda arm,seed:clean):
                R.train(0,'cpu')
                h=sha(clean/'manifest.json'); R.train(0,'cpu')
                assert sha(clean/'manifest.json')==h
            failed=[False]
            def save_with_failure(path,obj):
                if path.name=='selected.pt' and (path.parent/'resume.pt').exists() and not failed[0]:
                    state=torch.load(path.parent/'resume.pt',weights_only=False)
                    if state['step']==2:
                        failed[0]=True
                        raise RuntimeError('INJECTED_FINAL_COMMIT_FAILURE')
                saved_save(path,obj)
            with patch.object(R,'run_dir',lambda arm,seed:interrupted):
                with patch.object(R,'save_torch',save_with_failure):
                    try: R.train(0,'cpu')
                    except RuntimeError as e: assert str(e)=='INJECTED_FINAL_COMMIT_FAILURE'
                    else: raise AssertionError('Failure was not injected')
                assert failed[0] and not (interrupted/'manifest.json').exists()
                R.train(0,'cpu')
            for name in ('selected.pt','last.pt'):
                a=torch.load(clean/name,weights_only=True); b=torch.load(interrupted/name,weights_only=True)
                for k in a: torch.testing.assert_close(a[k],b[k],atol=0,rtol=0)
            assert load(clean/'selected_dev.json')==load(interrupted/'selected_dev.json')
            assert load(interrupted/'manifest.json')['validation_points']==3
            assert load(interrupted/'manifest.json')['actual_steps']==2
    return True


if __name__=='__main__': print('runner_recovery',check_runner_recovery())
