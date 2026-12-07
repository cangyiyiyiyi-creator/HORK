import json
import numpy as np
import torch
from common import HERE,ROOT,CACHE,sha,write,verify

FICA=HERE.parent/'q1_fica_cams_s0_v1_20261019'
FULL=HERE.parent/'q1_cams_innovation_full_s0_v1_20261019'
DATA=ROOT/'RESEARCH/data/q1_multiregion_point_v1'

def kernel_features(xt,rawclimate,annual,lat,lon):
    # This builder cannot accept current observations or current-value summaries.
    hist=xt[12:19][::-1];mask=xt[19:26][::-1]>.5
    means=[];availability=[]
    for days in (3,7):
        count=mask[:days].sum(0)
        value=np.where(mask[:days],hist[:days],0).sum(0)
        mean=np.divide(value,count,out=rawclimate.copy(),where=count>0)
        means.append((mean-rawclimate)/.1);availability.append(count/days)
    yy,xx=np.meshgrid((np.asarray(lat,float)-34)/7,(np.asarray(lon,float)-112)/11,indexing='ij')
    result=np.stack((*means,*availability,rawclimate/.3,yy,xx,annual[0],annual[1])).astype('float32')
    assert result.shape[0]==9 and np.isfinite(result).all()
    return result

def prepare():
    verify();folder=HERE/'kernel_inputs';folder.mkdir(exist_ok=True)
    if (HERE/'KERNEL_FREEZE.json').exists():return
    if list(folder.glob('*.npz')):raise RuntimeError('partial kernel inputs; preserve')
    m=json.loads((CACHE/'manifest.json').read_text());original=json.loads((FULL/'cache/manifest.json').read_text())
    orig={r['file']:r for r in original['records']};files={};sources={}
    for i,r in enumerate(m['records']):
        assert r['date'][:4] in ('2022','2023','2024')
        p=FULL/'cache'/r['file'];assert sha(p)==orig[r['file']]['sha256']
        with np.load(p,allow_pickle=False) as z:
            xt=z['xt'].copy();xc=z['xc'].copy();prior=z['extra'][0:1].copy();climate=z['extra_climate'][0:1].copy()
        folder_geo=DATA/r['region'];lat=np.load(folder_geo/'lat.npy');lon=np.load(folder_geo/'lon.npy')
        for key in ('lat','lon'):
            p=folder_geo/(key+'.npy');sources[str(p.relative_to(ROOT))]=sha(p)
        inputs=kernel_features(xt,xc[0],xc[3:5],lat,lon)
        q=folder/r['file'];np.savez(q,kernel_base=inputs,prior_cams=prior,prior_climate=climate);files[q.name]=sha(q)
        if (i+1)%200==0:print(json.dumps({'kernel_cases':i+1}),flush=True)
    write(HERE/'KERNEL_FREEZE.json',{'files':files,'sources':sources,'no_2025':True,'current_value_free_kernel_design':True})

class Cases:
    def __init__(self,records):
        self.records=records;self.cache={};self.kernel=json.loads((HERE/'KERNEL_FREEZE.json').read_text())['files']
        self.latent=json.loads((FICA/'LATENT_FREEZE.json').read_text())['files']
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        if index not in self.cache:
            r=self.records[index];p=CACHE/r['file'];q=FICA/'latent'/(r['file']+'.npy');k=HERE/'kernel_inputs'/r['file']
            if sha(p)!=r['sha256'] or sha(q)!=self.latent[q.name] or sha(k)!=self.kernel[k.name]:raise RuntimeError('case changed')
            with np.load(p,allow_pickle=False) as z:c={key:torch.from_numpy(z[key].copy()) for key in z.files}
            with np.load(k,allow_pickle=False) as z:c.update({key:torch.from_numpy(z[key].copy()) for key in z.files})
            c['latent']=torch.from_numpy(np.load(q,allow_pickle=False).copy());c.update(r);self.cache[index]=c
        return self.cache[index]

if __name__=='__main__':prepare()
