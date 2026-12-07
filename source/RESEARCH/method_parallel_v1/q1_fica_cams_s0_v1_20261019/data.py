import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
import sys
import numpy as np
import torch
from torch import nn
from common import HERE,ROOT,OLD,CACHE,sha,write,verify

FULL=HERE.parent/'q1_cams_innovation_full_s0_v1_20261019'
sys.path.insert(0,str(ROOT))
from research_v3.q1_method import InputUNet,SPATIAL_CHANNELS,TEMPORAL_CHANNELS,SEASON_CHANNELS

class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone=InputUNet(SPATIAL_CHANNELS+TEMPORAL_CHANNELS+SEASON_CHANNELS+3,24,base=24,depth=3)
        self.residual=nn.Conv2d(24,1,1);self.gate=nn.Conv2d(24,1,1)
    def forward(self,xs,xt,xc,extra):
        f=self.backbone(torch.cat((xs,xt,xc,torch.zeros_like(extra)),1));raw=xs[:,:1]+self.residual(f)
        return torch.where(xs[:,1:2]>.5,xs[:,:1],raw),f

@torch.no_grad()
def extract(teacher,z,device):
    h,w=z['xs'].shape[-2:]
    starts=lambda n:sorted(set(list(range(0,n-40+1,20))+[n-40]))
    positions=[(i,j) for i in starts(h) for j in starts(w)]
    pred=np.zeros((h,w));latent=np.zeros((24,h,w));den=np.zeros((h,w))
    edge=np.maximum(.1,1-np.abs(np.linspace(-1,1,40)));weight=edge[:,None]*edge[None,:]
    for begin in range(0,len(positions),12):
        crops=positions[begin:begin+12]
        inputs=[torch.stack([torch.from_numpy(z[k][:,i:i+40,j:j+40].copy()) for i,j in crops]).to(device) for k in ('xs','xt','xc','extra')]
        a,b=teacher(*inputs)
        for (i,j),p,f in zip(crops,a[:,0].cpu().numpy(),b.cpu().numpy()):
            pred[i:i+40,j:j+40]+=p*weight;latent[:,i:i+40,j:j+40]+=f*weight[None];den[i:i+40,j:j+40]+=weight
    return pred/den,(latent/den[None]).astype('float32')

def prepare():
    verify();folder=HERE/'latent';folder.mkdir(exist_ok=True)
    if (HERE/'LATENT_FREEZE.json').exists():return
    if list(folder.glob('*.npy')):raise RuntimeError('partial latent cache; preserve and diagnose')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    teacher=Teacher();weight=ROOT/'RESEARCH/runs/q1_cams_full_unet_s0_v1/selected.pt'
    teacher.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    for p in teacher.parameters():p.requires_grad_(False)
    teacher=teacher.cuda().eval();assert all(not p.requires_grad for p in teacher.parameters())
    m=json.loads((CACHE/'manifest.json').read_text());original=json.loads((FULL/'cache/manifest.json').read_text())
    orig={r['file']:r for r in original['records']};files={};sums=np.zeros(24);squares=np.zeros(24);n=0;max_difference=0
    for i,r in enumerate(m['records']):
        assert r['date'][:4] in ('2022','2023','2024')
        p=FULL/'cache'/r['file'];assert sha(p)==orig[r['file']]['sha256']
        with np.load(p,allow_pickle=False) as z:case={k:z[k].copy() for k in ('xs','xt','xc','extra')}
        prediction,latent=extract(teacher,case,'cuda')
        p=CACHE/r['file'];assert sha(p)==r['sha256']
        with np.load(p,allow_pickle=False) as z:p0=z['p0'][0]
        difference=float(np.abs(prediction-p0).max());max_difference=max(max_difference,difference)
        if difference>1e-10:raise RuntimeError('teacher replay mismatch: '+str(difference))
        q=folder/(r['file']+'.npy');np.save(q,latent,allow_pickle=False);files[q.name]=sha(q)
        if r['split']=='train':
            a=latent.reshape(24,-1).astype(float);sums+=a.sum(1);squares+=(a*a).sum(1);n+=a.shape[1]
        if (i+1)%100==0:print(json.dumps({'latent_cases':i+1,'max_teacher_difference':max_difference}),flush=True)
    mean=sums/n;std=np.maximum(np.sqrt(np.maximum(squares/n-mean*mean,0)),.01)
    write(HERE/'LATENT_FREEZE.json',{'files':files,'statistics':{'mean':mean.tolist(),'std':std.tolist()},
         'normalization_split':'2022/23 train only','teacher_sha256':sha(weight),'teacher_replay_max':max_difference,'no_2025':True})

class Cases:
    def __init__(self,records):
        self.records=records;self.cache={};self.frozen=json.loads((HERE/'LATENT_FREEZE.json').read_text())['files']
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        if index not in self.cache:
            r=self.records[index];p=CACHE/r['file'];q=HERE/'latent'/(r['file']+'.npy')
            if sha(p)!=r['sha256'] or sha(q)!=self.frozen[q.name]:raise RuntimeError('cache changed')
            with np.load(p,allow_pickle=False) as z:c={k:torch.from_numpy(z[k].copy()) for k in z.files}
            c['latent']=torch.from_numpy(np.load(q,allow_pickle=False).copy());c.update(r);self.cache[index]=c
        return self.cache[index]

if __name__=='__main__':prepare()
