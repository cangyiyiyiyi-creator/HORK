import json
from collections import OrderedDict
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from common import HERE,ROOT,OLD_CACHE,CACHE,TEACHER,REGIONS,sha,write,verify_source,frozen_teacher

def features(xs,xt,xc,extra,extra_climate,p0,raw):
    # No label/miss argument. Raw pre-copy neural values avoid zero innovation.
    keep=xs[1]>.5
    residual=np.where(keep,xs[0]-raw,0.)
    support=gaussian_filter(keep.astype(float),4,mode='constant',cval=0)
    propagated=gaussian_filter(residual,4,mode='constant',cval=0)/(support+.02)
    f=np.stack((extra[0]-p0,extra[1]-p0,keep.astype(float),support,residual,
                propagated,xc[0]-p0,xt[0]-p0,xs[2],xs[4])).astype('float32')
    cp=np.stack((extra_climate[0]-p0,extra_climate[1]-p0)).astype('float32')
    if not np.isfinite(f).all() or not np.isfinite(cp).all():raise FloatingPointError('features')
    return f,cp

def starts(size):return sorted(set(list(range(0,size-40+1,20))+[size-40]))

@torch.no_grad()
def teacher_predict(model,z,device):
    h,w=z['y'].shape[-2:];positions=[(i,j) for i in starts(h) for j in starts(w)]
    final=np.zeros((h,w));raw=np.zeros_like(final);den=np.zeros_like(final)
    edge=np.maximum(.1,1-np.abs(np.linspace(-1,1,40)));weight=edge[:,None]*edge[None,:]
    captured=[]
    handle=model.residual.register_forward_hook(lambda _m,_i,o:captured.append(o))
    try:
        for begin in range(0,len(positions),12):
            crops=positions[begin:begin+12]
            inputs=[torch.stack([torch.from_numpy(z[k][:,i:i+40,j:j+40].copy()) for i,j in crops]).to(device)
                    for k in ('xs','xt','xc','extra')]
            captured.clear();pred=model(*inputs)
            latent=inputs[0][:,:1]+captured[-1]
            if not torch.equal(pred,torch.where(inputs[0][:,1:2]>.5,inputs[0][:,:1],latent)):
                raise RuntimeError('raw teacher reconstruction disagrees with frozen forward')
            for (i,j),a,b in zip(crops,pred[:,0].cpu().numpy(),latent[:,0].cpu().numpy()):
                final[i:i+40,j:j+40]+=a*weight;raw[i:i+40,j:j+40]+=b*weight;den[i:i+40,j:j+40]+=weight
    finally:handle.remove()
    return final/den,raw/den

def prepare():
    verify_source()
    if (CACHE/'manifest.json').exists():return json.loads((CACHE/'manifest.json').read_text())
    CACHE.mkdir(exist_ok=True)
    if list(CACHE.glob('*.npz')):raise RuntimeError('partial derived cache; do not overwrite')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    device=torch.device('cuda');model=frozen_teacher().to(device).eval()
    original=json.loads((OLD_CACHE/'manifest.json').read_text())
    reference=json.loads((TEACHER/'selected_dev.json').read_text())
    key=lambda r:(r['region'],r['date'],r['donor'])
    ref={key(r):r for r in reference};max_diff=0.;dev_replayed=0;records=[];teacher_rows=[]
    sums=np.zeros(10);squares=np.zeros(10);cs=np.zeros(2);cq=np.zeros(2);n=0
    for index,row in enumerate(original['records']):
        if (row['split']=='train' and row['date'][:4] not in ('2022','2023')) or (row['split']=='dev' and row['date'][:4]!='2024'):
            raise RuntimeError('unexpected training/development year')
        source=OLD_CACHE/row['file']
        if sha(source)!=row['sha256']:raise RuntimeError('upstream case changed')
        with np.load(source,allow_pickle=False) as archive:z={k:archive[k].copy() for k in ('xs','xt','xc','extra','extra_climate','y','miss')}
        p0,raw=teacher_predict(model,z,device)
        f,cp=features(z['xs'],z['xt'],z['xc'],z['extra'],z['extra_climate'],p0,raw)
        if row['split']=='dev':
            mask=z['miss'][0].astype(bool);value=float(np.abs(p0[mask]-z['y'][0][mask]).mean())
            d=abs(value-ref[key(row)]['mae']);max_diff=max(max_diff,d);dev_replayed+=1
            if d>1e-10:raise RuntimeError('teacher score replay mismatch')
            teacher_rows.append({'region':row['region'],'date':row['date'],'donor':row['donor'],'mae':value,'n_hidden':int(mask.sum())})
        else:
            a=f.reshape(10,-1).astype(float);c=cp.reshape(2,-1).astype(float)
            sums+=a.sum(1);squares+=(a*a).sum(1);cs+=c.sum(1);cq+=(c*c).sum(1);n+=a.shape[1]
        name=row['file'];p=CACHE/name
        np.savez(p,features=f,climate_pair=cp,p0=p0[None],y=z['y'],miss=z['miss'],
                 keep=(z['xs'][1:2]>.5),observed=z['xs'][0:1])
        records.append({k:row[k] for k in ('region','date','donor','split','file')})
        records[-1]['sha256']=sha(p)
        if (index+1)%100==0:print(json.dumps({'derived_cases':index+1,'total':len(original['records'])}),flush=True)
    if dev_replayed!=len(reference):raise RuntimeError('incomplete teacher replay')
    mean=sums/n;std=np.maximum(np.sqrt(np.maximum(squares/n-mean*mean,0)),.01)
    cm=cs/n;st=np.maximum(np.sqrt(np.maximum(cq/n-cm*cm,0)),.01)
    m={'records':records,'statistics':{'mean':mean.tolist(),'std':std.tolist(),'climate_mean':cm.tolist(),'climate_std':st.tolist()},
       'normalization_split':'2022/2023 train only','teacher_sha256':sha(TEACHER/'selected.pt'),
       'teacher_replay':{'cases':dev_replayed,'max_case_mae_difference':max_diff,'pass':True},'no_2025':True}
    write(CACHE/'manifest.json',m)
    write(HERE/'teacher_dev.json',teacher_rows)
    value={str((CACHE/'manifest.json').relative_to(ROOT)):sha(CACHE/'manifest.json')}
    value.update({str((CACHE/r['file']).relative_to(ROOT)):r['sha256'] for r in records})
    value[str((HERE/'teacher_dev.json').relative_to(ROOT))]=sha(HERE/'teacher_dev.json')
    write(HERE/'INPUT_FREEZE.json',value);print(json.dumps({'teacher_replay':m['teacher_replay']}),flush=True)
    return m

class Cases:
    def __init__(self,records):self.records=records;self.cache=OrderedDict()
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        if index not in self.cache:
            r=self.records[index];p=CACHE/r['file']
            if sha(p)!=r['sha256']:raise RuntimeError('derived case changed')
            with np.load(p,allow_pickle=False) as z:c={k:torch.from_numpy(z[k].copy()) for k in z.files}
            c.update(r);self.cache[index]=c
            if len(self.cache)>4096:self.cache.popitem(last=False)
        self.cache.move_to_end(index);return self.cache[index]

if __name__=='__main__':prepare()
