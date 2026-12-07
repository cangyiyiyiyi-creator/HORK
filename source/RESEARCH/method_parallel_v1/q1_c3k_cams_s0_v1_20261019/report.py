import json
import numpy as np
from common import HERE,ROOT,OLD,REGIONS,ARMS,write,verify,run_dir,sha
from train import macro

def interval(new,control):
    key=lambda r:(r['region'],r['date'],r['donor'])
    ref={key(r):r for r in control}
    if set(ref)!=set(map(key,new)):raise RuntimeError('paired identities differ')
    dates=sorted({r['date'] for r in new});lookup={d:i for i,d in enumerate(dates)}
    ids=np.array([lookup[r['date']] for r in new]);groups=np.array([REGIONS.index(r['region'])*12+int(r['date'][5:7])-1 for r in new])
    a=np.array([r['mae'] for r in new]);b=np.array([ref[key(r)]['mae'] for r in new])
    rng=np.random.default_rng(20261019);delta=[]
    while len(delta)<2000:
        counts=rng.multinomial(len(dates),np.full(len(dates),1/len(dates)));w=counts[ids]
        den=np.bincount(groups,weights=w,minlength=36)
        if not den.all():continue
        delta.append(float(np.mean(np.bincount(groups,weights=w*(b-a),minlength=36)/den)))
    return {'absolute_improvement':macro(control)-macro(new),'ci95':np.quantile(delta,[.025,.975]).tolist(),
            'scope':'development-selected, conditional on seed0 and donor masks'}

def main():
    verify();results={};rows={}
    fica=HERE.parent/'q1_fica_cams_s0_v1_20261019'
    latent=json.loads((fica/'LATENT_FREEZE.json').read_text())
    kernel=json.loads((HERE/'KERNEL_FREEZE.json').read_text())
    for name,h in kernel['files'].items():assert sha(HERE/'kernel_inputs'/name)==h
    for name,h in kernel['sources'].items():assert sha(ROOT/name)==h
    for name,h in latent['files'].items():assert sha(fica/'latent'/name)==h
    for arm in ARMS:
        out=run_dir(arm);results[arm]=json.loads((out/'manifest.json').read_text());rows[arm]=json.loads((out/'selected_dev.json').read_text())
        assert abs(macro(rows[arm])-results[arm]['macro_mae'])<1e-12
    old=json.loads((OLD/'RESULT.json').read_text());oslr=old['results']['satellite_coarse']
    audit=json.loads((HERE.parent/'q1_cams_innovation_budget_audit_s0_v1_20261019/RESULT.json').read_text())['results']
    best=min(audit,key=lambda a:audit[a]['macro_mae']);new=results['calibrated_cams']
    oslr_rows=json.loads((ROOT/'RESEARCH/runs/q1_cams_coarse_satellite_coarse_s0_v1/selected_dev.json').read_text())
    intervals={'oslr':interval(rows['calibrated_cams'],oslr_rows)}
    gains={'oslr':1-new['macro_mae']/oslr['macro_mae']}
    for a in ARMS:
        if a!='calibrated_cams':
            gains[a]=1-new['macro_mae']/results[a]['macro_mae'];intervals[a]=interval(rows['calibrated_cams'],rows[a])
    gains['previous_cams_coarse']=1-new['macro_mae']/old['results']['cams_coarse']['macro_mae']
    reference_gain=1-new['macro_mae']/audit[best]['macro_mae']
    degradation={r:new['regions'][r]/oslr['regions'][r]-1 for r in REGIONS}
    previous_best=min(m['macro_mae'] for name in ('cora','ctt','fica','gca') for m in json.loads((HERE.parent/f'q1_{name}_cams_s0_v1_20261019/RESULT.json').read_text())['results'].values())
    passed=new['macro_mae']<previous_best and reference_gain>=.01 and min(gains.values())>=.005 and max(degradation.values())<=.01 and min(i['ci95'][0] for i in intervals.values())>0
    result={'results':results,'gain_vs_controls':gains,'best_unet_reference':best,'gain_vs_best_unet':reference_gain,
            'paired_date_intervals':intervals,'region_degradation_vs_oslr':degradation,'screen_pass':passed,
            'no_2025':True,'automatic_formal_training':False,'freeze_sha256':sha(HERE/'FREEZE.json')}
    write(HERE/'RESULT.json',result)
    text=['# C3K 开发集筛查结果','','2022–2023 训练，2024 开发；未评分2025。单种子，不证明文献首创。','',
          '| 方法 | log10-MAE | 最佳步数 |','|---|---:|---:|',f"| OSLR（既有） | {oslr['macro_mae']:.9f} | 2400 |"]
    for a,r in results.items():text.append(f"| {a} | {r['macro_mae']:.9f} | {r['selected_step']} |")
    text+=['',f'预注册推进关口：{passed}。',f'相对OSLR改善：{gains["oslr"]:.3%}；相对最强U-Net改善：{reference_gain:.3%}。',
           '如未通过，保留结果，不宣称CAMS有效、不组合正式长跑。后续新机制需另立版本和预注册。',
           '核设计不依赖当前观测值；保留观测仅作为回归响应。分块留出仅为可靠性特征，不替代独立缺口验证。']
    (HERE/'REPORT.md').write_text('\n'.join(text)+'\n');print(json.dumps({'screen_pass':passed,'gains':gains}),flush=True)

if __name__=='__main__':main()
