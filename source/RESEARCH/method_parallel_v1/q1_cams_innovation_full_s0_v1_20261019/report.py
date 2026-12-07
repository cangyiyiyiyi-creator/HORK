import json
import numpy as np
from common import HERE, ROOT, CACHE, ARMS, REGIONS, write, verify_freeze
from data import Cases
from train import macro

def paired_interval(new,control):
    key=lambda r:(r['region'],r['date'],r['donor'])
    controls={key(r):r for r in control}
    if set(controls)!=set(map(key,new)):raise ValueError('paired cases differ')
    dates=sorted({r['date'] for r in new});date_index={d:i for i,d in enumerate(dates)}
    day=np.array([date_index[r['date']] for r in new])
    group=np.array([REGIONS.index(r['region'])*12+int(r['date'][5:7])-1 for r in new])
    a=np.array([r['mae'] for r in new]);b=np.array([controls[key(r)]['mae'] for r in new])
    def weighted_mean(values,w):
        denominator=np.bincount(group,weights=w,minlength=36)
        if (denominator==0).any():return None
        return float(np.mean(np.bincount(group,weights=w*values,minlength=36)/denominator))
    rng=np.random.default_rng(20261019);values=[];relative=[]
    while len(values)<2000:
        count=rng.multinomial(len(dates),np.full(len(dates),1/len(dates)));w=count[day]
        aa=weighted_mean(a,w);bb=weighted_mean(b,w)
        if aa is None:continue
        values.append(bb-aa);relative.append((bb-aa)/bb)
    return {'improvement_mae':macro(control)-macro(new),'ci95_mae':np.quantile(values,[.025,.975]).tolist(),
            'improvement_relative':(macro(control)-macro(new))/macro(control),
            'ci95_relative':np.quantile(relative,[.025,.975]).tolist(),'date_clusters':len(dates),
            'scope':'date variation conditional on trained seed; development selection; not seed variance'}

def main():
    verify_freeze();results={};rows={};common_steps=None
    for arm in ARMS:
        out=ROOT/'RESEARCH/runs'/f'q1_cams_full_{arm}_s0_v1'
        results[arm]=json.loads((out/'manifest.json').read_text())
        rows[arm]=json.loads((out/'selected_dev.json').read_text())
        h=json.loads((out/'history.json').read_text());steps={x['step'] for x in h}
        common_steps=steps if common_steps is None else common_steps&steps
        if (out/'shuffled_dev.json').exists():results[arm]['shuffled_mae']=macro(json.loads((out/'shuffled_dev.json').read_text()))
    common_step=max(common_steps)
    for arm in ARMS:
        h=json.loads((ROOT/'RESEARCH/runs'/f'q1_cams_full_{arm}_s0_v1'/'history.json').read_text())
        results[arm]['common_step_mae']=next(x['macro_mae'] for x in h if x['step']==common_step)
    new=results['innovation'];control=results['unet_cams']
    gain=lambda arm:(results[arm]['macro_mae']-new['macro_mae'])/results[arm]['macro_mae']
    regions={r:(new['regions'][r]-control['regions'][r])/control['regions'][r] for r in REGIONS}
    advance=gain('unet_cams')>=.01 and max(regions.values())<=.01 and gain('innovation_fixed')>=.005 and gain('innovation_climate')>=.005
    intervals={arm:paired_interval(rows['innovation'],rows[arm]) for arm in ARMS if arm!='innovation'}
    m=json.loads((CACHE/'manifest.json').read_text());cases=Cases([r for r in m['records'] if r['split']=='dev'])
    fixed=[]
    for idx in range(len(cases)):
        c=cases[idx];y=c['y'][0].numpy();mask=c['miss'][0].numpy().astype(bool);base=c['xs'][0].numpy()
        for prefix,features in [('cams',c['extra']),('climate',c['extra_climate'])]:
            for suffix,pred in [('prior',features[0].numpy()),('analysis',features[1].numpy()),('half_blend',(base+features[1].numpy())*.5)]:
                fixed.append({'method':prefix+'_'+suffix,'region':c['region'],'date':c['date'],'donor':c['donor'],
                              'mae':float(np.abs(pred[mask]-y[mask]).mean())})
    fixed_macro={name:macro([x for x in fixed if x['method']==name]) for name in sorted({x['method'] for x in fixed})}
    best_fixed=min(fixed_macro,key=fixed_macro.get)
    report={'results':results,'common_fixed_step':common_step,'region_relative_degradation':regions,
            'paired_date_intervals':intervals,'advance_to_multiseed_planning':advance,
            'fixed_solvers':fixed_macro,'best_fixed_solver':best_fixed,
            'beats_best_fixed_solver':new['macro_mae']<fixed_macro[best_fixed],
            'fixed_solver_relative_gain':(fixed_macro[best_fixed]-new['macro_mae'])/fixed_macro[best_fixed],
            'no_2025_scoring':True,'automatic_multiseed_training':False,
            'interpretation':'full-budget single-seed development experiment, not confirmation or literature novelty proof'}
    write(HERE/'FIXED_SOLVER_ROWS.json',fixed);write(HERE/'RESULT.json',report)
    text=['# Full single-seed CAMS innovation experiment','',
          '2022–2023 train / 2024 development; 2025 not scored. All results conditional on seed 0.',
          '', '| Arm | Selected MAE | Last MAE | Best step | Actual steps | Stop |',
          '|---|---:|---:|---:|---:|---|']
    for arm,x in results.items():text.append(f"| {arm} | {x['macro_mae']:.6f} | {x['last_macro_mae']:.6f} | {x['selected_step']} | {x['actual_steps']} | {x['stop_reason']} |")
    text+=['',f'Common fixed step: {common_step}.',f'Gain vs same-input U-Net: {gain("unet_cams"):.2%}.',
           f'Gain vs fixed neural anchor: {gain("innovation_fixed"):.2%}.',f'Gain vs same architecture without CAMS: {gain("innovation_climate"):.2%}.',
           f'Predeclared operational advance gate: {advance}.',f'Best fixed solver: {best_fixed}, MAE={fixed_macro[best_fixed]:.6f}.',
           f'Learned method beats best fixed solver: {report["beats_best_fixed_solver"]}.',
           '', '## Limits','',
           'Development-selected scores are not an unbiased confirmation estimate. Date-cluster intervals condition on one trained seed.',
           'Early stopping is not proof of convergence; cap-with-recent-best flags must be retained. All validation opportunity counts are in RESULT.json.',
           'Expanded cases differ from the 600-step screen: do not compare those absolute scores directly.',
           'No 2025 scoring, automatic multiseed launch, novelty or journal-tier claim.']
    (HERE/'REPORT.md').write_text('\n'.join(text)+'\n');print(json.dumps({'advance':advance,'same_input_unet_gain':gain('unet_cams'),'climate_ablation_gain':gain('innovation_climate')}),flush=True)

if __name__=='__main__':main()
