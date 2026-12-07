import json
import numpy as np
from common import HERE,ROOT,AUDIT,TEACHER,REGIONS,TRAIN_ARMS,write,verify_inputs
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
        counts=rng.multinomial(len(dates),np.full(len(dates),1/len(dates)));w=counts[ids];den=np.bincount(groups,weights=w,minlength=36)
        if not den.all():continue
        delta.append(float(np.mean(np.bincount(groups,weights=w*(b-a),minlength=36)/den)))
    return {'improvement':macro(control)-macro(new),'ci95_improvement':np.quantile(delta,[.025,.975]).tolist(),
            'scope':'date uncertainty conditional on this seed, development-selected models'}

def main():
    verify_inputs();results={};rows={}
    teacher=json.loads((HERE/'teacher_dev.json').read_text());teacher_mae=macro(teacher)
    for arm in TRAIN_ARMS:
        p=ROOT/'RESEARCH/runs'/f'q1_cams_coarse_{arm}_s0_v1'
        results[arm]=json.loads((p/'manifest.json').read_text());rows[arm]=json.loads((p/'selected_dev.json').read_text())
    reference=json.loads((AUDIT/'RESULT.json').read_text())['results']
    best=min(reference,key=lambda a:reference[a]['macro_mae']);best_mae=reference[best]['macro_mae']
    new=results['cams_coarse'];gain_best=(best_mae-new['macro_mae'])/best_mae
    gains={a:(results[a]['macro_mae']-new['macro_mae'])/results[a]['macro_mae'] for a in TRAIN_ARMS if a!='cams_coarse'}
    teacher_regions=json.loads((TEACHER/'manifest.json').read_text())['regions']
    degradation={r:(new['regions'][r]-teacher_regions[r])/teacher_regions[r] for r in REGIONS}
    advance=gain_best>=.01 and min(gains.values())>=.005 and max(degradation.values())<=.01
    best_rows=json.loads((ROOT/'RESEARCH/runs'/f'q1_cams_budget_audit_{best}_s0_v1'/'selected_dev.json').read_text())
    r={'results':results,'teacher_mae':teacher_mae,'best_audit_reference':best,'best_audit_reference_mae':best_mae,
       'gain_vs_best_audit_reference':gain_best,'gain_vs_matched_controls':gains,'region_degradation_vs_teacher':degradation,
       'paired_date_intervals':{'best_audit_reference':interval(rows['cams_coarse'],best_rows),
                               **{a:interval(rows['cams_coarse'],rows[a]) for a in TRAIN_ARMS if a!='cams_coarse'}},
       'advance_to_formal_review':advance,'no_2025':True,'automatic_further_training':False}
    write(HERE/'RESULT.json',r)
    text=['# 冻结U-Net的低频修正结构：开发集实验','',
          '训练2022–2023，开发2024；未读取或评分2025。固定U-Net，四组小修正网络匹配参数和训练预算。','',
          '| 方法 | 最佳2024 MAE | 固定2400步MAE | 最佳步数 |','|---|---:|---:|---:|',
          f'| 冻结U-Net | {teacher_mae:.6f} | — | — |']
    for a,m in results.items():text.append(f"| {a} | {m['macro_mae']:.6f} | {m['last_macro_mae']:.6f} | {m['selected_step']} |")
    text+=['',f'此前固定4800步审计中最强对照：{best}，MAE={best_mae:.6f}。',
           f'新低频结构相对该最强对照改善：{gain_best:.2%}；预注册推进关口：{advance}。',
           '若选中step0，代表退回原U-Net，没有取得模型增量。',
           '这是开发集、单种子结构筛查；不是新的独立确认、因果根因证明或一区创新认证。',
           '冻结主干、零初始化和频率投影是已有技术思想；本任务的独特增量仍需强对照验证。']
    (HERE/'REPORT.md').write_text('\n'.join(text)+'\n');print(json.dumps({'advance':advance,'gain_vs_best':gain_best}),flush=True)

if __name__=='__main__':main()
