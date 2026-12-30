"""Generate descriptive tables from completed, verified results only."""
from common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args();out=ROOT/'results'/a.name
assert not (ROOT/'RESULTS.md').exists()
v=json.loads((out/'verification.json').read_text());assert v['passed']
d=json.loads((out/'decision.json').read_text());m=pd.read_csv(out/'metrics.csv');f=pd.read_csv(out/'predictions.csv');updates=pd.read_csv(out/'updates.csv');pivot=m.pivot(index='seed',columns='condition',values='rmse')
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(str(x) for x in row)+' |' for row in rows])
means=m.groupby('condition').rmse.agg(['mean','std','min','max']);paired=[]
for old,new in [('A','B'),('B','C'),('C','D')]:
 for seed,row in pivot.iterrows():paired.append(dict(seed=seed,comparison=old+'→'+new,old_rmse=row[old],new_rmse=row[new],difference=row[new]-row[old],ratio=row[new]/row[old] if row[old]>1e-8 else np.nan))
pd.DataFrame(paired).to_csv(out/'paired_comparisons.csv',index=False)
lines=['# 1C 추가 진단 결과', '', '**사전 지정 D의 모델 유지 판정: '+d['predeclared_D_verdict']+'**. 이는 B 단일 표적과 세 시드의 축소 CPU 실험이며 논문 성능 재현이나 충분한 수렴의 증명이 아니다. 기존 1C의 네 표적 평균과 직접 비교하지 않는다.', '', '## 실행', '', '새 시드 20261126/27/28, 4조건의 BayesDAG 모델 12개를 적합했다. 기존 SCM/신경망/masked 경로를 유지했다. A는 초기 관측 128행·128 epoch, B는 같은 128행·224 epoch, C는 새 관측 96행 추가·128 epoch, D는 A/C/D 각각 50% 억제 32행 추가·128 epoch이다. 독립 관측 검증 128행을 사용했고 설정 조정은 하지 않았다. 12개 적합을 고정한 뒤 B100% 억제 정답을 생성했다.', '', '설정·판정 규칙은 DESIGN_LOCK/config에 실행 전에 고정했다. 기능 검증, 학습, 평가, 저장 상태 검증을 각각 제한 시간 안에 실행했다. 자세한 시간과 소스 SHA는 logs와 code_snapshots에 있다. 기존 파일/환경/결과를 보존하고 커밋·푸시·Notion 수정은 하지 않았다.', '', '## 주 결과: B100% 억제 후 A/C/D 평균 변화 RMSE', '', table(['조건','3시드 평균','표준편차','최소','최대'],[[k,*[f'{means.loc[k,x]:.6f}' for x in ['mean','std','min','max']]] for k in CONDITIONS+['zero_change']]),'',table(['시드',*CONDITIONS,'변화 없음'],[[seed,*[f'{row[k]:.6f}' for k in CONDITIONS+['zero_change']]] for seed,row in pivot.iterrows()]),'','![RMSE](results/'+a.name+'/rmse_comparison.png)','','## 미리 지정한 가설 비교','']
labels={'A→B':'같은 자료에서 추가 학습','B→C':'같은 minibatch 예산에서 관측 자료 추가','C→D':'같은 자료량/예산에서 조작 자료 추가'}
for key,x in d['comparisons'].items():
 lines += [f"- **{key}: {labels[key]} — {x['verdict']}**. 후/전 평균 RMSE 비율 {x['ratio']:.4f}, 감소한 시드 {x['seed_wins']}/3. 사전 규칙은 평균 10% 이상 감소와 세 시드 모두 감소를 동시에 요구한다."]
lines += ['', '시드별 차이는 paired_comparisons.csv에 모두 기록했다. 혼합/판단 유보는 효과가 없다는 증명이 아니며 추가 학습이 개선되지 않아도 수렴을 입증하지 않는다. B/C는 dataset_size에 따른 likelihood/optimizer scaling 및 posterior 추출 행 수도 달라진다. C/D는 총 행 수와 갱신 수를 같게 했지만 조작 조건에 따른 입력 분포도 함께 달라진다. 이 비교만으로 구조 식별과 함수 외삽 원인을 완전히 분리하지 못한다.', '', '## 방향과 반응 크기', '']
rows=[]
for k,g in m.groupby('condition',sort=False):rows.append([k,f'{g.active_correct.sum()}/{g.active_count.sum()}',f'{g.false_effects.sum()}/{g.near_count.sum()}'])
lines += [table(['조건','실제 활성 D 방향 일치','실제 무효과 A/C 거짓 효과'],rows),'','방향 문턱은 공통 초기 학습 평균에서 max(0.01, 5%×abs(mean))으로 고정했다. 생물학적 유의성 기준이 아니다. B는 직접 억제된 표적이므로 지표에서 제외한다.', '']
rows=[]
for k in CONDITIONS+['zero_change']:
 g=f[(f.condition==k)&f.included]
 for gene in ['A','C','D']:
  h=g[g.gene==gene];rows.append([k,gene,f'{h.true_change.mean():.6f}',f'{h.predicted_change.mean():.6f}',f'{h.predicted_change.min():.6f}',f'{h.predicted_change.max():.6f}'])
lines += [table(['조건','반응 유전자','실제 변화 평균','예측 변화 평균','예측 최소','예측 최대'],rows),'','![반응 크기](results/'+a.name+'/response_changes.png)','','## BayesDAG 유지 여부의 다음 판단','',f"사후 최선 조건이 아닌 사전 지정 D를 판정했다. D/변화 없음 평균 RMSE 비율은 {d['D_ratio_to_zero']:.4f}, 시드 승리는 {d['D_seed_wins']}/3, 활성 방향 일치는 {d['D_active_direction_correct']}/3, A/C 거짓 효과 비율은 {d['D_false_effect_rate']:.1%}이다. 결과 판정은 **{d['predeclared_D_verdict']}**이다.",'','채택 후보 조건은 비율≤0.8, 세 시드 모두 승리, 활성 방향 3/3, 거짓 효과≤20%를 모두 요구한다. 평균이 변화 없음 이상 또는 두 시드 이상에서 변화 없음 이상이면 보류, 그 외는 추가 확인 필요이다. 이 실험으로 모델 교체나 추천 기준 변경은 하지 않는다. 다음 결정은 단일 SCM/표적 밖에서 재검증할 근거가 충분한지 판단하는 것이며, 현재 결과에 맞춘 추가 학습은 수행하지 않았다.','','## 갱신 및 재현 검증','',table(['조건','minibatch','학습 p/weights 각','helper','추출 p/weights 각','추출 행/회'],[[k,int(g.minibatches.iloc[0]),int(g.p_updates.iloc[0]),int(g.helper_updates.iloc[0]),int(g.posterior_p_updates.iloc[0]),int(g.posterior_rows_per_update.iloc[0])] for k,g in updates.groupby('condition')]),'',f"A/B 첫 512 batch 상태와 모든 조건의 초기 digest 일치를 확인했다. 기존 native burnin +1과 posterior +2를 구분했다. 공통 초기 자료/표준 난수, 조건별 학습자료/표지, D 실제 표적값 보존, B 조작 학습 제외, 독립 관측 검증을 확인했다. 저장 상태에서 예측·정답 표본을 정확히 재생성했고 15조건 RMSE 최대 재계산 차이는 {v['max_rmse_difference']:.3g}이다. 기록된 학습 scalar {v['finite_loss_rows']}개는 유한하다.",'','prediction CSV에는 실제/예측 control·조작 평균과 변화·방향·오차를 모두 보존한다. zero_change는 변화만 정의하므로 절대 발현 예측은 빈칸이다. 해석상 제한과 native loss의 마지막 batch 기록 방식은 METHOD_NOTES.md, 환경과 재실행 및 파일 목록은 README.md를 참고한다.']
(ROOT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print((ROOT/'RESULTS.md').read_text())
