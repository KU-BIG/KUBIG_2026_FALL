# 1B 라운드별 저장 상태 재채점 — f57cf47

기준 commit: **f57cf4781892603b2961ebc1c22b4bdd513fb3dc**. 1B 작업 branch는 kahyun/1b이며 시작 시 HEAD=e57d397, 미커밋 변경 없음이었다. fetch 후 기준 commit이 원격 1A branch에 포함됨을 재확인했다.
기존 detached worktree results/source_f57cf47을 그대로 읽었고, 그 HEAD가 지정 commit이며 작업 트리가 clean인지 검사했다.

## 라운드별 결과

| 라운드 | 100% 가정 순위 | 50% 가정 순위 | 첫 선택 변경 여부 |
|---|---|---|---|
| 1 | A > C > D | A > C > D | 아니오 (A → A) |
| 2 | C > D > A | C > A > D | 아니오 (C → C) |
| 3 | A > C > D | A > C > D | 아니오 (A → A) |
| 4 | C > A > D | C > D > A | 아니오 (C → C) |

**선택이 처음 갈리는 라운드는 1~4라운드 안에서 관찰되지 않았다.** 최상위 선택은 두 가정 모두 A/C/A/C였고 하위 순위만 2·4라운드에서 바뀌었다. 1라운드는 [이전 검증 결과](ONE_B_FIRST_CHOICE_F57CF47.md)를 그대로 재사용했으며 초기 모델을 다시 채점하지 않았다.

이 표의 각 행은 **원래 100% 가정 추천 전략의 저장 상태**에서 alpha 인자만 1.0→0.5로 바꾼 비교다. 50% 전략을 별도로 학습·실행한 결과가 아니다. 만약 선택이 갈렸다면 그 다음 행부터는 100% 경로에 대한 조건부 재채점이며 50% 전략의 실제 경로라고 볼 수 없다. 이번에는 그런 분기점이 없었지만, 이 결과를 새로운 50% 4라운드 실행이나 그 예측 성능 결과로 표현하지 않는다.

## 선택 직전 상태와 복원 범위

모든 상태 경로는 지정 commit 안의 다음 폴더를 기준으로 한다.
`1A_bayesdag_extension/four_round/main_four_round_20261122/`

| 채점 라운드 | 선택 직전 저장 폴더 | 기존 학습 행 | 후보 집합 | 재채점 복원 |
|---|---|---:|---|---|
| 1 | initial/ | 128 | A/C/D | 기존 검증 재사용 |
| 2 | project_response_disagreement/round_01/ | 160 | A/C/D | 가능 |
| 3 | project_response_disagreement/round_02/ | 192 | A/C/D | 가능 |
| 4 | project_response_disagreement/round_03/ | 224 | A/C/D | 가능 |

2~4라운드에 필요한 fit.json, predictive_snapshot.pt, training.csv, intervention_mask.csv가 모두 있었다. config.json의 후보/재선택 설정, candidate_scores.csv의 해당 전략·라운드 후보 순서와 점수, selection_history.json의 실제 선택도 확인했다. **재채점을 위해 복원 불가능한 라운드나 누락된 필수 자료는 없다.** round_04는 4라운드 선택 후 상태이므로 사용하지 않았다.

- snapshot에서 weighted graph, 학습 기전 params/buffers, 실제 예측 noise와 standard_noise, base_mean/base_logscale을 복원한다.
- seed=20261119, posterior_seed=20261219, noise_seed=20261229; 4 chains, posterior 8개 × MC 128개, 학습 당시 128 epochs이다.
- 각 snapshot tensor hash가 해당 fit.json과 일치하고, snapshot 파일 바이트가 f57cf47의 Git blob과 정확히 같음을 확인했다.
- original freeze_fixed의 표준 잡음은 라운드 간 같고 학습된 scale/mean에 따라 실제 noise는 달라질 수 있다. **각 라운드 안에서는 두 가정이 같은 저장 noise를 사용**했다.
- 후보 A/C/D는 재선택을 허용하므로 앞 라운드에서 선택했다고 제거하지 않는다. 점수는 project_response_disagreement이며 동점은 GENES.index(target) 오름차순으로 푼다.
- 당시의 **전역 Torch/NumPy RNG 전체 checkpoint와 optimizer/MCMC 재개 상태는 저장돼 있지 않다**. 하지만 추천 점수는 새 난수를 뽑지 않는 결정적 계산이다. 저장 posterior·실현 잡음이 있어 필요한 예측 난수 조건을 완전히 고정할 수 있다. 학습 RNG 전체를 복원했다고 주장하지 않는다.
- 복원용 객체 생성 뒤 채점 전후의 Torch/NumPy RNG 상태가 동일함을 검사했다. 새 posterior/잡음 추출·학습·추가 실험·평가 호출은 실패하도록 차단했고 호출 횟수는 0이다.

## 100% 원본 재현 판정과 수치 차이

원본 verify_four_round.py의 엄격 기준은 atol=1e-12, rtol=1e-10이다. 이전 첫 선택 검증에서 이미 별도 기록한 float32 보조 기준은 atol=1e-8, rtol=1e-6이다. 두 판정을 모두 보존하며 보조 기준 통과를 원본 엄격 기준 통과로 바꾸어 보고하지 않는다.

| 라운드 | 100% 점수 최대 절대차 | 원본 엄격 기준 | 기존 float32 보조 기준 | 100% 원본 순위·선택 |
|---|---:|---|---|---|
| 1 | 0 | 통과 | 통과 | 일치 |
| 2 | 0 | 통과 | 통과 | 일치 |
| 3 | 3.7252902984619141e-09 | **미통과** | 통과 | 일치 |
| 4 | 4.6566128730773926e-10 | **미통과** | 통과 | 일치 |

첫 실행은 원본 엄격 기준만 적용하다 3라운드에서 종료 코드 1로 멈췄다. 이 실패 로그 results/f57cf47_rounds.log와 당시 스크립트 results/replay_f57cf47_rounds_strict.py를 보존했다. 입력·학습·점수 산식은 변경하지 않았다. 수치 진단 후 후속 실행에서는 기존 1라운드에 기록된 float32 보조 판정을 함께 기록하고 같은 상태의 50% 점수를 계산했다.

3라운드 C/D 점수의 차이는 각각 float32 표현 1/2 ULP, 4라운드 A는 1 ULP였다. 원본 snapshot 바이트·tensor hash·실행 소스 SHA256은 일치하고, 현재 환경에서 반복 채점은 정확히 같은 값을 냈다. 따라서 플랫폼/연산 라이브러리의 float32 수치 차이와 양립하는 양상으로 판단하되, 차이를 낸 개별 연산까지 확정한 것은 아니다. **3·4라운드 점수는 비트 단위/엄격 허용오차 재현으로 부르지 않는다.** 전체 순위 및 실제 첫 선택은 원본과 일치했고, 점수 차이는 후보 간 간격보다 훨씬 작았다.

현재 Windows/Python 3.11.9/PyTorch 2.2.2+cpu/NumPy 1.26.4/pandas 2.2.3, torch threads=1이다. 원본은 macOS 환경이었다. 보조 기준에 대한 판정은 [verification.json](one_b_results/f57cf47_rounds/verification.json), 후보별 차이·ULP는 [numeric_diagnostic.json](one_b_results/f57cf47_rounds/numeric_diagnostic.json)에 있다.

## 후보별 전체 점수

| 라운드 | 후보 | 100% 원본 | 100% 재계산 | 50% 재계산 |
|---|---|---:|---:|---:|
| 1 | A | 0.011723928153514862 | 0.011723928153514862 | 0.0060059814713895321 |
| 1 | C | 0.0076475986279547215 | 0.0076475986279547215 | 0.0045866882428526878 |
| 1 | D | 0.0034027535002678633 | 0.0034027535002678633 | 0.0017911324976012111 |
| 2 | A | 0.048895616084337234 | 0.048895616084337234 | 0.028133293613791466 |
| 2 | C | 0.093678534030914307 | 0.093678534030914307 | 0.035610608756542206 |
| 2 | D | 0.072338618338108063 | 0.072338618338108063 | 0.023304522037506104 |
| 3 | A | 0.085131265223026276 | 0.085131265223026276 | 0.033324386924505234 |
| 3 | C | 0.03784184530377388 | 0.037841849029064178 | 0.011176500469446182 |
| 3 | D | 0.015886740759015083 | 0.015886737033724785 | 0.0036295324098318815 |
| 4 | A | 0.0059669949114322662 | 0.0059669944457709789 | 0.00095458485884591937 |
| 4 | C | 0.01958695612847805 | 0.01958695612847805 | 0.0072988588362932205 |
| 4 | D | 0.0057027037255465984 | 0.0057027037255465984 | 0.0018671021098271012 |

1라운드 3행은 재사용한 기존 값이다. 2~4라운드의 50% 점수는 이번에 새로 계산한 값이며 100% 원본은 각 선택 라운드의 저장 점수다. [candidate_comparison.csv](one_b_results/f57cf47_rounds/candidate_comparison.csv)에 전체 정밀도·순위·차이를 보존했다. [round_summary.csv](one_b_results/f57cf47_rounds/round_summary.csv)는 요약 표의 기계 판독 기록이다.

## 결론과 추가 재학습 필요 여부

이번 저장 상태에서 **가정 억제율은 하위 순위를 바꿀 수 있지만 최상위 선택은 4라운드 모두 바꾸지 않았다**. 이번 범위의 선택 차이 확인에는 추가 재학습이 필요하지 않다. 실제 억제율 .5, 자료 생성 seed/표적 반복 규칙과 masked 학습 조건을 유지하면 선택이 같은 구간은 같은 추가 자료·학습 입력을 사용할 수 있다.

다른 조건에서 선택이 처음 갈리는 라운드가 생기면 그 라운드의 50% 선택 표적을 실제 .5로 조작한 자료를 누적해 재학습해야 **다음 선택 직전의 50% 경로 상태**를 얻을 수 있다. 그 이후의 100% 저장 상태를 대신 쓰면 안 된다. 이번 결과는 네 라운드 저장 경로의 민감도 점검이며, 새 망/다른 seed에서의 일반적 선택 일치나 우월성을 증명하지 않는다.

예측 오차는 계산하지 않았고 평가 정답 파일도 읽지 않았다. 1A의 추천 대 무작위 최종 오차 0.109621/0.355181을 이번 100% 대 50% 오차로 인용하지 않는다.

## 실행과 재현

실제 명령과 결과:

1. git status --short, git fetch origin --prune: 시작 checkout clean, 1B 원격과 0/0. f57cf47 포함 여부와 source worktree HEAD/clean 확인.
2. 초기 파일 목록·설정/선택 코드 검사: 2~4라운드 필수 자료 모두 존재.
3. ./.venv-1b/Scripts/python.exe -X utf8 results/replay_f57cf47_rounds.py: 원본 엄격 판정으로 3라운드에서 exit 1. 실패 보존.
4. ./.venv-1b/Scripts/python.exe -X utf8 results/diagnose_f57cf47_rounds.py: 원본 snapshot 바이트, hash, 반복 점수 및 float32 ULP 진단 통과.
5. ONE_B_ROUNDS_OUT=results/f57cf47_rounds_verified로 같은 스크립트 실행: exit 0, 원본 엄격 판정의 false 값을 숨기지 않고 100% 원본 순위/선택 및 기존 float32 보조 기준 확인 후 50% 계산.
6. 문서에 포함한 아래 코드도 새 출력 경로에서 실행했다. verification.json/candidate_comparison.csv/round_summary.csv 세 파일이 최초 성공 실행과 바이트 단위로 같았고, 엄격 기준 false 기록도 그대로였다. 과거 1라운드 파일과 기존 1B 코드·결과는 변경하지 않았다.

아래는 저장소 루트의 PowerShell 명령이다. source worktree가 없다면 먼저 지정 commit으로 만든다. 새 OUT 경로를 쓰며 기존 결과를 덮어쓰지 않는다.

```powershell
git fetch origin
# results/source_f57cf47이 없을 때만:
git worktree add --detach results/source_f57cf47 f57cf4781892603b2961ebc1c22b4bdd513fb3dc
$env:ONE_B_SOURCE_ROOT='results/source_f57cf47'
$env:ONE_B_ROUNDS_OUT='results/f57cf47_rounds_doc_replay'
./.venv-1b/Scripts/python.exe -X utf8 -c "from pathlib import Path; lines=Path('docs/ONE_B_ROUNDS_F57CF47.md').read_text(encoding='utf-8').splitlines(); b=lines[lines.index('<!-- PYTHON_START -->')+2:lines.index('<!-- PYTHON_END -->')-1]; assert b; exec(compile(chr(10).join(b),'f57cf47_rounds_replay','exec'))"
```

## 실행한 재채점·검증 코드

<!-- PYTHON_START -->
```python
"""Reuse verified R1; rescore R2-R4 only on the stored 100%-strategy path."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

PIN = 'f57cf4781892603b2961ebc1c22b4bdd513fb3dc'
SOURCE = Path(os.environ.get('ONE_B_SOURCE_ROOT', 'results/source_f57cf47')).resolve()
OUT = Path(os.environ.get('ONE_B_ROUNDS_OUT', 'results/f57cf47_rounds')).resolve()
PRIOR = Path('docs/one_b_results/f57cf47_first_choice/verification.json').resolve()
ATOL, RTOL = 1e-12, 1e-10  # unchanged from the original 1A verifier
VAR_ATOL, VAR_RTOL = 1e-8, 1e-6  # float64 independent check of float32 means

def git(*args):
    return subprocess.check_output(['git', '-C', str(SOURCE), *args], stderr=subprocess.DEVNULL)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

assert git('rev-parse','HEAD').decode().strip() == PIN
assert not git('status','--porcelain').strip()
OUT.mkdir(parents=True, exist_ok=False)
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME',str(OUT/'cache'))
import torch
torch.set_num_threads(1)
sys.path.insert(0,str(SOURCE/'1A_bayesdag_extension/scripts'))
import bayesdag_extension as api
from inspect_initial import restore_predictor
import run_four_round as original
import numpy as np

assert Path(api.__file__).resolve().is_relative_to(SOURCE)
BASE = SOURCE/'1A_bayesdag_extension/four_round/main_four_round_20261122'
config = read(BASE/'config.json')
history = read(BASE/'selection_history.json')
execution = read(BASE/'run_execution.json')
with (BASE/'candidate_scores.csv').open(encoding='utf-8',newline='') as stream:
    stored_all = list(csv.DictReader(stream))
assert config['candidates'] == original.TARGETS == ['A','C','D'] and config['replacement']
assert config['assumed_alpha']==1. and config['actual_alpha']==.5 and config['alpha_in_learning'] is False
common_files = [BASE/n for n in ('config.json','candidate_scores.csv','selection_history.json','run_execution.json')]
input_hashes = {p.relative_to(SOURCE).as_posix():sha(p) for p in common_files}
prior = read(PRIOR)
assert prior['source_commit']==PIN and prior['strict_tolerance']['passed']
DIAG_ATOL=prior['float32_diagnostic_tolerance']['atol']
DIAG_RTOL=prior['float32_diagnostic_tolerance']['rtol']
assert (DIAG_ATOL,DIAG_RTOL)==(1e-8,1e-6)  # already recorded before this task
assert prior['checks']['original_100_ranking_and_choice_match'] and prior['checks']['training_or_posterior_calls']==0
for name, digest in prior['source_inputs_sha256'].items():
    assert sha(SOURCE/name)==digest
source_hashes = {}
for name in ('inspect_initial.py','bayesdag_extension.py','run_four_round.py','verify_four_round.py'):
    rel='1A_bayesdag_extension/scripts/'+name
    source_hashes[rel]=hashlib.sha256(git('show',PIN+':'+rel)).hexdigest()
    assert source_hashes[rel]==execution['source_sha256'][rel]

forbidden_calls=[]
def forbidden(*args,**kwargs):
    forbidden_calls.append('training_or_sampling_or_evaluation')
    raise AssertionError('No training, new posterior/noise sampling, observations, or evaluation allowed')
api.fit_model=api.freeze_posterior=api.load_scm=forbidden
api.ConditionalInterventionBayesDAG.run_train=forbidden
api.ConditionalInterventionBayesDAG.get_weighted_adj_matrix=forbidden
api.ConditionalInterventionBayesDAG._sample_base=forbidden
original.train=original.freeze_fixed=original.observe=original.evaluate=forbidden
initial_state=torch.load(BASE/'initial/predictive_snapshot.pt',map_location='cpu')
assert original.snapshot_sha(initial_state)==prior['snapshot_tensor_sha256']
standard_noise=initial_state['standard_noise'].clone()

summary=[{'round':1,'restored':True,'state_folder':'initial','reused_prior_result':True,
          'order_100':prior['order_100'],'order_50':prior['order_50'],
          'choice_100':prior['order_100'][0],'choice_50':prior['order_50'][0],
          'choice_changed':prior['top_choice_changed'],'max_abs_difference_100':prior['max_abs_difference_100'],
          'strict_pass':prior['strict_tolerance']['passed'],'float32_diagnostic_pass':True,
          'snapshot_tensor_sha256':prior['snapshot_tensor_sha256'],
          'top_two_gap_100':prior['top_two_gap_100'],'top_two_gap_50':prior['top_two_gap_50']}]
candidate_rows=[{'round':1,'reused_prior_result':True,**r} for r in prior['rows']]
availability=[]
sort_rows=lambda table:sorted(table.to_dict('records'),key=lambda r:(-r['project_response_disagreement'],api.GENES.index(r['target'])))

for r in (2,3,4):
    rel=f'project_response_disagreement/round_{r-1:02d}'
    folder=BASE/rel
    required=[folder/n for n in ('fit.json','predictive_snapshot.pt','training.csv','intervention_mask.csv')]
    missing=[p.relative_to(SOURCE).as_posix() for p in required if not p.exists()]
    availability.append({'round':r,'pre_choice_state_folder':folder.relative_to(SOURCE).as_posix(),
                         'required_inputs_present':not missing,'missing_inputs':missing,
                         'candidates':config['candidates'],'new_random_draws_required':False,
                         'global_training_rng_checkpoint_present':False})
    if missing:
        summary.append({'round':r,'restored':False,'state_folder':rel,'missing_inputs':missing})
        continue
    for p in required:input_hashes[p.relative_to(SOURCE).as_posix()]=sha(p)
    fit=read(folder/'fit.json')
    assert fit['n_rows']==128+32*(r-1) and fit['epochs']==config['epochs']==128
    assert fit['seed']==config['seed']==20261119 and fit['chains']==config['chains']==4
    assert fit['likelihood_mode']=='masked' and fit['alpha_in_likelihood'] is False
    mask=np.loadtxt(folder/'intervention_mask.csv',delimiter=',',skiprows=1)
    assert mask.shape==(fit['n_rows'],4) and not mask[:,1].any()
    model,state=restore_predictor(folder)
    assert git('show',PIN+':'+(folder/'predictive_snapshot.pt').relative_to(SOURCE).as_posix()) == (folder/'predictive_snapshot.pt').read_bytes()
    digest=original.snapshot_sha(state)
    assert digest==fit['snapshot_sha256']
    assert state['seed']==config['posterior_seed']==20261219 and state['noise_seed']==config['noise_seed']==20261229
    assert tuple(state['weighted'].shape)==(8,4,4) and tuple(state['noise'].shape)==(8,128,4)
    assert torch.equal(standard_noise,state['standard_noise'])
    torch.testing.assert_close(state['noise'],(state['base_mean']+state['base_logscale'].exp()*state['standard_noise']).reshape(8,128,4),atol=1e-6,rtol=1e-6)
    model_before=api.model_digest(model)
    torch_rng=torch.get_rng_state().clone();numpy_rng=copy.deepcopy(np.random.get_state())
    stored=[row for row in stored_all if row['strategy']=='project_response_disagreement' and int(row['round'])==r]
    assert [row['target'] for row in stored]==config['candidates']
    assert all(float(row['assumed_alpha'])==1. for row in stored)
    full=api.rank_candidates(model,state,config['candidates'],1.)
    saved=np.array([float(row['project_response_disagreement']) for row in stored])
    full_values=full.project_response_disagreement.to_numpy()
    diffs=np.abs(full_values-saved)
    strict_pass=bool(np.allclose(full_values,saved,atol=ATOL,rtol=RTOL))
    diagnostic_pass=bool(np.allclose(full_values,saved,atol=DIAG_ATOL,rtol=DIAG_RTOL))
    # Retain strict failures explicitly; use only the pre-existing float32
    # diagnostic tolerance to decide whether the frozen-state comparison is usable.
    assert diagnostic_pass, 'Scores exceed the previously recorded float32 diagnostic tolerance'
    order_full=[row['target'] for row in sort_rows(full)]
    original_order=[row['target'] for row in sorted(stored,key=lambda row:(-float(row['project_response_disagreement']),api.GENES.index(row['target'])))]
    saved_choice=next(h['selected'] for h in history if h['strategy']=='project_response_disagreement' and h['round']==r)
    assert order_full==original_order and order_full[0]==saved_choice
    assert [row['target'] for row in stored if row['selected']=='True']==[saved_choice]
    assert original.choose(full,'project_response_disagreement',np.random.default_rng(config['random_selection_seed']))==saved_choice
    half=api.rank_candidates(model,state,config['candidates'],.5)
    order_half=[row['target'] for row in sort_rows(half)]
    for alpha,table in ((1.,full),(.5,half)):
        repeated=api.rank_candidates(model,state,config['candidates'],alpha)
        np.testing.assert_array_equal(repeated.project_response_disagreement,table.project_response_disagreement)
        control=api.predict_samples(model,state).mean(axis=1)
        for row in table.to_dict('records'):
            means=api.predict_samples(model,state,row['target'],alpha).mean(axis=1)
            ix=[j for j in range(4) if api.GENES[j]!=row['target']]
            response=(means[:,ix]-control[:,ix]).astype(np.float64)
            independent=np.mean(np.sum((response-response.mean(0))**2,axis=0)/8)
            assert np.isclose(independent,row['project_response_disagreement'],atol=VAR_ATOL,rtol=VAR_RTOL)
    assert api.model_digest(model)==model_before and original.snapshot_sha(state)==digest
    assert torch.equal(torch_rng,torch.get_rng_state())
    now=np.random.get_state()
    assert numpy_rng[0]==now[0] and np.array_equal(numpy_rng[1],now[1]) and numpy_rng[2:]==now[2:]
    gap=lambda table:float(sort_rows(table)[0]['project_response_disagreement']-sort_rows(table)[1]['project_response_disagreement'])
    summary.append({'round':r,'restored':True,'state_folder':rel,'reused_prior_result':False,
                    'order_100':order_full,'order_50':order_half,'choice_100':order_full[0],
                    'choice_50':order_half[0],'choice_changed':order_full[0]!=order_half[0],
                    'max_abs_difference_100':float(diffs.max()),'strict_pass':strict_pass,
                    'float32_diagnostic_pass':diagnostic_pass,
                    'snapshot_tensor_sha256':digest,'top_two_gap_100':gap(full),'top_two_gap_50':gap(half),
                    'checks':{'snapshot_matches_fit':True,'saved_noise_and_seeds_restored':True,
                              'original_100_scores_within_prior_float32_tolerance':diagnostic_pass,
                              'original_100_rank_and_choice_match':True,'snapshot_binary_matches_git_blob':True,
                              'repeat_scores_exact':True,
                              'independent_non_target_variance':True,'model_snapshot_rng_unchanged':True}})
    for i,target in enumerate(config['candidates']):
        candidate_rows.append({'round':r,'reused_prior_result':False,'candidate':target,
                              'original_100_score':float(saved[i]),'recomputed_100_score':float(full_values[i]),
                              'recomputed_50_score':float(half.project_response_disagreement.iloc[i]),
                              'rank_100':order_full.index(target)+1,'rank_50':order_half.index(target)+1,
                              'abs_difference_100':float(diffs[i])})

assert not forbidden_calls
assert input_hashes=={name:sha(SOURCE/name) for name in input_hashes}
assert not git('status','--porcelain').strip()
first=next((row['round'] for row in summary if row['restored'] and row['choice_changed']),None)
for row in summary:
    row['original_100_path_after_first_choice_divergence']=bool(first is not None and row['round']>first)
    row['interpretation']=('original_100_path_only_not_actual_50_path' if row['original_100_path_after_first_choice_divergence']
                           else 'matched_original_prefix_up_to_this_choice')
result={'source_commit':PIN,'source_root':str(SOURCE),
        'prior_round_1':{'path':str(PRIOR),'sha256':sha(PRIOR),'reused_without_rescoring':True},
        'source_inputs_sha256':input_hashes,'source_code_git_blob_sha256':source_hashes,
        'availability':availability,'rounds':summary,'first_observed_choice_divergence_round':first,
        'tolerance':{'atol':ATOL,'rtol':RTOL},'training_or_sampling_or_evaluation_calls':0,
        'prior_float32_diagnostic_tolerance':{'atol':DIAG_ATOL,'rtol':DIAG_RTOL},
        'all_original_strict_score_checks_passed':all(row.get('strict_pass',False) for row in summary),
        'global_rng_checkpoint_restored':False,
        'effective_prediction_randomness':'stored posterior tensors + realized noise + standard_noise + learned noise transform; ranking consumes no RNG',
        'actual_50_percent_training_path_executed':False,'prediction_error_computed':False,
        'checks':{'source_files_unchanged':True,'r1_reused_without_ranking':True,'all_available_states_verified':True},
        'environment':{'python':platform.python_version(),'platform':platform.platform(),'torch':torch.__version__,
                       'numpy':np.__version__,'pandas':api.pd.__version__,'torch_threads':torch.get_num_threads()}}
for row in candidate_rows:
    row['float32_ulp_distance_100']=abs(int(np.float32(row['original_100_score']).view(np.uint32))-
                                      int(np.float32(row['recomputed_100_score']).view(np.uint32)))
save_csv(OUT/'candidate_comparison.csv',candidate_rows)
save_csv(OUT/'round_summary.csv',[{'round':row['round'],'restored':row['restored'],
         'rank_100':' > '.join(row.get('order_100',[])),'rank_50':' > '.join(row.get('order_50',[])),
         'choice_changed':row.get('choice_changed','unknown'),
         'original_100_path_after_first_choice_divergence':row['original_100_path_after_first_choice_divergence'],
         'max_abs_difference_100':row.get('max_abs_difference_100',''),
         'strict_pass':row.get('strict_pass',False),'float32_diagnostic_pass':row.get('float32_diagnostic_pass',False),
         'state_folder':row['state_folder']} for row in summary])
(OUT/'verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps({'first_observed_choice_divergence_round':first,'availability':availability,'rounds':summary},indent=2))
```
<!-- PYTHON_END -->
