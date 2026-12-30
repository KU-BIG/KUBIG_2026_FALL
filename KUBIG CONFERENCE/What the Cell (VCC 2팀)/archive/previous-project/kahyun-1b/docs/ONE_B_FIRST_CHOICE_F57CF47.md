# 1B 첫 선택 재현 — 은하의 4라운드 초기 상태 f57cf47

2026-11-22 KST. 기준 commit은 **f57cf4781892603b2961ebc1c22b4bdd513fb3dc**로 고정했다.
fetch 후 이 commit이 origin/1a-author-reproduction의 조상임을 확인했고 당시 원격 tip도 동일했다.
이후 원격이 바뀌어도 이번 기록의 기준은 이 commit이다. 1B 작업 기준은 kahyun/1b의 c4816df이다.
시작 시 미커밋 변경은 없었다. 기존 1B 코드·결과와 팀 tracked 파일은 수정하지 않았다.

## 후보별 비교

| 후보 | 100% 원본 점수 | 100% 재계산 점수 | 50% 재계산 점수 | 100% 순위 | 50% 순위 |
|---|---:|---:|---:|---:|---:|
| A | 0.011723928153514862 | 0.011723928153514862 | 0.0060059814713895321 | 1 | 1 |
| C | 0.0076475986279547215 | 0.0076475986279547215 | 0.0045866882428526878 | 2 | 2 |
| D | 0.0034027535002678633 | 0.0034027535002678633 | 0.0017911324976012111 | 3 | 3 |

100% 원본은 지정 실행의 candidate_scores.csv에서 strategy=project_response_disagreement,
round=1인 세 행이다. 순위는 저장 점수와 당시 동점 규칙으로 산출했고 실제 선택은
selection_history.json의 첫 추천 A와 대조했다. 해당 실행에는 assumed_alpha=.5인 점수가
없으므로 **50% 열은 이번에 새로 계산한 값**이다. 과거 seed42/43/44 결과를 합치지 않았다.

**결론: 가정 억제율을 100%에서 50%로 바꿔도 첫 선택은 A→A, 하위 순위도 C>D로 유지됐으며,
1·2위 점수 차이는 0.004076329525560141에서 0.0014192932285368443으로 줄었다.**

점수는 비표적 평균 반응의 posterior 간 분산이지 예측 오차나 정보이득이 아니다. 이 첫 선택
비교에서 재학습·추가 자료 수집·평가·4라운드 재실행을 하지 않았다. 따라서 100% 대 50%의
재학습 후 예측 오차 차이는 이번 요청에서 계산하지 않았다. 은하의 0.109621/0.355181은
1A의 **추천 대 무작위** 최종 RMSE로, 이 표의 두 가정 간 예측 오차가 아니다.

## 원본과 초기 상태 식별

아래 경로는 모두 고정 commit의 저장소 상대 경로다. 실제로는 현재 checkout을 바꾸지 않고
results/source_f57cf47이라는 별도 detached worktree에서 읽었다. 이 worktree는 로컬에 보존하고
소스 전체나 대형 snapshot을 1B branch에 중복 커밋하지 않았다.

| 용도 | f57cf47의 경로 |
|---|---|
| 인계 | 1A_bayesdag_extension/HANDOFF_1B.md |
| 실행 정의·해석 | 1A_bayesdag_extension/four_round/RESULTS.md |
| 실행 설정 | 1A_bayesdag_extension/four_round/main_four_round_20261122/config.json |
| 첫 선택 직전 상태 | 1A_bayesdag_extension/four_round/main_four_round_20261122/initial/predictive_snapshot.pt |
| 초기 학습 정보 | 1A_bayesdag_extension/four_round/main_four_round_20261122/initial/fit.json |
| 두 전략의 시작 상태 증거 | 1A_bayesdag_extension/four_round/main_four_round_20261122/branch_initial_states.json |
| 100% 원본 점수 | 1A_bayesdag_extension/four_round/main_four_round_20261122/candidate_scores.csv |
| 실제 첫 선택 | 1A_bayesdag_extension/four_round/main_four_round_20261122/selection_history.json |
| 복원 코드 | 1A_bayesdag_extension/scripts/inspect_initial.py: restore_predictor |
| 점수·예측 코드 | 1A_bayesdag_extension/scripts/bayesdag_extension.py: rank_candidates, predict_samples |
| 후보·선택·snapshot hash 규칙 | 1A_bayesdag_extension/scripts/run_four_round.py: TARGETS, choose, snapshot_sha |
| 원본 허용오차 | 1A_bayesdag_extension/scripts/verify_four_round.py |

initial은 초기 128개 관측 행을 128 epochs로 적합하고 posterior를 고정한 시점이다.
round_01의 상태는 추가 실험 후이므로 사용하지 않았다. 저장 snapshot의 학습된 기전·그래프·잡음을
복원했고, 무작위로 초기화한 추론용 객체의 파라미터를 예측 결과 대신 사용하지 않았다.
이 snapshot은 예측 상태이며 optimizer/MCMC 학습 재개용 checkpoint가 아니다.

- 초기 seed 20261119, 학습 당시 4 chains, 저장 posterior 8개, posterior당 MC 128개.
- 저장 posterior seed 20261219, 저장 noise_seed 20261229. 잡음은 새로 뽑지 않고 snapshot의 noise를 그대로 사용했다.
- 후보 전달 순서 A/C/D. 동점 규칙은 점수 내림차순 후 GENES.index(target) 오름차순(A/B/C/D).
- 실제 실험 억제율은 원본 설정의 .5이며, 이번에는 실험을 생성하지 않았다. .5는 50% 억제(잔존 50%)다.
- 점수는 posterior별 비표적 평균 반응 변화의 분산(ddof=0)을 비표적 유전자에 대해 평균한다. 직접 조작한 출력은 제외한다.
- 초기 snapshot tensor SHA256: 553a38bc6b1d780fab75dcbced8b171abca375a2eb8bda6961f877cfaf2fd2ce.
  initial/fit.json 및 두 전략의 branch_initial_states.json 값과 모두 일치했다.

## 재현 검증 결과

| 검증 | 결과 |
|---|---|
| 100% 점수의 최대 절대차 | **0.0** (세 후보 모두 차이 0) |
| 원본 verifier 허용오차 | atol=1e-12, rtol=1e-10; 후보별 abs(diff) <= atol+rtol*abs(original) |
| 100% 점수 판정 | **PASS**, 원본 허용오차 통과, 저장 숫자와 float 비교도 정확히 일치 |
| 순위 및 실제 첫 선택 | 원본/재계산 A>C>D, 선택 A; PASS |
| 보조 float32 진단 허용오차 | atol=1e-8, rtol=1e-6도 계산 전 지정. 원본 허용오차를 대체하지 않음 |
| 같은 가정 반복 계산 | 100%/50% 각각 점수의 정확 일치 |
| 점수 독립 검산 | predict_samples의 비표적 반응에서 중심화 제곱합/8을 직접 계산, 보조 허용오차 통과 |
| 상태 보존 | model digest, snapshot tensor hash, 원본 파일 SHA256 모두 전후 동일 |
| 난수 보존 | 점수 계산 전후 torch/NumPy RNG 상태가 동일; 새 MC 표본 없음 |
| 학습/추가 posterior 추출 | 0회; 호출 시 실패하도록 차단한 뒤 복원·추천만 실행 |
| 평가 정답/예측 오차 | 평가 정답 파일을 열지 않았고 예측 오차를 계산하지 않음 |
| 두 checkout 보존 | 원본 worktree clean, 기존 one_b/·tests/ 및 과거 결과 변경 없음 |
| 실행 당시 코드 대조 | inspect_initial.py/bayesdag_extension.py/run_four_round.py/verify_four_round.py의 Git blob SHA256이 은하의 run_execution.json 기록과 모두 일치 |
| 문서 명령 재실행 | 별도 출력 경로의 후보 표와 verification.json 전체가 첫 실행과 일치 |

환경: Windows / Python 3.11.9 / PyTorch 2.2.2+cpu / NumPy 1.26.4 / pandas 2.2.3,
torch threads=1. 은하의 macOS 실행과 OS/Python은 다르지만 이번 저장 점수는 정확히 재현됐다.
functorch deprecation 경고는 원본 코드에서 발생했고 점수 계산은 exit 0으로 종료됐다.
원본 소스 해시는 Git blob 기준으로 기록해 Windows의 CRLF checkout 차이와 구분한다.

원시 정밀도 표는 [candidate_comparison.csv](one_b_results/f57cf47_first_choice/candidate_comparison.csv),
설정·원본 파일/소스 해시·모든 검증 판정은 [verification.json](one_b_results/f57cf47_first_choice/verification.json)에 보존한다.

## 재현 명령

저장소 루트에서 실행한다. worktree 생성은 해당 경로가 없을 때 한 번만 수행한다.
새 출력 경로는 비어 있어야 하며 기존 결과를 덮어쓰지 않는다. 별도 설치가 필요하면
기존 requirements-team-lock.txt를 사용한다. 아래 재현은 기존 .venv-1b를 재사용했다.

```powershell
git status --short
git fetch origin
git merge-base --is-ancestor f57cf47 origin/1a-author-reproduction
git worktree add --detach results/source_f57cf47 f57cf4781892603b2961ebc1c22b4bdd513fb3dc
$env:ONE_B_SOURCE_ROOT='results/source_f57cf47'
$env:ONE_B_REPRO_OUT='results/f57cf47_first_choice_rerun'
./.venv-1b/Scripts/python.exe -X utf8 -c "from pathlib import Path; lines=Path('docs/ONE_B_FIRST_CHOICE_F57CF47.md').read_text(encoding='utf-8').splitlines(); b=lines[lines.index('<!-- PYTHON_START -->')+2:lines.index('<!-- PYTHON_END -->')-1]; assert b; exec(compile(chr(10).join(b),'f57cf47_first_choice_replay','exec'))"
```

실제로 처음 실행한 명령은 `./.venv-1b/Scripts/python.exe -X utf8 results/reproduce_f57cf47_first_choice.py`이며
출력은 results/f57cf47_first_choice/, 로그는 results/f57cf47_first_choice.log에 보존했다.
같은 스크립트 전문을 아래에 포함했다. 문서에서 추출한 명령도 별도 출력 경로로 실행해 검증했다.
기존 1B 실행 코드는 수정하지 않고 **새 결과와 문서만** kahyun/1b에 커밋한다.

## 실행한 재현·검증 코드

<!-- PYTHON_START -->
```python
"""Frozen first-choice replay only; no training, acquisition, or evaluation."""
import copy
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

PIN = 'f57cf4781892603b2961ebc1c22b4bdd513fb3dc'
SOURCE = Path(os.environ.get('ONE_B_SOURCE_ROOT', 'results/source_f57cf47')).resolve()
OUT = Path(os.environ.get('ONE_B_REPRO_OUT', 'results/f57cf47_first_choice')).resolve()
# Prespecified: retain the original verifier tolerance and report a separate
# cross-platform float32 diagnostic tolerance; never silently replace the former.
STRICT_ATOL, STRICT_RTOL = 1e-12, 1e-10
FP32_ATOL, FP32_RTOL = 1e-8, 1e-6


def git(*args):
    return subprocess.check_output(['git', '-C', str(SOURCE), *args], stderr=subprocess.DEVNULL)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


assert git('rev-parse', 'HEAD').decode().strip() == PIN
assert not git('status', '--porcelain').strip(), 'Pinned source worktree must be clean'
OUT.mkdir(parents=True, exist_ok=False)
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'mplconfig'))
os.environ.setdefault('XDG_CACHE_HOME', str(OUT / 'cache'))
import torch  # Windows initialization: torch before setuptools
torch.set_num_threads(1)
sys.path.insert(0, str(SOURCE / '1A_bayesdag_extension/scripts'))
import bayesdag_extension as api
from inspect_initial import restore_predictor
import run_four_round as original
import numpy as np

assert Path(api.__file__).resolve().is_relative_to(SOURCE)
BASE = SOURCE / '1A_bayesdag_extension/four_round/main_four_round_20261122'
initial = BASE / 'initial'
config = read(BASE / 'config.json')
fit = read(initial / 'fit.json')
starts = read(BASE / 'branch_initial_states.json')
history = read(BASE / 'selection_history.json')
with (BASE / 'candidate_scores.csv').open(encoding='utf-8', newline='') as stream:
    all_scores = list(csv.DictReader(stream))
stored = [r for r in all_scores if r['strategy'] == 'project_response_disagreement' and int(r['round']) == 1]
assert config['candidates'] == original.TARGETS == ['A', 'C', 'D']
assert [r['target'] for r in stored] == config['candidates']
assert fit['epochs'] == config['epochs'] == 128 and fit['seed'] == config['seed'] == 20261119
assert all(float(r['assumed_alpha']) == 1 for r in stored)
inputs = [BASE / n for n in ('config.json', 'candidate_scores.csv', 'selection_history.json', 'branch_initial_states.json')]
inputs += [initial / n for n in ('fit.json', 'predictive_snapshot.pt', 'training.csv', 'intervention_mask.csv', 'adjacency.npy')]
input_hashes = {p.relative_to(SOURCE).as_posix(): sha(p) for p in inputs}
source_paths = [SOURCE / '1A_bayesdag_extension/scripts' / n for n in
                ('inspect_initial.py', 'bayesdag_extension.py', 'run_four_round.py', 'verify_four_round.py')]
source_paths += list((SOURCE / '1A_bayesdag_extension/vendor').rglob('*.py'))
source_paths += [SOURCE / '1A_author_reproduction/vendor/upstream/active/DAG_acquisition_functions.py',
                 SOURCE / '1A_author_reproduction/vendor/upstream/utils.py']
# Git blob hashes avoid a Windows checkout's CRLF conversion changing provenance.
source_hashes = {p.relative_to(SOURCE).as_posix(): hashlib.sha256(
    git('show', PIN + ':' + p.relative_to(SOURCE).as_posix())).hexdigest() for p in source_paths}

forbidden_calls = []
def forbidden(*args, **kwargs):
    forbidden_calls.append('training_or_posterior_extraction')
    raise AssertionError('Training or posterior extraction is forbidden in frozen replay')
api.fit_model = api.freeze_posterior = forbidden
api.ConditionalInterventionBayesDAG.run_train = forbidden
original.train = original.freeze_fixed = forbidden
model, state = restore_predictor(initial)
snapshot_hash = original.snapshot_sha(state)
assert snapshot_hash == fit['snapshot_sha256'] == starts[0]['snapshot_sha256'] == starts[1]['snapshot_sha256']
assert state['noise_seed'] == config['noise_seed'] == 20261229
assert state['seed'] == config['posterior_seed'] == 20261219
assert tuple(state['weighted'].shape) == (8, 4, 4) and tuple(state['noise'].shape) == (8, 128, 4)
np.testing.assert_array_equal(state['noise'].numpy(), (
    state['base_mean'] + state['base_logscale'].exp() * state['standard_noise']).reshape(8, 128, 4).numpy())
before_model = api.model_digest(model)
torch_rng = torch.get_rng_state().clone()
numpy_rng = copy.deepcopy(np.random.get_state())
full = api.rank_candidates(model, state, config['candidates'], 1.)
saved_values = np.array([float(r['project_response_disagreement']) for r in stored])
full_values = full.project_response_disagreement.to_numpy()
diff = np.abs(full_values - saved_values)
strict_pass = bool(np.allclose(full_values, saved_values, atol=STRICT_ATOL, rtol=STRICT_RTOL))
fp32_pass = bool(np.allclose(full_values, saved_values, atol=FP32_ATOL, rtol=FP32_RTOL))
assert fp32_pass, f'Original 100% scores not reproduced: max abs difference={diff.max()}'
saved_table = api.pd.DataFrame([{'target': r['target'], 'project_response_disagreement': float(r['project_response_disagreement'])} for r in stored])
sort_rows = lambda table: sorted(table.to_dict('records'), key=lambda r: (-r['project_response_disagreement'], api.GENES.index(r['target'])))
full_order = [r['target'] for r in sort_rows(full)]
saved_order = [r['target'] for r in sort_rows(saved_table)]
saved_choice = next(h['selected'] for h in history if h['strategy'] == 'project_response_disagreement' and h['round'] == 1)
assert full_order == saved_order and full_order[0] == saved_choice
assert [r['target'] for r in stored if r['selected'] == 'True'] == [saved_choice]
assert original.choose(full, 'project_response_disagreement', np.random.default_rng(config['random_selection_seed'])) == saved_choice

# Only the assumed suppression argument changes; same model and saved noise.
half = api.rank_candidates(model, state, config['candidates'], .5)
half_order = [r['target'] for r in sort_rows(half)]
assert torch.equal(torch_rng, torch.get_rng_state())
now = np.random.get_state()
assert numpy_rng[0] == now[0] and np.array_equal(numpy_rng[1], now[1]) and numpy_rng[2:] == now[2:]
assert before_model == api.model_digest(model) and snapshot_hash == original.snapshot_sha(state)
for alpha, table in ((1., full), (.5, half)):
    repeated = api.rank_candidates(model, state, config['candidates'], alpha)
    np.testing.assert_array_equal(table.project_response_disagreement, repeated.project_response_disagreement)
    # Independently calculate the population variance of non-target response means.
    control = api.predict_samples(model, state).mean(axis=1)
    for row in table.to_dict('records'):
        means = api.predict_samples(model, state, row['target'], alpha).mean(axis=1)
        ix = [j for j in range(4) if api.GENES[j] != row['target']]
        response = (means[:, ix] - control[:, ix]).astype(np.float64)
        centered = response - response.mean(axis=0)
        independently = np.mean(np.sum(centered**2, axis=0) / 8)
        assert np.isclose(independently, row['project_response_disagreement'], atol=FP32_ATOL, rtol=FP32_RTOL)
assert not forbidden_calls
assert input_hashes == {p.relative_to(SOURCE).as_posix(): sha(p) for p in inputs}
assert not git('status', '--porcelain').strip()

rows = [{'candidate': target, 'original_100_score': float(stored[i]['project_response_disagreement']),
         'recomputed_100_score': float(full_values[i]), 'recomputed_50_score': float(half.project_response_disagreement.iloc[i]),
         'rank_100': full_order.index(target)+1, 'rank_50': half_order.index(target)+1,
         'abs_difference_100': float(diff[i])} for i, target in enumerate(config['candidates'])]
with (OUT / 'candidate_comparison.csv').open('x', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
gap = lambda table: float(sort_rows(table)[0]['project_response_disagreement'] - sort_rows(table)[1]['project_response_disagreement'])
result = {'source_commit': PIN, 'source_root': str(SOURCE), 'one_b_code_commit': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
          'source_inputs_sha256': input_hashes, 'source_code_git_blob_sha256': source_hashes,
          'snapshot_tensor_sha256': snapshot_hash, 'seed': config['seed'], 'posterior_seed': config['posterior_seed'],
          'noise_seed': config['noise_seed'], 'chains': 4, 'graphs': 8, 'samples_per_graph': 128,
          'tie_rule': 'descending project_response_disagreement; GENES.index(target) ascending (A/B/C/D)',
          'original_selected': saved_choice, 'order_100': full_order, 'order_50': half_order,
          'top_choice_changed': full_order[0] != half_order[0], 'lower_order_changed': full_order[1:] != half_order[1:],
          'top_two_gap_100': gap(full), 'top_two_gap_50': gap(half),
          'max_abs_difference_100': float(diff.max()), 'strict_tolerance': {'atol':STRICT_ATOL,'rtol':STRICT_RTOL,'passed':strict_pass},
          'float32_diagnostic_tolerance': {'atol':FP32_ATOL,'rtol':FP32_RTOL,'passed':fp32_pass},
          'original_50_scores_available_in_this_run': any(float(r['assumed_alpha']) == .5 for r in all_scores),
          'checks': {'saved_branch_snapshot_identity':True,'original_100_ranking_and_choice_match':True,
                     'independent_non_target_population_variance':True,'repeat_scores_exact':True,
                     'model_and_snapshot_unchanged':True,'torch_and_numpy_rng_unchanged':True,
                     'source_worktree_and_inputs_unchanged':True,'training_or_posterior_calls':0,
                     'evaluation_truth_loaded':False,'prediction_error_computed':False},
          'environment': {'python':platform.python_version(),'platform':platform.platform(),
                          'torch':torch.__version__,'numpy':np.__version__,'pandas':api.pd.__version__,'torch_threads':torch.get_num_threads()},
          'rows': rows}
(OUT / 'verification.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
print(json.dumps({k: v for k, v in result.items() if k not in ('source_inputs_sha256','source_code_git_blob_sha256')}, indent=2, ensure_ascii=False))
```
<!-- PYTHON_END -->

## 후속: 2~4라운드 선택 직전 상태 확인

이 문서의 1라운드 점수는 그대로 재사용했다. 원래 100% 추천 경로의 다음 세 저장 상태까지 검사한 결과와 수치 재현의 제한은 [ONE_B_ROUNDS_F57CF47.md](ONE_B_ROUNDS_F57CF47.md)에 추가했다. 최상위 선택은 네 라운드 모두 A/C/A/C로 같고, 하위 순위는 2·4라운드에서 달랐다.
