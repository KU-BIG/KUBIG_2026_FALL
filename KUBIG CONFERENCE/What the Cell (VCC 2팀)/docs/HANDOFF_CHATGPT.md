# 김가현 1B 작업 인계 — 2026-11-22

> 후속 확인: f57cf47의 추천 2~4라운드 직전 상태까지 복원했다. 1라운드는 재사용; 최상위 선택 A/C/A/C는 두 가정에서 같고 하위 순위만 2·4라운드에서 달랐다. 3·4라운드 100% 점수는 float32 보조 기준 안에서만 근접 재현됐고 원본 엄격 기준은 미통과다. 새 학습·평가는 없었다. 상세 표·복원 범위·재현 명령·재학습 조건은 [ONE_B_ROUNDS_F57CF47.md](ONE_B_ROUNDS_F57CF47.md)에 있다.

> 최신 기준 업데이트: f57cf47의 실제 4라운드 초기 상태에서 첫 선택을 재현했다. 100% 원본 점수 최대 절대차 0, A>C>D 및 A 선택 일치. 50%에서도 A>C>D 유지. 학습·평가·4라운드 재실행 없이 수행했으며, 상세 결과와 재현 명령은 [ONE_B_FIRST_CHOICE_F57CF47.md](ONE_B_FIRST_CHOICE_F57CF47.md)에 있다. 아래 16-epoch seed42/43/44 작업은 이전 기록으로 보존한다.

## 1. 변경한 파일과 이유

| 파일 | 변경과 이유 |
|---|---|
| [experiment.py](../one_b/experiment.py) | ZIP의 모델 독립 두 분기 비교를 도입. 같은 초기 상태의 독립 복사, 추천 확정 후 평가, 동일 표적 자료 재사용. 비정수 예산 거절, 100% 순위 대조와 동일 선택 오차 대조 추가 |
| [synthetic.py](../one_b/synthetic.py), [__init__.py](../one_b/__init__.py) | ZIP의 개발용 비선형 DAG와 bootstrap 회귀 앙상블 도입. BayesDAG/GNW/논문 acquisition과 구분 |
| [team_one_a.py](../one_b/team_one_a.py) | 현재 원격에 실제 1A 코드가 있어 이를 우선 연결. 팀의 학습/예측/점수/SCM 재사용, masked 재학습, 저장 초기 자료 검증·해시, 개별 자료/평가 기록 |
| [__main__.py](../one_b/__main__.py) | CLI와 전체 후보/선택/반응 기록. 설정·환경·소스 SHA256·git 버전·완료 여부 기록, 완료 사례별 checkpoint, 중복 grid/출력 덮어쓰기 거절, 가까운 억제율의 ID 충돌 수정 |
| [test_experiment.py](../tests/test_experiment.py) | ZIP의 기존 8개 테스트를 현재 환경에서 재실행 |
| [test_invariants.py](../tests/test_invariants.py) | 분기/자료 격리, 평가 순서·정답 비유입, 직접 조작 출력 제외, 20% 억제 의미, 동일 선택 난수 대조 검증 |
| [test_cli.py](../tests/test_cli.py) | 출력 보존, 환경/해시 기록, 중복·충돌하는 사례 ID 검증 |
| [test_team_adapter.py](../tests/test_team_adapter.py) | 실제 저장 BayesDAG snapshot, 원본 점수 일치, tensor 복사, 조건부 재학습, B 평가 제외, 초기 B 조작 데이터 거절 검증 |
| [requirements.txt](../requirements.txt), [requirements-team.txt](../requirements-team.txt), [requirements-team-lock.txt](../requirements-team-lock.txt) | 개발 의존성과 실제 Windows 팀 환경 분리. 주요 버전 및 전체 실행 환경 고정 |
| [.gitignore](../.gitignore) | 실행 결과/가상환경/ZIP/bundle/캐시 제외. 팀의 기존 tracked 결과는 보존 |
| [README](../README.md), [PROTOCOL](PROTOCOL.md), [HANDOFF_1A](HANDOFF_1A.md), [team_saved_initial.json](team_saved_initial.json) | 실행 명령, 정확한 모델·점수·평가·학습 정의, 1A 연결 조건과 개발 기준의 차이 |
| [DEVELOPMENT_RUN](DEVELOPMENT_RUN.md), [TEAM_RUN](TEAM_RUN.md), [one_b_results/](one_b_results/) | 새로 실행한 모든 24개 비교 요약, 전체 후보 264행, 선택/예측/관측 반응, 환경/해시/감사 결과 보존 |
| [one_b_audit.py](one_b_audit.py) | 이번 고정 실행의 파일 감사와 문서 생성 스크립트. 저장 자료를 SCM으로 재생성하고 36개 평가 RMSE를 CSV에서 독립 재계산 |
| [실행 계획과 검증 기록](superpowers/plans/2026-11-22-one-b.md) | 요구사항·판단·실행 진행과 독립 리뷰 기록 |

기존 팀의 `1A_round1/`, `1A_author_reproduction/`, `1A_bayesdag_extension/` tracked 파일은 **수정하지 않았다**. main과 다른 팀 브랜치도 변경하지 않았다.

## 2. 실제 실행한 명령과 결과

작업 위치는 `C:/Users/kahyu/Desktop/KUBIG/KUBIG_conference_26-2`이다.
프로젝트 및 부모 경로에서 적용되는 AGENTS.md는 없었다. 시작 시 main=`cd912ab`, 사용자 미커밋 변경 없음. origin은 요청한 저장소의 HTTPS 주소였으며 프로토콜을 임의 변경하지 않았다.

| 명령/절차 | 실제 결과 |
|---|---|
| `Get-Location`, `git status --short`, `git remote -v`, `git branch -a -vv`, `git log --all`, `rg --files`, 부모 AGENTS.md 검사 | 로컬은 초기 README만 있었으나 원격 추적 브랜치에 1A 코드가 존재 |
| `git fetch origin --prune` | 처음 sandbox의 FETCH_HEAD 쓰기/네트워크 거절. 권한 확장 후 성공. 최신 1A=`7bd139f` 확인 |
| `git switch -c kahyun/1b origin/1a-author-reproduction` | 같은 이름의 기존 브랜치가 없음을 확인하고 생성. 사용자 추가 요청 전에도 이 브랜치로 진행 |
| ZIP 목록/소스/문서/테스트 검사 및 선택 추출 | 루트에 소스·테스트·문서 10개만 가져옴. 기존 README는 내용을 비교해 통합. .git 덮어쓰기·프로젝트 폴더 중첩·과거 실행 결과 복사 없음 |
| `git bundle list-heads results/KUBIG_1B_commits.bundle`, `git bundle verify results/KUBIG_1B_commits.bundle` | 완전한 bundle 구조와 tip `137d94f9ad646a0182b2ed3e4301c6659d2c4210` 확인. 별도 과거 이력으로 유지하고 최신 팀 이력을 대체하지 않음 |
| `python -m unittest discover -s tests -v` | 최초 ZIP 테스트 8개 PASS. 이를 현재 환경에서 재검증 |
| 회귀 테스트 RED → 수정 → GREEN | 비정수 예산 3개 입력/동일 표적 비결정 오차 거절, 가까운 alpha의 ID 충돌, 저장 초기 자료에 B 조작 행 유입을 각각 실패로 확인하고 수정 |
| `python -m venv .venv-1b --system-site-packages` | 초기 의존성 점검용 생성. 이후 pyvenv.cfg의 include-system-site-packages를 false로 바꾸어 독립 환경으로 전환 |
| `./.venv-1b/Scripts/python.exe -m pip install -r requirements-team.txt` | 네트워크 권한 확장 후 완료. PyTorch 2.2.2로 고정. 전역 Python 패키지는 변경하지 않음 |
| `./.venv-1b/Scripts/python.exe -m pip check` | `No broken requirements found.` |
| `./.venv-1b/Scripts/python.exe -m pip freeze` | [전체 버전 기록](../requirements-team-lock.txt)에 저장 |
| `python -m py_compile one_b/experiment.py one_b/team_one_a.py one_b/__main__.py` | 통과 |
| 아래 전체 테스트 명령 | **23 tests PASS, skip 없음**, 68.351초. 실제 팀 재학습은 통합 테스트에서 1 epoch로 기능 검증; 정식 grid에서는 16 epochs |
| 아래 개발/팀 grid 명령 | **각각 12개 비교 완료, exit 0**, 코드 SHA `11291c4`, 실행 당시 dirty=False |
| `./.venv-1b/Scripts/python.exe -X utf8 results/audit_and_document.py` | 두 grid 감사 통과 후 문서 생성. 동일 스크립트를 [one_b_audit.py](one_b_audit.py)로 보존 |
| `git diff --name-only 7bd139f -- 1A_round1 1A_author_reproduction 1A_bayesdag_extension` | 출력 없음. 기존 팀 tracked 파일 변경 없음 |

```powershell
$env:ONE_B_TEST_TEAM='1'
./.venv-1b/Scripts/python.exe -X utf8 -m unittest discover -s tests -v

$env:OPENBLAS_NUM_THREADS='1'
./.venv-1b/Scripts/python.exe -X utf8 -m one_b --seeds 42 43 44 --strengths 0.2 0.5 0.8 1.0 --out results/development_verified_11291c4
./.venv-1b/Scripts/python.exe -X utf8 -m one_b --backend one_b.team_one_a:make_backend --seeds 42 43 44 --strengths 0.2 0.5 0.8 1.0 --out results/team_verified_11291c4
```

실제 로그는 각각 `results/tests_green.log`, `results/development_verified.log`, `results/team_verified.log`에 남겼다. PowerShell에서 `*>`로 저장하고 최종 테스트/실험 exit code를 명시적으로 확인했다. 감사 스크립트는 이번 경로와 코드 SHA에 고정되어 있으며 다른 실행을 감사할 때는 상단 상수를 맞춘다. 새 실험은 기존 폴더를 덮어쓰지 않고 새 `--out`으로 실행한다.

환경 점검 중에는 torch보다 setuptools를 먼저 불러올 때 Windows DLL 초기화 오류(WinError 1114), tensorboard 미설치, 설치 중 sklearn 모듈 미완성 오류가 관찰됐다. adapter에서 torch를 먼저 초기화하고 의존성 설치가 끝난 독립 환경에서 재검증했다. 초기 system-site 환경의 d2l/torchvision 충돌은 독립 환경 전환으로 제거했다. 팀 원본에는 손대지 않았다.

현재 환경은 Windows / Python 3.11.9 / NumPy 1.26.4 / pandas 2.2.3 / PyTorch 2.2.2 CPU이다. 팀의 기존 Linux Python 3.12 실행과 OS/Python이 다르다. `functorch.vmap` deprecation 경고는 팀 원본에서 발생하며 2.2.2에 고정해 실행했다. sandbox의 사용자 Git ignore 읽기 경고는 있었지만 status·commit·실행 버전 조회는 완료했다.

ZIP SHA256: `400ca8e830b2279b7229f5a6ff3ce02d643d9086f7f08792d2f314185632b6b7`.

## 3. 실험 결과와 해석 범위

| 실행 | 비교 수 | 전체 순위 변화 | 선택 변화 | known 오차 낮음/높음/같음 |
|---|---:|---:|---:|---|
| 개발용 synthetic | 12 | 6 | 3 | 1 / 2 / 9 |
| 실제 팀 BayesDAG 코드 연결 진단 | 12 | 6 | 0 | 0 / 0 / 12 |

개발용 20% 사례 3개: seed42는 G11/G11로 선택 유지; seed43은 G01/G06으로 바뀌지만 full 쪽 오차가 낮음(2.610905 vs 2.638571); seed44는 G08/G01로 바뀌며 known 쪽 오차가 낮음(0.787196 vs 0.766412). seed44에서는 두 분기 모두 초기 0.736779보다 악화했다. 따라서 “known이 더 낮은 오차”와 “초기보다 개선”을 구분해야 한다.

팀의 20% 사례는 seed42 D/D, seed43 C/C, seed44 C/C였다. seed43의 순서는 full C/A/D → known C/D/A, seed44는 full C/D/A → known C/A/D로 바뀌었으나 첫 선택은 유지됐다. seed42는 D/A/C로 순서도 같았다. 같은 자료·seed를 사용하므로 각 경우 두 분기의 오차와 개선량이 같았다. 재학습 후 RMSE는 0.396242 / 0.399150 / 0.395886이고 각각 초기보다 약 0.004794 / 0.002223 / 0.002892 감소했다.

팀 초기 RMSE는 무반응(변화량 0) 기준과 근접했다: seed42 0.401036 vs 0.401034, seed43 0.401373 vs 0.401373, seed44 0.398778 vs 0.398401. 작은 CPU 적합에서 반응 모델의 학습 품질/수렴을 주장할 수 없다. 팀 학습 로그의 SHD/NLL 등 nan은 정답 그래프/validation 분할이 없는 미산출 진단이다. 실제 선택 점수·반응 예측·비교 RMSE는 유한함을 검사했다.

모든 사전 지정 결과를 보존했고 후보/표적을 결과에 따라 교체하지 않았다. 100% 실제 억제 3개/실행에서 순위·선택·오차 일치. 같은 선택 조건에서 단순히 오차만 맞춘 것이 아니라 팀 추가 자료를 실제 SCM으로 재생성해 일치, 학습 초기 128행과 32행 추가 예산/마스크, 동일 상태 fingerprint, 36개 저장 평가표의 RMSE를 독립 확인했다.

개선량은 `E_before-E_after`, 분기 차이는 `E_after(full)-E_after(known)`이다. 추천 점수와 오차 개선량은 단위가 달라 직접 빼지 않았다. 3개 seed의 조작 강도 반복을 독립 망 반복으로 세거나 일반적인 우월성·유의성을 주장하지 않는다. 무작위 선택 비교는 이 두 분기 1B 실행에 없으므로 전체 연구 질문의 무작위 대비 유용성은 아직 답하지 않았다.

## 4. 개발용인가, 실제 1A 연결인가

- 개발 결과: 12 genes, 초기 256개, 후보 8/평가 4, 임의 DAG 순서의 bootstrap 회귀 앙상블, 표준화 비표적 반응 MSE, 평가 alpha=1. BayesDAG/GNW가 아니다.
- 팀 연결 결과: 4 genes(A/B/C/D), 초기 128개, 후보 A/C/D, 평가 B(.5/1), BayesDAGNonLinear를 상속한 기존 팀 확장, 비표적 반응 RMSE, 16 epochs/4 chains/8 graphs/128 MC. 실제 팀 함수를 사용했으며 새 seed42/43/44에서 초기 적합 후 한 라운드 비교했다. 기존 공식 실행 20261119/20261120 snapshot은 통합 테스트에서 별도로 재로딩 검증했다.
- 선택은 팀의 `project_response_disagreement`이며 **논문의 BALD/ECES/EBALD 구현이 아니다**. 원 edge-entropy에는 alpha 입력이 없다. 부분 억제/조건부 학습도 프로젝트 확장이다.
- 새 조절망이나 실제 유전자 데이터의 본실험 완료가 아니다. 두 실행은 평가 단위도 달라 오차의 절대값을 직접 비교하지 않는다.

## 5. 남은 문제와 팀에 받아야 할 자료

1. 은하와 최종 acquisition을 확정: 기존 edge-entropy는 alpha를 쓰지 않으므로 추천 가정 1B에는 프로젝트 반응 불일치 기준 또는 다른 alpha 인식 기준이 필요하다.
2. 충분한 posterior 학습 예산·수렴 진단과 독립 반복 수를 정한다. 현재 16 epochs 작은 실행은 기능/비교 절차 검증이다.
3. 송종은의 새 조절망/GNW 자료와 실제 조작 정의를 받는다. 유전자 순서, 후보/평가 분할, 초기/추가 예산, seed, 관측 잡음과 평가 억제율·단위를 함께 고정한다.
4. 오은하의 같은 예산 random 비교와 1B를 합쳐 전체 연구 질문을 평가한다. 현재의 A/B 비교를 random 대조라고 해석하지 않는다.
5. 추천 가정 오류와 학습 라벨 오류는 별도 질문으로 유지한다. 현재 masked 재학습은 실제 관측값을 유지하고 assumed alpha를 학습 label로 전달하지 않는다.

현재 필수 팀 초기 모델·자료·코드는 원격에서 찾아 연결했으므로 “1A 모델이 없어 연결하지 못했다”는 상태는 해소됐다. 남은 것은 본실험 조건 확정과 독립 검증이다.

독립 코드 리뷰: Critical 없음. Important인 저장 초기 자료 오염 검증은 실패 테스트 후 수정해 전체 23개 테스트를 통과했다. 가까운 alpha의 사례 ID 충돌도 회귀 테스트 후 수정했다. Minor로 남긴 범위: 임의의 새 외부 factory 소스는 자동 해시 수집 대상이 아니다. 현재 built-in과 알려진 팀 소스는 모두 SHA256을 기록했다. 새로운 adapter에서는 출처 기록을 확장하고 공유 캐시/전역 RNG 및 평가 정답 접근을 통합 검증해야 한다.

새 망에서 검증할 가설: **실제 억제율이 낮을수록 100% 가정과 실제 값 제공 사이의 추천 순위 및 재학습 후 예측 오차 차이가 커질 수 있다.** 이번 결과는 이를 확증하지 않는다.

## 6. branch, commit, push 상태

- 작업 branch: `kahyun/1b`.
- 팀 기반 commit: `7bd139f` (`origin/1a-author-reproduction`).
- 실제 실행 코드 commit: `11291c484fe9137de76179f10101f51b096fa841` — `Add paired 1B comparison and team BayesDAG adapter`.
- 결과/인계 commit: `bd5f194e19423dc13b34dd4a3b505e24cb042502` — `Record verified 1B development and team-model comparisons`.
- **push 성공**: `git push -u origin kahyun/1b`가 exit 0으로 원격 브랜치를 생성했다. 기존 환경의 인증 실패는 이번 환경에서 재현되지 않았다.
- `git ls-remote --heads origin refs/heads/kahyun/1b refs/heads/main`으로 1B 원격 SHA가 위 결과 commit과 일치하고 main은 `cd912abb75bcb95a9ebad34a7d4b2e34626d9dc9` 그대로임을 확인했다.
- `git rev-list --left-right --count HEAD...origin/kahyun/1b`는 `0 0`, upstream은 `origin/kahyun/1b`, 작업 트리는 clean이었다.
- 이 push 확인 기록은 결과 commit 뒤에 별도 문서 commit으로 추가하고 같은 브랜치에 푸시한다. 구현/실험 코드는 바뀌지 않는다.
- 원격 브랜치: [GitHub kahyun/1b](https://github.com/eunha-oh/KUBIG_conference_26-2/tree/kahyun/1b). PR 생성이나 main 병합은 수행하지 않았다.
- 최종 문서 자체의 SHA를 같은 문서 안에 넣으면 순환하므로 최종 checkout SHA는 `git rev-parse HEAD`, 동기화는 `git rev-list --left-right --count HEAD...origin/kahyun/1b`로 확인한다.

## 7. 다음 ChatGPT와 논의할 질문

1. 팀의 논문 기준과 프로젝트 반응 불일치 점수를 어떤 역할로 구분해 본실험에 쓸 것인가?
2. “하위 순위는 달라졌지만 top-1은 동일”이라는 팀 결과를 새 망에서 어떻게 검증하고, 단일 표적 선택과 여러 표적 묶음 중 무엇을 연구할 것인가?
3. 학습 예산·평가 지표·random 대조·독립 망 반복을 어떻게 고정해야 전체 연구 질문에 답할 수 있는가?
