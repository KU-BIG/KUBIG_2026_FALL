# KUBIG_conference_26-2

김가현 담당 **1B: 추천 시 억제율 가정이 선택과 한 라운드 후 예측 오차에 미치는 영향**.

팀의 기존 1A 코드는 원격 `1a-author-reproduction`의 `7bd139f` 상태로 보존했다.
1B 코드는 `kahyun/1b`에서 개발하며 main에 직접 반영하지 않는다.

## 구현과 결과의 구분

- [공통 비교](one_b/experiment.py): 동일 초기 상태의 두 복사본에서 추천 가정만 100%/실제 값으로 변경한다.
- [개발용 예제](one_b/synthetic.py): 비선형 모의 DAG와 bootstrap 회귀 앙상블. BayesDAG/GNW/논문 acquisition 구현이 아니다.
- [팀 adapter](one_b/team_one_a.py): 기존 `1A_bayesdag_extension`의 BayesDAG 학습·예측·반응 불일치 점수와 SCM을 직접 호출한다. 프로젝트 확장 진단이며 논문 BALD/ECES/EBALD 재현이나 GNW 본실험이 아니다.
- [실험 규약](docs/PROTOCOL.md), [개발 실행](docs/DEVELOPMENT_RUN.md), [팀 실행](docs/TEAM_RUN.md), [ChatGPT 인계](docs/HANDOFF_CHATGPT.md).

## 개발용 실행 (Python 3.10 이상)

```powershell
python -m pip install -r requirements.txt
python -X utf8 -m unittest discover -s tests -v
python -X utf8 -m one_b --seeds 42 43 44 --strengths 0.2 0.5 0.8 1.0 --out results/development_new
```

## 팀 모델 연결 실행 (현재 Windows 검증 환경)

```powershell
python -m venv .venv-1b
./.venv-1b/Scripts/python.exe -m pip install -r requirements-team.txt
$env:ONE_B_TEST_TEAM='1'
./.venv-1b/Scripts/python.exe -X utf8 -m unittest discover -s tests -v
./.venv-1b/Scripts/python.exe -X utf8 -m one_b --backend one_b.team_one_a:make_backend --seeds 42 43 44 --strengths 0.2 0.5 0.8 1.0 --out results/team_new
```

1A 코드의 기본 텍스트 읽기에 UTF-8 모드를 적용한다. 기존 팀 파일과 전역 Python 패키지는 변경하지 않는다. 팀 adapter 기본값은 4개 유전자, 초기 128개, A/C/D 추천, B 평가, 4 chains, 8 posterior draws, draw당 128개 모의 세포, 16 epochs이다. 이 작은 CPU 실행은 수렴·일반적인 성능 우열을 입증하지 않는다.

기존 초기 snapshot을 사용할 때는 `--backend-config docs/team_saved_initial.json --seeds 20261119`를 추가한다. 초기 모델의 학습 seed와 실행 seed가 다르면 거절한다. snapshot은 예측 상태이고 optimizer/MCMC 재개용 체크포인트가 아니다. 재학습은 초기 자료+추가 자료를 같은 seed로 처음부터 적합한다.

## 출력

새 출력 경로를 지정해야 한다. 기존 파일은 덮어쓰지 않는다.

| 파일 | 내용 |
|---|---|
| `candidate_ranks.csv` | 모든 가정/후보의 점수와 순위 |
| `summary.csv` | 선택, 실제/가정 억제율, 전후 오차와 `E_before-E_after` |
| `responses.csv`, `cases.json` | 예상/관측 반응, 전체 사례·분기 차이·초기 fingerprint |
| `run_config.json`, `metadata.json` | 사전 지정 grid, backend 설정, 환경, seed, git SHA/dirty, 소스 SHA256 |
| `completion.json` | 모든 사례가 완료되었는지 확인 |
| `backend_seed*/` | 팀 초기 상태·각 update 자료/표지/예측 snapshot·개별 평가 |

중단된 실행도 이미 완료된 사례와 사전 지정 설정을 보존한다. 전체 순위는 완료 사례의 `cases.json`에도 들어 있다. 큰 실행 산출물·가상환경·ZIP·bundle은 커밋하지 않으며 작은 전체 비교표와 후보 순위표는 문서와 함께 보존한다.

`error_full_minus_known = E_after(100% 가정)-E_after(실제 값 제공)`으로 양수는 실제 값 제공 분기의 낮은 오차를 뜻한다. 추천 점수와 오차 개선량의 단위가 다르므로 직접 빼지 않는다. 동일 선택과 100% 대조 결과도 보존하며 실제 값 제공의 우월성을 전제하지 않는다.
