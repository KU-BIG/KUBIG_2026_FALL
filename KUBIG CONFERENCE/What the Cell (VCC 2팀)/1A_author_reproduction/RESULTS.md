# 실제 실행 결과와 1B 인계

2026-11-22 KST, `1a-author-reproduction` 브랜치. 커밋·푸시 없음. 기존 main/1a-round1 파일 변경 없음.

## 실행과 검증

DAG-GFlowNet + 저자 edge-entropy로 초기 학습 → 후보 점수 → 선택 → 가상 KO 관측 → 32행 추가 → 누적 자료 재학습 → 구조 평가를 두 방법 각각 4라운드 완료했다. 단일 seed 20261119, 4변수, 초기 128행, 최종 256행, 각 fit 128 optimizer update, 64 DAG 표본. 별도 `.venv`에서 CPU로 실행했다.

- 작은 1라운드: 전체 프로세스 124.42초, 의존성 로딩 81.13초, 실험 부분 41.58초, 종료 코드 0.
- 본 4라운드 비교: 전체 프로세스 209.87초, 실험 부분 199.64초, 종료 코드 0. 초기 재생성 포함 총 10회 fit 및 별도 버그 회귀 검사 1 update. 개별 fit 시간은 metrics.csv/fit.json에 있다.
- 초기 학습을 다시 수행해 가중치 해시·posterior 정확 일치 확인. 저장한 초기 checkpoint를 새 모델에 복원한 posterior도 정확 일치.
- 모든 라운드에서 scorer의 실제 입력값·행 수, 기존 행 보존, 추가 32행, 유한 loss, DAG 표본, 동일 초기 가중치와 변화한 학습 가중치/BGe 통계를 검사했다.
- 원본 repeated fit에 160행을 주어도 scorer가 128행으로 남는 문제를 실제 재현했다. 비교 실험은 매 단계 새 scorer/replay/optimizer를 만들어 우회했다.
- 저장 posterior에서 10개 평가 행의 구조 지표를 다시 계산했고, 8개 선택 및 추가 데이터의 일치도 재검증했다. 무작위 RNG도 다시 재생했다.

## 실제 수치

SHD는 낮을수록, F1은 높을수록 좋다. 각 값은 64개 구조 표본의 평균이다.

| 라운드 | 저자 선택 | 무작위 선택 | 저자 D-SHD | 무작위 D-SHD | 저자 F1 | 무작위 F1 | 누적 행 |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | 초기 | 초기 | 4.500000 | 4.500000 | 0.333333 | 0.333333 | 128 |
| 1 | C | D | 4.125000 | 3.890625 | 0.416667 | 0.468750 | 160 |
| 2 | D | C | 3.968750 | 3.968750 | 0.451389 | 0.451389 | 192 |
| 3 | B | B | 4.156250 | 4.156250 | 0.144221 | 0.144221 | 224 |
| 4 | A | A | 3.796875 | 3.796875 | 0.358991 | 0.358991 | 256 |

1라운드에서는 무작위 선택이 더 좋았다. 2라운드부터 두 방법의 관측 후보 집합이 같아져 보고 지표도 같아졌다. 3라운드에서는 두 방법 모두 SHD가 악화되고 F1이 크게 낮아졌다. 최종 SHD는 초기보다 낮지만, 축소 학습·단일 seed이므로 선택 방식의 우열이나 수렴을 입증하지 않는다.

정답은 3개 edge인 반면 초기부터 2라운드까지 posterior의 평균 edge 수는 6개(4변수 DAG의 최대치)였다. loss에도 큰 변동이 남아 있다. 충분히 학습된 구조 posterior라고 해석하지 않는다.

![구조 비교](results/main/comparison.png)

## 해결한 문제와 남은 한계

기존 환경의 패키지 파일 읽기가 매우 느려 첫 실행은 600초 timeout, 재시도는 872.57초에 로딩 단계에서 중단했다. 캐시 경로 우회 검사도 180초 timeout이었다. 환경 복사도 같은 병목으로 중단했다. 실패 기록은 성공 실행과 별도로 보존했다. 저장소 내부 새 가상환경 설치 후 실행에 성공했다. 핵심 학습 패키지는 기존 버전을 유지했고 torch 2.15.0→2.2.2, tqdm 4.67.1→4.70.1만 달라졌다. 기존·전역 환경은 변경하지 않았다. 이 차이가 모든 환경에서 무관함을 입증한 것은 아니며, 정확한 재실행에는 실행용 lock 파일을 사용한다.

가장 중요한 미해결 사항은 **연속 BGe가 KO 표지를 likelihood에 반영하지 않는다는 점**이다. 추가 데이터는 실제 학습에 들어가지만 일반 관측 자료로 취급한다. 재학습은 warm-start가 아닌 동일 초기화에서의 restart이다. GNW/실제 유전자 대신 저자 선형 Gaussian 생성기의 작은 합성 DAG를 사용했고 논문 학습량·데이터·전체 구조 평가를 재현하지 않았다.

부분 억제, 억제율 alpha를 반영한 학습, 연속 조작 반응 예측은 이 경로에서 지원되지 않는다. `predict`는 pass이며 `score`는 -1이다. RMSE는 계산하지 않았고 대체 회귀 모델을 사용하지 않았다. 별도 평가 KO 데이터는 추후 사용을 위한 자료이며 예측 성공 결과가 아니다. PDAG 지표도 이번에는 검증하지 않았다. 상세 코드 위치와 차이는 README 및 logs/source_locations.json 참고.

1B는 다음 연구 단계 전에 (1) 조작 표지·부분 억제율의 의미와 likelihood, (2) 구조 posterior를 연속 반응 예측에 연결할 기전, 또는 검증할 다른 저자 모델 경로를 결정해야 한다. 현재 결과만으로 억제 효율 오차 연구의 반응 예측 성능을 논할 수 없다.

## 재실행과 전달 자료

저장소 루트에서 실행한다. 출력 이름은 기존 폴더와 다르게 지정한다.

```bash
1A_author_reproduction/.venv/bin/python -B 1A_author_reproduction/scripts/execute.py --name rerun_main --seconds 1800 --rounds 4 --variables 4 --updates 128
1A_author_reproduction/.venv/bin/python -B 1A_author_reproduction/scripts/summarize.py 1A_author_reproduction/results/rerun_main
```

- 실행 코드·설정: `scripts/`, `simulation_spec.json`, `results/main/config.json`.
- 소스·환경: `vendor/`, `source_manifest.json`, `requirements-executed-lock.txt`, `logs/environment_executed.json`, `logs/environment_diff.json`.
- 초기 데이터·상태: `results/main/initial_observations.csv`, `initial/`, `initial_recreated/`.
- 후보·선택: `results/main/candidate_scores.csv`, `selection_history.json`.
- 각 방법/라운드 폴더: `added_data.csv`, `training.csv`, `loss.csv`, `fit.json`, `scorer_R.npy`, `checkpoint.pkl`, `posterior.npy`.
- 평가: `metrics.csv`, `comparison.png`, `losses.png`, 평가 전용 truth/CPD/KO CSV.
- 검증: `verification.json`, `stale_fit_regression.json`, `artifact_verification.json`, `selection_data_verification.json`.
- 실패·성공 실행 기록: `logs/*execution.json`, `logs/*.log`.

초기 checkpoint는 가중치/optimizer/RNG 복원과 posterior 재추출용이다. replay와 env 진행 상태를 포함하지 않으므로 임의 중간 step부터 동일한 이어학습은 지원하지 않는다. 초기부터 seed로 재생성하거나, 본 실험처럼 누적 자료를 restart 학습한다.

체크포인트는 파일당 약 77 MiB이며, smoke와 본 실험 14회 fit 결과를 포함해 산출물은 약 1.1 GiB다. 커밋/푸시는 하지 않았으므로 향후 Git 반영 시 체크포인트 보관 범위를 별도로 결정할 수 있다.
