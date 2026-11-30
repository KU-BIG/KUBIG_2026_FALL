# 1A 4라운드 실제 실행 결과

2026-11-22 KST, 시작 커밋 `7bd139f3f758099b63d45d15803ba60b78c13be3`, 브랜치 `1a-author-reproduction`. 기존 코드·환경·예비 결과를 보존하고 새 실행 경로로 수행했다. 커밋과 푸시는 하지 않았다.

## 결과

기존 BayesDAG 신경망과 masked 학습을 사용해 추천·무작위를 각각 4라운드 실행했다. **추천은 프로젝트 추가 기준 `project_response_disagreement`이며 논문의 edge-entropy 또는 EIG가 아니다.** 가정 억제율 100%, 실제 실험 억제율 50%이다.

평가 대상은 매번 **B의 100% 억제**이며, B를 제외한 A/C/D의 대조군 대비 평균 발현 변화 RMSE이다. 50% 평가와 합치지 않았다. 결과 폴더: `main_four_round_20261122/`.

| 라운드 | 추천 선택(반복 번호) | 무작위 선택(반복 번호) | 추천 RMSE | 무작위 RMSE | 누적 행 |
|---:|---|---|---:|---:|---:|
| 0 | 초기 | 초기 | 0.513679 | 0.513679 | 128 |
| 1 | A (1) | D (1) | 0.261285 | 0.405565 | 160 |
| 2 | C (1) | D (2) | 0.461427 | 0.397285 | 192 |
| 3 | A (2) | D (3) | 0.315933 | 0.229314 | 224 |
| 4 | C (2) | D (4) | 0.109621 | 0.355181 | 256 |

변화량을 모두 0으로 예측하는 기준의 RMSE는 **0.511683**이다. 초기 모델은 이 기준보다 약간 나빴다. 최종값은 추천이 더 낮지만, **2·3라운드는 무작위가 더 좋았고 추천 2라운드와 무작위 4라운드에서 오차가 악화**됐다. 단일 seed의 결과로 일반적인 추천 우월성을 주장하지 않는다.

![B 100% 억제의 비표적 평균 반응 RMSE](main_four_round_20261122/comparison.png)

무작위가 네 번 모두 D를 선택한 것은 후보를 제거하지 않는 균등 복원 추출의 실제 결과이다. 후보를 강제로 순회하게 하거나 원하는 차이가 나타나도록 바꾸지 않았다. 매번 A/C/D의 확률은 각각 1/3이었다. 이번 두 방법이 실제 선택한 표적 집합은 겹치지 않는다. 같은 표적·반복 번호의 표본 일치는 난수 규칙 및 A/C/D × 반복 1~4의 독립 재생성 검사로 확인한다.

## 요구사항별 충족 여부

| 요구사항 | 결과·증거 |
|---|---|
| 기존 네 유전자 SCM과 BayesDAG 신경망 재사용 | 충족. 원 노트북 생성 함수와 기존 `bayesdag_extension.py` 사용, 회귀 모델 대체 없음. 실행 소스 해시 보존 |
| A/C/D 후보, B 평가용 분리 | 충족. 모든 후보 표는 A/C/D, 모든 학습 표지의 B 열은 0. 원 SCM으로 각 학습 행을 재생성해 확인 |
| 두 방법 4라운드, 재선택·새 32행 | 충족. 추천 A/C가 각 2회, 무작위 D가 4회. 표적별 반복 seed로 새 자료 생성 |
| 같은 표적·같은 반복 번호에 같은 표본 | 충족. 방법명과 전체 라운드를 seed에서 제외. 12개 표적/반복 조합으로 동일성·새로움 검사 |
| 가정 100%·실제 50%, masked 학습 | 충족. 학습 likelihood에 alpha를 넣지 않고 실제 표적값 유지. `config.json`, 각 `fit.json` |
| 동일 초기 자료·예측 상태·예산 | 충족. 초기 128행, 실제 초기 재학습의 모델·snapshot 해시 일치, 두 방법 시작 해시 일치. 라운드별 epoch·행 수·optimizer 및 posterior 추출 갱신 수 일치 |
| 기존 128 epoch 검토 후 고정 | 충족. `DESIGN_LOCK.json`에 본 실행 전 기록. 128 epoch·4체인·8표본·128세포 유지, 결과 기반 조정 없음 |
| B 100%만, A/C/D 평균 변화 RMSE 0~4 | 충족. 10개 metric 행, 각 단계 평가 CSV의 효율은 1.0, B는 점수에서 제외 |
| 고정 평가 조건·난수 | 충족. SCM 평가 4096세포와 seed 고정, control/조작 paired noise, 모든 snapshot의 표준 예측 잡음 정확 일치 |
| 저장 결과로 선택·RMSE 재계산 | `artifact_verification.json` 및 `recomputed_metrics.csv`. 예측 상태를 복원해 점수·선택·반응·RMSE를 다시 계산 |
| 데이터·표지·예측 상태·로그·그림 보존 | 각 라운드 자료 및 snapshot, `run/verify_execution.json`, 로그, `comparison.png`, 코드 사본 |
| 기존 결과 보존·커밋/푸시 보류 | 기존 결과·vendor·기존 실행 코드 변경 없음. 기존 이름의 실행을 거부하는 검사도 통과 |

최종 검증의 기계 판독 기록은 `main_four_round_20261122/delivery_audit.json`이다. 본 요청의 소규모 실행 조건 충족과 원래 연구 계획 전체의 완성을 구분한다.

## 실행·검증 근거

- 2 epoch·1라운드 smoke에서 native 생성기와 control/B 완전 억제 예측 일치, 초기 상태 재생성, 반복 표본 및 masked 입력 정렬을 확인했다.
- 첫 smoke의 CSV 재검증에서 float32 출력 자릿수 때문에 불일치가 발생했다. **계산과 학습 설정은 변경하지 않고** 저장 직전에 float64 형식으로 변환했다. 실패 로그를 보존하고 `smoke_four_round_v2_20261122`를 새로 실행해 재검증했다.
- 본 실행 종료 코드 0, 전체 프로세스 **506.64초**, 실험 내부 **496.84초**. 초기 재생성 포함 총 10회 fit이다. 모델별 시간은 `fit.json`에 있다.
- 본 프로세스 상한 1200초, fit/posterior 상한 180초, 저장 결과 검증 상한 120초를 적용했다. 매 라운드 중간 저장을 수행했다.
- 각 단계의 실제 학습 입력 값과 표지가 누적 CSV에 일치하는지 실행 중 확인했다. 이후 저장 자료를 다시 조립하고 SCM으로 추가 표본을 재생성해 검사했다.
- 학습 seed를 같게 하여 초기화와 optimizer 예산을 맞췄다. 누적 행 수가 늘므로 epoch당 minibatch 수도 증가하지만, 같은 라운드의 두 방법은 동일하다. native posterior 추출의 추가 갱신도 기록했다.
- 기본 로그의 구조/NLL 진단 `nan`은 검증 세트나 정답 그래프를 학습기에 주지 않아 표시되는 값이다. 이번 RMSE가 아니다. 실제 epoch loss들은 별도로 확인하고 `epoch_losses.csv`로 보존한다.

## 재실행

저장소 루트에서 새 이름으로 실행한다. 기존 이름의 결과·로그는 덮어쓰지 않는다.

```bash
PY=1A_bayesdag_extension/.venv/bin/python
"$PY" -B 1A_bayesdag_extension/scripts/execute_four_round.py --name rerun_four_round --seconds 1200 --seed 20261119 --epochs 128 --rounds 4
"$PY" -B 1A_bayesdag_extension/scripts/execute_four_round.py --verify --name rerun_four_round --seconds 120
"$PY" -B 1A_bayesdag_extension/scripts/audit_four_round_delivery.py --name rerun_four_round
```

기존 확장 환경을 재사용했으며 패키지를 변경하지 않았다. 일부 패키지를 `1A_author_reproduction/.venv`에서 읽는 기존 구성이므로 두 환경을 유지한다. 독립 기기로 옮기는 경우 기존 `requirements-runtime.txt`와 환경 설명을 참고한다. 독립 설치·다른 하드웨어의 비트 단위 일치는 이번에 검증하지 않았다.

## 1B 전달과 남은 한계

`four_round/README.md` 및 상위 `HANDOFF_1B.md`에 파일별 용도와 예측 상태 복원 방법을 정리했다. 핵심 인계는 새 실행 코드 4개와 본 결과 폴더의 설정·명령·로그, 초기 상태, 후보 점수/선택 이력, 각 라운드의 추가·누적 자료와 조작 표지, 예측 snapshot, 평가 CSV/그림 및 재검증 기록이다. `DELIVERY_MANIFEST.csv`는 전달 파일과 해시를 나열한다.

남은 한계는 단일 SCM·단일 seed, 작은 CPU 학습과 유한 posterior/모의 세포 표본이다. 수렴이나 혼합을 입증하지 않았다. SCM의 곱셈 잡음과 모델의 Gaussian additive noise가 다르며, masked 학습은 부분 억제 전체 joint likelihood나 학습 가정 오류를 다루는 실험이 아니다. 여기서는 추천 가정의 효과를 분리했다. 여러 seed/SCM의 안정성 및 학습량 적정성 검토는 후속 연구이며 이번 평가값을 보고 설정을 다시 고르지 않았다.

예측 snapshot은 학습된 기전·그래프·잡음의 복원용이며 optimizer/MCMC 중간 재개 상태가 아니다. 재학습은 저장 데이터와 seed로 처음부터 수행한다. 기존 2라운드의 혼합 효율 RMSE와 이번 B 100% 전용 RMSE는 직접 비교하지 않는다.
