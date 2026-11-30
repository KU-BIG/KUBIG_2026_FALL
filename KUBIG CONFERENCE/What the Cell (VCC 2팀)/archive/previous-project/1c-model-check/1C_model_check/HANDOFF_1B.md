# 1B 전달 안내: 1C 모델 점검

이 폴더는 **관측 데이터로만 학습한 반응 모델**의 점검이다. 기존 1A 추천 대 무작위 비교 결과와 섞지 않는다. 평가용 B만 보던 기존 설정과 달리 A/B/C/D 전체의 100% 억제를 채점하며, 50% 결과는 없다.

1. `RESULTS.md`에서 사전 기준에 따른 판정과 조건별 실패를 확인한다.
2. `results/observational_3seeds_v1/config.json`과 `fit_lock.json`으로 평가 전에 고정된 학습 데이터·예측 상태를 식별한다.
3. 시드별 `bayesdag/predictive_snapshot.pt`를 기존 `inspect_initial.restore_predictor`로 복원한다. 예측용 텐서 복원이며 optimizer/MCMC 중간 학습의 재개가 아니다.
4. 비교 회귀는 `scripts/common.py:restore_reg`, 기존 `simulate_candidate`로 복원한다. 관측 검증으로 고른 그래프를 사용하며 정답 그래프가 아니다.
5. `predictions.csv`의 `included=True` 행만 주 지표에 사용한다. 직접 억제 유전자 행을 포함하면 모델의 반응 전달 성능을 잘못 요약한다. `ratio_to_zero` 빈칸은 정답 변화가 0인 경우이며 실패나 누락이 아니다.
6. `verification.json`과 `recomputed_metrics.csv`에서 저장된 예측/정답/지표의 재현을 확인한다. 정확한 재실행 명령은 README에 있다.
7. `support_diagnostics.csv`, `observational_diagnostics.csv`, `epoch_losses.csv`는 원인에 대한 제한적인 증거이다. 학습 부족, 방향 식별, 함수 외삽을 서로 분리한 실험은 아니다.

이 결과만으로 실험 추천 기준을 변경하거나 정답 DAG를 학습에 넣지 않는다. 다음 실험은 별도 사전 설계에서 예산·자료량·구조 식별 가정을 명시하고 새로운 평가 세트를 사용한다. 현재 세 시드와 표적 중 좋은 결과만 골라 인계하지 않는다.
