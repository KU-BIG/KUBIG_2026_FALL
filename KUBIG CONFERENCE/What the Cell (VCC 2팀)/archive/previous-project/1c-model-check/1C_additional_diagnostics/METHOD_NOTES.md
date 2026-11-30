# 구현과 비교상의 제한

- 기존 `1A_bayesdag_extension/scripts/bayesdag_extension.py`의 fit_model/ConditionalInterventionBayesDAG 경로를 그대로 사용한다. 새 common.CountedModel은 호출 계측만 덧붙이며 likelihood나 optimizer를 바꾸지 않는다. 기존 파일 수정은 없다.
- 네 조건이 모두 표준화하지 않는 같은 float32 원자료 경로를 사용한다. 무처리 행 mask는 0이며, D에서만 새 96행에 표적 mask가 있다. D의 관측된 표적값은 0이 아닌 실제 50% 억제 발현이다.
- native run_train의 마지막 weights 단계 이후 digest를 기록하여 A/B의 첫 512 minibatch 상태를 비교한다. 초기 before_sha256도 모든 조건에서 비교한다. digest는 기존 model_digest 범위(p, 신경망 파라미터, helper 파라미터, noise logscale)이며 전체 optimizer 상태를 직렬화해 비교한 것은 아니다.
- 실제 minibatch 호출, p_steps, weights_steps, helper 호출 수를 따로 기록한다. posterior는 deepcopy에서 native get_weighted_adj_matrix를 호출하고 전후 카운터 차이를 측정한다. 원 학습 모델 digest가 posterior 추출로 바뀌지 않았음을 assert한다.
- posterior의 native 최대 500행 batch는 여기서 전체 자료를 포함한다. 따라서 A/B와 C/D의 추출 호출 수는 같아도 행 수는 다르다. B와 C는 dataset_size에 따른 optimizer/likelihood scaling도 다르므로 순수한 표본 수 효과만 완전히 분리한 비교가 아니다.
- native GaussianBase.sample의 sample-major/chain-major 순서에 맞춰 공통 표준정규 epsilon에 조건별 Gaussian mean/scale을 적용한다. 이는 조건 간 난수 통제용 구현이며 신경망/잡음 분포의 변경이 아니다. standard_noise, base_mean, base_scale, 실제 noise를 함께 저장해 다시 계산한다.
- 검증 관측 RMSE는 주어진 관측 부모 값에서 조건부 평균을 예측한 진단으로, 조작 자유 생성 RMSE와 직접 같은 척도나 문제는 아니다. 검증 결과로 설정을 바꾸지 않는다.
- 원 native epoch 로그의 loss는 마지막 minibatch의 p/helper/weights 손실 평균이다. p_loss/weights_loss/W_loss도 마지막 batch 값이다. 전체 epoch 평균이나 서로 다른 자료 구성에서 같은 목적함수 크기라고 해석하지 않는다. 구조 평가 nan은 정답 그래프를 제공하지 않아 기록되지 않은 필드이다.
- 이번 평가는 평균 반응만 평가한다. 분포/분산 보정, 충분한 posterior 혼합, 완전 수렴, 실제 생물 데이터 적합성은 검증하지 않는다. 모델의 common random numbers도 조건별 posterior 구조의 대응을 보장하지 않는다.
