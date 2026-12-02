# 실제 반응 screening — 조건 선정 참고용 (2026-12-02)

## 결과
9종 중 두 plate 모두에서 대조군 참고선을 넘는 조건은 없었다. 8종은 두 plate 모두 참고선 이내, pentostatin은 BR00117011에서만 약간 넘었다. median absolute z 대신 RMS z를 사용해도 위/아래 구분은 같았다. 이는 9종이 모두 생물학적으로 약하다는 결론이 아니다. 현재 수량 기준 후보로 강한 반응이 포함된다고 보장할 수 없다는 뜻이다.

|약물|BR00117011 비율|BR00117012 비율|
|---|---:|---:|
|4-CMTB|0.967|0.575|
|dalbavancin|0.337|0.196|
|efaproxiral|0.508|0.183|
|nilvadipine|0.665|0.772|
|olopatadine|0.674|0.566|
|orantinib|0.486|0.323|
|pentostatin|1.056|0.418|
|taladegib|0.547|0.186|
|vitamin-E|0.388|0.215|

비율 1은 해당 plate의 음성 대조군 leave-one-out 점수 95백분위다. 확정된 강약 임계값이나 통계적 유의성 기준이 아니다. 점수와 threshold는 실제 profile만으로 계산했고 generated data는 사용하지 않았다.

## 방법
각 plate의 Metadata_control_type=negcon 64well을 사용했다. 공통 morphology feature 5,792개 중, 두 plate의 대상/대조군에서 유한하고 전체 및 모든 leave-one-out 대조군의 MAD가 양수인 5,674개를 유지했다. 결측/비유한/변동 없음 등으로 118개를 제외했으며 대체값을 채우지 않았다.

각 feature를 대조군 중앙값과 1.4826*MAD로 표준화했다. 주 점수는 feature별 |z|의 중앙값, 보조 점수는 RMS(z)다. 각 대조군 well을 평가할 때 그 well을 제외한 63개로 중앙값/MAD를 다시 계산했다. 단, feature 선정과 공개 upstream 정규화까지 완전히 nested 처리한 것은 아니다. 따라서 reference 분포이지 엄격히 보정된 귀무분포나 p-value가 아니다. feature 상관을 제거하지 않았으므로 feature 수를 독립 차원 수로 해석하지 않는다.

대조군 주 점수 95백분위는 BR00117011=1.266, BR00117012=2.635로 두 번째 plate가 더 크다. 보조 RMS 기준도 1.782 대 8.133이다. 대조군 이상 well/위치 효과 및 feature 선택의 영향을 추가 점검해야 하며 결과가 마음에 들지 않는다는 이유로 대조군을 제거하지 않는다.

real_plate_cosine은 두 plate의 실제 표준화 반응 벡터 사이의 기술적 유사도다. generated fidelity가 아니다. 반응 크기가 작을 때 방향 해석을 제한한다. 조건당 처리 well은 plate당 1개뿐이므로 생물학적 반복 분산을 추정했다고 주장하지 않는다.

## 검증 및 재현
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/screen_real_responses.py
source 파일 SHA256 검증, 정확한 약물 ID 매칭, plate당 64control 검증 후 실행했다. plate_scores.csv 18행, control_loo_scores.csv 128행, candidate_screen.csv 9행, features.txt 5,674개를 저장했다. validation.json에 소스/스크립트 해시와 제한사항을 기록했다.

## 다음 단계 권고 (승인 전)
450장 생성은 보류한다. 두 plate의 대조군 이상치/위치별 변동을 점검하고, 현재 metadata에서 이용 가능한 나머지 compound까지 동일한 절차로 탐색할지 팀과 결정한다. 공개 positive control로 기준의 감도를 확인하는 것도 유용하다. 후보 확장 시 약물당 50장이라는 수량 조건을 재검토하고 C와 표본 수를 맞춘다. generated 결과를 보고 임계값을 조정하지 않는다. 최종 강약 정의와 후보 선정은 팀 공동 결정이다.
