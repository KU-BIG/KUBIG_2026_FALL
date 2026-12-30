# 후보 확대 및 대조군 위치 점검 (2026-12-02)

## 범위와 검증
현재 CellFlux metadata에 있는 DMSO 제외 40종을 두 plate의 공개 실제 profile와 연결했다. 총 84개 처리 well이다. CYT-997와 ganetespib은 plate당 2well이므로 각 well 점수를 계산하고 plate별 중앙값으로 조건을 요약했다. 나머지는 plate당 1well이다. 기존 9종 screening의 5,674개 feature와 plate별 대조군 q95를 고정했으며, 기존 9종 점수가 수치적으로 재현되는지 검증했다. 128개 대조군을 모두 유지했다. 생성 이미지나 추가 다운로드를 사용하지 않았다.

## 결과
40종 중 9종은 두 plate 모두 참고선 초과, 27종은 두 plate 모두 참고선 이내, 4종은 plate 간 구분 불일치였다. 두 plate 모두 초과한 9종은 보조 RMS 점수에서도 초과했다. 기준은 탐색용이며 강함/약함의 생물학적 확정 판정 또는 p-value가 아니다.

|두 plate 모두 참고선 초과 후보|plate당 최소 test 수|총 test 수|
|---|---:|---:|
|colchicine|3|11|
|TG-02|3|9|
|CYT-997|4|10|
|GK921|3|7|
|ganetespib|8|22|
|azeliragon|3|7|
|NSC-95397|1|5|
|epothilone-b|9|23|
|pyrrolidine-dithiocarbamate|0|1|

이미지 수는 metadata 행 수이며 다운로드/QC 통과 수가 아니다. 두 plate의 공개 well profile가 존재하더라도 해당 well의 배포 test crop이 충분하다는 뜻은 아니다. pyrrolidine-dithiocarbamate는 한 plate에서 test crop이 없어 현재 test-only 균형 평가에 사용할 수 없다. 강한 반응 후보는 test crop 수가 적다는 연관이 관찰되지만 세포독성/필터링 등 원인은 확인하지 않았다.

## 위치 점검
control_positions.png와 행/열별 수량 및 중앙값을 기록했다. BR00117012에서 높은 대조군은 O07(참고선의 약2.30배), G04(1.82배), K05(1.30배), K06(1.04배)이다. BR00117011은 A02(1.26배), P10(1.11배), D14(1.04배), A17(1.03배)가 상대적으로 높다. 높은 점수가 특정 가장자리에만 나타나는 단순 패턴으로 설명되지는 않는다. 인접 K05/K06 등은 추가 원본 QC 검토 후보지만 위치 효과의 인과 증거는 아니다. 행별 대조군 수가 적고 불균일하므로 위치별 중앙값을 확정적인 batch effect 진단으로 사용하지 않는다. 그림을 직접 확인했으며 대조군은 제거하지 않았다.

## 평가 설계에 미치는 영향
기존 plate당 test 25장 조건은 반응 크기 관점에서 선택 편향을 만들 수 있다. 기존 9종만 생성하면 강한 반응을 포함했다고 주장할 수 없다. 반면 test 수를 늘리려고 train 이미지를 몰래 섞거나 seed를 생물학적 반복으로 늘려서는 안 된다. 지금 450장 생성은 계속 보류한다.

다음 권고: 후보 명단을 잠정적으로 넓힌 상태에서 더 많은 원본/배포 crop을 확보할 수 있는지 출처를 조사한다. 독립성이 없는 추가 crop을 확보해도 pretrained 학습 노출 문제는 해결되지 않는다. 적은 test-only 표본으로 진행한다면 B/C와 탐색 평가 범위 및 FID/KID 표본 한계를 먼저 합의한다. 추가 원본 확보 대 비용, 현재 데이터 탐색 평가 중 어떤 목표를 택할지는 공동 결정이다.

재현: cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/expand_real_screen.py. 주요 결과는 all_condition_summary.csv, well별 원본 점수는 all_condition_scores.csv, 검증은 validation.json이다. source 해시 검증 후 계산하며 모든 파일은 Lightning에 저장했다.
