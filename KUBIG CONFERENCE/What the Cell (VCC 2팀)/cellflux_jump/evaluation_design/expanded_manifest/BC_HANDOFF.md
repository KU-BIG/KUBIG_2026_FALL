# CellFlux + JUMP 확대 평가 전달 세트

이 세트는 U2OS, 48시간의 CPJUMP1 화합물 실험 두 plate (BR00117011, BR00117012)를 사용한다. 실제 처리군 400개, DMSO 대조군 40개, CellFlux 생성 400개를 포함한다. 처리군의 5 µM은 논문에 기재된 명목 농도다. DMSO 비율은 확인되지 않았다.

## 파일 열기

Lightning Studio의 이 폴더 아래 assets/cellflux_bc_handoff.zip을 풀고, ZIP 안의 analysis_image_manifest.csv를 읽는다. image_path는 압축을 푼 폴더 기준의 상대 경로다. 이미지 배열은 96×96×5, HWC, uint8, 값 범위 0–255이며 다섯 채널을 원래 인덱스 순서대로 보존했다. 이전 원본 대조 표본에서 관찰한 채널 대응은 RNA, ER, AGP, Mito, DNA다. 전체 배포 파일에서 채널 의미를 별도로 확정한 것은 아니므로, 분석에서는 채널 인덱스를 보존하고 채널 이름 및 RGB 합성 규칙을 먼저 합의한다.

| 역할 | 개수 | 사용법 |
| --- | ---: | --- |
| control | 40 | 같은 plate에서 사용할 DMSO 대조군 20개씩 |
| real | 400 | 화합물 10개 × plate 2개 × 20개 |
| generated | 400 | 화합물 10개 × plate 2개 × 20개. 입력 대조군은 control_sample_id로 연결 |

## 분석 시 유의점

- real과 generated는 condition과 plate로 묶어 비교한다. real_reference_sample_id는 같은 조건·plate에서 고른 참고 이미지다. 생성 이미지와 같은 세포 또는 동일 well이라는 의미가 없다.
- generated 행의 well·site는 입력 DMSO 이미지에서 온 위치다. real 행의 well·site는 실제 처리군 위치다. seed는 생성 재현용이며 생물학적 반복 횟수에 넣지 않는다. 대조군별 동일 seed와 초기 노이즈가 10개 화합물에 공유된다.
- 배포 train/test에는 실제 이미지 기준 test 271개와 train 129개가 포함된다. 같은 well이 배포 split 양쪽에 나타날 수 있다. 독립적인 plate/well 또는 새로운 화합물에 대한 평가로 해석하지 않는다. 같은 well에서 나온 crop을 독립 반복으로 세지 않는다.
- 생성 이미지 55개는 전체 픽셀값 평균 5 미만(0–255)으로 표시했다. 제외된 이미지는 없다. B는 저신호와 세포 분할 실패를 기록하고, C는 동일 조건 기준과 사용 표본 수를 명시한다. 최종 제외 기준은 팀에서 합의한다.
- 강한 반응/약한 반응 라벨은 공개 실제 morphology profile을 바탕으로 고른 탐색용 그룹이다. 조건당 실제 40개, 생성 40개로 FID/KID를 계산할 경우 표본 수에 따른 변동과 동일 전처리 규칙을 함께 기록한다.

## 재현과 검증

- 입력 및 출처: assay_annotated_manifest.csv, ASSAY_REVIEW.md, acquisition_validation.json.
- 생성 계획 및 결과: generation_jobs.csv, generated_image_manifest.csv, generation_summary.json, run_records/ 아래 파일럿 및 확대 실행 기록.
- 저장소 최상위에서 프로젝트 Python으로 cellflux_jump/scripts/run_expanded_pilot.py preflight --remaining을 실행하면 입력 및 기존 파일럿을 확인할 수 있다. generate로 바꾸면 새 확대 생성이 실행되며 기존 출력 디렉터리는 덮어쓰지 않는다. 저장된 400개에 대해서는 validate --remaining으로 결과를 검사한다.
- 동일 폴더에서 cellflux_jump/scripts/build_bc_handoff.py를 프로젝트 Python으로 실행하면 840개 배열을 원본 해시와 비교한 뒤 전달 ZIP을 만든다. handoff_validation.json에 검증 결과와 ZIP SHA-256이 있다.
- GitHub에는 코드, 목록, 검증과 실행 기록이 있다. 분석 이미지 ZIP은 Lightning에 둔다.
