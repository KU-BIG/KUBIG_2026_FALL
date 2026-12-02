# 배포 NPY와 원본 TIFF의 단일 이미지 대응 검증

## 결과

비교 대상은 기존에 받은 nilvadipine 이미지 BR00117011_I01_5_67이다. 앞서 조사한 ganetespib I17 site 1의 NPY는 로컬 서버에 없고 배포 압축파일의 재순회가 필요하므로, 이미 확보한 NPY에 해당하는 원본 site를 선택했다. 로컬 컴퓨터로 데이터를 복사하지 않았다.

- 원본 5채널 TIFF: 13,136,678바이트. 좌표 DB 부분 조회: 9,699,328바이트. 공식 촬영 metadata 추가 확인: 143,326바이트. S3 목록 응답 제외 약 22.98MB의 데이터를 새로 읽었다.
- I01 site 5는 DB ImageNumber 1733에 대응한다. Cells/Nuclei 각각 223개의 좌표를 조회했다.
- 경계 안에서 자를 수 있는 Cells/Nuclei 중심의 96 및 256픽셀 crop 총 668개를 비교했다. 각 후보에서 5개 채널의 120가지 순열 중 평균 Spearman 공간 상관이 최대인 순서를 선택했다.
- 최상위 후보: **Nuclei ObjectNumber 67**, 중심 x=276.4332155477032, y=405.1625441696113, **256×256 crop → 96×96 bilinear resize**.
- 평균 Spearman: **0.970066**. 다른 object 번호 중 최고: **0.515823**. 96픽셀 crop 후보 최고도 0.515823이다.
- 같은 세포 번호의 Cells/Nuclei 후보는 독립적인 대조군이 아니므로 best_other_object는 번호 자체가 다른 후보로 정의했다.
- 비교 그림을 시각 확인했다. 세포 배치와 채널별 공간 패턴이 대응한다. 표시 밝기는 서로 다른 규칙이므로 그림의 밝기 차이를 정량적으로 해석하면 안 된다.

| NPY 채널 (0부터) | 대응 원본 채널 | 촬영 기록상 이름 | 공간 Spearman |
|---|---|---|---|
| 0 | 3 | RNA | 0.988505 |
| 1 | 4 | ER | 0.989428 |
| 2 | 2 | AGP | 0.992272 |
| 3 | 1 | Mito | 0.922180 |
| 4 | 5 | DNA | 0.957946 |

원본 채널명은 동일 plate/well/site의 공식 load_data.csv.gz와 실제 파일명을 대조했다. 따라서 이 NPY 한 장에서는 RNA→ER→AGP→Mito→DNA 순서가 강하게 지지된다. 모든 배포 이미지에 적용되는 보편적 순서로 확정한 것은 아니다.

## 전처리 검증의 범위

좌표는 반올림하고 원본 uint16을 float32로 변환하여 crop/resizing만 적용했다. Illumination correction, log/intensity clipping, uint8 변환을 재현하지 않았다. Spearman은 밝기의 순위에 대한 지표이므로 높은 값만으로 절대 intensity 또는 정확한 전처리의 일치를 증명할 수 없다. Bilinear 역시 비교용 선택이며 원본 구현의 정확한 보간법을 확정하지 않는다.

raw/best_diagnostic_crop_float32.npy는 비교용이며 생성 입력이나 평가용 최종 이미지가 아니다. 기존 real/control/generated 세트에 섞지 않는다. GPU inference를 실행하지 않았다.

## 재현

기존 cellflux-validation에 위 NPY가 있어야 한다. source_manifest.json의 NPY 경로와 SHA-256을 사용한다. 원본/진단 crop은 raw/에 저장하며 Git에서 제외한다. 좌표 조회 의존성은 ../raw_site_check/requirements-coordinate.txt를 사용한다.

~~~sh
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/prepare_npy_raw_comparison.py
OPENBLAS_NUM_THREADS=1 cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/compare_npy_to_raw.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/plot_npy_raw_comparison.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/validate_npy_raw_comparison.py
~~~

prepare는 원본 TIFF가 있으면 재사용하지만 좌표 DB는 다시 부분 조회한다. 원격 DB 조회는 프로세스당 16MiB/180초 상한이다. 원본 다운로드는 목록 기준 총 20MB 미만으로 제한한다.

## 산출물과 다음 단계

source_manifest.json / coordinate_extraction.json / site_cell_centers.csv는 출처와 좌표를 기록한다. spatial_match_candidates.json에는 전체 후보, spatial_match_summary.json에는 최고 후보와 대안, channel_comparison.json에는 채널별 수치를 기록했다. validation.json은 촬영 기록, 파일 해시, 후보 정렬 및 스크립트 구문 검증 통과를 기록한다.

다음에는 다른 plate/조건의 소수 이미지에서도 대응이 재현되는지 확인하고, 공개 전처리 근거 및 illumination 자료로 밝기 변환을 점검해야 한다. 최종 조건 확대나 B/C 전달 데이터 확정 전에 이 불확실성을 해결하거나 배포 NPY만 사용하는 범위로 명시적으로 제한한다.
