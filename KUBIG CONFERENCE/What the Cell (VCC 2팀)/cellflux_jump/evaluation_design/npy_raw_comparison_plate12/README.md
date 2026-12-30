# 두 plate의 배포 NPY 대응 및 밝기 전처리 점검

## 반복 확인 결과

두 표본 모두 nilvadipine이며 서로 다른 plate/site의 이미지다. 약물 간 일반화나 독립적인 생물학적 반복 검증을 수행한 것은 아니다.

| 항목 | BR00117011_I01_5_67 | BR00117012_I01_3_13 |
|---|---|---|
| 최상위 후보 | Nuclei 67 | Nuclei 13 |
| crop / 출력 | 256 / 96 | 256 / 96 |
| NPY 0–4 → raw 채널 | 3,4,2,1,5 | 3,4,2,1,5 |
| 평균 공간 Spearman | 0.970066 | 0.754472 |
| 다른 object 번호 최고 | 0.515823 | 0.625056 |
| 96 crop 후보 최고 | 0.515823 | 0.541311 |
| 비교 후보 수 | 668 | 181 |

plate12에서 Cells/Nuclei 각각 55개 좌표를 확인했다. 14,085,132,288바이트 DB 중 4,325,376바이트만 읽었다. TIFF/metadata 전송량은 source_manifest.json에 기록했다. 두 번째 원본의 채널명도 동일 site의 공식 촬영 metadata에서 파일명으로 확인했다.

결론: 두 표본에서는 파일명 object 번호, 핵 중심, 256→96 crop, RNA→ER→AGP→Mito→DNA 채널 대응이 일관되게 지지된다. 모든 조건과 이미지에서의 보편적 보장은 아니다. 인접 세포 crop은 겹칠 수 있고, 최적 순열/후보를 선택한 상관은 통계적 검정이나 독립 검증 성능이 아니다.

## 밝기 진단

plate12의 채널별 공간 Spearman은 RNA 0.824767 / ER 0.815610 / AGP 0.915843 / Mito 0.518758 / DNA 0.697384이다. 비교 그림에서 세포 배치는 대응하지만 Mito 배포 이미지의 대비가 특히 약하다. 이 차이가 특정 보정 방식, 염색 품질 또는 생물학적 반응 때문이라고 단정할 수 없다.

배포 NPY에서 0 또는 255인 픽셀을 제외해 다시 계산해도 plate12의 상관은 실질적으로 개선되지 않았다. 따라서 단순한 끝값 픽셀 제거로 차이가 해결되지는 않는다. 이 진단은 target 값으로 픽셀을 선택했으므로 원인 분석이나 전처리 동등성 증명이 아니다. 상세 분위수와 비율은 brightness_audit.json에 저장했다.

## 논문과 공개 보정 자료에서 확인한 것

[IMPA 논문, Methods p.16](https://push-zb.helmholtz-munich.de/deliver.php?id=40801)은 일반 전처리로 plate별 픽셀 10분위수 flatfield, Gaussian sigma 50 평활화, 원본/flatfield 나눗셈, 1 하한과 자연로그, 로그값 5 상한, 0–255 선형 변환 및 8bit 양자화를 설명한다. JUMP 절에서는 plate 기반 보정과 8bit 변환 후 공개 중심 좌표의 256픽셀 영역을 96픽셀로 축소했다고 명시한다.

현재 확인하지 못한 것은 실제 배포본 생성에 사용된 flatfield 배열, 정확한 rescale 범위/구현, 중심 좌표 정수화 및 보간 세부 방식이다. 논문 설명만으로 배포 NPY와 수치적으로 동일한 변환을 재현했다고 주장하지 않는다.

S3의 두 plate illum 폴더에서 채널별 NPY 보정 파일 목록을 확인했다. 각 파일은 4,665,728바이트다. 파일을 다운로드하거나 적용하지 않았다. 공개 CellProfiler 보정 파일과 IMPA의 flatfield가 동일하다는 근거는 아직 확보하지 못했다. 상세 경로는 brightness_audit.json에 있다.

## 산출물 및 재현

- source_manifest.json: raw/NPY 출처, 해시, metadata.
- coordinate_extraction.json 및 site_cell_centers.csv: DB 조회와 좌표.
- spatial_match_candidates.json 및 spatial_match_summary.json: 후보별 공간 비교.
- channel_comparison.json 및 npy_raw_channel_comparison.png: 채널 수치와 시각 비교.
- brightness_audit.json: 두 표본의 밝기 진단 및 공개 illum 목록.
- validation.json: 저장된 해시, 배열 형식, 순위, 좌표, 구문 검증.

~~~sh
OPENBLAS_NUM_THREADS=1 cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/audit_cross_plate_npy.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/plot_npy_raw_comparison.py cellflux_jump/evaluation_design/npy_raw_comparison_plate12
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/audit_npy_brightness.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/validate_cross_plate_audit.py
~~~

기존 plate11 비교 결과와 cellflux-validation의 배포 NPY가 필요하다. 좌표 추출용 APSW 의존성은 ../raw_site_check/requirements-coordinate.txt를 사용한다. raw/ 파일은 Git에서 제외하며 원격 DB 부분 조회 상한은 기존과 동일하다.

이번 단계에서 GPU 생성은 실행하지 않았다. 원본 기반 진단 crop을 최종 real/control/generated 데이터에 섞지 않는다. 원본 데이터 확장을 확정하려면 정확한 보정 자산을 추가로 검증해야 하며, 그 전에는 배포 NPY로 실행 가능한 평가 조건과 표본 수를 별도로 결정하는 것이 적절하다.
