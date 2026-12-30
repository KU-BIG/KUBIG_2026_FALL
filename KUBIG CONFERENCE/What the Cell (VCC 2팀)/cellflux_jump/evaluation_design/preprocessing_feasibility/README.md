# 원본 밝기 전처리 재현 가능성: 제한된 추가 조사

## 요약

현재 확보한 공개 코드와 CellProfiler illumination 파일을 그대로 결합하는 경로는 배포 NPY를 재현하지 못했다. 이는 원본 재현이 불가능하다는 결론이 아니며, 실제 IMPA flatfield / 입력 단위 / 추가 스케일 설정이 아직 확보되지 않았다는 의미다.

## 1. 코드와 배포 자료 확인

- 고정 IMPA commit의 Python/YAML/Markdown 파일 31개, 총 193,116바이트를 조사했다. illumination, flatfield, percentile, quantization, uint8, rescale, log 관련 검색에서 원본 TIFF→배포 NPY 전처리 구현을 찾지 못했다.
- source_audit.json에 조사 범위, 파일별 URL/해시, 일치하는 줄을 기록했다. 이 단계는 notebook, 과거 release, 외부 저장소를 모두 조사한 것이 아니다.
- 기존 배포 출처인 Zenodo IMPA_source.zip의 중앙 목록을 HTTP Range로 읽었다. 전체 33GB 이상 파일 중 7,492바이트만 읽어 최상위 멤버 53개를 확인했다. 파일 목록에서 .py/.ipynb 전처리 코드는 찾지 못했다. normalized라는 이름의 데이터 압축파일은 존재한다. 중첩 압축파일 내부는 이번에 조사하지 않았다. archive_inventory.json 참고.

## 2. 공개 보정 파일 시험

BR00117011/BR00117012의 Mito, AGP, RNA, ER, DNA 보정 NPY 10개를 받았다. 총 46,657,280바이트이며 각 파일은 1080×1080 float32, 유한한 양수다. 최솟값은 모두 1이고 최댓값은 대략 1.73–2.20이다. 파일 경로/해시/통계는 illumination_assets.json에 있다. 배열은 assets/ 아래에 보관하며 Git에서 제외한다.

[IMPA Methods p.16](https://push-zb.helmholtz-munich.de/deliver.php?id=40801)의 로그 보정 설명을 바탕으로, 다음의 고정된 해석을 사전에 정해 두 기존 표본에 동일 적용했다.

~~~text
ratio = raw_uint16 / public_illum
log_value = min(log(max(ratio, 1)), 5)
uint8_image = uint8(log_value * 255 / 5)
round(nucleus_center) → crop256 → bilinear resize96
~~~

이는 논문의 0–255 변환을 고정 구간 [0,5]로 해석한 비교 후보이며, 저자의 정확한 구현이라고 주장하지 않는다. 대상 NPY에 맞춘 gain/offset 추정, 파라미터 탐색, 표본별 임의 밝기 조정은 하지 않았다.

## 3. 결과와 해석

두 표본의 5채널 모두 출력 픽셀 100%가 255로 포화되었다. 배포 NPY와 픽셀 MAE(0–255 단위)는 아래와 같다.

| 표본 | RNA | ER | AGP | Mito | DNA |
|---|---:|---:|---:|---:|---:|
| BR00117011_I01_5_67 | 241.43 | 240.25 | 239.53 | 243.80 | 245.68 |
| BR00117012_I01_3_13 | 233.87 | 236.48 | 239.11 | 253.69 | 244.23 |

상수 출력이므로 공간 상관은 0이 아니라 미정의(null)로 기록했다. literal_transform_trial.json에 수치와 정확한 식이 있다. 이 시험은 실패한 재현 후보이며 평가용 출력이 아니다.

관측 결과는 공개 보정 파일을 논문의 flatfield 자리에 직접 대입하는 위 식이 적절하지 않음을 보여준다. 1 근처로 정규화된 듯한 보정 배열의 범위는 plate 배경의 절대 밝기 기준이 별도로 필요할 가능성을 시사한다. 다만 실제 IMPA가 어떤 입력 단위, gain 또는 flatfield를 사용했는지는 이 실험으로 확정할 수 없다. 원인과 올바른 스케일을 추정해 확정된 설정으로 기록하지 않는다.

## 판단에 필요한 다음 선택

원본 확장을 계속하려면 실제 IMPA 전처리 코드/flatfield/정규화 설정을 확보하거나, plate 원본을 모아 논문 방식의 flatfield를 재계산하는 추가 작업이 필요하다. 전자는 다른 배포 버전/노트북 조사 또는 저자 문의가 될 수 있고, 후자는 더 큰 데이터 수집이 필요하다. 문의는 보내지 않았다. 어느 경로든 기존 NPY 여러 장에서 동일한 설정으로 독립 확인해야 한다.

현재 승인 없이 평가 데이터의 범위를 늘리지 않았다. 사용 가능한 배포 NPY로 소규모 평가를 시작하는 경로는 여전히 가능하며, 원본 기반 진단 crop은 final real/control/generated 세트에 섞지 않는다.

## 재현

기존 두 plate의 원본/NPY/좌표 비교 산출물이 필요하다. 저장소 루트에서:

~~~sh
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/audit_preprocessing_sources.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/inspect_impa_archive.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/trial_public_illumination.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/validate_preprocessing_trial.py
~~~

코드 조사 각 파일 1MB 상한, ZIP 목록 조회 2MB 상한, illumination 목록 기준 50MB 상한을 두었다. 보정 NPY가 이미 있으면 재사용한다. GPU inference 및 최종 데이터 생성은 실행하지 않았다.
