# CellFlux 이미지 입력 검증 완료

5개 chemical 조건 × 4개 plate의 treated 20개와 plate별 DMSO 4개, 총 24개를 확인했습니다.

- 전체 shape: 96 × 96 × 5
- 자료형: uint8
- 전체 픽셀 범위: 0–255, NaN/무한대 없음
- 메타데이터 경로와 실제 파일 일치: 24/24
- 서로 다른 파일 해시: 24개, 값이 일정한 채널: 0개
- 저장된 이미지: 1,108,992 bytes (약 1.11 MB)
- 전체 압축파일은 저장하지 않았고, 대상 파일을 모두 찾은 후 작업을 종료했습니다.

## 해석 범위와 다음 단계

이번 결과는 입력 파일의 기술적 형식 검사입니다. phenotype의 강도나 모델 성능을 평가한 결과는 아닙니다.
채널의 생물학적 의미/순서, dose, timepoint는 추가 확인이 필요합니다.
checkpoint 다운로드·로딩 및 이미지 생성은 실행하지 않았습니다.
다음 단계는 원본 메타데이터와 채널 정보를 확인해 팀 전달용 데이터 설명을 보완하는 것입니다. 사용자 승인 후 진행합니다.

## 결과 파일

- [상세 검증 결과](validation_report.json)
- [이미지별 검사표](image_checks.csv)
- [다운로드·검증 스크립트](validate_images.py)
- images/: 추출한 24개 이미지

---

# CellFlux input validation

Validated images: 24
Shape check: True
Range check: True
Archive bytes consumed in final run: 10299113472

| Treatment | Plate | State | Shape | Dtype | Pixel range |
|---|---|---|---|---|---|
| pentostatin | BR00117011 | trt | [96, 96, 5] | uint8 | 1.0 to 227.0 |
| efaproxiral | BR00117011 | trt | [96, 96, 5] | uint8 | 0.0 to 193.0 |
| dalbavancin | BR00117011 | trt | [96, 96, 5] | uint8 | 0.0 to 255.0 |
| nilvadipine | BR00117011 | trt | [96, 96, 5] | uint8 | 0.0 to 149.0 |
| orantinib | BR00117011 | trt | [96, 96, 5] | uint8 | 0.0 to 253.0 |
| DMSO | BR00117011 | control | [96, 96, 5] | uint8 | 0.0 to 183.0 |
| nilvadipine | BR00117010 | trt | [96, 96, 5] | uint8 | 0.0 to 254.0 |
| orantinib | BR00117010 | trt | [96, 96, 5] | uint8 | 0.0 to 248.0 |
| pentostatin | BR00117010 | trt | [96, 96, 5] | uint8 | 0.0 to 254.0 |
| dalbavancin | BR00117010 | trt | [96, 96, 5] | uint8 | 0.0 to 223.0 |
| DMSO | BR00117010 | control | [96, 96, 5] | uint8 | 0.0 to 207.0 |
| efaproxiral | BR00117010 | trt | [96, 96, 5] | uint8 | 1.0 to 200.0 |
| dalbavancin | BR00117012 | trt | [96, 96, 5] | uint8 | 0.0 to 251.0 |
| DMSO | BR00117012 | control | [96, 96, 5] | uint8 | 1.0 to 254.0 |
| efaproxiral | BR00117012 | trt | [96, 96, 5] | uint8 | 0.0 to 254.0 |
| nilvadipine | BR00117012 | trt | [96, 96, 5] | uint8 | 0.0 to 255.0 |
| orantinib | BR00117012 | trt | [96, 96, 5] | uint8 | 0.0 to 200.0 |
| pentostatin | BR00117012 | trt | [96, 96, 5] | uint8 | 0.0 to 251.0 |
| DMSO | BR00117013 | control | [96, 96, 5] | uint8 | 0.0 to 235.0 |
| dalbavancin | BR00117013 | trt | [96, 96, 5] | uint8 | 0.0 to 254.0 |
| efaproxiral | BR00117013 | trt | [96, 96, 5] | uint8 | 0.0 to 254.0 |
| pentostatin | BR00117013 | trt | [96, 96, 5] | uint8 | 1.0 to 230.0 |
| orantinib | BR00117013 | trt | [96, 96, 5] | uint8 | 0.0 to 230.0 |
| nilvadipine | BR00117013 | trt | [96, 96, 5] | uint8 | 0.0 to 199.0 |

## Limits
- This is a technical input check of 20 treated and 4 control images, not a biological or model-performance evaluation.
- Biological channel identities/order were not inferred from array indices.
- Checkpoint loading and image generation were not run.
- The images are test rows; train/test share wells in the official metadata.
- Full outer archive CRC was not verified because extraction stops after finding all targets; per-image SHA256 hashes are recorded.
- The original single-connection attempt was stopped before the parallel run; network transfer also includes that attempt and prefetched chunks.

## Files
- validate_images.py: extraction and checks
- validation_report.json: manifest and detailed per-channel checks
- image_checks.csv: compact table
- images/: the 24 extracted npy files
- requirements.txt: validation dependencies

## 저장소에서 재현하기

이 폴더의 JSON/CSV는 Lightning에서 실행한 24개 입력 검증 스냅샷이다. 이미지·원본 metadata·로그는 Git에 포함하지 않는다. 두 Python 파일은 당시 실행 코드다. 검증 환경은 Python 3.14.7, NumPy 2.5.5, requests 2.34.2이며 CellFlux 모델 환경과 별개다.

스크립트는 자신의 폴더에 결과를 쓰므로 기존 결과를 보존하려면 빈 작업 폴더로 복사한다. 아래는 저장소 루트 기준이다.

```bash
mkdir -p /tmp/cellflux-input-check
cp cellflux_jump/input_validation/validate_images.py cellflux_jump/input_validation/summarize.py /tmp/cellflux-input-check/
python -m pip install -r cellflux_jump/input_validation/requirements.txt
python /tmp/cellflux-input-check/validate_images.py
python /tmp/cellflux-input-check/summarize.py
```

동일 출력 폴더에 검증 프로세스를 동시에 실행하지 않는다. 저장되는 이미지는 약 1.11 MB지만 ZIP 내부 tar.gz를 순차 해제하므로 네트워크 전송은 약 10 GB 이상 필요할 수 있다. 전체 ZIP은 저장하지 않는다. 조기 종료로 전체 archive CRC는 검증하지 않았으며, 파일별 SHA256은 이후 동일성 비교용이다.

24개 shape/dtype/범위 검증은 전체 데이터 검증이나 모델 성능 평가가 아니다. 생물학적 채널 순서, dose/timepoint, checkpoint 호환성과 GPU 생성은 후속 단계다.
