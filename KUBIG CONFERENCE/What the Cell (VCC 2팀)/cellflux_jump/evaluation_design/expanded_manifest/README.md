# 10조건 확대 탐색: 이미지 목록 및 확보 계획

**완료 결과:** 440개 입력과 400개 생성을 검증했다. 분석 자료는 [B·C 전달 안내](BC_HANDOFF.md)를 참고한다. 아래 내용은 초기 설계 기록이다.

사용자가 승인한 범위는 10조건 확대 탐색을 준비하고 일부를 먼저 점검하는 것이다. 현재는 목록/계획 단계이며 데이터 수신과 GPU 실행은 아직 하지 않았다.

## 선택 결과

- 실제 처리군 400개: 10조건×2plate×20개. test 271개, train 129개.
- 공유 DMSO control 40개: plate당 20개, 모두 test이며 40개의 서로 다른 negative-control well에서 1개씩 선정했다.
- 생성 계획 400개: 각 condition에 동일한 control 40개. 같은 control에는 모든 조건에서 같은 seed를 사용한다. 실제 실행에서는 동일 noise 배열을 저장/재사용하는 것도 확인한다.
- 초기 점검은 이 400개 중 16개: ganetespib/epothilone-b/dalbavancin/efaproxiral × plate당 control 2개. QC를 통과한 출력은 나머지 384개 생성 시 그대로 사용한다.
- 초기 real 확인 목록은 해당 4조건의 plate당 2개씩 16개다. 생성 이미지와 같은 세포의 전후 쌍이 아니다.
- 알려진 기존 validation 폴더에서 선정 파일 6개를 찾았고 형식/유한값/해시를 검사했다. 나머지 434개는 미확보다.

선택은 고정 문자열 seed로 순서를 정하고, condition/plate별 test를 우선 사용한 뒤 train으로 부족분을 채웠다. 각 단계에서 well/site를 순환하여 분산했다. 각 조건의 embedding이 유일하며 1224차원 유한 숫자인지 확인했다.

| 조건 | test | train | 처리군 well 수 |
|---|---:|---:|---:|
| GK921 | 7 | 33 | 2 |
| TG-02 | 9 | 31 | 2 |
| CYT-997 | 10 | 30 | 4 |
| ganetespib | 22 | 18 | 4 |
| epothilone-b | 23 | 17 | 2 |
| dalbavancin | 40 | 0 | 2 |
| efaproxiral | 40 | 0 | 2 |
| orantinib | 40 | 0 | 2 |
| vitamin-E | 40 | 0 | 2 |
| taladegib | 40 | 0 | 2 |

## 파일

image_manifest.csv는 고유 입력 이미지 440개의 sample ID, 원래 split, plate/well/site, archive suffix, 기존 파일 위치, 초기 점검 여부를 기록한다. generation_jobs.csv는 생성 400개의 condition, target embedding ID, control ID, seed와 초기 점검 여부다. condition_summary.csv, preparation_summary.json, validation.json에 용량/선택 규칙/검증 결과를 기록했다.

cell_line/dose/timepoint는 원래 이미지 metadata에 없으므로 빈 값과 pending_assay_metadata_join 상태로 명시했다. 이미 알려진 U2OS/48h 명목 범위를 모든 개별 샘플의 확인된 값으로 복사하지 않았다. 조건별 dose/timepoint가 다르면 그 차이를 반영하기 전까지 final manifest로 확정하지 않는다.

## 파일 확보 계획

기존 Zenodo IMPA_source.zip의 cpg0000_u2os_normalized_segmented_large.tar.gz 멤버만 HTTP Range로 순차 읽는다. ZIP 전체를 저장하지 않고 요청된 NPY만 추출한다. 해당 멤버의 압축 크기는 13,211,524,076바이트다. 선택한 파일이 뒤쪽에 있으면 거의 전부를 읽어야 하므로 소수 파일의 용량만으로 전송량을 추정하지 않는다.

제안 전송 상한은 14,000,000,000바이트(메타데이터/미리읽기 포함), 여유 디스크 최소 500MB다. 재시도로 상한을 넘기거나 파일 누락/손상이 발견되면 멈추고 보고한다. 저장할 440개 uint8 배열의 픽셀 payload는 약 20.28MB이며 NPY 헤더·검증 로그가 추가된다. 전체 압축파일을 디스크에 보관하지 않는다. 실제 네트워크 속도 확인 전 완료 시간을 단정하지 않는다.

처음 16개 생성용 자료만 따로 받으면 같은 압축파일을 재순회할 수 있어, 승인 후 440개 입력을 한 번에 확보하는 방식을 권장한다. 이는 GPU 생성 400개를 한 번에 승인하는 것과 다르다.

## 생성 전 통과 기준

1. 요청 ID 440개 모두 발견, 중복 archive suffix 없음, 배열 shape 96×96×5/uint8/유한값 확인 및 SHA-256 기록. 누락/오류 시 다음 단계로 진행하지 않는다.
2. assay metadata를 결합하고 plate/well/condition/embedding 대응을 확인한다. train 노출 및 같은 well의 split 공유를 표시한다.
3. 실제·control을 같은 채널 규칙으로 시각 점검한다. 상수 채널, 포화, 극단 밝기는 flag로 남기되 강한 생물학적 반응을 보고 임의로 제외하지 않는다. 제외/대체 규칙은 B/C와 확인 후 고정한다.
4. 별도 승인 후 초기 16개 생성. 정상 완료, 파일 유일성, control 복사 여부, NaN/범위/채널·모양을 확인한다. B의 segmentation 적용 가능성을 확인하기 전 생물학적 평가 준비 완료로 표시하지 않는다.
5. 문제가 없으면 나머지 384개 실행 단계를 보고하고 승인받는다. seed를 반복 실험으로 세지 않는다.

이 설계는 학습 노출 가능성이 있는 소규모 탐색이다. 독립 well/plate holdout이나 unseen perturbation 평가가 아니며, 두 plate·적은 well·10조건의 제한을 유지한다. FID/KID 및 지표 간 관계의 최종 해석은 C와 검토한다. 원본에서 만든 미검증 밝기 전처리 crop은 사용하지 않는다.

재현: build_expanded_manifest.py 후 validate_expanded_manifest.py를 기존 프로젝트 Python으로 실행한다. 스크립트는 네트워크 수신이나 모델 실행을 하지 않는다.
