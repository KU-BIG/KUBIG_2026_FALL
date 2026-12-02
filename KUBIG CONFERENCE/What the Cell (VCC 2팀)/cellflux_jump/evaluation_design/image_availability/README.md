# 반응 큰 후보의 추가 이미지 가용성 (2026-12-02)

## 확인 결과
공개 S3의 파일 목록/크기만 조회했다. 반응 큰 탐색 후보 9종의 22well에 대해 각 well 9개 촬영 위치, 총 198site, 형광 채널 TIFF 990개가 존재하며 합계 1,830,862,939 bytes(약1.83GB)다. 5개 형광 채널의 조합과 파일 수를 검증했다. 이미지 파일 본문은 받지 않았다. cellflux_jump/evaluation_design/image_availability/raw_image_listing.json에 파일 key와 bytes를 기록했다.

원본은 cpg0000-jump-pilot/source_4/images/2020_11_04_CPJUMP1/images/ 아래 BR00117011/012의 실제 API 반환 폴더에서 조회했다. well A01->r01c01 등 공식 파일명 규칙을 적용했다. 다른 촬영 시간이나 독립 반복을 추가한 것이 아니라 현재 평가와 같은 plate/well이다. site마다 세포 수는 다르며 crop 수는 아직 알 수 없다.

|약물|배포 train|배포 test|원본 site|5채널 원본 MB|
|---|---:|---:|---:|---:|
|colchicine|29|11|18|166.2|
|TG-02|39|9|18|166.2|
|CYT-997|52|10|36|332.6|
|GK921|45|7|18|163.4|
|ganetespib|83|22|36|332.6|
|azeliragon|39|7|18|167.0|
|NSC-95397|31|5|18|166.3|
|epothilone-b|49|23|18|177.8|
|pyrrolidine-dithiocarbamate|4|1|18|158.7|

배포 train/test 수는 현재 metadata 기준이며 archive 내부 파일 검증 또는 다운로드된 수가 아니다. 원본 TIFF 존재를 확인했다고 그 영상에서 충분한 품질의 세포를 확보할 수 있다는 뜻은 아니다. 추출 때 배포 이미지와 겹치는 세포가 생길 수 있으며 pretrained 학습 독립성이 확보되는 것도 아니다.

## 선택지
- 배포 test만 사용: 현재 실행 파이프라인과 맞지만 반응 큰 조건의 수가 작아 FID/KID 등의 안정적인 조건별 평가에 한계가 크다.
- train까지 섞기: 수는 늘지만 평가 해석을 바꾸므로 기본안으로 사용하지 않는다. unseen/held-out이라고 주장할 수 없다.
- 원본 재전처리: crop 후보를 늘릴 가능성이 있으나 CellFlux 배포 전처리/채널 순서/QC와 동등한지 먼저 확인해야 한다. 원본 1.83GB 외 대조군, 조명 보정 자료, 중간 파일은 별도다. 모델 입력 분포를 바꿀 위험과 crop 중복 문제를 기록해야 한다.

## 권장 다음 단계 — 아직 미실행
전체 다운로드 전에 metadata와 공식 전처리 코드를 더 추적하고, 한 site의 5채널 원본 표본으로 배포 입력과 채널/전처리를 연결하는 기술 검증을 수행한다. 표본의 실제 파일 크기를 먼저 합산하고 승인된 범위만 다운로드한다. illumination correction이 필요한 경우 한 site만으로 보정장을 추정하지 않으며 공개 보정자료의 가용성을 별도로 확인한다. 이 검증이 실패하면 원본 확장보다 연구 질문/평가 규모를 조정한다. GPU 생성은 아직 필요 없다.

## 재현
python cellflux_jump/scripts/audit_image_availability.py
S3 ListObjectsV2 응답만 사용. 페이지가 잘리면 실패하도록 했고 22well 모두 5채널 site 완결성을 확인했다. candidate_availability.csv, raw_image_listing.json, validation.json을 저장했다. 최종 생성 계획은 승인 전이다.
