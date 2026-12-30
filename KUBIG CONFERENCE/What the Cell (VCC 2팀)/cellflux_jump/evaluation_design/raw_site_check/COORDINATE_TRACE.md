# 원본 site와 배포 이미지 ID 연결 조사

- ganetespib / BR00117011 / I17 / site 1에 대응하는 촬영 metadata 1행을 확인했다.
- 공식 load_data.csv.gz 143,326바이트의 SHA-256을 검증했다. 전체 3,456개 촬영 위치 중 해당 site를 선택했다.
- 원본 TIFF 채널명은 ch1=Mito, ch2=AGP, ch3=RNA, ch4=ER, ch5=DNA로 확인했다. 이는 배포 NPY의 채널 순서를 입증하지 않는다.
- 배포 metadata에서 BR00117011_I17_1_ 접두사에 대응하는 ID와 split은 coordinate_trace.json에 기록했다. 마지막 숫자와 CellProfiler ObjectNumber의 대응은 미확인이다.
- 촬영 metadata의 PositionX/Y는 촬영 위치이며 세포 중심 좌표가 아니다. 배포 metadata에도 세포 중심 좌표가 없다. 따라서 동일한 세포 crop을 재현했다는 결론을 내릴 수 없다.
- 공개 plate 단위 single-cell SQLite는 14,693,106,688바이트다. 이번 단계에서는 다운로드하지 않았다.

## 다음 단계

세포 중심 좌표를 확보하는 방법과 IMPA의 illumination correction / uint8 변환 / 256→96 resize 세부 구현을 확인해야 한다. 좌표를 얻더라도 전처리가 일치하지 않으면 기존 배포 NPY와 혼합 평가하지 않는다. 작은 좌표 export를 찾거나, 승인 후 SQLite에서 필요한 plate/well/site 좌표를 추출하는 경로를 검토한다.

이번 조사에서는 segmentation, crop 생성, GPU inference를 실행하지 않았다.
