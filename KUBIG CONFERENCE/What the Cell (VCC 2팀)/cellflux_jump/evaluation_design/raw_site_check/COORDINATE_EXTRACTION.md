# 세포 중심 좌표 부분 추출 결과

## 확인 결과

- 대상: ganetespib / BR00117011 / I17 / site 1.
- 14,693,106,688바이트 SQLite의 전체 다운로드 없이 HTTP Range로 조회했다.
- schema 탐색 589,824바이트, 좌표 추출 2,424,832바이트(37개 요청). 초기 header 확인을 제외한 합계 3,014,656바이트.
- plate/well 및 TableNumber/ImageNumber 색인 사용을 EXPLAIN QUERY PLAN으로 확인했다.
- well에 9개 site가 있고, site 1은 ImageNumber 1873 하나로 연결되었다.
- Cells 8개, Nuclei 8개 좌표를 추출했다. 모든 좌표가 1080×1080 범위에 있고 object 번호는 각 유형 내에서 중복이 없다.
- 각 유형에서 4개 중심점이 단순 256×256 crop 경계 기준(128≤x,y<952)을 통과한다. 이 기준은 최종 품질 판정이나 IMPA의 정확한 border 필터 재현이 아니다.
- coordinate_overlay.png를 시각 확인했다. 핵 좌표는 원본 DNA 영상의 밝은 구조와 대체로 대응한다. 겹친 물체 및 경계 물체가 있으므로 segmentation 정확성의 정량 검증은 아니다. Cells 중심은 핵 중심과 다를 수 있다.

## 산출물

- site_cell_centers.csv: cell/nucleus 중심 좌표, image/object 키, 단순 crop 경계 플래그.
- coordinate_extraction.json: 조회 조건, 색인 검색 계획, 다운로드량, ETag, 검증 결과.
- sqlite_schema.json: 공개 DB 구조와 원본 정보.
- coordinate_overlay.png: 원본 DNA 위 중심점과 256픽셀 영역. 표시용 밝기만 p1–p99.5로 조절했다.

## 재현

저장소 루트의 Lightning 터미널에서:

~~~sh
uv pip install --python cellflux_jump/.venv-cellflux/bin/python -r cellflux_jump/evaluation_design/raw_site_check/requirements-coordinate.txt
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/query_remote_plate.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/extract_site_coordinates.py
cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/plot_site_coordinates.py
~~~

원본 TIFF 5채널은 앞선 raw site 확인 단계에서 받은 파일을 사용한다. PNG 렌더링은 기존 NumPy/Pillow/Matplotlib 환경을 사용한다. 원격 조회는 읽기 전용이며 프로세스당 16MiB/180초 상한, HTTP 206/Content-Range 검사, 응답 길이 검사, ETag 일관성 검사를 적용한다. SQLite 전체 파일을 디스크에 저장하지 않는다.

## 아직 해결하지 않은 것

공개 세포 좌표는 확보했지만 배포 NPY ID 마지막 숫자가 이 ObjectNumber와 같은지는 확인하지 않았다. NPY의 채널 순서, illumination correction, uint8 변환, crop 중심/반올림과 256→96 resize도 아직 완전히 검증하지 않았다. 따라서 이번 좌표를 이용한 crop을 기존 배포 이미지와 동등한 평가 데이터로 취급하지 않는다. 실제 crop 생성과 GPU inference는 이번 단계에서 수행하지 않았다.

다음 단계는 배포 NPY 한 장과 원본의 해당 세포를 비교하여 ID 및 전처리 대응을 검증하는 것이다.
