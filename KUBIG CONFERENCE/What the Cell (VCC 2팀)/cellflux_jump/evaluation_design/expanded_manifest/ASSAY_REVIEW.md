# 확대 평가 실험 메타데이터 및 이미지 점검

- BR00117011·BR00117012는 CPJUMP1의 U2OS 48시간 화합물 plate다. 공개 barcode–platemap 연결을 거쳐 처리군 400개 모두 well별 Broad sample ID가 일치했고 대조군 40개 모두 화합물 ID가 없는 DMSO well과 일치했다.
- 처리군 농도 5 µM은 논문 Methods의 명목 농도다. DMSO 대조군은 화합물 농도 칸을 비워 두었으며 DMSO 비율은 확인되지 않았다. 세포주와 시간은 plate 수준에서 확인했다.
- 440개 전수(2,200개 채널)에서 픽셀값 255의 비율이 25% 이상이거나, 0의 비율이 95% 이상인 채널은 0개였다. 이는 사전 점검용 설명 기준이다.
- 32개 crop을 고정 범위 0–255로 5채널씩 점검했다. 첫 실행용 비교 처리군 16개·대조군 4개와 나머지 6개 조건에서 plate별 표본 1개씩이다. 대조군 표본에서 여러 핵과 세포 신호가 보였다. 처리군 중 작은 밝은 점에 신호가 집중돼 세포 윤곽이 불분명한 표본 3개를 재검토 대상으로 표시했다. 약물 반응과 crop 또는 segmentation 영향을 이 점검만으로 분리할 수 없어 표본을 유지한다.
- 이 검토는 입력 준비와 파일럿 평가를 위한 것이다. 전체 이미지의 생물학적 품질과 segmentation은 별도 검증이 필요하다. 최초 GPU 실행은 기존 계획의 16개 작업을 대상으로 한다.

공개 원본은 논문이 지정한 GitHub commit 6ba3fcd1495d9e844e4607373a568641981ffcd8의 benchmark/input/2020_11_04_CPJUMP1.csv 및 metadata/platemaps/2020_11_04_CPJUMP1 아래 barcode_platemap.csv와 platemap/JUMP-Target-1_compound_platemap.txt다. 명목 농도 근거는 doi:10.1038/s41592-024-02241-6 Methods의 Experimental conditions / Compounds다. 원본 SHA-256과 시각 검토 ID는 assay_review_summary.json에 기록했다. 공개 원본 CSV와 시각 검토 PNG는 Lightning의 assets/assay_review에 있다.
