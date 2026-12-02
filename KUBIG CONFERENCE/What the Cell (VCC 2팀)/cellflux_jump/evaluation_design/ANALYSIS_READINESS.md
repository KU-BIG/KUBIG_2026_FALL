# B 전달 적합성 및 실제 반응 근거 점검 (2026-12-02)

## 결론
현재 9종은 수량 기준 후보다. 강약 반응 및 CellProfiler 분석 적합성은 미확정이며 최종 450장 생성은 아직 시작하지 않는다. 이번 단계는 문헌/코드/metadata 점검으로, segmentation이나 biological fidelity 계산을 실행한 것이 아니다.

## 전처리 근거 — 중요 정정
CellFlux는 IMPA 데이터 전처리를 따른다고 설명한다. IMPA의 JUMP-specific Methods는 원본에서 256x256 crop을 만들고 96x96으로 축소했다고 명시한다. 따라서 96x96 저장 형태를 원본 픽셀 해상도나 세포 하나만 포함한다는 뜻으로 해석하지 않는다. 배포 NPY 생성 이력의 완전한 검증과는 구분한다.
출처: https://pmc.ncbi.nlm.nih.gov/articles/PMC11711326/ (Dataset pre-processing > JUMP-cpg0000)
CellFlux 연결 근거: https://github.com/yuhui-zh15/CellFlux/blob/main/README.md

## 채널 근거
공식 CPJUMP1 README는 원본 TIFF ch01=Alexa647, ch02=Alexa568, ch03=Alexa488 long, ch04=Alexa488, ch05=Hoechst33342라고 정의한다. 그러나 이 사실만으로 NPY channel0=ch01 등의 대응을 확정하지 않는다. NPY stack 코드/배포 문서 또는 원본-배포 영상 대응 검증이 필요하다. CellFlux 로더의 단순 HWC->CHW 변환은 저장 이전 순서의 증거가 아니다. 채널 라벨은 계속 channel0~4로 둔다.
출처: https://github.com/carpenter-singh-lab/2024_Chandrasekaran_NatureMethods (Image metadata)

## 공개 실제 profile 경로
공식 README에는 single-cell SQLite 및 well 집계 CSV, 음성 대조군 정규화 profile와 분석 pipeline이 안내되어 있다. plate BR00117011/012, batch 2020_11_04_CPJUMP1, well과 Broad compound ID를 기준으로 현재 9종과 연결할 수 있는지 검사하는 것이 다음 실행 작업이다. 파일의 실제 존재/해당 well 행/feature schema는 아직 확인 전이다. 예전 pilot-cpjump1-data 저장소는 outdated라고 명시하므로 최신 논문 저장소를 우선한다.
출처: https://github.com/carpenter-singh-lab/2024_Chandrasekaran_NatureMethods (Steps 2/3)
이 공개 full-field profile는 강약 선정 참고용이다. 축소 crop에서 재계산한 generated profile와 바로 빼서 fidelity 점수를 계산하지 않는다. 최종 B 비교는 동일한 이미지 전처리 및 feature 추출 기준으로 구성해야 한다.

## B의 확인 항목 (미실행)
- 근거로 확정된 nuclear channel에서 핵을 검출하고 overlay로 확인한다.
- 대조군/real/generated에 동일한 설정을 적용한다. 그룹별로 다른 임계값을 튜닝하지 않는다.
- 중앙 세포만 분석할지, 모든 완전한 세포를 분석할지 고정한다. border object 및 overlap/중복 crop 규칙을 정한다.
- object 수, 검출 실패율, 경계 제외율, 중심 핵 포함률을 기록한다. 기준값은 pilot overlay 검토 후 본 평가 전에 확정한다.
- 축소 영상의 area/texture는 원본 full-field 값과 직접 동일시하지 않는다. pixel 단위를 사용하고 물리 단위 환산 근거를 별도 확인한다.
- segmentation mask와 QC 제외 이유를 남기며 well 단위 집계한다. crop/site/seed를 독립 생물학적 반복으로 세지 않는다.

## 강약 분류 절차 초안
9종을 실제 profile만으로 screening한다. plate별 대조군 기준 정규화, 공통 feature 집합과 QC를 고정한다. DMSO well 간 변동을 기준으로 response magnitude가 구분되는지 확인한다. 약함/강함 기준은 B와 합의한 뒤 generated 결과를 보기 전에 고정한다. plate 간 반응이 일관되지 않으면 uncertain으로 남긴다. 9종에 강약이 모두 없다면 억지로 양분하지 않고 후보 또는 이미지 수 요건을 재검토한다. MoA/약물명만으로 강약을 지정하지 않는다. 공개 profile를 사용한 선정은 독립 최종 검증과 구분해 기록한다.

## 이번 산출물과 다음 단계
candidate_readiness.csv는 후보별 실제 plate/well 목록과 미해결 항목을 담는다. B에게 자동 전송하지 않았다. 다음에는 공개 profile 파일의 가용성과 용량을 확인하고 필요한 두 plate의 profile만 확보해 9종 매칭표를 만든다. 대용량 이미지 다운로드나 GPU 생성은 별도 승인 후 진행한다.
