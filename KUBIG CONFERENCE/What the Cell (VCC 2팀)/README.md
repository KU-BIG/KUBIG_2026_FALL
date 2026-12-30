# CellFlux + JUMP | KUBIG Conference

**CellFlux가 생성한 이미지가 실제 화합물 처리에 얼마나 가까운지 평가합니다.** JUMP CPJUMP1의 세포 이미지를 바탕으로, FID·KID에서 나타난 차이가 세포 형태 변화의 재현과도 일치하는지 비교합니다.

## 데이터와 결과

| 찾아볼 자료 | 내용 |
| --- | --- |
| [데이터 사용 안내](cellflux_jump/evaluation_design/expanded_manifest/BC_HANDOFF.md) | 이미지 ZIP 받는 방법, 분석용 CSV, 채널과 비교 단위 |
| [A · 데이터 구성 및 생성 기록](cellflux_jump/evaluation_design/expanded_manifest/generation_summary.json) | 실제 처리군 400장, DMSO 대조군 40장, CellFlux 생성 400장 |
| [B · 핵 형태 평가](cellflux_jump/README.md#b파트-핵-형태-평가) | CellProfiler 품질 점검, 핵 면적·길쭉함·원형도 비교 |
| [C · FID·KID 결과와 그림](cellflux_jump/analysis/part_c/README.md) | 화합물별 점수, DMSO 기준선, 표본 수에 따른 변동 |
| [연구 방법 및 재현 안내](cellflux_jump/README.md) | 데이터 선정, 파일 검증, 실행 설정, 결과 해석 범위 |

## 확인한 결과

B 분석에서 CellFlux는 20개 화합물·plate 조건 중 **핵 면적 15개, 길쭉함 16개, 원형도 12개**에서 실제 반응과 같은 변화 방향을 보였습니다. 핵 면적의 평균 절대 변화량은 실제 23.59 px², 생성 7.71 px²로, 생성 반응의 크기는 실제의 약 3분의 1이었습니다. [B 분석 상세](cellflux_jump/README.md#b파트-핵-형태-평가)

C 분석에서 CellFlux를 적용한 경우, **강한 반응 후보 5개 모두** 입력 DMSO를 그대로 비교했을 때보다 FID와 KID가 낮았습니다. **약한 반응 후보 5개에서는** KID가 모두 높았습니다. 두 지표는 이미지 특징 분포의 거리입니다. [C 분석 상세](cellflux_jump/analysis/part_c/README.md)

평가에는 U2OS·48시간의 화합물 조건 10개와 plate 2개를 사용했습니다. 화합물당 실제·생성 이미지가 각각 40장이며 DMSO 대조군은 plate별로 공유합니다. [평가 조건과 표본 수](cellflux_jump/evaluation_design/expanded_manifest/condition_summary.csv)

[이전 프로젝트 보관 자료](archive/previous-project/README.md)
