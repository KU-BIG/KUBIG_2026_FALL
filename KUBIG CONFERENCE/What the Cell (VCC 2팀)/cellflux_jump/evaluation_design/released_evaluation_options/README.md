# 배포 NPY만 사용하는 평가 범위 선택안

상태: 제안. 조건 선택·다운로드·생성은 아직 승인/실행하지 않았다. 기존 9조건×50장 제안을 대체할 수 있는 검토안이며, 기존 계획을 자동 확정하지 않는다.

## A안: test 이미지로 4조건 실행 가능성 점검 (먼저 권장)

- 강한 반응 후보: ganetespib, epothilone-b.
- 낮은 반응 후보: dalbavancin, efaproxiral.
- 조건마다 plate11 8장 + plate12 8장 = real 16장, generated 16장.
- 네 조건 합계 real 64장 + generated 64장 + 공유 control 16장 = 고유 이미지 배열 144개.
- control은 plate당 DMSO test 이미지 8개로 구성하고 같은 입력/초기 noise를 네 조건에 재사용한다. control당 seed 1개이며 생성 seed를 생물학적 반복으로 세지 않는다.
- 목적: 강한 반응 조건도 포함했을 때 생성·파일 대응·B의 segmentation/profile 추출·C의 전처리 코드가 작동하는지 확인하는 것. 최종 조건 간 FID/biological fidelity 상관 분석의 근거로 삼지 않는다.

## B안: train+test 배포 이미지로 10조건 확대 탐색

- 강한 반응 후보 5개: GK921, TG-02, CYT-997, ganetespib, epothilone-b.
- 낮은 반응 후보 5개: dalbavancin, efaproxiral, orantinib, vitamin-E, taladegib.
- 조건마다 plate당 20장, 총 real 40장 + generated 40장.
- 전체 real 400장 + generated 400장 + 공유 control 40장 = 고유 이미지 배열 840개.
- control은 plate당 DMSO test 이미지 20개. treated real에는 train 표기 이미지를 포함한다.
- 표본 수는 늘지만 학습 노출 가능성이 있는 이미지를 포함하므로 일반화 평가로 주장할 수 없다. 10조건/조건당 40장 역시 탐색적 규모이며 안정적인 FID·상관관계 결론을 보장하지 않는다. C가 표본 수 민감도, feature extractor와 차원, KID 설정 및 불확실성을 검토해야 한다.

## 실제 가용량 (metadata 기준)

| 조건 | test 전체 | 두 plate 균형 test 최대 | 두 plate 균형 train+test 최대 | 처리군 well 수 |
|---|---:|---:|---:|---:|
| GK921 | 7 | 6 | 48 | 2 |
| TG-02 | 9 | 6 | 46 | 2 |
| CYT-997 | 10 | 8 | 58 | 4 |
| ganetespib | 22 | 16 | 98 | 4 |
| epothilone-b | 23 | 18 | 60 | 2 |
| dalbavancin | 59 | 50 | 232 | 2 |
| efaproxiral | 65 | 56 | 238 | 2 |
| orantinib | 54 | 50 | 272 | 2 |
| vitamin-E | 59 | 58 | 270 | 2 |
| taladegib | 56 | 54 | 242 | 2 |

균형 최대는 더 적은 plate의 수×2다. 예를 들어 colchicine은 train+test 전체를 합쳐도 한 plate에 14장뿐이므로 B안의 plate당 20장 조건을 충족하지 않아 제외했다. 40개 조건 전체 목록은 condition_capacity.csv에 있다.

이미지 파일 확보와 metadata 존재는 구분한다. 현재 알려진 validation 폴더에는 dalbavancin/efaproxiral/orantinib가 각각 2장씩 있고 위 강한 후보는 없다. 별도 파일 존재 여부와 QC를 확인해야 실제 가용량을 확정할 수 있다. 누락 NPY 확보에는 큰 압축파일 재순회가 필요할 수 있어, 다운로드 시간/전송량은 이미지 장수만으로 계산하지 않는다.

## 공통 규칙과 제한

- 강함/낮음은 실제 well profile의 탐색적 선별 분류다. 확정된 생물학적 ground truth가 아니다. 두 plate가 모두 control 기준 이상인 후보와 모두 기준 이내인 후보를 비교한다. 같은 profile로 고르고 평가하는 선택 편향도 해석에 반영한다.
- 대부분 조건은 plate당 처리군 well 1개다. ganetespib/CYT-997은 2개씩이다. 이미지 수를 늘려도 well/plate 반복 수는 늘지 않는다. 조건 내 well은 가능한 모두 포함하고 site를 분산하되, well별 표본 수는 실제 분포에 맞춰 기록한다.
- 공식 train/test는 같은 well을 공유한다. A안도 독립 well/plate holdout이나 unseen perturbation 실험이 아니다. 두 plate만으로 정밀한 plate 수준 신뢰구간을 주장하지 않는다.
- plate가 일치하는 DMSO를 control로 사용하되 서로 다른 세포다. control-real 1:1 생물학적 대응으로 표시하지 않는다. Control well은 가능한 분산하고 불량 샘플 제외는 사전 QC 규칙으로 처리한다.
- dose/timepoint/cell line 및 well 대응은 sample manifest 작성 때 검증된 출처와 결합한다. 명목 조건을 개별 well의 확인된 값으로 대체하지 않는다. 다른 dose/timepoint가 확인되면 단순 합산하지 않고 설계를 재검토한다.
- B/C는 동일한 이미지 manifest와 제외 규칙을 공유한다. control을 여러 조건에 재사용한 의존성과 well/site/crop 중첩 가능성을 분석에 반영한다. 반복 seed를 독립 n으로 세지 않는다.
- 원본 TIFF에서 만든 미검증 전처리 crop은 포함하지 않는다. 최종 A 산출물 및 본 실험 평가 완료로 표시하지 않는다.

## 다음 승인 후 할 일

권장 순서: A안의 정확한 sample manifest와 QC 계획을 만들고 실제 파일 확보 경로/예상 전송량을 보고한다. 사용자가 승인한 뒤 다운로드·검증, 그 다음 별도 생성 단계 승인 후 GPU를 사용한다. B/C와 세포 분할 및 지표 적용 가능성을 확인한 뒤 B안 또는 다른 확대 범위를 결정한다.

재현: 저장소 루트에서 cellflux_jump/.venv-cellflux/bin/python cellflux_jump/scripts/build_released_evaluation_options.py. options.json은 제안 상태와 입력 파일 SHA-256을 기록하며 모든 생성/다운로드 승인 플래그는 false다.
