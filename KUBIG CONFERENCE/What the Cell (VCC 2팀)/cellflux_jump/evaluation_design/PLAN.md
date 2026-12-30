# 평가 세트 설계 초안 — 승인 및 B/C 협의 전 (2026-12-02)

## 근거와 목표
현재 확보한 metadata만 집계했다. BR00117011/012의 compound 이미지 행은 24,226개, DMSO 포함 조건은 41개다. 이미지 존재·다운로드·QC 통과 여부는 이 집계만으로 보장하지 않는다. 재현: python cellflux_jump/scripts/inventory_evaluation_conditions.py. condition_inventory.csv와 well_inventory.csv를 참조한다.

정상 plate 두 개에서 조건별 test 이미지 25개 이상이 있는 약물은 9종, 50개 이상인 약물은 0종이다. 9종은 4-CMTB, nilvadipine, dalbavancin, efaproxiral, taladegib, orantinib, olopatadine, pentostatin, vitamin-E다. 이는 수량에 따른 후보이며 강한/약한 생물학적 반응이 확인된 최종 조건 목록이 아니다.

## 권장 진행안
1. B와 먼저 현재 96x96x5 patch의 채널 매핑과 segmentation 가능 여부를 확인한다. patch 내 경계 절단과 여러 세포 존재 가능성을 점검하고, 이 입력에서 만들 수 있는 well profile의 의미를 합의한다. 기존 30장과 대조군/실제 참조를 사용하며 새로운 생성은 필요 없다.
2. 9종의 실제 처리군 및 대조군 메타데이터/실제 반응으로 강약 후보를 선정한다. 생성 결과를 보고 강약 기준을 정하지 않는다. 기존 공개 morphology profile과 현재 well의 대응이 가능한지 확인하고, 없으면 B의 실제 이미지 분석을 거친다. 반응 강약 기준은 팀 공동 결정이다.
3. 승인 시 조건당 real 50장(plate당 25), generated 50장(plate당 고유 control 25개, 주 분석 seed 1개)을 목표로 한다. 9종이면 real 450장 + generated 450장 + 공유 고유 control 50장 = 950개 고유 배열이다. control 50개는 약물별로 반복 사용하는 것이며 450개의 독립 control이 아니다. 같은 plate의 여러 DMSO well/site에 분산하고, 실측 후보 수 및 QC가 허용할 때만 이 수량을 확정한다.
4. QC 탈락 시 조건별 임의 보충을 하지 않고 사전 규칙으로 대체하거나 전 조건의 수를 동일하게 낮춘다. 최소 가용 조건에 맞춰 수량을 고정한다. 기본 seed는 고정 기록하며, 추가 seed는 별도 민감도 분석용으로만 취급한다.

## 분할 및 해석의 한계
선정된 기존 5종은 각각 plate당 1well, 총 2well이며 공식 train/test에 같은 well이 있다. 전체 후보의 중복은 inventory에 명시했다. 배포 train metadata에 존재하면 seen으로 기록한다. 실제 checkpoint 학습 로그를 독립 검증하지 않았으므로 metadata에서 안 보인다고 unseen으로 단정하지 않는다.

우리 프로젝트에서 새 분할을 해도 pretrained 모델의 기존 노출은 없어지지 않는다. 이 세트는 seen-condition 탐색 평가이며 unseen perturbation/held-out-well 일반화 평가가 아니다. 새 프로젝트 학습은 하지 않는다. 향후 튜닝/검증/평가 분할은 plate를 우선 묶고 최소 well 전체를 같은 분할에 둔다. control을 공유한 출력들은 함께 묶는다. 두 plate만으로 안정적인 plate-bootstrap CI를 보장하지 않으며, seed 또는 crop 수를 생물학적 반복 수로 바꾸어 세지 않는다. 진정한 일반화와 반복실험 노이즈 추정이 필요하면 추가 plate/독립 실험 출처를 확보해야 한다.

조건당 real/generated 50장은 최종 FID/KID 충분성의 근거가 아니다. C가 feature dimension과 부분표집 변동을 확인해 탐색 지표로 제한할지 결정한다. 조건 9개로 계산한 지표 간 상관 역시 탐색적이다. MoA 가용성은 별도 확인한다.

## metadata 전달 규격
image_id, relative_path, sha256, kind(control/real/generated), source_SAMPLE_KEY, parent_control_id, perturbation_id, drug, source, batch, plate, well, site, cell_line, dose_value, dose_unit, timepoint_h, split, pretrained_membership, seed, replicate_id, qc_status, metadata_provenance를 관리한다. 원본에 없는 dose/replicate 정보는 null과 unresolved 사유로 남긴다. U2OS/48h는 plate 정보와 연결하고 dose 5uM은 조건별 metadata 검증 전 확정값으로 채우지 않는다. real과 generated는 조건/plate 수준 대응이며 같은 세포의 paired ground truth가 아니다.

## 용량 및 실행 시간의 조건부 추산
96x96x5 uint8 950개 순수 배열은 43,776,000 bytes(약43.8MB, 파일 헤더 제외). 현재 생성 출력 6배열을 모두 유지하면 생성 450개에 약311MB(헤더 제외), source real/control 500개 약23MB가 필요하다. 원격 archive 다운로드 크기, 모델, 캐시, 추가 QC 후보는 이 계산에 포함되지 않는다.

기존 L4 30장 214.61초를 단순 비례하면 450장 생성 약54분. 이는 같은 설정/성능 가정의 생성 시간만이며 GPU 할당·모델 로딩·I/O는 제외한다. 요금은 실행 시 표시되는 단가를 확인해 별도 승인받는다. 이 문서는 다운로드나 GPU 사용 승인이 아니다.

## 현재 결정이 필요한 사항
권장: 먼저 B/C가 사용할 수 있는 소규모 탐색 세트를 위 9종 후보 범위에서 설계하고, 강약 반응과 채널/segmentation 적합성을 확인한 뒤 생성 수를 확정한다. 일반화·확증적 통계가 필수라면 현재 subset 확장만으로 해결되지 않으므로 독립 plate/실험 확보를 우선한다. 이 초안으로 다음 단계의 metadata/채널 및 B 전달 적합성 점검을 진행할지 사용자 승인을 받는다.
