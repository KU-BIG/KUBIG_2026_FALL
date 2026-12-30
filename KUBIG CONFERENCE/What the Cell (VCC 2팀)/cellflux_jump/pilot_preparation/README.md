# 파일럿 입력 준비 결과

확인일: 2026-11-30. 범위: 공식 실험 조건 대조, 입력 목록 구성. 모델 생성·checkpoint 로딩·추가 이미지 다운로드는 실행하지 않았다.

## 확인 결과

- 선택한 5개 약물의 20 treated 이미지와 4 DMSO 이미지를 원본 plate/well 표에 연결했다. 24개 모두 일치하며 실제 파일 SHA256도 기존 검증 결과와 일치한다.
- 4개 plate 모두 U2OS, Parental, compound, 48시간 처리, baseline seeding density 100%, antibiotics absent로 기록되어 있다.
- 처리 약물의 공통 명목 농도는 원논문 Methods에서 5 µM로 확인했다. 이는 실험 프로토콜 근거이며, 개별 well의 실제 측정 농도는 아니다. DMSO에는 약물 농도 5를 부여하지 않았다.
- 동일 조건의 plate 반복이지만 모든 train/test는 같은 well들을 공유한다. 독립 well 또는 unseen perturbation 평가로 해석하지 않는다.

|Plate|시간|Cell line|공식 이상 주석|
|---|---:|---|---|
|BR00117010|48 h|U2OS Parental|Mitotracker|
|BR00117011|48 h|U2OS Parental|none|
|BR00117012|48 h|U2OS Parental|none|
|BR00117013|48 h|U2OS Parental|Mitotracker|

이상 주석은 파일 손상을 뜻하지 않는다. 원본 README는 많은 이상이 염색량 차이와 관련되며 큰 영향은 예상하지 않는다고 설명한다. 그러나 현재 24개 배열 점검만으로 영향이 없음을 입증한 것은 아니다. none도 모든 품질 문제가 없다는 보증이 아니다.

공식 표에 동일 barcode의 _DL batch 행이 추가로 존재한다. 이번 4개 plate의 조건이 동일함을 확인하고 canonical 2020_11_04_CPJUMP1 batch를 사용했다. 이를 추가 반복 plate로 세지 않는다.

## 채널: 어디까지 확인했나

원본 load_data.csv.gz의 실제 FileName_Orig 열과 파일명을 대조했다.

|원본 TIFF 번호|채널 의미|
|---|---|
|ch1|Mito|
|ch2|AGP|
|ch3|RNA|
|ch4|ER|
|ch5|DNA|

**이 표는 .npy 배열 인덱스 0–4의 순서가 아니다.** 확인한 CellFlux/IMPA 코드와 Zenodo 설명에서 TIFF→NPY 저장 순서를 확정하는 근거를 찾지 못했다. 공개 loader는 HWC→CHW 변환을 하지만 채널 순서를 바꾸지 않는다. 현재 .npy 순서를 유지하며 생물학적 채널 이름을 인덱스에 붙이지 않는다. 모양만 보고 채널을 확정하지 않는다. 원본과 crop의 위치를 대조하거나 저자 전처리 코드/명시적 설명이 필요하다. 따라서 특정 채널의 생물학적 해석은 보류한다.

## 산출물

- pilot_test_index.csv: 기존 metadata의 열과 첫 index 열을 보존한 test 24행. SPLIT을 변경하지 않았다.
- pilot_manifest.csv: 24개 경로·해시·공식 조건·이상 주석과 검증 상태.
- pilot_pairs.csv: treated 20개마다 같은 plate/test의 DMSO를 연결한 목록. 같은 세포의 전후 이미지가 아니며 plate당 DMSO 1개를 5개 조건에서 재사용한다.
- plate_conditions.csv: 중복 batch를 제거한 4개 공식 실험 조건.
- preparation_audit.json: 출처 고정 revision, 원본 해시, 검증 결과, 제한 사항.

이 목록은 기술 점검용이다. plate당 DMSO 1개로 분포 평가나 약물 효과의 통계적 결론을 내리지 않는다. 최종 평가에는 대조군을 충분히 확대해야 한다.

## 실제 생성 전에 해결할 실행 사항

공식 CellFlux loader는 train 행에서 조건 ID/embedding 순서를 초기화한다. 따라서 **test 24행 CSV를 공식 학습·평가 진입점에 바로 넣으면 안 된다.** 다음 단계에서 원본 train metadata를 보존하는 구성 또는 평가 전용 adapter를 준비하고, checkpoint 조건 embedding 연결을 확인한다. test 행을 train으로 복제하거나 SPLIT을 임의 변경하지 않는다. mol_list를 사용할 경우 DMSO를 보존하고 add_controls는 false를 유지한다. 런타임 호환성 검증은 아직 하지 않았다.

## 재현

저장소 루트에서 실행한다. 기존 metadata와 input_validation/validation_report.json이 필요하다. 공식 조건표 약 200 KB 정도를 받아 .cache에 저장하며 이미지와 모델은 받지 않는다.

```bash
python cellflux_jump/scripts/prepare_pilot_inputs.py --image-root /teamspace/studios/this_studio/cellflux-validation/images
```

다른 환경에서는 image-root를 실제 이미지 루트로 바꾼다. 생략하면 metadata 연결만 검사하며 images_verified_now는 false다. 산출물은 cellflux_jump/pilot_preparation에 저장된다.

## 사용자 결정이 필요한 사항

현재 24개는 그대로 보존하고 이상 주석만 표시했다. 제안: 첫 GPU 생성 점검에는 이상 주석 없는 BR00117011/12의 12개 이미지(10 treated + 2 DMSO)를 사용하고, 나머지 2개 plate는 추가 비교 대상으로 둔다. 승인 전에는 제외 목록 적용이나 생성 실행을 하지 않는다. 최종 생물학적 평가는 별도의 충분한 표본과 plate 정책이 필요하다.

## 근거

- [공식 실험 조건표](https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1/blob/56845c7d4dc322652952783d91dae0ffef47829f/benchmark/output/experiment-metadata.tsv)
- [공식 well 배치표](https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1/blob/56845c7d4dc322652952783d91dae0ffef47829f/metadata/platemaps/2020_11_04_CPJUMP1/platemap/JUMP-Target-1_compound_platemap.txt)
- [원본 TIFF 경로·채널 표](https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1/blob/56845c7d4dc322652952783d91dae0ffef47829f/load_data_csv/2020_11_04_CPJUMP1/BR00117010/load_data.csv.gz)
- [원논문 Methods: Experimental conditions / Compounds](https://sites.broadinstitute.org/files/ciminilab/files/three_million_images_and_morphological.pdf), 인쇄본 Methods 페이지 및 PDF 10쪽.
- [공식 metadata 설명](https://github.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1/blob/56845c7d4dc322652952783d91dae0ffef47829f/README.md)
- [CellFlux loader](https://github.com/yuhui-zh15/CellFlux/blob/041c4c071056896316338872145cef164b07a5fc/training/dataloader.py), [배열 loader](https://github.com/yuhui-zh15/CellFlux/blob/041c4c071056896316338872145cef164b07a5fc/training/data_utils.py)
- [IMPA 코드](https://github.com/theislab/IMPA/tree/13eb82f582268b43ffe5173e75c3ba8b3f42c8d8), [Zenodo 배포 설명](https://zenodo.org/records/14618599)
