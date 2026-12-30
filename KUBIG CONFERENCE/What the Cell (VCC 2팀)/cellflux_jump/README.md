# CellFlux + JUMP 연구 방법 및 재현 안내

CPJUMP1에서 U2OS 세포를 48시간 동안 화합물에 노출한 두 plate를 사용했습니다. 강한 반응 후보 5개와 약한 반응 후보 5개를 탐색적으로 고르고, 동일한 DMSO 대조군에서 공개 CellFlux 모델로 이미지를 생성했습니다. [조건 목록](evaluation_design/expanded_manifest/condition_summary.csv) · [실험 정보 검증](evaluation_design/expanded_manifest/ASSAY_REVIEW.md)

## 분석 데이터 열기

1. [데이터 사용 안내](evaluation_design/expanded_manifest/BC_HANDOFF.md)에 따라 팀에서 제공하는 이미지 ZIP을 받습니다.
2. 압축을 풀고 `analysis_image_manifest.csv`의 `image_path`를 읽습니다. 경로는 압축을 푼 폴더를 기준으로 합니다.
3. 실제 처리군과 생성 이미지를 화합물·plate 단위로 비교합니다. 생성의 입력 대조군은 `control_sample_id`로 연결합니다.

전달 세트는 **실제 처리군 400장, 대조군 40장, 생성 이미지 400장**입니다. 각 배열은 96×96×5 HWC uint8이며, 840개 이미지의 경로와 해시를 검증했습니다. [분석용 목록](evaluation_design/expanded_manifest/analysis_image_manifest.csv) · [전달 파일 검증](evaluation_design/expanded_manifest/handoff_validation.json)

## 실행을 재현하거나 기록 보기

| 작업 | 확인할 기록 |
| --- | --- |
| 입력 이미지, 대조군·실험 조건 확인 | [실험 정보 대조](evaluation_design/expanded_manifest/ASSAY_REVIEW.md) · [입력 440개 검증](evaluation_design/expanded_manifest/acquisition_validation.json) |
| CellFlux 생성 재현 | [실행 절차](evaluation_design/expanded_manifest/BC_HANDOFF.md) · [모델 설정](evaluation_design/expanded_manifest/run_records/remaining_model_config.json) · [실행 기록](evaluation_design/expanded_manifest/run_records/remaining384_run.json) |
| 생성 결과 점검 | [파일럿 검토](evaluation_design/expanded_manifest/PILOT16_REVIEW.md) · [전체 생성 결과 요약](evaluation_design/expanded_manifest/generation_summary.json) |
| 핵 형태 평가 | [B파트 분석 방법과 결과](#b파트-핵-형태-평가) |
| FID·KID 계산 및 그림 | [C 분석 안내](analysis/part_c/README.md) · [화합물별 점수](analysis/part_c/results/condition_scores.csv) |

## B파트 핵 형태 평가

B파트는 CellProfiler로 DNA 채널의 핵을 분할해 핵 면적, 길쭉함(`Eccentricity`), 원형도(`FormFactor`)를 측정했습니다. 파일럿에서 저신호 이미지의 배경이 핵으로 검출되는 사례를 확인해 검출 밝기 하한을 0.02로 조정했습니다. 검출된 핵이 없는 이미지는 형태 측정에서 제외했습니다. 핵 면적을 측정할 수 있었던 이미지는 실제 처리군 390/400장, 생성군 382/400장이었습니다.

화합물 10개와 plate 2개를 조합한 20개 조건을 비교했습니다. 실제 처리군은 well별 핵 면적 중앙값을 집계해 같은 plate의 DMSO 대조군과 비교했습니다. 생성군은 각 생성 이미지와 입력 DMSO 이미지의 핵 면적 중앙값 차이를 구한 뒤 조건별로 평균했습니다.

| 핵 특징 | 변화 방향이 일치한 조건 | 생성 변화 폭이 실제보다 작은 조건 |
| --- | ---: | ---: |
| 면적 | 15/20 | 16/20 |
| 길쭉함 | 16/20 | 10/20 |
| 원형도 | 12/20 | 15/20 |

- **Ganetespib**은 두 plate에서 세 핵 특징의 변화 방향이 모두 일치했습니다.
- **Epothilone-b**는 두 plate에서 핵 면적 증가 방향을 재현했지만, 실제 증가량 81.1 및 77.7 px²에 비해 생성 증가량은 5.7 및 3.4 px²였습니다.
- 세포질과 미토콘드리아 채널도 검토했습니다. 세포질 분할은 안정적인 측정이 어려웠으며, 미토콘드리아의 핵 주변 형광 분석은 배경과 이웃 세포의 신호가 섞일 수 있어 최종 평가는 핵 특징으로 한정했습니다. 실제 반응이 0에 가까운 조건은 변화 방향의 일치 여부를 해석하기 어렵습니다.

[B파트 최종 보고서](https://cellflux-b-morphology-report.feistyburr2.chatgpt.site/)

## 해석 범위

- 생성과 실제 이미지는 같은 화합물·plate에서 비교한 별개의 세포 이미지입니다. 동일 입력 대조군에 여러 화합물 조건을 적용했으므로 생성 seed를 독립적인 생물학적 반복으로 세지 않습니다.
- 실제 처리군은 배포 데이터의 test 271장과 train 129장을 사용했습니다. 배포 split에 같은 well이 포함될 수 있어 탐색적 평가로 해석합니다.
- 평균 픽셀값이 5 미만인 생성 55장은 목록에 표시해 보관했습니다. FID·KID 결과를 형태 변화나 세포 분할 결과와 함께 해석할 때 조건별 표본 수와 제외 기준을 확인합니다.

<details>
<summary>초기 구성 및 메타데이터 점검 기록</summary>

아래는 초기 환경 구성과 공식 데이터 점검 당시의 작업 기록입니다.

확인일: 2026-11-30. 범위: JUMP 데이터 구성 확인, CellFlux 생성 파이프라인 조사, 평가 데이터 검증과 재현 환경 준비.
**모델 생성, 학습, FID/KID 계산은 실행하지 않았다.**

## 진행 상태 업데이트 — 2026-11-30

Chemical 5개 기술 파일럿 선정 및 Lightning 이미지 24개 입력 검증 완료. [선정 기준](reports/chemical_selection.md), [검증 결과와 재현](input_validation/README.md)를 참고한다. 모델 생성은 아직 실행하지 않았다. 아래 초기 메타데이터 환경과 입력 검증 환경은 별개다.

추가 확인: 공식 조건표에서 U2OS Parental·48시간, 원논문에서 공통 명목 농도 5 µM를 확인했다. 2개 plate의 Mitotracker 이상 주석과 NPY 채널 순서 미확정 사항은 [파일럿 입력 준비](pilot_preparation/README.md)에 정리했다. 실제 생성 전 사용자 검토가 필요하다.

## VSCode에서 시작

VSCode → File → Open Folder에서 이 `cellflux_jump` 폴더를 연다.
처음 받은 저장소에는 코드와 검증 결과만 포함되어 있다. VSCode 터미널에서 다음 순서로 실행한다:

```bash
cd cellflux_jump  # 저장소 루트에서 시작한 경우에만
python3 -m venv .venv
source .venv/bin/activate
python scripts/setup_sources.py
python scripts/fetch_metadata.py
python scripts/audit_metadata.py
```

이미 cellflux_jump 폴더를 열었다면 첫 cd 명령은 생략한다. Git과 인터넷 연결이 필요하다.
setup_sources.py는 source_lock.json에 고정된 공식 소스를 내려받고 데이터용 빈 폴더를 만든다.
마지막에 PASS: metadata checks가 나오면 성공이다. 결과는
reports/metadata_audit.json과 reports/perturbations.csv에 저장된다.
configs/cpg0000.local.yaml은 실행한 컴퓨터의 경로로 생성되며 Git에는 올리지 않는다.
다른 컴퓨터에서는 가상환경을 새로 만든다.

Python 3.10 이상과 표준 라이브러리만 사용한다. 이번 점검은 Python 3.12.3으로 실행했다.
별도 pip 설치나 GPU가 필요 없다. `fetch_metadata.py`는 약 51 MB의 CSV만 받으며,
버전과 SHA256을 확인한다. 이미지나 checkpoint는 받지 않는다.

## 1단계 — 어떤 데이터를 사용하는가

**확인한 것:** CellFlux 공식 CPG0000 설정은 U2OS의 전처리 이미지에 맞춰져 있다.
CPG0000 원본 전체의 A549/U2OS 범위와 구분해야 한다.
**중요한 이유:** 원본 JUMP를 통째로 받거나 임의로 RGB로 바꾸면 pretrained model의 입력과 달라진다.

| 항목 | 확인 결과 | 근거 |
|---|---|---|
| Cell line | U2OS 전처리 subset. 평가 CSV 자체에는 cell-line 열이 없음 | CellFlux config 경로, Zenodo 최신 레코드 |
| Perturbation | Compound, CRISPR knockout, ORF overexpression | 실제 CSV의 PERT_TYPE/ANNOT |
| 크기 | 전처리 crop 96 × 96 | CellFlux 논문 §4.1, IMPA config의 img_size: 96 |
| 채널 | 5개. Cell Painting의 DNA, RNA, ER, AGP, Mito | 공식 모델 입출력 5, Broad 채널 설명 |
| 저장 형식 | `.npy`, H × W × C → loader에서 C × H × W float tensor | training/data_utils.py |
| 정규화 | `(X + uniform noise) / 255`, 이후 mean/std 0.5로 대략 [-1, 1] | CustomTransform |
| pairing | 동일 SPLIT·PLATE의 control 중 무작위 선택 | dataloader.py, read_files_pert |
| 조건 입력 | BROAD_SAMPLE → embedding CSV 행 → 1,224차원 벡터 | 실제 embedding, model_configs.py |

DNA는 핵, RNA는 핵소체/세포질 RNA, ER은 소포체, AGP는 actin/Golgi/plasma membrane,
Mito는 미토콘드리아를 나타낸다. **이 나열은 `.npy`의 채널 순서 선언이 아니다.**
CellFlux loader는 채널을 재배열하지 않는다. 공개 코드와 CSV만으로 전처리 배열의
0–4번 생물학적 채널 순서는 확정하지 못했다. 원본 TIFF 채널 번호를 임의로 적용하지 말고,
이미지 확보 시 전처리 설명/원본과 확인해야 한다. 선정한 24개 .npy의 shape (96,96,5), uint8, 0–255를 확인했다. 전체 데이터는 미검증이다.
loader에는 resize가 없으므로 96 × 96로 전처리된 입력이 필요하다.

### 실제 공식 평가 CSV 집계

| split | control | treated | 합계 |
|---|---:|---:|---:|
| train | 71,443 | 35,960 | 107,403 |
| test | 17,696 | 9,077 | 26,773 |
| 전체 | 89,139 | 45,037 | 134,176 |

10개 plate, treated 조건 100개: **Compound 40, CRISPR 44, ORF 16**.
이는 논문 전체 학습 데이터의 747 perturbation과 다른 **평가용 subset**이다.
모든 test perturbation이 train에도 있으므로 이것을 unseen-perturbation 평가라고 부르면 안 된다.
train/test SAMPLE_KEY 중복은 0이지만, 이것만으로 plate/well 수준의 독립 분할을 보장하지 않는다.

control은 이름으로 재분류하지 않고 **STATE == control**로 판별한다.
treated는 **STATE == trt**다. Compound control은 DMSO지만, CRISPR/ORF도 모두 DMSO인 것은 아니다.
실제 CSV에는 ORF control의 CPD_NAME에 SLIRP, RB1 등 유전자명이 포함된다.
이것이 생물학적으로 어떤 대조군인지 원본 plate annotation과 확인할 필요가 있다.
현재 audit은 공식 STATE의 구조적 일관성을 확인한 것이며 생물학적 타당성 검증은 아니다.

공식 loader는 같은 세포의 전후 사진을 읽지 않는다. 같은 plate의 control 분포와
treated 분포를 연결하므로, subset을 만들 때 해당 split·plate의 control을 반드시 남겨야 한다.
`mol_list`는 control까지 필터링하므로 treated ID 5개만 넣으면 control이 사라질 수 있다.
파일럿 subset은 별도 CSV에서 control을 보존하는 방식으로 설계해야 한다.

## 2단계 — 코드, checkpoint, 입력과 경로

**확인한 것:** 공식 source, checkpoint 위치, 설정과 실행 흐름을 확인하고 CSV 연결을 점검했다.
**중요한 이유:** 공식 스크립트에는 연구실 서버 경로와 Slurm 옵션이 있어 바로 실행할 수 없다.

```text
cellflux_jump/
├── .venv/                       메타데이터 확인 환경
├── .vscode/settings.json        VSCode Python 경로
├── upstream/CellFlux/           공식 소스 원본
├── upstream/IMPA/               데이터 설정 대조용 공식 소스
├── configs/cpg0000.local.yaml   현재 컴퓨터용 경로, audit으로 재생성
├── data/metadata/               공식 평가 index CSV
├── data/embeddings/             공식 combined embedding CSV
├── data/images/                 비어 있음: 추후 전처리 이미지 루트
├── checkpoints/                 비어 있음: 추후 CPG0000 checkpoint
├── scripts/fetch_metadata.py    버전 고정 CSV 확보
├── scripts/audit_metadata.py    메타데이터 점검, 목록/설정 생성
└── reports/                     집계, 출처 API 정보, source lock
```

### 공식 코드에서 읽을 파일

| 파일 (upstream/CellFlux 아래) | 역할 |
|---|---|
| README.md | 데이터/모델 안내 |
| configs/cpg0000.yaml | 5채널, 정규화, CSV/이미지/embedding 경로 |
| training/dataloader.py | train/test 분할, STATE, BROAD_SAMPLE 매핑 |
| training/data_utils.py | SAMPLE_KEY → npy 경로, 동일 plate pairing, 정규화 |
| models/model_configs.py | 5채널 U-Net, condition_dim=1224 |
| scripts/slurm_eval_cpg0000.sh | checkpoint 기반 생성+전체 FID 예제 |
| submitit_train.py | Slurm 제출 및 분산 실행 |
| train.py / training/eval_loop.py | eval_only 생성 경로, ODE, 출력 저장 |
| training/load_and_save.py | checkpoint의 model 상태 로딩, optimizer 등 복구 |
| eval_fid.py / scripts/eval_fid.sh | 저장된 생성 이미지의 상세 FID/KID |
| environment.yml | 연구팀이 내보낸 Linux/CUDA 환경 |

`configs/cpg0000.yaml`에는 `multimodal: False`, `modality_list: [Compound]`가 있지만,
실제 CSV는 세 perturbation 유형을 포함한다. 코드는 combined embedding 하나와 BROAD_SAMPLE로
처리한다. 이 설정 문구만 보고 Compound-only 데이터라고 해석하면 안 된다.
`batch_correction: False`여도 read_files_pert의 동일 plate control 선택은 작동한다.

### 필요한 파일

| 파일/데이터 | 위치 및 상태 |
|---|---|
| 평가 index | data/metadata/metadata_large_gene2vec_subset.csv — 확보/해시 검증 |
| 조건 embedding | data/embeddings/cpg0000_combined_embeddings.csv — 확보/해시 검증, 763 × 1224 |
| 전처리 이미지 | Lightning에서 24개 입력 검증 완료. input_validation/README.md 참고 |
| pretrained checkpoint | checkpoints/checkpoint.pth — 미다운로드/미로딩 |

checkpoint의 **현재 확인된 실제 경로**:
<https://huggingface.co/suyc21/CellFlux/blob/ac33c8d5d74b06062bb3de571ff14d47314eb27e/checkpoints/cellflux/cpg0000/checkpoint.pth>

크기 901,638,255 bytes (약 902 MB), SHA256:
`486b4491ede0c425b7a1f14ea221891c3b66dcbb9820bb2053e6af9b939d0eb1`.
이전 검색 결과의 `model/cellflux/...`는 현재 경로와 다르다.
Git clone에 포함된 `moa/checkpoint*.pth`는 CPG0000 생성 checkpoint가 아니다.
이번에 generation checkpoint를 추가 다운로드하지 않았다.

전처리 이미지 출처는 공식 README가 연결하는 IMPA Zenodo다.
README의 구버전 8307629는 12.5 GB archive이고 설명에 CPG0000가 없다.
최신 [레코드 14618599](https://zenodo.org/records/14618599)는 U2OS CPG0000와
IMPA로 plate-corrected한 transported 데이터를 구분하며 `IMPA_source.zip`(33.76 GB)을 제공한다.
CellFlux 기본 config에는 **transported가 아닌** `cpg0000_u2os_normalized_segmented_large`가 적혀 있다.
archive에서 24개를 추출하여 CSV SAMPLE_KEY와 경로 일치를 확인했다. 전체 archive는 저장하지 않았다.
원본 CPG0000 전체 다운로드보다 이 전처리 데이터의 적합성을 먼저 확인해야 한다.

### CSV와 이미지의 연결 예

필수 열: `SPLIT`, `STATE`, `ANNOT`, `BROAD_SAMPLE`, `PLATE`, `SAMPLE_KEY`.
현재 파일은 첫 번째 열이 pandas index이고 loader는 `index_col=0`으로 읽는다.
`PERT_TYPE`, `CPD_NAME`, `WELL`, `GENE`, `SEQUENCE`는 해석과 subset 구성에도 유용하다.

```text
SAMPLE_KEY = BR00117010_M01_9_144
image_path = <이 프로젝트>/data/images
실제 파일 = data/images/BR00117010/M01_9/M01_9_144.npy
```

이미지 루트 바로 아래에 plate 폴더가 와야 한다. 이 loader는 원본 5개 TIFF나
well-level CellProfiler 수치표를 직접 받지 않는다. 모델 입력은 batch 기준 `(B, 5, 96, 96)`,
조건은 `(B, 1224)`다. 임베딩은 treated BROAD_SAMPLE과 일치해야 하며 이번 100개 모두 확인했다.

### 환경 및 실행 전 수정 사항

- 이번 메타데이터 점검 환경은 표준 라이브러리만 사용하며 모델 runtime 설치 완료를 뜻하지 않는다.
- 공식 environment.yml: Python 3.10.0, torch 2.5.1+cu124, torchvision 0.20.1+cu124,
  flow-matching 1.0.10, torchdiffeq 0.2.5, pytorch-lightning 2.5.2,
  torchmetrics 1.7.4, torch-fidelity 0.3.0, numpy 2.1.2, pandas 2.3.1,
  pyyaml 6.0.2, submitit 1.5.3 등. Linux build pin, NVIDIA 라이브러리와 작성자 prefix가 포함되어
  Mac에 그대로 설치할 파일이 아니다. 이후 GPU 서버에 맞게 별도 환경을 만들고 검증한다.
- 공식 eval 예제는 Slurm·4 GPU·batch 32를 지정한다. 이것은 최소 GPU/VRAM 요구사항이 아니다.
  `partition/account/exclude`, `job_dir/shared_dir`, `resume`, `your_start_epoch`를 변경해야 한다.
- `--config`는 임의 절대 경로가 아니라 `configs/<이름>.yaml`을 읽는다.
  향후 local config를 upstream/CellFlux/configs에 복사한 뒤 `--config cpg0000.local`로 지정한다.
  현재는 upstream을 수정하지 않았고 실행 명령도 자동으로 시작하지 않는다.
- 예제는 `--eval_only --use_ema --use_initial=2 --noise_level=1.0`, Heun2, nfe=50,
  edm_schedule, cfg_scale=0.2를 사용한다. use_initial=2는 control+Gaussian noise 초기화다.
- `--fid_samples=30720`은 목표 상한이다. 현재 test treated는 9,077개라 실제 생성 개수와
  분산 sampler의 중복 가능성을 확인해야 하며 30,720개 결과라고 가정하면 안 된다.
- `eval_fid.sh`의 활성 명령은 BBBC021이다. CPG0000 명령은 주석으로 되어 있다.
  `eval_fid.py`의 CUDA 사용과 로컬 config/생성 이미지 경로도 설정해야 한다.
- **공식 FID/KID 및 기본 저장 이미지 경로는 5채널 중 앞 3채널만 사용한다.**
  `convert_5ch_to_3ch`는 `images[:, :3]`을 반환한다. 5채널 전체 생물학적 평가와 구분해야 하고,
  A 역할에서 5채널 생성물을 전달하려면 이후 생성 단계에서 변환 전 배열 저장을 추가해야 한다.

## 이번에 검증한 것과 남은 것

검증 완료: CSV SHA256, 필수 열, 100개 treated 조건의 embedding 매칭,
train/test 각 plate의 control 존재, embedding 1224차원, test 조건의 train 포함,
SAMPLE_KEY의 train/test 교집합 0. 메타데이터 점검 정상 종료.

아직 검증하지 않은 것: 전체 이미지 일관성, 생물학적 채널 순서, checkpoint 내부 epoch·가중치 호환성, 모델 runtime, 생물학적 control 주석.
따라서 **데이터 구성 조사와 재현 환경은 준비되었지만, 모델 생성 파이프라인의 실제 실행은 아직 검증하지 않았다.**

## 다음 단계 — 입력 검증과 파일럿 생성

1. 24개 입력 shape/dtype/경로/범위 확인 완료. 생물학적 채널 순서와 dose/timepoint를 추가 확인한다.
   이 작업과 checkpoint 다운로드 자체에는 GPU가 필요 없다.
2. GPU 서버에 모델 환경을 구성하고 checkpoint를 로딩한다. 원본 가중치와 config 호환성을 확인한다.
3. control을 보존한 5개 perturbation 파일럿을 작은 batch로 생성하고 VRAM과 실행 시간을 측정한다.
   GPU 필요 시점은 이 생성 실행부터다. 지금은 실행하지 않았다.
4. 변환 전 5채널 생성 배열을 보존하고, 공식 3채널 FID/KID와 후속 생물학적 평가를 구분한다.
   작은 파일럿 점수를 최종 연구 성능으로 해석하지 않는다.

## 근거

- [CellFlux 공식 코드](https://github.com/yuhui-zh15/CellFlux/tree/041c4c071056896316338872145cef164b07a5fc)
- [CellFlux 논문 §4.1, Appendix C/E](https://arxiv.org/html/2502.09775v2)
- [공식 평가 CSV와 embedding](https://huggingface.co/suyc21/CellFlux/tree/ac33c8d5d74b06062bb3de571ff14d47314eb27e/data/cpg0000)
- [IMPA 공식 코드](https://github.com/theislab/IMPA)
- [전처리 데이터 최신 레코드](https://zenodo.org/records/14618599)
- [Broad의 Cell Painting 채널 설명](https://broadinstitute.github.io/jump_hub/explanations/data_description.html)

## 12장 파일럿 실행 준비

처리군 10장과 DMSO 2장으로 실행 준비 및 가중치 로드 검증을 완료했다. 실제 GPU 생성은 아직 실행하지 않았다. 실행 방법과 한계는 [pilot_runtime/README.md](pilot_runtime/README.md)를 참고한다.

</details>
