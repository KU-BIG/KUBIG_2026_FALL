# Ground-to-Satellite

MMLandmarks에서 CLIP ViT-L/14-336 backbone을 부분적으로 적응시켜 Ground → Satellite 검색(G2S) 성능을 개선하는 연구 코드입니다.

## 레포 구조

| 위치 | 내용 |
|---|---|
| `configs/base.yaml` | 공통 학습 레시피 (정본, 팀 합의로만 수정) |
| `configs/paths.example.yaml` | 경로 키 예시. `configs/paths.yaml`로 복사해서 사용 (git 제외) |
| `configs/test_targets.yaml` | test 평가 대상 run 목록 (팀 합의로만 수정) |
| `configs/train/` | 학습 run 설정 (실험 축 `tower`, `g_depth`, `s_depth`만) |
| `configs/analysis/` | 후속 분석 설정 (비교할 run 목록) |
| `g2s/` | 학습·평가·분석 공통 코드 (패키지 하나) |
| `g2s/analysis/` | 분석 모듈 (학습 결과를 바꾸는 코드 금지) |
| `korea/` | 한국 데이터 수집 (zero-shot 평가용) |
| `scripts/` | 실행 명령 (짧은 진입점, 로직은 `g2s/`) |
| `tests/` | 단위 테스트 (작은 CLIP, CPU) |
| `notebooks/` | 탐색용. 다른 코드가 import하지 않음. 출력 지우고 commit |
| `reports/` | 분석 결과 요약 (작은 CSV·PNG만) |
| `results.csv` | run 하나당 한 줄 (`scripts/add_result.py`로만 추가) |

## 설치

### 로컬 (Windows, PowerShell)

Python 3.11 권장 (고정 패키지가 설치되면 3.13도 가능). venv 또는 conda 중 하나를 씁니다.

```powershell
# venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 또는 conda
conda create -n g2s python=3.11 -y
conda activate g2s

$env:PYTHONUTF8 = "1"      # 한국어 Windows(cp949)에서 mmlandmarks 빌드가 인코딩 오류로 실패하는 경우
pip install -r requirements.txt
copy configs\paths.example.yaml configs\paths.yaml   # 로컬 경로로 수정
pytest tests -q
```

### Runpod Pod (Python 3.11)

```bash
mkdir -p /workspace/code && cd /workspace/code
git clone https://github.com/HyperAngle/Ground-to-Satellite.git <내이름 소문자>   # 예: byunggak
cd <내이름 소문자>
git checkout <내 브랜치>                             # Byunggak / Jungyong / Jiwoo
pip install -r requirements.txt
cp configs/paths.example.yaml configs/paths.yaml   # /workspace 기준이면 수정 불필요
pytest tests -q                                     # 작은 CLIP으로 1분 안에 끝나야 정상
```

`import cv2`가 libGL 오류로 실패하면 `apt-get update && apt-get install -y libgl1 libglib2.0-0`을 실행합니다.

데이터·체크포인트는 Pod 자체 디스크가 아니라 `/workspace` 아래에 둡니다.

## 실행

### 데이터 준비 (데이터 담당 1회, GPU 불필요)

```bash
bash scripts/fetch_data.sh train ground        # 원본 다운로드 (Pod/Linux 전용)
python scripts/prepare_data.py --verify         # 336 PNG 전처리 + 원본 파이프라인과 일치 확인
python scripts/build_manifests.py --seeds 427 428 429
```

### 학습·평가·분석·기록

```bash
python scripts/run_train.py --config configs/train/exp2_separate_g4s4.yaml --seed 427   # --debug: 짧은 확인 실행
python scripts/run_eval.py --run exp2_separate_g4s4_seed427 --split val                # test는 test_targets.yaml에 있는 run만
python scripts/run_analysis.py --config configs/analysis/complementarity_main.yaml
python scripts/add_result.py --run exp2_separate_g4s4_seed427
```

모든 실행 명령은 `--paths`(기본 `configs/paths.yaml`)를 받고, `run_train`·`run_eval`·`run_analysis`는 `--device {auto,cpu,cuda}`(기본 auto)를 받습니다.

run 이름은 `<설정 파일 이름>_seed<seed>`로 자동 생성됩니다 (예: `exp2_separate_g4s4_seed427`).

## 브랜치·PR 규칙

- 개인 브랜치: `Byunggak` / `Jungyong` / `Jiwoo`. 각자 본인 브랜치에만 push
- `main`에는 직접 push하지 않고 PR로만 합칩니다
- 매일 작업 시작 전 `git fetch origin && git merge origin/main`, 2~3일에 한 번 PR. 한 PR에는 한 가지 일만
- commit 메시지와 PR 제목: `<종류>: <무엇을>`, 종류 = `feat | fix | docs | exp | analysis | data | test`
  - 예: `feat: add separate tower branch`, `exp: add exp3 g4s2 config`
- PR 전에 `pytest tests -q`를 실행하고 결과를 PR 템플릿에 붙입니다

## run 결과 폴더 형식

```
<output_dir>/<run_name>/         # Pod에서는 /workspace/runs/<run_name>/
├── config.yaml                  # 합쳐진 최종 설정
├── meta.json                    # git commit, 라이브러리 버전, manifest hash, 학습 파라미터 수, 시간, VRAM
├── log_step.csv                 # step별: loss, lr, grad norm, clipping 여부
├── log_epoch.csv                # epoch별: train loss, val loss, val_mrr, trainprobe_mrr
├── probe_gradconflict.csv       # Shared run만: block별 G/S gradient cosine
├── ckpt_best.pt                 # val_mrr 최고 epoch
├── ckpt_last.pt                 # 마지막 epoch
├── val/
│   ├── emb_ground.npz  emb_satellite.npz  ranks.csv
├── test/                        # test_targets.yaml에 있는 run만
│   ├── metrics_official.json  retrieval_official.csv  ranks.csv
│   ├── emb_query_ground.npz  emb_gallery_satellite.npz
└── test_korea/                  # 형식은 test/와 같음
```

임베딩 파일 `emb_*.npz`

| key | 모양 | 설명 |
|---|---|---|
| `feat_head` | [N, 512] float16 | head 출력 (L2 정규화 전). 검색에 쓰는 임베딩 |
| `feat_clip` | [N, 768] float16 | head 이전 CLIP 공간 출력 (`visual_projection` 출력) |
| `landmark_id` | [N] int64 | 정답 landmark. gallery의 distractor는 −1 |
| `image_id` | [N] str | 원본 이미지 id |

순위 파일 `ranks.csv`

| 열 | 설명 |
|---|---|
| `query_image_id`, `landmark_id` | query |
| `rank_official` | 공식 정의의 순위 (distractor 제외) |
| `rank_full` | distractor를 포함한 전체 gallery 순위 |
| `top10_gallery_ids` | 상위 10개 gallery image id (공백 구분) |

분석 코드는 `g2s.artifacts.load_run("<run_name>")`으로 이 폴더만 읽습니다. 자세한 형식은 `g2s/artifacts.py` docstring에 있습니다.

## 공통 레시피

공통 레시피는 `configs/base.yaml`이 정본이며, 팀 전원 합의 없이 바꾸지 않습니다. run 설정에서 덮어쓸 수 있는 키는 `allow_override` 목록(현재 `backbone_lr`)뿐입니다.

## 설계 문서

설계 문서는 레포에 두지 않습니다 (각자 레포 옆 로컬 폴더에서 관리).
