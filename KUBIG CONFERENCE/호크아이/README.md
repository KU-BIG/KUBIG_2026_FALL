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
# 실행 위치: Runpod 원격 Bash. Network Volume 연결 확인 후 실행
findmnt -T /workspace
df -h /workspace
mkdir -p /workspace/code && cd /workspace/code
git clone https://github.com/HyperAngle/Ground-to-Satellite.git <내이름 소문자>   # 예: byunggak (기존 체크아웃이 있으면 생략)
cd <내이름 소문자>
git checkout <내 브랜치>                             # Byunggak / Jungyong / Jiwoo
bash scripts/setup_pod_env.sh                       # Pod를 켤 때마다 (컨테이너 디스크에 uv + Python 3.11.13 + requirements-lock.txt)
source /root/g2s_env.sh                             # 새 셸마다
python --version                                    # 3.11.13
test -f configs/paths.yaml || cp configs/paths.example.yaml configs/paths.yaml
python -m pytest tests -q
```

- 환경은 컨테이너 디스크(`/root/venv`)에 설치되므로 Pod를 Terminate하면 지워집니다. 새 Pod마다 `setup_pod_env.sh`를 다시 실행합니다.
- 공용 venv(`/workspace/venvs/g2s`)는 팀 전환이 끝날 때까지 대체 경로로 남습니다.
- 패키지는 `requirements-lock.txt`로만 설치하고 개인적으로 `pip install`하지 않습니다. 바꿀 때는 requirements 변경 PR이 팀에서 합의된 뒤에 적용합니다.
- import 오류가 있으면 팀 환경 담당자와 확인합니다.

wandb: 팀 계정이 생기기 전까지는 오프라인으로 실행하고, 나중에 올립니다. entity는 팀 계정 생성 후 갱신합니다.

```bash
export WANDB_MODE=offline
export WANDB_DIR=/workspace/logs/wandb_offline      # 오프라인 기록을 Volume 한곳에 모음
# 계정이 생긴 뒤 올리기 (키는 파일에 남기지 않고 그 셸의 환경 변수로만)
read -rs WANDB_API_KEY && export WANDB_API_KEY      # 입력은 화면·셸 기록에 남지 않음. wandb login은 키를 파일에 저장하므로 쓰지 않음
wandb sync /workspace/logs/wandb_offline/wandb/offline-run-*
```

데이터·체크포인트는 Pod 자체 디스크가 아니라 `/workspace` 아래에 둡니다.

## 실행

### 데이터 다운로드와 1,000장 시험 (GPU 불필요)

데이터 기본 주소는 **https://archive.compute.dtu.dk/files/public/projects/MMLandmarks** 입니다.
이전 `/downloads/` 경로는 사용하지 않습니다. 공식 서버의 실제 MD5 레코드는
`<32자리 MD5>  images_000`처럼 `.tar`가 없는 이름을 사용하므로,
검사기는 정확한 stem(`images_000`) 또는 정확한 파일명(`images_000.tar`)만 허용합니다.
MD5 값은 매번 배포 파일에서 읽고 다운로드한 **전체 tar**와 대조합니다.

규격은 첨부 소스의 학습 인터페이스와 Drive의
[guide_data.md](https://drive.google.com/file/d/1B7VCORSV6-CdyngghuJebq5PuoeM1Kkf/view),
[decision_log.md](https://drive.google.com/file/d/1ygaY9ytPukj55YimLrvqNov_sf7CQ5EC/view)를 따릅니다.
주소 교정은 데이터 경로·필터·변환 규격을 바꾸지 않습니다. `base.yaml`, requirements 및 학습/manifest 함수 계약은 유지합니다.
이 절은 기존 1,000장 시험 명령입니다. 전체 처리는 아래의 「전체 tar 순차 처리와 재개」 절을 따릅니다. 학습·manifest 생성은 자동 실행하지 않습니다.

#### 노트북과 Runpod 구분

| 실행 위치 | 하는 일 |
|---|---|
| Windows 노트북 PowerShell | 로컬 합성 데이터 테스트, 수정 코드 전송, SSH 연결 |
| 노트북 브라우저의 Runpod 콘솔 | EU-RO-1 CPU Pod와 Network Volume 연결 확인 |
| VS Code Remote - SSH의 원격 Bash | 실제 다운로드·MD5·전처리·B4 실행 |

여기서 노트북은 Windows 컴퓨터이며 Jupyter 셀이 아닙니다.
VS Code가 노트북 화면에 있어도 Remote - SSH 터미널 명령은 **Runpod에서** 실행됩니다.

#### 1. 노트북 PowerShell: 테스트와 코드 전달

```powershell
# 실행 위치: 노트북 PowerShell, 이 README가 있는 Ground-to-Satellite-main 폴더
# 현재 작업에서 만든 로컬 전용 환경 사용
$env:PYTHONUTF8 = "1"
$env:NO_ALBUMENTATIONS_UPDATE = "1"
..\.venv-data\Scripts\python.exe -m pytest tests -q
```

위 환경은 소스 폴더 옆 `.venv-data`에 있습니다. 별도 개발 환경을 이미 활성화했다면 `python -m pytest tests -q`를 사용합니다.
이번 수정은 로컬 소스 스냅샷에 적용됐으며 push하지 않았습니다. 기존 GitHub 브랜치를 clone하는 것만으로 이번 수정이 들어오지 않습니다.
팀의 `Jungyong` 체크아웃에 변경 파일을 반영하거나, 기존 파일과 섞이지 않게 새 폴더로 스냅샷을 전달합니다.
다음 `<...>` 값은 Runpod Connect 화면의 **직접 SSH/SCP** 주소·포트·개인 키 경로로 바꿉니다.

```powershell
# 실행 위치: 노트북 PowerShell, Ground-to-Satellite-main의 상위 폴더
# 같은 이름의 원격 폴더가 없는지 먼저 확인. 실패하면 다른 새 이름 사용
ssh -i <개인키경로> -p <SSH포트> root@<Pod주소> "test ! -e /workspace/code/jungyong-pilot && mkdir -p /workspace/code"
# 위 확인이 성공했을 때 실행
scp -i <개인키경로> -P <SSH포트> -r .\Ground-to-Satellite-main root@<Pod주소>:/workspace/code/jungyong-pilot
```

로컬 테스트로 생성된 `data/`, `raw_tmp/`, `__pycache__/`는 코드 전달 대상에서 제외해도 됩니다. 실제 데이터는 Pod에서 받습니다.

#### 2. Runpod 원격 Bash: Volume·환경·경로 확인

Runpod 콘솔에서 지정 Network Volume이 EU-RO-1 Pod의 `/workspace`에 연결됐는지 먼저 확인합니다.
`/workspace`라는 폴더가 존재한다는 사실만으로 영구 저장소라고 판단하지 않습니다.
마운트에서 보이는 전체 용량 외에 콘솔의 Volume 할당량·사용량도 확인합니다.

```bash
# 실행 위치: Runpod 원격 Bash
findmnt -T /workspace
df -h /workspace
test -x /workspace/venvs/g2s/bin/python
source /workspace/venvs/g2s/bin/activate
python --version
which python
cd /workspace/code/jungyong-pilot
test -f configs/paths.yaml || cp configs/paths.example.yaml configs/paths.yaml
cat configs/paths.yaml
```

Pod Python은 3.11을 사용합니다. `data_root`, `raw_tmp`, `hf_cache`는 `configs/paths.yaml`의 절대 경로로 읽습니다.
`HF_HOME`도 코드가 `hf_cache` 값으로 설정합니다. 기본 경로는 `/workspace/data`, `/workspace/raw_tmp`, `/workspace/cache/hf`입니다.
개인 경로 설정을 덮어쓰지 마세요.

#### 3. Runpod 원격 Bash: 접근 검사 → 첫 tar → 1,000장

```bash
# 실행 위치: Runpod 원격 Bash, 소스 루트
# CSV 6개와 첫 tar의 HEAD 응답 및 MD5 레코드 확인. tar 본문은 받지 않음
bash scripts/fetch_data.sh train ground --paths configs/paths.yaml --check-source

# 첫 tar와 해당 split의 공식 CSV 전체(text/라이선스 CSV 포함)를 다운로드
# tar MD5 확인 후 전체 tar 항목의 경로·종류 검사
bash scripts/fetch_data.sh train ground --paths configs/paths.yaml

# outdoor 1,000장 시험. 부족하면 최대 3개 tar까지 순차적으로 다운로드·처리
python scripts/prepare_data.py --paths configs/paths.yaml --split train --modality ground --limit 1000 --workers 2 --max-tars 3
```

각 단계가 성공한 뒤 다음 명령을 실행합니다. `--check-source` 성공은 전체 tar MD5 통과를 의미하지 않습니다.
`--fetch-only`(fetch_data.sh가 지정)는 첫 tar까지만 받고 전처리하지 않습니다.
다운로드가 중단되면 같은 명령으로 `.part` 파일부터 이어받습니다. 서버가 Range를 무시하면 처음부터 다시 받습니다.
MD5 불일치이면 해당 파일을 남기고 실패하므로 그 tar와 checksum을 확인한 뒤 해당 파일만 다시 받습니다.

`--limit`은 **기존 정상 캐시를 포함한 선택 수량**입니다(1~1,000).
같은 명령을 재실행해도 추가 1,000장을 만들지 않습니다. 실패 이미지는 실패로 기록하고 성공 수량으로 계산하지 않습니다.
`--max-tars`는 tar 수 상한이며, 처음 tar는 약 807MB입니다. 1,000장 제한이 다운로드 용량 제한은 아닙니다.
종료 코드 0은 명령의 해당 단계 완료, 1은 예외, 2는 이미지 부족·변환 실패·B4 불완전/실패입니다.
오프라인으로 이미 받은 CSV·tar·MD5만 쓰려면 `--offline`을 붙입니다.

#### 4. 데이터 처리 규칙과 결과 확인

- train/ground는 outdoor CSV의 ID만, train/satellite는 landmark별 CSV 목록의 마지막 ID만 사용합니다.
  query/ground·query/satellite·index/satellite는 해당 CSV 전체를 대상으로 하되 시험 수량 제한은 유지합니다.
- 모든 tar 항목을 먼저 검사합니다. `a/b/c/id.ext`가 아닌 구조, 경로 탈출, 링크, 특수 파일, 중복 ID는 거부합니다.
- 선택된 원본만 추출해 RGB → `INTER_LINEAR_EXACT` 336×336 → PNG(compress_level=6)로 저장합니다.
  ground의 `.jpg` 이름을 유지하며 JPEG로 재인코딩하지 않습니다.
- 임시 파일 후 원자적 교체를 사용하고, 재실행 시 PNG 디코딩·크기·모드와 원본/출력 해시·변환 버전을 확인합니다.
- 시험에서는 B4·재실행에 필요한 원본과 tar를 보존합니다. 전체 운영의 원본 삭제→완료 기록 단계는 아직 실행하지 않습니다.
  부분 처리 tar를 전체 완료로 기록하지 않습니다. 이는 1,000장 시험을 위한 보류이며 Drive의 전체 처리 규칙을 대체하지 않습니다.

기본 YAML 경로에서 결과는 다음 위치에 저장됩니다.

| 위치 | 내용 |
|---|---|
| `/workspace/data/train/ground/a/b/c/id.jpg` | RGB 336 PNG |
| `/workspace/data/train/*.csv` | 공식 CSV 원본 그대로 |
| `/workspace/raw_tmp/pilot/train/ground/` | tar·MD5·`originals/`의 선택된 원본 |
| `/workspace/data/_reports/pilot/train/ground/` | 시험 전용 보고서 |

시험 보고서는 기존 `data/_reports/` 바로 아래의 전체 보고서를 덮어쓰지 않습니다.
`source_check.json`은 접근 검사, `md5_check.txt`는 실제 tar MD5 통과 기록,
`preprocess_report.json`은 expected/selected/written/skipped/failed·실패 ID·출력 바이트·원본 보존 바이트·버전·완료 시각입니다.
`done_tars.txt`는 시험이므로 비워 두고 `full_dataset_complete=false`로 남깁니다.
`expected`는 요청한 시험 수량이며 전체 데이터 수량은 `eligible_in_full_csv`로 구분합니다.
같은 split/modality의 보고서는 최신 실행 기준으로 갱신됩니다.

```bash
# 실행 위치: Runpod 원격 Bash. YAML에서 경로를 읽어 보고서 출력
python -c 'import pathlib,yaml; p=yaml.safe_load(open("configs/paths.yaml")); print((pathlib.Path(p["data_root"])/"_reports/pilot/train/ground/preprocess_report.json").read_text())'

# 실제 원본을 보존한 상태에서 공식 train/val transform 텐서 비교
python scripts/prepare_data.py --paths configs/paths.yaml --limit 1000 --workers 2 --max-tars 3 --offline --verify
```

B4는 공식 `get_transforms`를 import하고 같은 seed로 `torch.equal`을 확인합니다.
실제 이미지 300장 이상과 grayscale/CMYK/palette PNG/small/extreme aspect가 모두 있어야 캐시를 승인합니다.
여기서 small은 짧은 변 336 미만, extreme aspect는 긴 변/짧은 변 4 이상으로 집계합니다.
희귀 유형이 없으면 텐서가 같아도 `failed_or_incomplete`입니다. 합성 테스트를 실제 B4 통과로 해석하지 않습니다.
캐시 불일치 시 학습에 사용하지 않고 원본 파이프라인을 검토합니다.
새 버전은 OS 잠금을 사용하므로 강제 종료 뒤에도 자동 해제됩니다. `.data-pilot.lock` 파일이 남는 것은 정상이며 삭제하지 않습니다.
공유 raw_tmp 전체를 지우지 마세요. 전체 용량·Volume 확장 여부는 실제 데이터 실측 후 결정합니다.
manifest 생성과 학습 Dataset의 구현은 후속 단계입니다.

#### 확인한 범위 (2026-11-16)

- 로컬 실시간 네트워크 검사: train CSV 6개와 첫 tar HEAD 모두 HTTP 200, 공식 MD5 읽기 성공.
  tar의 첫 64KB Range 요청은 HTTP 206, 첫 항목은 `0/0/0/00001b19fbcbbd9d.jpg`.
  이는 첫 항목 확인이며 전체 tar 구조·무결성 검증은 아님.
- 구현한 다운로드 함수로 실제 outdoor CSV(4,504,456 bytes)와 MD5 파일 다운로드 성공.
  CSV 파싱 결과 outdoor ID 259,451개. 첫 tar의 공개 MD5는 `d681abc2e85ff72c835f073af0bbe87b`.
- `[tested-small]` Windows CPU / Python 3.13.9, `python -m pytest tests -q`:
  **200 passed, 4 skipped**, 76.59초. 데이터 테스트 29개 포함.
  합성 1,003장 중 1,000장 제한, 필터, 재실행, 멀티프로세스, 중단 복구, MD5 형식·불일치,
  tar 안전성, HTTP 이어받기·404, 공식 변환 비교를 확인.
- `[tested-small]` 임시 합성 tar의 실제 CLI 실행(`--offline --limit 2 --workers 1 --max-tars 1`):
  종료 코드 0, written=2, failed=0. Python 3.11 문법 및 Bash 문법 검사도 통과.
- `[unverified]` Runpod 접속, tar 전체 다운로드/실제 MD5 대조, 실제 1,000장 처리·용량, 실제 B4는 미실행.
  기존 실제 가중치 테스트 4개는 기본 설정대로 skip. 경고 2건(bottleneck 버전, torch.jit.script 폐기 예정)은 테스트 실패가 아님.

### 학습·평가·분석·기록

```bash
python scripts/run_train.py --config configs/train/exp2_separate_g4s4.yaml --seed 427   # --debug: 짧은 확인 실행
python scripts/run_eval.py --run exp2_separate_g4s4_seed427 --split val                # test는 test_targets.yaml에 있는 run만
python scripts/run_analysis.py --config configs/analysis/stats_exp2val.yaml --device cpu   # split: test 설정은 runs가 모두 test_targets.yaml에 있어야 실행됨. --force: 같은 태그 결과를 지우고 다시 씀
python scripts/add_result.py --run exp2_separate_g4s4_seed427 --owner <이름>             # 학습 후 1회, test 평가 후 1회 (빈 칸만 채움)
```

모든 실행 명령은 `--paths`(기본 `configs/paths.yaml`)를 받고, `run_train`·`run_eval`·`run_analysis`는 `--device {auto,cpu,cuda}`(기본 auto)를 받습니다.

run 이름은 `<설정 파일 이름>_seed<seed>`로 자동 생성됩니다 (예: `exp2_separate_g4s4_seed427`).

### 긴 run 실행 (Pod)

터미널이 끊겨도 계속 돌도록 `nohup`으로 띄웁니다. 로그 첫 부분에 GPU 종류와 커밋을 남깁니다.

```bash
source /root/g2s_env.sh
export WANDB_MODE=offline WANDB_DIR=/workspace/logs/wandb_offline   # 팀 계정 생성 전까지
mkdir -p /workspace/logs
run_log="/workspace/logs/<설정>_seed<seed>-$(date +%Y%m%d-%H%M%S).log"
{ nvidia-smi -L; git rev-parse HEAD; } > "$run_log" 2>&1
nohup python -u scripts/run_train.py --config configs/train/<설정>.yaml --seed <seed> --device cuda \
  >> "$run_log" 2>&1 < /dev/null &
tail -f "$run_log"                                        # Ctrl+C로 닫아도 학습은 계속됨
wc -l /workspace/runs/<설정>_seed<seed>/log_step.csv      # 진행 확인 (헤더 1줄 + 지난 step 수)
```

## 브랜치·PR 규칙

- 개인 브랜치: `Byunggak` / `Jungyong` / `Jiwoo`. 각자 본인 브랜치에만 push
- `main`에는 직접 push하지 않고 PR로만 합칩니다
- 매일 작업 시작 전 `git fetch origin && git merge origin/main`, 2~3일에 한 번 PR. 한 PR에는 한 가지 일만
- commit 메시지와 PR 제목: `<종류>: <무엇을>`, 종류 = `feat | fix | docs | exp | analysis | data | test`
  - 예: `feat: add separate tower branch`, `exp: add exp3 g4s2 config`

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

### 전체 tar 순차 처리와 재개 (2026-11-16 추가)

아래는 새 `--full` 모드입니다. 위의 1,000장 pilot 명령은 그대로 유지됩니다.
Python 로직은 `g2s/data.py`, 명령 진입점은 `scripts/prepare_data.py`입니다.
이 코드는 다운로드·전처리까지만 수행합니다. 학습과 manifest 생성은 실행하지 않습니다.

- tar 다운로드(중단 시 `.part` 이어받기) → 공식 MD5 → 모든 항목 경로 검사 → CSV 필터 → 변환 순서입니다.
- tar 전체 선택분의 변환 성공과 B4 원본 보존을 확인한 뒤 복구용 journal을 원자적으로 저장합니다.
  해당 tar의 `raw_tmp/full/<split>/<modality>/images_NNN`만 정리하고 완료 기록을 남깁니다.
  정리 도중 중단돼도 journal로 출력 해시를 검사한 뒤 남은 정리를 마칩니다.
- `--max-tars 1`은 **이번 실행에서 새로 처리할 tar 최대 1개**입니다. 재실행하면 다음 tar로 진행합니다.
  pilot의 `--max-tars`(처음 N개 탐색)와 다릅니다. `--limit`과 `--full`은 함께 사용할 수 없습니다.
- `--max-tars`를 생략하면 해당 split/modality의 남은 모든 tar를 처리합니다.
- 완료 tar는 재다운로드하지 않고 출력 PNG의 SHA256·디코딩을 검사해 건너뜁니다.
  재개 시 완료 출력 전체를 읽으므로 데이터가 많아지면 검증에 시간이 걸립니다.
- 기존 pilot tar와 receipt는 재사용하되 삭제하지 않습니다. pilot 원본과 보고서는 보존됩니다.
- 변환 실패·MD5 불일치·구조 변경은 중단하며 완료로 기록하지 않습니다.
  출력 손상 또는 CSV/변환 라이브러리 버전 변경도 멈춥니다. journal을 임의로 지워 우회하지 마세요.
- OS 파일 잠금은 Ctrl+C·강제 종료 시 해제됩니다. `.data-pilot.lock` 파일이 남는 것은 정상입니다.
  잠금 파일을 지우지 않습니다. 이전 ZIP의 구버전 프로세스와 동시에 실행하지 마세요.
- 기본 여유 공간 하한은 5 GiB입니다. tar 다운로드 전과 추출 전 예상 공간을 검사합니다.
  디스크의 free 값과 별도로 Runpod 콘솔의 Network Volume 할당량도 확인하세요.

#### B4 원본 보존

`data_root/_reports/b4_samples/<split>/<modality>/originals/`에 원본 바이트를 보존합니다.
`b4_samples.json`에는 원본/PNG 경로·SHA256·출처 tar/MD5·실험 대상 여부·이미지 유형을 기록합니다.
각 split/modality에서 일반 실험 표본 300장과 각 특수 유형을 최소 10장까지 수집하는 방식입니다.
표본끼리 겹칠 수 있으며 발견되는 만큼만 보존합니다. 모든 희귀 원본을 무제한 저장하지 않습니다.

모든 tar 이미지의 헤더를 검사하므로 outdoor/lastsat 필터 밖에서 발견된 CMYK·흑백·팔레트 PNG도
B4 표본으로 보존할 수 있습니다. 이런 표본의 변환본은 `_reports/b4_samples/.../converted/`에만 두고
실험 이미지 경로에는 추가하지 않습니다. 파일 확장자가 아니라 PIL 이미지 모드·형식으로 판별합니다.
작은 이미지와 극단적 종횡비도 함께 수집합니다. 보존 표본은 B4 실행 후에도 자동 삭제하지 않습니다.

전체 B4는 모달리티별 공식 transform을 적용하고 결과를 합칩니다. 실제 표본 300장 이상,
다섯 유형 전부, ground/satellite 모두 비교, train/val 텐서 완전 일치여야 `cache_approved=true`입니다.
원본 유형이 실제 데이터에 없으면 계속 미승인입니다. 합성 이미지로 실제 B4 공백을 메우지 않습니다.
새 전처리 실행은 이전 승인을 무효화하므로 마지막 전처리 이후 B4를 다시 실행합니다.

#### 1. 노트북 PowerShell — 새 코드 ZIP 전송

배포 파일 `g2s_full_code_20261116.zip`은 코드만 담고 개인 `configs/paths.yaml`은 제외합니다.
아래 예시의 주소와 포트에는 **현재 Pod의 Connect → SSH over exposed TCP** 값을 넣습니다.
Pod를 다시 시작하면 값이 바뀔 수 있습니다. SSH 인증이 실패하면 먼저 접속을 복구해야 합니다.

```powershell
Set-Location C:\Users\User\Documents\ChatGPT\G2S
$podAddress = Read-Host 'Runpod Connect에 표시된 IP'
$podPort = Read-Host 'Runpod Connect에 표시된 SSH 포트'
scp -i "$env:USERPROFILE\.ssh\g2s_runpod" -P $podPort .\g2s_full_code_20261116.zip "root@${podAddress}:/workspace/g2s_full_code_20261116.zip"
```

#### 2. Runpod 웹 터미널 또는 SSH Bash — 준비

Windows의 `PS C:\...>` 창에는 다음 Linux 명령을 입력하지 않습니다.
Runpod Connect → Open web terminal로 열면 Runpod에서 실행됩니다.
먼저 콘솔 Volumes 탭에서 KUBIG-g2s Network Volume 연결을 확인합니다.

```bash
findmnt -T /workspace
df -h /workspace
source /workspace/venvs/g2s/bin/activate
python --version
python - <<'PY'
from pathlib import Path
import zipfile
out = Path('/workspace/code/jungyong-full-20261116')
if out.exists():
    raise SystemExit('폴더가 이미 있습니다. 기존 코드를 확인한 뒤 아래 cd 단계부터 진행하세요.')
with zipfile.ZipFile('/workspace/g2s_full_code_20261116.zip') as archive:
    archive.extractall(out)
PY
cd /workspace/code/jungyong-full-20261116
cp -n /workspace/code/jungyong-pilot-20261116/configs/paths.yaml configs/paths.yaml
cat configs/paths.yaml
python scripts/prepare_data.py --help
```

`cp`가 실패하면 경로 파일부터 확인합니다. 가상환경 패키지는 추가 설치하지 않습니다.
Bash 명령은 한 단계씩 실행하고 오류가 나면 그 단계에서 멈춥니다.

#### 3. Runpod Bash — 먼저 소수 tar로 시험

```bash
# 지상 tar 최대 1개를 끝까지 처리. 1,000장 제한이 아님
python scripts/prepare_data.py --full --split train --modality ground --max-tars 1 --workers 2

# 위성 tar 최대 1개
python scripts/prepare_data.py --full --split index --modality satellite --max-tars 1 --workers 2

# 다운로드 없이 보존 표본만 B4 비교
python scripts/prepare_data.py --full --verify-only
```

소수 tar 처리는 `limited_complete`와 종료 코드 0이 정상입니다.
B4는 유형 부족으로 종료 코드 2가 나올 수 있습니다. `mismatches=[]`인 유형 부족과
실제 텐서 불일치를 구분하세요. 불일치가 있으면 확장하지 않고 팀에 공유합니다.

```bash
# YAML에 지정한 보고서 경로를 사용해 결과 확인
python - <<'PY'
import json
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path('configs/paths.yaml').read_text())
r = Path(cfg['data_root']) / '_reports'
for name in ('preprocess_report.json', 'verify_b4.json', 'done_tars.txt'):
    print('\n' + name)
    print((r / name).read_text())
samples = json.loads((r / 'b4_samples.json').read_text())
print('보존 표본 수:', len(samples))
print('유형별 표본 수:', {c: sum(c in s['categories'] for s in samples.values())
      for c in ('cmyk', 'grayscale', 'palette_png', 'small', 'extreme_aspect')})
PY
```

확인 항목은 `failed_ids=[]`, 처리 수·바이트 증가, `done_tars.txt`의
`train/ground/images_000.tar` 같은 분리된 이름, B4 원본 파일 존재입니다.
`raw_tmp/full`의 완료 shard 폴더는 없어지고 pilot 폴더는 남아 있어야 합니다.

중단 복구 시험은 다음 명령을 실행하고 다운로드나 변환 중 Ctrl+C를 한 번 누른 뒤,
프로세스가 종료되어 프롬프트가 돌아오면 같은 명령을 다시 실행합니다.

```bash
python scripts/prepare_data.py --full --split train --modality ground --max-tars 1 --workers 2
```

중단 전에 이미 tar가 완료됐다면 재실행은 그 다음 tar를 처리합니다.
정상 파일은 receipt 검증 후 건너뛰고 미완료 tar만 마칩니다. done 기록은 중복되지 않습니다.
Pod Stop은 실행도 멈춥니다. 재시작 후 환경 활성화·cd·같은 명령 순서로 재개합니다.

#### 4. Runpod Bash — 소수 tar 결과 확인 후 전체 확장

다음 블록은 실제 대량 다운로드를 시작합니다. 소수 tar 결과와 Volume 여유를 확인한 뒤 실행합니다.
이번 코드 작성 작업에서는 이 명령을 원격 실행하지 않았습니다.

```bash
(
set -e
python scripts/prepare_data.py --full --split train --modality ground --workers 2
python scripts/prepare_data.py --full --split train --modality satellite --workers 2
python scripts/prepare_data.py --full --split query --modality ground --workers 2
python scripts/prepare_data.py --full --split query --modality satellite --workers 2
python scripts/prepare_data.py --full --split index --modality satellite --workers 2
python scripts/prepare_data.py --full --verify-only
)
```

`set -e`는 실패하면 후속 그룹 다운로드를 멈추게 합니다. 중단 후 같은 블록을 다시 실행해도
완료 tar는 출력 검증 후 건너뜁니다. 노트북을 닫아도 계속 처리하려면 서버에 이미 설치된
`tmux`가 있는지 `command -v tmux`로 확인하고 `tmux new -s g2s-full` 안에서 실행합니다.
분리는 Ctrl+B 다음 D, 재접속은 `tmux attach -t g2s-full`입니다. Pod Stop 중에는 계속 실행되지 않습니다.

완료 판단은 다섯 그룹의 CSV ID가 빠짐없이 처리되어 `full_dataset_complete=true`,
실패 0, 별도 B4 `cache_approved=true`를 함께 보는 것입니다.
전체 전처리 완료와 학습용 캐시 승인은 별개이며 B4 승인 전에 학습에 사용하지 않습니다.
`full_state.json`은 재개 기준 원본이고 나머지 텍스트 보고서는 그 상태를 요약합니다.
보고서의 written/skipped는 완료 shard에서 처음 확정된 변환 결과의 누계입니다.
미완료 shard의 중간 출력은 그 shard가 완료될 때 누계에 반영됩니다.

#### 이번 전체 처리 구현의 검증 상태

- `[tested-small]` Windows CPU에서 `python -m pytest Ground-to-Satellite-main/tests -q --basetemp=.test-suite-full` 실행.
  **210 passed, 4 skipped**, 105.55초. 데이터 테스트 39개 포함.
- tar 수 제한, 중단/재개, 정리 직전 중단 복구, 완료 tar 재다운로드 방지, 출력 손상 감지,
  last-satellite 선택, pilot receipt 재사용, 희귀 유형 보존, 변환 실패 시 원본 유지,
  공간 부족·CSV 변경 중단, 실제 CLI 오프라인 실행을 작은 로컬 tar로 확인했습니다.
- Python 3.11 문법 검사 통과. 실제 가중치 테스트 4개는 기존 조건에 따라 skip했습니다.
- Windows의 긴 임시 경로 문제를 피하려고 테스트 전용 `--basetemp`를 사용했습니다.
- `[unverified]` 이번 전체 모드의 Runpod 실제 tar 시험과 대량 처리, 실제 B4 최종 승인은 아직 실행하지 않았습니다.
  앞선 pilot의 실제 결과와 이번 전체 모드 로컬 테스트를 구분합니다.

### 4단계 — 고정 manifest 생성과 T17·T22

Runpod CPU Pod에서 개인 `configs/paths.yaml`이 있는 코드 폴더로 이동해 실행합니다.
공식 `MMLDataset`에서 train/val landmark와 이미지 ID를 읽습니다. 이 단계는 CSV만 읽으므로
B4 판정과 독립적으로 진행할 수 있습니다. PNG 캐시를 사용하는 학습은 B4 판정이 확정된 뒤 진행합니다.

```bash
/workspace/venvs/g2s/bin/python scripts/build_manifests.py --seeds 427 428 429
# 기본 paths.yaml인 경우
cat /workspace/manifests/manifest_report.json
cd /workspace/manifests && sha256sum -c SHA256SUMS
```

- `manifest_dir`에 seed별 최신 위성 기준 학습 Parquet 3개와 공통 `val.parquet`,
  `train_probe.parquet`, `manifest_report.json`, `SHA256SUMS`를 씁니다.
- **T17의 manifest 항목**은 두 번 독립 생성한 Parquet의 SHA256을 비교합니다.
  **T22**는 실제 저장한 Parquet를 다시 열어 seed별 모든 학습 배치의 landmark 중복을 검사합니다.
  T17의 worker 0 대 4 텐서 비교는 5단계의 학습용 Dataset 구현과 함께 검증합니다.
- 생성 결과는 읽기 전용으로 두고, 내용이 다른 기존 파일을 덮어쓰지 않습니다.
  생성 결과를 비교하려면 별도 `paths.yaml`에서 다른 `manifest_dir`를 지정합니다.
- 보고서에 실제 train/val landmark 수, `steps_per_epoch`, 설정값과 해시를 남깁니다.
  ZIP 사본에 Git 이력이 없으면 `git_commit`은 `unknown`이고 `generator_sha256`으로 코드 파일을 식별합니다.
  정식 인계용 생성은 팀 Git 체크아웃에서 수행해 생성 커밋을 기록합니다.

### 5단계 — 학습용 Dataset과 T17 worker 검증

학습용 Dataset은 manifest의 위치 순서대로 이미지 쌍을 읽습니다. 공식 transform에
지상은 `aug_seed`, 위성은 `aug_seed + 1`을 샘플마다 적용합니다.
학습에는 train transform을 쓰고 val·train-probe에는 val transform을 씁니다.

Runpod CPU Pod에서 프로젝트 코드 폴더로 이동한 뒤 기존 manifest를 검사합니다.
아래 예시는 4단계에서 만든 별도 확인용 경로를 사용합니다.

```bash
(cd /workspace/manifests-jungyong-check && sha256sum -c SHA256SUMS)
/workspace/venvs/g2s/bin/python scripts/verify_dataset_t17.py \
  --paths configs/paths.manifest-check.yaml --seeds 427 428 429 --samples-per-manifest 16
```

seed별 학습 manifest와 val·train-probe에서 각각 고정된 16행을 읽어 총 80쌍을 확인합니다.
worker 0개와 4개 결과에서 지상·위성 텐서 및 landmark ID가 전부 일치하면
`T17 worker tensor equality passed`가 출력됩니다. 이 검사는 기존 manifest와 이미지를
읽기만 하며, 학습이나 B4 판정을 실행하지 않습니다.
