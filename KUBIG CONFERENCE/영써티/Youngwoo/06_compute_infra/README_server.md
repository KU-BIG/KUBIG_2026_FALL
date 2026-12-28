# 학교 서버(고려대 AI 컴퓨팅 클러스터) 실행 안내

사전등록 부속 결정 A5·A6(`prereg/protocol_record.md`)대로 미국 기준 분포의 일부를 학교 서버에서 돌리는 절차다. 명령은 모두 복사해 그대로 붙여 넣는다.

- **인스턴스**(CPU 1, 메모리 3~4 GiB): 준비만 한다(저장소 받기, 자료 풀기, conda 환경 만들기, 결과 묶기). 계산은 하지 않는다.
- **잡**(CPU 8, 메모리 32 GiB): 계산한다. 잡은 리눅스 명령 하나를 한 번 실행한다. 명령은 아래에 적힌 것만 쓴다.
- 모든 파일은 볼륨 `/volume/marketregime/MR` 아래에 있다. 인스턴스와 잡이 같은 볼륨을 본다.
  - 저장소: `/volume/marketregime/MR/work`
  - conda 환경: `/volume/marketregime/MR/work/.condaenv` (파이썬은 `.condaenv/bin/python`)
  - 로그: `/volume/marketregime/MR/work/results/p8/logs/`
- 컴퓨터 이름은 **`SERVER8`**(잡 8코어/32 GiB)이다. 32코어 증설이 승인되면 **`SERVER32`**를 따로 재현 확인한 뒤에 쓴다(6번).
- `pipeline/`, `prereg/`는 고치지 않는다. 서버는 저장소를 **읽기만** 한다(push 하지 않는다). 결과는 zip으로 연구팀에 보낸다.
- **미국 결과를 열어 보지 않는다.** 판정 단계 전에는 `results/p8/dist/`의 csv를 열지 않는다. 로그에는 진행 상황만 나온다.

| 순서 | 어디서 | 할 일 | 시간 |
|---|---|---|---|
| 1 | GitHub 웹 | 개인 접근 토큰 만들기 | 5분 |
| 2 | 인스턴스 | 자료 zip 올리기 → 준비 명령 | 30분~1시간 (대부분 conda) |
| 3 | 잡 | 재현 확인 (`SERVER8`) | 1~2시간 (추정) |
| 4 | 잡 | 통과하면 BB-dm 판정 칸 + 보조 칸, 통과 못 하면 보조 칸만 | 아래 5번 |
| 5 | 인스턴스 | 결과 확인, zip 묶어 내려받기 | 몇 분 |

---

## 1. GitHub 개인 접근 토큰 만들기 (한 번만)

저장소 `maple5795/market_regime`은 비공개라 받을 때 토큰이 필요하다. **저장소 주인 계정(maple5795)으로 로그인해** 만든다.

1. github.com 오른쪽 위 프로필 사진 → **Settings**.
2. 왼쪽 메뉴 맨 아래 **Developer settings**.
3. **Personal access tokens** → **Fine-grained tokens** → **Generate new token**.
4. 칸을 이렇게 채운다.
   - **Token name**: `MR-server`
   - **Resource owner**: `maple5795` (목록에 없으면 로그인한 계정이 저장소 주인이 아니다. 주인에게 부탁한다.)
   - **Expiration**: **30 days**
   - **Repository access**: **Only select repositories** → `maple5795/market_regime` 하나만 고른다.
   - **Permissions** → **Repository permissions** → **Contents**: **Read-only**. 다른 권한은 건드리지 않는다(**Metadata: Read-only**는 저절로 붙는다).
5. 맨 아래 **Generate token** → 나온 토큰(`github_pat_…`)을 복사한다. 이 화면을 떠나면 다시 볼 수 없다.

> **토큰은 채팅·메신저·메일·파일 어디에도 적지 않는다.** 2번에서 인스턴스 터미널에 붙여 넣을 때만 쓴다(화면에 보이지 않고, 서버의 파일이나 git 설정에도 저장되지 않는다). 잃어버리면 지우고 새로 만든다. 30일이 지나면 저절로 못 쓰게 된다.

## 2. 인스턴스에서 준비 (한 번만)

### 2-1. 자료 zip 올리기 (247 MB)
1. 연구팀이 공유한 Google Drive 링크에서 `market_regime_data_v1.zip`(246,980,333 바이트)을 내 컴퓨터로 내려받는다.
2. 인스턴스의 VS Code에서 **터미널**(메뉴 Terminal → New Terminal)을 열고 폴더를 만든다.
   ```bash
   mkdir -p /volume/marketregime/MR
   ```
3. VS Code 메뉴 **File → Open Folder…** → `/volume/marketregime/MR` 를 연다.
4. 내려받은 zip을 VS Code 왼쪽 **탐색기**의 `MR` 폴더 안으로 끌어다 놓는다. 오른쪽 아래 업로드가 끝날 때까지 기다린다.
   - 파일 이름은 바꾸지 않는다: `/volume/marketregime/MR/market_regime_data_v1.zip`
   - zip은 준비 명령이 SHA-256(`b4702703…9276c`)을 확인한 뒤 푼다. 다르면 멈춘다.

### 2-2. 준비 명령
터미널에 아래 네 줄을 **한꺼번에** 붙여 넣는다. 토큰을 물으면 1번에서 복사한 토큰을 붙여 넣고 Enter (화면에 보이지 않는 것이 정상이다).
```bash
cd /volume/marketregime/MR && read -rsp "GitHub 토큰 (붙여 넣고 Enter, 화면에 안 보임): " MR_GH_TOKEN && echo && export MR_GH_TOKEN
[ -d work/.git ] || git -c credential.helper= -c "http.https://github.com/.extraHeader=Authorization: Basic $(printf 'x-access-token:%s' "$MR_GH_TOKEN" | base64 -w0)" clone https://github.com/maple5795/market_regime.git work
bash work/server/setup_server.sh
unset MR_GH_TOKEN
```
`setup_server.sh`가 하는 일 (이미 된 단계는 건너뛴다):
1. 폴더 `/volume/marketregime/MR`
2. 저장소 `work` (있으면 최신으로 받기, `git pull`)
3. 자료 zip 해시 확인 → 풀기 (`work/data/…`, `work/results/…`, `team/…`, `korea_data_factor.csv`)
4. conda 환경 `work/.condaenv` (`prereg/env_v1/environment_linux.yml`, 버전이 윈도와 같다). 20~40분 걸린다.
5. 입력 확인 (`verify_inputs.py`, `p8_us_run.py inputs`)

끝에 아래 두 가지가 보이면 준비가 끝났다.
- 버전 줄: `3.13.9 2.3.5 1.16.3 2.3.3 1.7.2 0.14.5 0.65.1 0.47.0 1.4.2`
- `준비 끝. 다음: README_server.md 3번 (재현 확인 잡).`

중간에 멈추면 원인을 고친 뒤 **같은 네 줄을 다시** 붙여 넣는다. 끝난 단계는 건너뛴다.

### 2-3. 나중에 저장소를 최신으로 받을 때
연구팀이 "서버에서 git pull 하라"고 하면 (예: 데스크톱이 `selection.json`을 올린 뒤):
```bash
bash /volume/marketregime/MR/work/server/setup_server.sh
```
토큰을 한 번 묻는다. 돌고 있는 잡이 있을 때는 하지 않는다(잡이 끝난 뒤나 잡과 잡 사이에 한다).

## 3. 잡 만들기 화면에 넣을 값

모든 잡에 같은 값을 쓰고, **실행 명령어**만 다르다.

| 칸 | 값 |
|---|---|
| 이미지 | `myaiocean/pytorch:2.1.2-cuda12.1-cudnn8-runtime` |
| CPU | `8` |
| 메모리 | `32` (GiB) |
| GPU | `0` |
| 볼륨 | `marketregime`, `/volume`, `marketregime` (인스턴스를 만들 때와 같은 세 값, 같은 순서) |
| 반복 | `1` |
| 실행 명령어 | 아래 잡 A·B·C 중 하나 |

**잡 A — 재현 확인 (맨 먼저, 한 번):**
```bash
bash /volume/marketregime/MR/work/server/job_verify.sh SERVER8 8
```
- 실제 계산과 같은 자원(CPU 8, 32 GiB), 같은 환경(`server/env_threads.sh`), 같은 스레드 옵션(`--threads-ref`)으로 돈다(A6).
- 결과: `results/verify_machine/SERVER8_<시각>.json`. 판정은 로그 끝의 `판정:` 줄이다(4번).
- 판정에 따라 다음 잡이 갈린다.
  - **통과(비트)** 또는 **통과(허용 오차)** → 잡 B, 그다음 잡 C
  - **불통과** → 잡 C만. 연구팀에 알린다(데스크톱이 BB-dm을 맡는다).

**잡 B — BB-dm 판정 칸 9칸 (621회 + 겹침 대조 8회):**
```bash
bash /volume/marketregime/MR/work/server/job_us_dist.sh BBdm 0-8 8
```
- 시작하기 전에 `work/results/p8/calib/selection.json`이 있어야 한다(데스크톱 보정이 끝나고 올린 뒤 2-3으로 받는다). 없으면 잡이 바로 멈춘다.
- 허용 오차 통과면 맨 먼저 겹침 대조 NV Sc1 rep 0~7(8회)이 돌고, 그다음 BB-dm 621회가 돈다. 겹침 대조 결과는 연구팀이 노트북 기준 값과 대조한다. 한도를 넘으면 이 서버의 판정 칸은 쓰지 않는다(A6).
- 재현 확인을 통과하지 않았으면 판정 칸은 시작하지 않고 멈춘다.

**잡 C — 보조 칸 BB·N × Sc1 (138회):**
```bash
bash /volume/marketregime/MR/work/server/job_us_dist.sh BB,N 0 8
```
- 재현 확인 결과와 상관없이 돌 수 있다.

**지켜야 할 것**
- **같은 칸을 쓰는 잡 두 개를 동시에 만들지 않는다.** 같은 결과 파일을 쓴다. 잡 B가 끝난 뒤 잡 C를 만든다. (B와 C는 칸이 달라 동시에 돌아도 되지만, 그러면 CPU 8개를 나눠 쓰게 되어 빨라지지 않는다.)
- 잡의 최대 실행 시간은 아직 모른다. 잡이 끝나거나 잘리면 **같은 실행 명령어로 잡을 다시 만든다.** 끝난 회차는 건너뛰고 이어서 돈다(회차가 끝날 때마다 저장된다). 잘릴 때 돌던 회차(최대 8개)만 다시 계산된다.
- 동시 회차 수(마지막 인자 `8`)는 잡 CPU 수와 같게 둔다(5번 근거). 바꾸라는 말이 없으면 그대로 둔다.

## 4. 결과 확인과 내려받기

### 4-1. 로그 보기 (인스턴스 터미널)
```bash
cd /volume/marketregime/MR/work && ls -lt results/p8/logs/ | head
```
- 재현 확인: `results/p8/logs/verify_SERVER8_<시각>.log`
  ```bash
  grep -E "판정|끝" results/p8/logs/verify_SERVER8_*.log | tail -3
  ```
- 분포: `results/p8/logs/dist_SERVER8_<gen>_s<scen>_<시각>.log`
  ```bash
  tail -5 "$(ls -t results/p8/logs/dist_SERVER8_*.log | head -1)"
  ```
  8회마다 `n/전체 done, 경과 h, ETA h` 한 줄이 나온다. 마지막 줄이 `### 끝 … (종료 코드 0)`이면 다 끝났다.
- 로그 맨 앞의 환경 부분(`== 환경 ==`)에 `PYTHON_CPU_COUNT=8`, `os.cpu_count 8`, `start method spawn`이 보여야 한다. 아니면 연구팀에 로그를 보낸다.
- `cpu model:` 줄(8c부터)이 재현 확인 잡과 같아야 한다(SERVER8: ds06 노드, Intel Xeon Gold 6348). 다르면 그 잡의 판정 칸 결과는 쓰지 않는다(A7). 잡 화면의 **노드 이름**도 잡마다 적어 둔다.
- **첫 잡 B(또는 C)의 첫 ETA 줄**을 연구팀에 알려 준다(이 서버의 실제 속도). `results/p8/dist/`의 csv는 열지 않는다.

### 4-2. 결과 묶기와 내려받기
잡이 돌고 있지 않을 때 인스턴스 터미널에서:
```bash
bash /volume/marketregime/MR/work/server/job_pack.sh SERVER8
```
- `/volume/marketregime/MR/results_us_SERVER8_<yyyyMMdd>.zip` 이 생기고 SHA-256이 출력된다. 담기는 것: `results/p8/dist`, `results/p8/calib`, `results/p8/time1`, `results/p8/logs`, `results/verify_machine/SERVER8_*`.
- VS Code 탐색기의 `MR` 폴더에서 그 zip을 **오른쪽 클릭 → Download…** 로 내 컴퓨터에 받는다.
- zip과 출력된 SHA-256 줄을 연구팀에 보낸다(메신저에 SHA-256 한 줄만 적는다. 토큰은 적지 않는다).
- 재현 확인이 끝난 직후에도 한 번 묶어 보낸다(재현 확인 기록 확인용). 잡 B의 처음 8회(겹침 대조)가 끝난 뒤 묶어 보내면, 연구팀이 BB-dm 621회가 끝나기 전에 겹침 대조를 미리 확인할 수 있다.

## 5. 동시 실행 수와 걸리는 시간 (근거)

- **권고: 동시 회차 8 (= 잡 CPU 8).** 리눅스 서버에서 직접 잴 수 없어 아래로 정했다. **첫 잡의 로그로 확인한다.**
  - 메모리: 미국 1회 최대 약 0.79 GB(노트북 `synth_mem`, 가상 미국 자료 전체 모드). 8회 동시 ≈ 6.3 GB + 주 프로세스 ≈ 7~8 GB로 32 GiB의 4분의 1이다. 메모리는 묶이지 않는다.
  - CPU: 1회 계산은 거의 CPU 하나를 쓴다. 잡에 허용된 CPU가 8개라 8보다 많이 돌리면 서로 기다리기만 한다. 노드에는 논리 코어 112개가 보이지만(`nproc` 112) 쓸 수 있는 것은 할당량 8개다. `server/env_threads.sh`가 파이썬·OpenMP가 보는 CPU 수를 8로 묶어 112개 스레드·프로세스가 생기지 않게 한다.
  - 로그 ETA가 회차당 너무 느리면(예: 8회 한 줄에 4시간 넘게) 연구팀에 알린다. CPU 제한으로 서로 막히는 경우 동시 회차 6을 시험한다.
- **걸리는 시간(추정):** 노트북(6코어 12스레드)이 미국 회차를 시간당 약 18회, 데스크톱이 약 40회 돈다. 서버 CPU 8개는 코어당 속도가 노트북보다 느린 편이라 시간당 **약 10~20회**로 본다.
  - 잡 B: 629회 → **약 30~60시간**
  - 잡 C: 138회 → **약 7~14시간**
  - 정확한 값은 첫 ETA 줄로 다시 계산한다. 잡 최대 시간이 이보다 짧으면 같은 잡을 여러 번 다시 만든다(3번).

## 6. 32코어 증설이 승인되면

컴퓨터 이름을 **`SERVER32`**로 따로 둔다. 재현 확인도 따로 한다(A6: 이름마다 재현 확인).

| 칸 | 값 |
|---|---|
| CPU | `32` |
| 메모리 | `128` (GiB) |
| 나머지 | 3번과 같다 |

1. 잡 A′ (재현 확인): `bash /volume/marketregime/MR/work/server/job_verify.sh SERVER32 32`
2. 통과하면 연구팀이 남은 칸을 알려 준다. 실행 명령어 꼴: `bash /volume/marketregime/MR/work/server/job_us_dist.sh <gen> <scen> 32 SERVER32 32`
3. 묶기: `bash /volume/marketregime/MR/work/server/job_pack.sh SERVER32`
- SERVER8 잡이 돌고 있는 칸과 같은 칸을 SERVER32로 돌리지 않는다.

## 7. 칸 단위로 나눠 돌리기 (부속 결정 A7, JHP 서버 SERVER8J)

BB-dm 9칸(칸 0~8)을 두 서버가 양쪽 끝에서 나눠 돈다. 칸 배정은 계획이며 고정이 아니다(A7).

| 컴퓨터 | 맡는 칸 | 잡 |
|---|---|---|
| SERVER8 (SJY 계정) | BB-dm 칸 0부터 **오름차순** | 지금 도는 `job_us_dist.sh BBdm 0-8 8` 그대로 (칸 0, 1, 2 … 순서로 돈다) |
| SERVER8J (JHP 계정) | BB-dm 칸 8부터 **내림차순** | 칸마다 잡 하나 (아래) |

- 1칸은 69회다. 서버 속도(시간당 약 7회)로 **1칸에 약 10시간**이 걸린다. SERVER8J의 첫 칸 잡은 겹침 대조 8회(약 1시간)가 먼저 돈다.
- **두 서버가 같은 칸을 동시에 돌지 않게 한다.** SERVER8이 들어갈 다음 칸을 SERVER8J가 이미 했거나 돌고 있으면, 연구팀이 정한 쪽의 잡을 지운다(잡 목록에서 삭제). 지운 잡은 끝난 회차까지 저장되어 있다.
- SERVER8 진행 칸은 로그의 `n/629 done`으로 안다: 겹침 대조 8회 뒤 69회마다 한 칸이다(8+69 = 77회에서 칸 0 끝, 146회에서 칸 1 끝, …).

### JHP: SERVER8J 잡 (잡 화면 값은 3번과 같다: 이미지 같음, CPU 8, 메모리 32, GPU 0, 볼륨 같음, 반복 1)
JHP의 볼륨이 `/volume/marketregime`이 아니면 명령의 그 부분만 바꾼다.

0. (끝났으면 건너뜀) 재현 확인:
```bash
bash /volume/marketregime/MR/work/server/job_verify.sh SERVER8J 8
```
   - 재현 확인이 끝난 뒤, 다음 잡을 만들기 전에 인스턴스 터미널에서 저장소를 최신으로 받는다(새 안내와 CPU 기록): `bash /volume/marketregime/MR/work/server/setup_server.sh`
   - 판정이 **불통과**면 아래 칸 잡을 만들지 않고 연구팀에 알린다(보조 칸만 돈다).
1. 칸 8 (첫 잡, 겹침 대조 8회가 먼저 돈다):
```bash
bash /volume/marketregime/MR/work/server/job_us_dist.sh BBdm 8 8 SERVER8J 8
```
2. 칸 8 잡이 `### 끝 … (종료 코드 0)`으로 끝나면 칸 7:
```bash
bash /volume/marketregime/MR/work/server/job_us_dist.sh BBdm 7 8 SERVER8J 8
```
3. 그다음 칸 6, 칸 5, … (연구팀이 멈추라고 할 때까지 한 칸씩 내려간다):
```bash
bash /volume/marketregime/MR/work/server/job_us_dist.sh BBdm 6 8 SERVER8J 8
```
```bash
bash /volume/marketregime/MR/work/server/job_us_dist.sh BBdm 5 8 SERVER8J 8
```
```bash
bash /volume/marketregime/MR/work/server/job_us_dist.sh BBdm 4 8 SERVER8J 8
```
- 인자 순서: `<생성기> <칸> <동시 회차 수> <컴퓨터 이름> <잡 CPU 수>`. 컴퓨터 이름 `SERVER8J`는 대소문자까지 재현 확인과 같아야 한다.
- 칸 잡이 중간에 잘리면 같은 명령으로 다시 만든다. 끝난 회차는 건너뛴다.
- 묶기(칸 하나가 끝날 때마다 보내면 좋다): `bash /volume/marketregime/MR/work/server/job_pack.sh SERVER8J` → `/volume/marketregime/MR/results_us_SERVER8J_<날짜>.zip` 을 내려받아 SHA-256 줄과 함께 연구팀에 보낸다.

### SJY: SERVER8을 칸 단위로 바꿀 때
지금 잡을 지운 뒤 같은 방식으로 칸 하나씩 오름차순으로 낸다(끝난 회차는 건너뛴다).
```bash
bash /volume/marketregime/MR/work/server/job_us_dist.sh BBdm 1 8
```
(칸 번호만 2, 3, …으로 바꾼다. 컴퓨터 이름과 CPU 수를 생략하면 SERVER8, 8이다.)

## 부록: 파일

| 파일 | 하는 일 |
|---|---|
| `server/setup_server.sh` | 인스턴스 준비(2번). 이미 된 단계는 건너뜀 |
| `server/env_threads.sh` | 잡 환경: `CPUS`(기본 8)로 `PYTHON_CPU_COUNT`, `OMP_THREAD_LIMIT`을 정하고 스레드 환경 변수를 비움. 재현 확인 잡과 분포 잡이 같은 파일을 씀 |
| `server/py/sitecustomize.py` | 작업자 프로세스 시작 방식을 spawn으로(윈도와 같게, fork + OpenMP 멈춤 방지) |
| `server/job_verify.sh` | 재현 확인 잡 (`verify_machine.py --threads-ref --machine SERVER8`) |
| `server/job_us_dist.sh` | 분포 잡 (`p8_us_run.py dist --go-us … --threads-ref`). 겹침 대조 자동, 이어 돌리기 |
| `server/job_pack.sh` | 결과 zip (경로 구분자 `/`, SHA-256 출력) |
| `prereg/env_v1/environment_linux.yml` | 리눅스 conda 환경 (윈도 `environment.yml`과 같은 버전, linux-64 빌드) |
