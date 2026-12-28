# 미국 확증 실행 안내 (데스크톱 단독 + 연구팀 노트북)

사전등록 부속 결정 A5(`prereg\protocol_record.md`)대로 미국 기준 분포를 돌리는 절차다. 명령은 모두 **PowerShell**에서 한 줄씩 복사해 실행한다.

- 데스크톱 경로는 **`C:\MR\work`** 로 쓴다. 다른 곳이면 `cd` 줄만 바꾼다. 저장소 폴더 이름은 반드시 `work`다.
- **JHP는 미국 계산에 쓰지 않는다.** 판정 칸은 데스크톱(DESKTOP, 재현 확인 통과(허용 오차)), 연구팀 노트북(REF-5600H, 기준), 그리고 재현 확인을 통과한 학교 서버(SERVER8 등, 부속 결정 A6, `README_server.md`)만 돈다.
- `pipeline\`, `prereg\`는 고치지 않는다. 저장소에 올리는 미국 결과는 `results\p8\us\targets.json`(노트북이 올림)과 `results\p8\calib\selection.json`(데스크톱이 올림) 둘뿐이다. 그 밖의 결과는 zip으로 연구팀에 보낸다.
- **미국 결과를 열어 보지 않는다.** 판정 단계 전에는 `results\p8\dist\`의 csv를 열지 않는다. 화면에는 진행 상황만 나온다.

| 순서 | 컴퓨터 | 할 일 | 시간 |
|---|---|---|---|
| 0 | 노트북 | 미국 점추정치 → `targets.json` 커밋 (끝남) | — |
| 1 | 데스크톱 | 보정 7,200회 → `selection.json` 커밋·push | 약 3~6시간 |
| 2 | 노트북 | 겹침 대조 기준 회차 NV Sc1 rep 0~7 | 약 40분 |
| 3 | 데스크톱 | 판정 칸 NV × 시나리오 0~8, 621회(겹침 대조 8회 포함, 먼저 돈다) | 약 16시간 |
| 3′ | 학교 서버 | 재현 확인 → (통과하면) BB-dm 9칸 621회 + 겹침 대조 8회 → 보조 BB·N 138회 (`README_server.md`) | 서버 사정에 따름 |
| 4 | 데스크톱 → 연구팀 | 결과 zip 보내기 | 몇 분 |

2, 3, 3′은 서로 기다리지 않는다. 회차마다 시드가 정해져 있고, 결과는 연구팀이 합칠 때만 만난다. 칸 배정은 계획이며 고정이 아니다(A2). 실제로 돈 컴퓨터는 결과 행에 남는다.

---

## 시작 전 확인 (데스크톱, 한 번만)
```powershell
cd C:\MR\work
git pull
.\.condaenv\python.exe -c "import numpy, pandas, sklearn, numba; print(numpy.__version__, pandas.__version__, sklearn.__version__, numba.__version__)"
Get-ChildItem results\verify_machine\DESKTOP_*
Test-Path data\us\hks\hks_anomaly_map.csv
systeminfo | Select-String "메모리|Memory"
```
- 버전 줄이 `2.3.5 2.3.3 1.7.2 0.65.1`이어야 한다.
- `results\verify_machine\`에 `DESKTOP_20261223_185615_rejudge_20261223_193613.json`이 있어야 한다. 한국 실행 때의 재현 확인 기록이다. 없으면 한국 실행 폴더에서 이 폴더를 그대로 복사해 온다. 그래도 없으면 연구팀에 알린다.
- `Test-Path`가 `True`여야 한다(미국 자료). `False`면 `market_regime_data_v1.zip`을 `C:\MR`에 다시 푼다(README_team.md 3절).
- `systeminfo` 줄의 "총 실제 메모리(Total Physical Memory)"를 보고 아래 표에서 `--workers`를 고른다.

| 총 실제 메모리 | 보정 `--workers` | 기준 분포 `--workers` |
|---|---|---|
| 8 GB | 8 | 3 |
| 12 GB | 12 | 6 |
| **16 GB 이상** | **12** | **8** |

- 근거: 가상 자료(미국 크기: 팩터 50, 11,162거래일)로 잰 회차 1개의 최대 메모리는 기준 분포 0.79 GB, 보정 0.17 GB다(연구팀 노트북, 2026-12-25). 회차당 1.0 GB와 운영체제 몫 약 4 GB를 잡았다. 16 GB 이상이면 메모리가 아니라 CPU가 한계라서, 한국 실행에서 가장 빨랐던 8(기준 분포)과 12(보정)를 쓴다.
- 실행 중 작업 관리자에서 메모리 사용이 90%를 넘으면 창을 닫고 `--workers`를 줄여 같은 명령을 다시 실행한다. 끝난 회차는 남는다.

절전을 끈다(전원 연결 기준. 끝나면 되돌린다).
```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```

## 데스크톱 1단계: 보정 (약 3~6시간)
```powershell
cd C:\MR\work
git pull
$env:PYTHONIOENCODING="utf-8"
.\.condaenv\python.exe code\p8_us_run.py inputs
.\.condaenv\python.exe -W ignore code\p8_us_run.py calib --go-us --threads-ref --machine DESKTOP --workers 12
.\.condaenv\python.exe -W ignore code\p8_us_run.py select --go-us
git add results/p8/calib/selection.json
git commit -m "8: 미국 보정 선택점 (DESKTOP)"
git push
```
- `inputs`의 마지막 두 줄이 `→ 통과`와 `고정 코드·입력 전체(verify_inputs): 통과`여야 한다. `불통과`면 멈추고 화면을 연구팀에 보낸다. (`calib`, `select`도 시작할 때 같은 확인을 한다.)
- `git pull`로 받은 `results\p8\us\targets.json`(노트북이 만든 보정 목표)을 읽는다. 데스크톱은 미국 점추정치를 계산하지 않는다.
- 진행 상황이 200회마다 한 줄(`n/7200 (분, ETA 분)`) 나온다. 끝나면 생성기마다 `선택 NV: SR …, η₀ …, gap_to_second …` 한 줄씩만 나온다. 그 네 줄을 연구팀에 보낸다.
- `select`는 보정 끝에 자동으로 한 선택을 한 번 더 하는 것이다(같은 결과). 보정이 중간에 멈췄다가 다시 돌린 경우에도 이 줄로 선택을 확정한다.
- `git commit`에서 "Please tell me who you are"가 나오면 `git config user.name "DESKTOP"`과 `git config user.email "<연구팀이 정한 주소>"`를 한 번 넣고 commit을 다시 한다.
- `git push`가 거부되면(저장소 쓰기 권한) `results\p8\calib\selection.json` 파일을 연구팀에 보낸다.

## 노트북: 겹침 대조 기준 회차 8회 (약 40분)
연구팀 노트북(REF-5600H)의 `work` 폴더에서 한다. 데스크톱 1단계의 `selection.json`이 push된 뒤에 한다.
```powershell
git pull
$env:PYTHONIOENCODING="utf-8"
.\.condaenv\python.exe -W ignore code\p8_us_run.py dist --go-us --gen NV --scen 0 --reps 0-7 --threads-ref --machine REF-5600H --workers 8
```
- 시작 줄의 `'verify': '통과(비트):REF-5600H_20261223_104531.json'`을 확인한다.
- 이 8회가 판정 칸의 NV Sc1 rep 0~7이 된다(A5).

## 데스크톱 2단계: 기준 분포
1단계가 끝난 뒤 같은 창에서, 또는 새 창에서 한다.

**지금 쓰는 판 — NV만 (약 16시간).** BB-dm 칸은 학교 서버가 맡는다(8b 배정 계획). 서버와 같은 칸을 동시에 돌리지 않는다.
```powershell
cd C:\MR\work
$env:PYTHONIOENCODING="utf-8"
# 판정 칸 NV × 시나리오 0~8 × 69회 = 621회. 맨 먼저 겹침 대조 8회(NV Sc1 rep 0~7)가 돈다
.\.condaenv\python.exe -W ignore code\p8_us_run.py dist --go-us --gen NV --scen 0-8 --threads-ref --machine DESKTOP --workers 8
```
- NV가 끝난 뒤 할 일은 연구팀이 서버 상황을 보고 알려 준다.
  - 서버(SERVER8)가 재현 확인을 **통과하지 못했으면**: 데스크톱이 이어서 `--gen BBdm --scen 0-8`(아래 (1)의 BBdm 부분)을 돈다. 서버는 보조 BB·N만 돈다.
  - 서버가 통과했으면: 데스크톱은 NV로 끝난다. 서버가 늦어 연구팀이 BB-dm 칸 일부를 넘겨 달라고 하면, 연구팀이 말한 `--scen` 번호만 돈다(서버와 겹치지 않게 칸 단위로 나눈다).

**예전 판 — 데스크톱 단독(서버를 쓰지 않을 때, 약 35시간).**
```powershell
cd C:\MR\work
$env:PYTHONIOENCODING="utf-8"
# (1) 판정 칸 NV·BB-dm × 시나리오 0~8 × 69회. 맨 먼저 겹침 대조 8회(NV Sc1 rep 0~7)가 돈다
.\.condaenv\python.exe -W ignore code\p8_us_run.py dist --go-us --gen NV BBdm --scen 0-8 --threads-ref --machine DESKTOP --workers 8
# (2) 보조 칸 BB·N × Sc1 × 69회
.\.condaenv\python.exe -W ignore code\p8_us_run.py dist --go-us --gen BB N --scen 0 --threads-ref --machine DESKTOP --workers 8
```
두 줄을 한 번에 넣어 두려면 이 한 줄을 쓴다((1)이 끝나면 (2)가 이어서 돈다).
```powershell
cd C:\MR\work; $env:PYTHONIOENCODING="utf-8"; .\.condaenv\python.exe -W ignore code\p8_us_run.py dist --go-us --gen NV BBdm --scen 0-8 --threads-ref --machine DESKTOP --workers 8; .\.condaenv\python.exe -W ignore code\p8_us_run.py dist --go-us --gen BB N --scen 0 --threads-ref --machine DESKTOP --workers 8
```
- 시작할 때 `[A3] 허용 오차 통과 컴퓨터: 겹침 대조 NV 칸 0 rep 0~7 (8회)를 먼저 계산한다.` 줄과, 설정 줄의 `'verify': '통과(허용오차):DESKTOP_…json'`이 나와야 한다.
- `판정 칸(NV·BB-dm × Sc1·Sc2)은 재현 확인을 통과한 컴퓨터만 돈다`로 멈추면 `results\verify_machine\`의 기록과 `--threads-ref --machine DESKTOP`(대소문자까지)을 확인한다.
- 진행 상황이 8회마다 한 줄(`n/전체 done, 경과 h, ETA h`) 나온다. 1회는 동시 실행에서 약 12분이 걸리므로 처음 줄이 나오기까지 10~15분이 걸린다.
- 데스크톱 단독 판에서 판정 칸은 1,242회(겹침 대조 8회 포함), 보조 칸은 138회다. NV만 도는 판은 621회다.

### 이어 돌리기
- 컴퓨터가 꺼지거나 창을 닫아 멈췄으면 **같은 명령을 그대로 다시** 실행한다. 끝난 회차는 건너뛰고, 멈출 때 돌던 회차만 다시 돈다(회차가 끝날 때마다 안전하게 저장된다).
- 한 줄 명령으로 돌리다 멈췄으면 그 한 줄을 그대로 다시 넣는다. (1)이 이미 끝났으면 (1)은 바로 끝나고 (2)로 넘어간다.
- `읽을 수 없는 결과 파일` 오류가 나면 그 파일을 다른 폴더로 옮기고 같은 명령을 다시 실행한 뒤 연구팀에 알린다.

### PowerShell 창 주의
- **창 안을 마우스로 클릭하지 않는다.** PowerShell 창은 클릭하면 "선택" 상태가 되고, 그동안 화면 출력이 멈추면서 실행도 멈춘다(제목 줄에 "선택"이 붙는다). 실수로 클릭했으면 `Esc`나 `Enter`를 한 번 눌러 풀어 준다.
- 아예 막으려면 창 제목 줄 오른쪽 클릭 → 속성 → 옵션 → "빠른 편집 모드"를 끈다.
- 실행 중에는 무거운 프로그램을 같이 돌리지 않는다(결과는 같지만 느려진다).

끝나면 절전을 되돌린다(예).
```powershell
powercfg /change standby-timeout-ac 30
powercfg /change hibernate-timeout-ac 60
```

## 결과 묶기 (데스크톱)
```powershell
cd C:\MR\work
$env:PYTHONIOENCODING="utf-8"
.\.condaenv\python.exe code\p8_us_run.py pack --machine DESKTOP
```
- `C:\MR\results_us_DESKTOP_<날짜>.zip`이 생기고 파일 수와 SHA-256이 출력된다. zip 안의 경로 구분자는 `/`다(PowerShell `Compress-Archive`를 쓰지 않는다).
- 들어가는 것: `results\p8\dist\`(기준 분포), `results\p8\calib\`(보정 회차, 격자, 선택점), `results\verify_machine\DESKTOP_*`.
- zip과 SHA-256 값을 연구팀이 정한 곳으로 보낸다. GitHub에는 올리지 않는다.
- 연구팀은 노트북에서 `code\p8_us_run.py merge --go-us`로 합친다. 겹침 대조 8회가 A3 3·4번 조건(통계 1e-8, 결합 통계 `us.joint.*`·κ 1e-10, 정수 같음)을 넘으면 데스크톱의 판정 칸 결과를 쓰지 않고 노트북이 대신 계산한다(A5).
