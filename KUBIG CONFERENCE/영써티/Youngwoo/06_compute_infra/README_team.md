# 팀 공동 실행 안내 (한국 기준 분포)

연구팀이 정해 준 칸(생성기 × 시나리오)만 내 컴퓨터에서 돌리고, 결과 폴더를 압축해 보내는 절차다.
시드가 회차마다 정해져 있어서, 여러 컴퓨터에 나눠 돌린 뒤 합쳐도 한 컴퓨터로 돌린 결과와 같다.

**규칙(사전등록 부속 결정 A2, A3)**
- **판정 칸**(NV·BB-dm × Sc1·Sc2 8칸, 시나리오 번호 0~8)은 **재현 확인(5단계)을 통과한 컴퓨터만** 돈다.
- 재현 확인 판정은 세 등급이다(A3).

  | 등급 | 뜻 | 할 일 |
  |---|---|---|
  | **통과(비트)** | 기준 컴퓨터와 마지막 자리까지 같다 | 맡은 칸을 그대로 돌린다 |
  | **통과(허용 오차)** | 다른 CPU(예: Intel)라 마지막 자리만 다르다. 국면·정수 결과는 같고, 실수 차이는 정해진 기준(1e-10, 회차 통계 1e-8) 안이다 | 맡은 칸을 돌린다. **겹침 대조 8회가 자동으로 먼저 돈다**(약 5분). 연구팀이 이 8회를 기준 컴퓨터 값과 대조한다 |
  | **불통과** | 기준을 넘는다 | 판정 칸은 돌리지 않는다(명령이 멈춘다). 보조 칸만 돌릴 수 있다. `.json`을 연구팀에 보낸다 |

- 보조 칸은 Sc3(시나리오 9), BB·N Sc1, 민감도다. 불통과 컴퓨터가 계산한 결과 행에는 컴퓨터 이름과 불통과 사실이 자동으로 기록되고, 보고서에 "재현 확인 불통과 컴퓨터에서 계산"이라고 적힌다.
- 실행 스크립트가 이 규칙을 지킨다. 같은 컴퓨터 이름(`--machine`)과 같은 스레드 옵션(`--threads-ref`)의 통과 기록이 없으면, 판정 칸 명령은 시작하지 않고 멈춘다.

- 대상: Windows 10/11 64비트. 시간: 재현 확인 약 1시간 + 맡은 칸 실행(칸 하나 100회에 약 0.8시간(약 50분), 6코어 12스레드 기준). 맡은 칸과 명령은 6단계 표에 있다.
- 이 저장소의 `pipeline\`과 `prereg\`는 **고치지 않는다**. 결과를 이 저장소에 커밋하거나 push하지 않는다.
- 아래 명령은 모두 **PowerShell**에서 한 줄씩 복사해 실행한다.

---

## 0. 준비물
- Git: https://git-scm.com/download/win
- Miniconda(또는 Anaconda): https://docs.anaconda.com/miniconda/ — 설치 후 "Anaconda Prompt"가 아니라 PowerShell에서 `conda`가 안 되면, 아래 명령의 `conda`를 `$HOME\miniconda3\Scripts\conda.exe`(Anaconda는 `$HOME\anaconda3\Scripts\conda.exe`)로 바꿔 쓴다.
- 연구팀에게서 받은 자료 묶음 `market_regime_data_v1.zip`(약 247 MB)과 그 SHA-256 값.
- 저장소가 비공개이므로 GitHub 계정이 저장소에 초대돼 있어야 한다. 처음 `git clone` 때 GitHub 로그인 창이 뜨면 브라우저에서 승인한다.

## 1. 폴더 만들고 저장소 받기
프로젝트 폴더 이름은 자유지만, **저장소 폴더 이름은 반드시 `work`** 여야 한다(파이프라인이 `work`의 상위 폴더를 기준으로 자료를 찾는다).
```powershell
New-Item -ItemType Directory -Force D:\market_regime
cd D:\market_regime
git clone https://github.com/maple5795/market_regime.git work
```
(D 드라이브가 없으면 `C:\market_regime` 등으로 바꾸고, 아래에서도 같은 경로를 쓴다.)

## 2. 환경 만들기 (한 번만, 10~20분)
버전이 고정된 패키지 목록(win-64)으로 만든다. 다른 버전을 설치하지 않는다.
```powershell
cd D:\market_regime\work
conda create -y -p .\.condaenv --file prereg\env_v1\conda_explicit_win64.txt
.\.condaenv\python.exe -c "import numpy, pandas, sklearn, numba; print(numpy.__version__, pandas.__version__, sklearn.__version__, numba.__version__)"
```
마지막 줄이 `2.3.5 2.3.3 1.7.2 0.65.1`이어야 한다.

## 3. 자료 넣기
`market_regime_data_v1.zip`을 **프로젝트 폴더(`D:\market_regime`, `work`의 상위)** 에 놓고, 해시를 확인한 뒤 그 자리에서 푼다.
```powershell
cd D:\market_regime
Get-FileHash .\market_regime_data_v1.zip -Algorithm SHA256
.\work\.condaenv\python.exe -m zipfile -e .\market_regime_data_v1.zip .
```
- `Get-FileHash`의 값이 연구팀이 알려 준 값(`b4702703cdb88fd433ed224e1a0374a9d4bbff9abcc6f5140e414cae2aa9276c`)과 다르면 멈추고 알린다.
- 풀고 나면 `D:\market_regime\work\data\`, `D:\market_regime\work\results\`, `D:\market_regime\korea_data_factor.csv`, `D:\market_regime\team\SJY\...`, `D:\market_regime\MANIFEST.txt`가 생긴다.

## 4. 입력 확인
```powershell
cd D:\market_regime\work
.\.condaenv\python.exe code\verify_inputs.py
```
마지막 줄이 `→ 통과`여야 한다. `불통과`면 다른 파일 목록이 출력된다. 멈추고 그 화면을 연구팀에 보낸다.
(기준 분포 실행 명령도 시작할 때 같은 확인을 하고, 다르면 실행하지 않는다.)

## 5. 재현 확인 (한 번만, 약 1시간)
`내이름` 자리에 **6단계 표의 컴퓨터 이름**(`SJY`, `JHP`, `DESKTOP`)을 그대로 쓴다. 6단계의 `--machine`과 글자 하나까지 같아야 한다(대소문자 포함).
```powershell
cd D:\market_regime\work
$env:PYTHONIOENCODING="utf-8"
.\.condaenv\python.exe code\verify_machine.py --threads-ref --machine 내이름
```
- 마지막에 `판정: 통과(비트)`, `판정: 통과(허용 오차)`, `판정: 불통과` 중 하나가 나온다(위 표). 그 위에 조건별 차이가 한 줄씩 나온다.
- 결과는 `results\verify_machine\내이름_시각.json`에 남는다. 6단계 명령은 이 파일을 읽어 판정 칸을 돌아도 되는지 정한다. **이 폴더를 지우지 않는다.**
- **불통과면** 판정 칸(BB-dm·NV의 시나리오 0~8)을 돌리지 않는다. 명령을 넣어도 시작하지 않는다. `.json` 파일을 연구팀에 보낸다(어디서 얼마나 다른지가 들어 있다). 그 칸은 예비 컴퓨터가 맡는다.
- **이미 만든 기록 다시 판정하기**(`--rejudge`): 다시 계산하지 않고, 기록 파일을 새 규칙(A3)으로 판정한다. 결과는 같은 폴더에 `…_rejudge_시각.json`으로 생기고, 6단계 명령은 가장 최근 판정을 쓴다. 기록에 정보가 모자라면 `판정 불가(다시 계산 필요)`가 나온다. 그때는 위 명령으로 재현 확인을 다시 실행한다.
- `--threads-ref`는 행렬 계산 라이브러리(MKL)의 스레드 수를 기준 컴퓨터와 같은 6으로 고정한다. 이 수가 바뀌면 결과가 마지막 자리에서 달라지기 때문이다. 6단계에서도 반드시 같이 준다.

## 6. 맡은 칸 실행
### 맡는 칸 (연구팀 배정)
| 컴퓨터 이름 (`--machine`) | 맡는 칸 | 회차 | 예상 시간(6코어 12스레드 기준, 시간당 약 120회) |
|---|---|---|---|
| `SJY` | BB-dm 시나리오 0~4 (Sc1, Sc2 지속 105일 4칸) | 500 | 약 4.2시간 |
| `JHP` | BB-dm 시나리오 5~8 (Sc2 지속 252일 4칸) | 400 | 약 3.3시간 |
| `DESKTOP` | NV 시나리오 1~8 (Sc2 8칸. 칸 1의 rep 0~7은 기준 컴퓨터가 이미 계산했고, 겹침 대조로 다시 계산한다) → 이어서 보조 칸 | 800 + 900 | 약 6.5시간 + 약 7.3시간 |
| 연구팀 노트북 (`REF-5600H`) | 예비: 다른 컴퓨터가 불통과하거나 결과가 오지 않을 때 | – | – |

배정은 계획이다. 실제로 어느 컴퓨터가 어느 회차를 계산했는지는 결과 행에 자동으로 기록된다. 같은 회차를 두 컴퓨터가 돌려도 합칠 때 값을 대조하므로 문제없다.

**겹침 대조(통과(허용 오차) 컴퓨터만, 자동)**: 판정 칸 명령을 넣으면 기준 컴퓨터가 이미 계산한 회차 8개를 맨 먼저 다시 계산한다.
- NV를 맡으면 NV Sc2 칸 1 rep 0~7, 아니면(SJY, JHP) NV Sc1 rep 36~43이다.
- 시작할 때 `[A3] 허용 오차 통과 컴퓨터: 겹침 대조 … (8회)를 먼저 계산한다.` 줄이 나온다.
- 따로 할 일은 없다. 8회만큼(약 5분) 더 걸리고, 결과 zip에 함께 들어간다.
- 연구팀이 합칠 때 이 8회를 기준 컴퓨터 값과 대조한다. 기준을 넘으면 그 컴퓨터의 판정 칸 결과를 쓰지 않는다.

### 시작 전: 절전 끄기, 동시 회차 수 정하기
절전을 끈다(전원 연결 상태 기준. 끝나면 원래대로 돌린다).
```powershell
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
```
내 컴퓨터의 코어 수를 확인한다.
```powershell
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
```
`--workers`(동시에 돌리는 회차 수)는 아래 표에서 고른다. 이 값은 **결과에 영향을 주지 않고 속도만** 바꾼다.

| 물리 코어(`NumberOfCores`) | 권장 `--workers` | 근거 |
|---|---|---|
| 4 | 4 | 추정 |
| 6 | **8** | 기준 컴퓨터(Ryzen 5 5600H, 6코어 12스레드)에서 측정한 최적값. 시간당 123.6회. 4·6·12도 119~120회로 거의 같았다 |
| 8 이상 | 8 | 추정. 논리 코어(`NumberOfLogicalProcessors`)가 16 이상이면 12도 시험해 볼 만하다 |

- 회차 하나가 MKL 6스레드를 쓰므로 `--workers`를 크게 해도 빨라지는 폭은 작다.
- 실행 중 작업 관리자에서 메모리 사용이 90%를 넘으면 창을 닫고 `--workers`를 줄여 같은 명령을 다시 실행한다. 끝난 회차는 남는다.

### 그대로 복사할 명령
모든 명령은 `D:\market_regime\work`에서, 5단계를 **통과한 뒤에** 실행한다. 아래 `--workers 8`은 6코어 기준이다. 코어 수가 다르면 위 표의 값으로 바꾼다.

**SJY** (BB-dm 시나리오 0~4, 500회. 허용 오차 통과면 겹침 대조 8회가 먼저)
```powershell
cd D:\market_regime\work
$env:PYTHONIOENCODING="utf-8"
.\.condaenv\python.exe -W ignore code\p6_run.py dist --gen BBdm --scen 0-4 --threads-ref --machine SJY --workers 8
```

**JHP** (BB-dm 시나리오 5~8, 400회. 허용 오차 통과면 겹침 대조 8회가 먼저)
```powershell
cd D:\market_regime\work
$env:PYTHONIOENCODING="utf-8"
.\.condaenv\python.exe -W ignore code\p6_run.py dist --gen BBdm --scen 5-8 --threads-ref --machine JHP --workers 8
```

**DESKTOP** (NV Sc2 8칸 800회, 이어서 보조 칸 900회). 한 줄씩 차례로 실행한다. 앞 명령이 끝나야 다음 명령을 넣는다.
```powershell
cd D:\market_regime\work
git pull
$env:PYTHONIOENCODING="utf-8"
# (1) 6b 때 만든 재현 확인 기록을 새 규칙(A3)으로 다시 판정 (몇 초)
.\.condaenv\python.exe code\verify_machine.py --rejudge results\verify_machine\DESKTOP_20261223_185615.json --tests-dir results\p5\tests
# (2) (1)이 "판정 불가(다시 계산 필요)"이거나 "--tests-dir 의 요약이 기록과 달라 쓰지 않는다"가 나오면 재현 확인을 다시 실행 (약 20분)
.\.condaenv\python.exe code\verify_machine.py --threads-ref --machine DESKTOP
# (3) 판정 칸: (1)이나 (2)가 통과(비트)·통과(허용 오차)일 때만 시작된다. 허용 오차면 겹침 대조(칸 1 rep 0~7)가 먼저 돈다
.\.condaenv\python.exe -W ignore code\p6_run.py dist --gen NV --scen 1-8 --threads-ref --machine DESKTOP --workers 8
# (4) 보조 칸: 불통과여도 돌린다
.\.condaenv\python.exe -W ignore code\p6_run.py dist --gen NV BBdm --scen 9 --threads-ref --machine DESKTOP --workers 8
.\.condaenv\python.exe -W ignore code\p6_run.py dist --gen BB N --scen 0 --threads-ref --machine DESKTOP --workers 8
.\.condaenv\python.exe -W ignore code\p6_run.py sens --threads-ref --machine DESKTOP --workers 8
```
- (1)의 `--tests-dir`는 6b 재현 확인이 남긴 실패 테스트 세부 파일이다. 그 뒤에 테스트를 다시 돌리지 않았으면 그대로 남아 있다. 요약이 기록과 다르면 스크립트가 쓰지 않는다.
- (1)이 통과(허용 오차)로 나오면 (2)는 건너뛴다.
- (3)은 `--reps` 없이 칸 1~8 전체를 돈다. 칸 1의 rep 0~7은 기준 컴퓨터가 이미 계산한 회차다. 비트 통과면 합칠 때 비트 단위로 대조하고, 허용 오차면 겹침 대조로 쓴다.
- DESKTOP이 불통과하면 (3)은 시작하지 않고 멈춘다. (4)만 돌리고, NV 칸은 연구팀 노트북이 맡는다(연구팀이 따로 지시).
- (4)의 세 줄은 Sc3(NV·BB-dm, 200회), BB·N Sc1(200회), 민감도(500회)다.

### 실행 중
- 진행 상황이 24회마다 한 줄씩(`n/전체 done, 경과, ETA`) 나온다. 시작할 때 나오는 줄의 `'verify': '통과(비트):…'` 또는 `'통과(허용오차):…'`로 재현 확인 기록이 인식됐는지 볼 수 있다.
- 실행 중에는 무거운 프로그램을 같이 돌리지 않는다(결과는 같지만 느려진다).
- 시나리오 번호: 0 = Sc1, 1~4 = Sc2(타이밍 SR 0.5·1·2·4, 지속 105일), 5~8 = Sc2(0.5·1·2·4, 252일), 9 = Sc3. 생성기: `NV`, `BBdm`, `BB`, `N`.
- **이어 돌리기**: 컴퓨터가 꺼지거나 창을 닫아 멈췄으면 **같은 명령을 그대로 다시** 실행한다.
  - 이미 끝난 회차는 건너뛴다.
  - 결과는 회차가 끝날 때마다 안전하게(임시 파일 → 디스크 확정 → 이름 바꾸기) 저장되므로 끝난 회차는 잃지 않는다. 멈출 때 돌던 회차만 다시 돈다.
- `읽을 수 없는 결과 파일` 오류가 나면 그 파일을 다른 폴더로 옮기고 같은 명령을 다시 실행한 뒤 연구팀에 알린다.

끝나면 절전을 되돌린다(예: 30분).
```powershell
powercfg /change standby-timeout-ac 30
powercfg /change hibernate-timeout-ac 60
```

## 7. 결과 보내기
보낼 파일 이름은 **`results_<이름>_<날짜>.zip`** 이다. `<이름>`은 `--machine` 값이고, `<날짜>`는 `yyyyMMdd` 꼴이다(예: `results_SJY_20261224.zip`). 아래 명령이 이 이름을 만든다. 첫 줄의 `SJY`만 내 이름으로 바꾼다.
```powershell
cd D:\market_regime\work
$name = "SJY"
$d = Get-Date -Format yyyyMMdd
$paths = @("results\p6\dist", "results\p6\sens", "results\verify_machine") | Where-Object { Test-Path $_ }
Compress-Archive -Path $paths -DestinationPath "..\results_${name}_$d.zip" -Force
Get-FileHash "..\results_${name}_$d.zip" -Algorithm SHA256
```
- `D:\market_regime\results_<이름>_<날짜>.zip`과 해시 값을 연구팀에 보낸다(공유 드라이브 등, 연구팀이 정한 곳). GitHub에는 올리지 않는다.
- 재현 확인을 통과하지 못했으면 `results\verify_machine`만이라도 같은 방법으로 묶어 보낸다.
- 연구팀은 받은 결과를 `code\p6_merge.py`로 합친다. 합칠 때 확인하는 것:
  - 같은 회차를 두 컴퓨터가 돌렸으면 모든 통계가 비트 단위로 같은지 대조한다.
  - 중복, 누락, 시드를 확인한다.
  - 판정 칸에 재현 확인 불통과 컴퓨터의 행이 있으면 쓰지 않는다.
  - 허용 오차 컴퓨터의 겹침 대조 8회를 기준 컴퓨터 값과 대조한다. 기준을 넘으면 그 컴퓨터의 판정 칸 결과를 쓰지 않는다.

---

## 자주 묻는 것
- **CPU가 Intel이어도 되나?** 재현 확인에서 통과(비트)나 통과(허용 오차)가 나오면 판정 칸을 돌 수 있다. 기준 노트북은 AMD라 Intel에서는 허용 오차 통과가 나올 수 있다. 불통과면 보조 칸만 돌 수 있다(규칙 A2, A3).
- **명령이 "판정 칸은 재현 확인을 통과한 컴퓨터만 돈다"며 멈췄다.** 다음 두 가지를 확인한다.
  - 5단계를 같은 `--machine` 이름과 `--threads-ref`로 돌렸는가.
  - `results\verify_machine\`에 그 json이 있는가.

  통과했는데도 멈추면 그 화면을 연구팀에 보낸다.
- **`--threads1`, `--cbwr` 옵션은?** 기준 컴퓨터에서 결과가 기존과 비트 단위로 같지 않아(6b 검증) 쓰지 않는다.
- **노트북 덮개를 닫아도 되나?** 덮개를 닫으면 절전으로 들어가는 설정이 많다. 제어판 → 전원 옵션 → "덮개를 닫으면" → "아무것도 안 함"(전원 연결 시)으로 바꾸거나 열어 둔다.
