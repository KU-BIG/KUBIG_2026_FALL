# 06_compute_infra

담당: 서영우. 기준 분포를 여러 컴퓨터(노트북, 데스크톱, 팀원 컴퓨터, 학교 서버)에 나눠 계산한 방법과 재현 확인 기록.

## 안내 문서
| 파일 | 내용 |
|---|---|
| `README_team.md` | 팀 공동 실행 안내(한국 기준 분포): 재현 확인, 맡은 칸 실행, 결과 압축 |
| `README_us.md` | 미국 확증 실행 안내 |
| `README_server.md` | 학교 서버(Linux) 실행 안내: 환경 설치, 저장소 받기, 재현 확인·계산 잡, 결과 묶기 |

## 서버 스크립트 (`server/`)
| 파일 | 내용 |
|---|---|
| `server/env_threads.sh` | [P8b] 학교 서버 잡의 스레드·프로세스 환경 (부속 결정 A6). 재현 확인(job_verify.sh)과 계산(job_us_dist.sh)이 이 파일 하나를 쓴다. |
| `server/job_pack.sh` | [P8b] 서버 결과 묶기. code/p8_us_run.py pack: results/p8/{dist, calib, time1, logs} 와 results/verify_machine/<MACHIN |
| `server/job_us_dist.sh` | [P8b] 미국 기준 분포 잡 (부속 결정 A5·A6). code/p8_us_run.py dist 를 부른다. |
| `server/job_verify.sh` | [P8b] 재현 확인 잡 (부속 결정 A6). 실제 계산과 같은 잡 자원, 같은 환경(env_threads.sh), 같은 스레드 옵션(--threads-ref). |
| `server/py/sitecustomize.py` | [P8b] 학교 서버(Linux) 전용. server/env_threads.sh 가 PYTHONPATH 에 이 폴더를 넣어, 모든 파이썬 프로세스(재현 확인의 하위 프로세스, |
| `server/setup_server.sh` | [P8b] 학교 서버 준비 (인스턴스 터미널에서 한 번). 이미 된 단계는 건너뛴다. 다시 실행하면 저장소를 최신으로 받는다(git pull). |

- **토큰 관련 주의**: `README_server.md`와 `server/setup_server.sh`에는 비공개 저장소를 받을 때 쓰는 GitHub 토큰 이야기가 나온다. 들어 있는 것은 **자리표시뿐**이다(토큰 접두어 뒤에 `…`를 붙인 예시 표기, 그리고 실행할 때 환경변수에서 토큰을 읽어 인증 헤더를 만드는 명령). 실제 토큰 값은 어느 파일에도 없다(업로드 전에 실제 토큰 형태의 문자열이 없음을 검사했다). 토큰은 채팅·메신저·메일·파일 어디에도 적지 않는다.

## 재현 확인 판정 기록 (`verify_machine/`)
각 컴퓨터가 고정 파이프라인 테스트와 기준 회차를 다시 계산해 기준 컴퓨터(REF-5600H)와 대조한 결과다(부속 결정 A3, A5~A7).

| 파일 | 컴퓨터 | CPU | OS | 테스트 통과 | 회차 최대 차이 | 판정 |
|---|---|---|---|---|---|---|
| `verify_machine/REF-5600H_20261223_104531.json` | REF-5600H | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD | Windows-10-10.0.19045-SP0 | 48/48 | 0 | 통과 |
| `verify_machine/DESKTOP_20261223_185615_rejudge_20261223_193613.json` | DESKTOP | Intel64 Family 6 Model 165 Stepping 3, GenuineIntel | Windows-10-10.0.19045-SP0 | 38/48 | 7.5e-10 | 통과(허용 오차) |
| `verify_machine/SERVER8_20261226_110117.json` | SERVER8 | x86_64 | Linux-6.8.0-138-generic-x86_64 | 38/48 | 3.2e-10 | 통과(허용 오차) |

- 통과(허용 오차): 다른 CPU라 마지막 자리만 다르고, 국면·정수 결과가 같으며 실수 차이가 기준(1e-10, 회차 통계 1e-8) 안이다.
- DESKTOP은 처음 판정(불통과) 뒤 A3의 등급 규칙으로 다시 판정한 기록(`_rejudge_`)을 넣었다.
- DESKTOP과 SERVER8의 테스트 불통과 10개는 같은 10개(`test_repro_*` 9개, `test_axis_groups_korea_unchanged`)이고, 모두 기준 덤프와 비트 단위로 같은지 보는 테스트다. 차이는 허용 오차 안이다.
- 기록 안 `node`는 컴퓨터 이름이다.

## 관련 보고서
`../07_results_reports/p6_report.md` 2절(한국 합치기, 컴퓨터별 등급), `p8_report.md` 2절(미국 합치기, 겹침 대조).
