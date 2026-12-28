#!/usr/bin/env bash
# [P8b] 미국 기준 분포 잡 (부속 결정 A5·A6). code/p8_us_run.py dist 를 부른다.
# 쓰는 법 (잡 "실행 명령어"): bash /volume/marketregime/MR/work/server/job_us_dist.sh <gen> <scen> [workers] [MACHINE] [CPUS]
#   gen  : NV, BBdm, BB, N. 여럿이면 쉼표로 (예: BB,N)
#   scen : 시나리오 번호 (예: 0-8, 0, 1,3,5)
#   workers: 동시 회차 수. 기본 = CPUS (8)
#   MACHINE(기본 SERVER8), CPUS(기본 8): 컴퓨터 이름과 잡 코어 수. 4·5번째 인자나 같은 이름의 환경 변수로 준다.
#   32코어 잡이면: ... job_us_dist.sh BBdm 0-8 32 SERVER32 32
# - 판정 칸(NV·BB-dm × 시나리오 0~8)이 들어 있고 이 컴퓨터가 통과(허용 오차)면, 겹침 대조 NV Sc1 rep 0~7 이 자동으로 먼저 돈다.
# - 재현 확인을 통과하지 않았으면 판정 칸은 시작하지 않는다 (보조 칸만).
# - 이어 돌리기: 같은 명령으로 잡을 다시 만들면 끝난 회차는 건너뛴다.
# - 같은 칸을 쓰는 잡 두 개를 동시에 돌리지 않는다 (같은 결과 파일을 쓴다).
set -uo pipefail
WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -ge 2 ] || { echo "쓰는 법: job_us_dist.sh <gen> <scen> [workers] [MACHINE] [CPUS]" >&2; exit 2; }
GENS="${1//,/ }"
SCEN="$2"
MACHINE="${4:-${MACHINE:-SERVER8}}"
# shellcheck source=/dev/null
source "$WORK/server/env_threads.sh" "${5:-${CPUS:-8}}" || exit 1
WORKERS="${3:-$CPUS}"
cd "$WORK"
mkdir -p results/p8/logs
LOG="results/p8/logs/dist_${MACHINE}_${1//,/}_s${SCEN//,/_}_$(date +%Y%m%d_%H%M%S).log"
{
    echo "### job_us_dist $MACHINE gen [$GENS] scen $SCEN workers $WORKERS (CPUS $CPUS)  로그: $WORK/$LOG"
    env_threads_report
    echo
    # shellcheck disable=SC2086
    "$PY" -W ignore code/p8_us_run.py dist --go-us --gen $GENS --scen "$SCEN" --threads-ref --machine "$MACHINE" --workers "$WORKERS"
    rc=$?
    echo "### 끝 $(date '+%Y-%m-%d %H:%M:%S %Z') (종료 코드 $rc)"
    exit $rc
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
