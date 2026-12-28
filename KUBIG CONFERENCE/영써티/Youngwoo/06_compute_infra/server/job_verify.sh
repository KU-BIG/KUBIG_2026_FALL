#!/usr/bin/env bash
# [P8b] 재현 확인 잡 (부속 결정 A6). 실제 계산과 같은 잡 자원, 같은 환경(env_threads.sh), 같은 스레드 옵션(--threads-ref).
# 쓰는 법 (잡 "실행 명령어"): bash /volume/marketregime/MR/work/server/job_verify.sh [MACHINE] [CPUS]
#   MACHINE 기본 SERVER8, CPUS 기본 8. 32코어 잡이면: ... job_verify.sh SERVER32 32
# 결과: results/verify_machine/<MACHINE>_<시각>.json, 로그 results/p8/logs/verify_<MACHINE>_<시각>.log
set -uo pipefail
WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MACHINE="${1:-${MACHINE:-SERVER8}}"
CPUS_ARG="${2:-${CPUS:-8}}"
# shellcheck source=/dev/null
source "$WORK/server/env_threads.sh" "$CPUS_ARG" || exit 1
cd "$WORK"
mkdir -p results/p8/logs
LOG="results/p8/logs/verify_${MACHINE}_$(date +%Y%m%d_%H%M%S).log"
{
    echo "### job_verify $MACHINE (CPUS $CPUS)  로그: $WORK/$LOG"
    env_threads_report
    echo
    "$PY" code/verify_inputs.py || { echo "입력 확인 불통과 — 멈춘다"; exit 1; }
    "$PY" -W ignore code/verify_machine.py --threads-ref --machine "$MACHINE"
    echo "### 끝 $(date '+%Y-%m-%d %H:%M:%S %Z')"
} 2>&1 | tee "$LOG"
exit "${PIPESTATUS[0]}"
