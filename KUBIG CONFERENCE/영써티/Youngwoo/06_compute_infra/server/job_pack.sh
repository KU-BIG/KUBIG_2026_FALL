#!/usr/bin/env bash
# [P8b] 서버 결과 묶기. code/p8_us_run.py pack: results/p8/{dist, calib, time1, logs} 와 results/verify_machine/<MACHINE>_* 를
# /volume/marketregime/MR/results_us_<MACHINE>_<yyyyMMdd>.zip 으로 (zip 안 경로 구분자 '/'), SHA-256 출력.
# 쓰는 법 (인스턴스 터미널이나 잡): bash /volume/marketregime/MR/work/server/job_pack.sh [MACHINE]
set -uo pipefail
WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MACHINE="${1:-${MACHINE:-SERVER8}}"
# shellcheck source=/dev/null
source "$WORK/server/env_threads.sh" 1 || exit 1
cd "$WORK"
"$PY" code/p8_us_run.py pack --machine "$MACHINE"
