#!/bin/bash
# [P2sim v2 Part 3] 8칸 순차 실행. 이어 돌리기: 같은 명령을 다시 실행하면 끝난 rep 은 건너뛴다.
cd "$(dirname "$0")/../.."
PY=/c/Users/User/AppData/Local/Programs/Python/Python313/python.exe
export PYTHONIOENCODING=utf-8
for spec in "N 0.5 1" "BB 1.5 1"; do
  set -- $spec; G=$1; SR=$2; E=$3
  for S in sc1 sc2w sc2s sc3; do
    $PY -W ignore work/code/p2sim_run.py --mode v2 --gen $G --scn $S --reps 0 50 --sr $SR --eta0 $E --ncand 2 >> work/results/p2sim_v2/logs/part3_${G}_${S}.log 2>&1
  done
done
echo PART3_ALL_DONE >> work/results/p2sim_v2/logs/part3_done.log
