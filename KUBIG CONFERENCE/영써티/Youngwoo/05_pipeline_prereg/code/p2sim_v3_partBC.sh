#!/bin/bash
# [P2sim v3 Part B, C] 순차 실행. 다시 실행하면 끝난 rep 은 건너뛴다. 선택점은 partA/selection.json (NV 3/0.5, BB 3/0.5, N 3/0).
cd "$(dirname "$0")/../.."
PY=/c/Users/User/AppData/Local/Programs/Python/Python313/python.exe
export PYTHONIOENCODING=utf-8
L=work/results/p2sim_v3/logs
R="$PY -W ignore work/code/p2sim_v3_run.py --mode full --ncand 2"
for S in sc1 sc2w sc2s sc3; do $R --part B --gen NV --scn $S --reps 0 50 --sr 3.0 --eta0 0.5 >> $L/partB_NV_$S.log 2>&1; done
for C in c_t2_d105 c_t4_d105 c_t0.5_d252 c_t1_d252 c_t2_d252 c_t4_d252; do
  $R --part C --gen NV --scn $C --reps 0 25 --sr 3.0 --eta0 0.5 >> $L/partC_$C.log 2>&1; done
for S in sc1 sc2w sc2s sc3; do $R --part B --gen BB --scn $S --reps 0 50 --sr 3.0 --eta0 0.5 >> $L/partB_BB_$S.log 2>&1; done
for S in sc1 sc2w sc2s sc3; do $R --part B --gen N --scn $S --reps 0 50 --sr 3.0 --eta0 0.0 >> $L/partB_N_$S.log 2>&1; done
echo PARTBC_ALL_DONE >> $L/partBC_done.log
