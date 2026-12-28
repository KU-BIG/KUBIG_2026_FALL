#!/usr/bin/env bash
# [P1b] 실행 묶음. 루트에서: bash work/code/p1b_run_all.sh
PY=/c/Users/User/AppData/Local/Programs/Python/Python313/python.exe
O=work/results/p1b; L=$O/logs; mkdir -p $L
COMMON="--lam 10 --volscale --start88 --ncand 10 --bmlag"
$PY -W ignore work/code/run_mvp_p0.py $COMMON --seed 0 --outdir $O/check_A_s0_nosym > $L/check_A_s0_nosym.log 2>&1
$PY -W ignore work/code/run_mvp_p0.py $COMMON --symfeat --seed 0 --flip --outdir $O/runs/CB_s0 > $L/CB_s0.log 2>&1
for s in 0 1 2 3 4; do
  $PY -W ignore work/code/run_mvp_p0.py $COMMON --symfeat --seed $s --outdir $O/runs/CA_s$s > $L/CA_s$s.log 2>&1
done
echo ALL_DONE
