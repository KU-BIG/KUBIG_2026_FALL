#!/usr/bin/env bash
# [P1] 1단계 실행 묶음. 루트에서: bash work/code/p1_run_all.sh
PY=/c/Users/User/AppData/Local/Programs/Python/Python313/python.exe
O=work/results/p1; L=$O/logs; mkdir -p $L
COMMON="--lam 10 --volscale --start88 --ncand 10 --bmlag"
$PY -W ignore work/code/run_mvp_p0.py --lam 10 --volscale --start88 --outdir $O/check_s88 > $L/check_s88.log 2>&1
for s in 0 1 2 3 4; do
  $PY -W ignore work/code/run_mvp_p0.py $COMMON --seed $s --outdir $O/runs/A_s$s > $L/A_s$s.log 2>&1
  $PY -W ignore work/code/run_mvp_p0.py $COMMON --seed $s --flip --outdir $O/runs/B_s$s > $L/B_s$s.log 2>&1
done
echo ALL_DONE
