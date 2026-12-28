#!/usr/bin/env bash
# [P0] E 절 실행 묶음. 루트에서: bash work/code/p0_run_all.sh
PY=/c/Users/User/AppData/Local/Programs/Python/Python313/python.exe
L=work/results/logs
$PY -W ignore work/code/run_mvp_p0.py --lam 10 --volscale > $L/p0_vs.log 2>&1
$PY -W ignore work/code/run_mvp_p0.py --lam 10 > $L/p0_base.log 2>&1
$PY -W ignore work/code/p0_leak.py > $L/p0_leak.log 2>&1
$PY -W ignore work/code/regimes.py --lam 10 --volscale > $L/regimes_lam10_vs.log 2>&1
$PY -W ignore work/code/pca_compare.py work/code > $L/pca_compare.log 2>&1
for s in 0 1 2 3 4; do $PY -W ignore work/code/run_mvp_p0.py --lam 10 --volscale --seed $s > $L/p0_vs_seed$s.log 2>&1; done
$PY -W ignore work/code/regimes.py --lam 10 > $L/regimes_lam10.log 2>&1
$PY -W ignore work/code/run_mvp_p0.py --lam 10 --volscale --flip --no-is > $L/p0_vs_flip.log 2>&1
$PY -W ignore work/code/run_mvp_p0.py --lam 10 --flip --no-is > $L/p0_base_flip.log 2>&1
echo ALL_DONE
