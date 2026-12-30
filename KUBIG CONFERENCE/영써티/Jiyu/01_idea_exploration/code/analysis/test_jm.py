"""jump model 자체 점검: 알려진 국면 4구간을 복원하는지. python3 code/analysis/test_jm.py"""
import sys, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
from run_mvp import jm_best

rng = np.random.default_rng(0)
true = np.repeat([0, 1, 0, 1], [600, 600, 700, 600])
s = jm_best(rng.normal(size=(2500, 5)) + true[:, None], 50.0)
acc = max((s == true).mean(), (s != true).mean())
assert acc > 0.95 and (np.diff(s) != 0).sum() <= 6, acc
print("ok", acc)
