r"""[P4] 한국 실행 (v4 자료, vs_warmup = "drop"). 덤프: oos_dump.npz, is_dump.npz, strategy_returns.csv, summary.txt, env.json
  --set v5      : work/results/baseline_v5/{capw,base}_nc{2,10}      (새 기준. jm_engine = "python" = 가속 전 코드)
  --set v5accel : work/results/p4/accel/{capw,base}_nc{2,10}         (같은 사양, jm_engine = "numba". 5번 동일성 검사용)
사용: python work/code/p4_make_runs.py --set v5   (이미 있는 폴더는 건너뜀, --force 로 다시)
"""
import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.config import SPEC_BY_SCHEME, SPEC_BY_SCHEME_NC10  # noqa: E402
from pipeline.data import load_data  # noqa: E402
from pipeline.run import run  # noqa: E402

V5 = {"capw_nc2": SPEC_BY_SCHEME["capw"], "capw_nc10": SPEC_BY_SCHEME_NC10["capw"],
      "base_nc2": SPEC_BY_SCHEME["base"], "base_nc10": SPEC_BY_SCHEME_NC10["base"]}
SETS = {
    "v5": (ROOT / "work/results/baseline_v5", {k: v.with_(jm_engine="python") for k, v in V5.items()}),
    "v5accel": (ROOT / "work/results/p4/accel", {k: v.with_(jm_engine="numba") for k, v in V5.items()}),
}


def env():
    import numpy, pandas, sklearn, scipy
    try:
        import numba
        nb = numba.__version__
    except ImportError:
        nb = None
    return dict(python=sys.version, executable=sys.executable, numpy=numpy.__version__, pandas=pandas.__version__,
                sklearn=sklearn.__version__, scipy=scipy.__version__, numba=nb, platform=platform.platform(),
                processor=platform.processor(), pandas_use_numexpr=pandas.get_option("compute.use_numexpr"))


def main(which, force, only):
    odir, specs = SETS[which]
    pool = ProcessPoolExecutor()
    try:
        for name, spec in specs.items():
            if only and name not in only:
                continue
            out = odir / name
            if (out / "oos_dump.npz").exists() and not force:
                print(f"skip {name} (exists)", flush=True)
                continue
            t0 = time.time()
            r = run(spec, load_data(spec), outdir=out, pool=pool, verbose=False)
            (out / "env.json").write_text(json.dumps({**env(), "spec": spec.to_dict(), "seconds_total": round(time.time() - t0, 1),
                                                      "seconds_oos": round(r["seconds"], 1), "n_fallback": r["n_fallback"]},
                                                     ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            print(f"{which} {name}: OOS {r['seconds']:.0f}s, total {time.time() - t0:.0f}s, fallback {r['n_fallback']}", flush=True)
    finally:
        pool.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="v5", choices=list(SETS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    main(a.set, a.force, a.only)
