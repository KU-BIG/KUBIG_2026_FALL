r"""[P3] 한국 실행 (v4 자료). 덤프: oos_dump.npz, is_dump.npz, strategy_returns.csv, summary.txt, env.json
  --set baseline : work/results/baseline_v4/{capw,base}_nc{2,10}    (테스트 기준 = Part 3 의 capw, base 점추정치)
  --set part3    : work/results/p3/runs/{ex2,capshare}_nc{2,10}
  --set sjycmp   : work/results/p3/runs/{capw,base}_nc10_nobmlag    (SJY 대조용: bm 신호 지연 없음, 나머지 같음)
사용: python work/code/p3_make_runs.py --set baseline   (이미 있는 폴더는 건너뜀, --force 로 다시)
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

SETS = {
    "baseline": (ROOT / "work/results/baseline_v4",
                 {"capw_nc2": SPEC_BY_SCHEME["capw"], "capw_nc10": SPEC_BY_SCHEME_NC10["capw"],
                  "base_nc2": SPEC_BY_SCHEME["base"], "base_nc10": SPEC_BY_SCHEME_NC10["base"]}),
    "part3": (ROOT / "work/results/p3/runs",
              {"ex2_nc2": SPEC_BY_SCHEME["ex2"], "ex2_nc10": SPEC_BY_SCHEME_NC10["ex2"],
               "capshare_nc2": SPEC_BY_SCHEME["capshare"], "capshare_nc10": SPEC_BY_SCHEME_NC10["capshare"]}),
    "sjycmp": (ROOT / "work/results/p3/runs",
               {"capw_nc10_nobmlag": SPEC_BY_SCHEME_NC10["capw"].with_(bmlag=False),
                "base_nc10_nobmlag": SPEC_BY_SCHEME_NC10["base"].with_(bmlag=False)}),
}


def env():
    import numpy, pandas, sklearn, scipy
    return dict(python=sys.version, executable=sys.executable, numpy=numpy.__version__, pandas=pandas.__version__,
                sklearn=sklearn.__version__, scipy=scipy.__version__, platform=platform.platform(),
                processor=platform.processor(), pandas_use_numexpr=pandas.get_option("compute.use_numexpr"))


def main(which, force):
    odir, specs = SETS[which]
    pool = ProcessPoolExecutor()
    try:
        for name, spec in specs.items():
            out = odir / name
            if (out / "oos_dump.npz").exists() and not force:
                print(f"skip {name} (exists)", flush=True)
                continue
            t0 = time.time()
            r = run(spec, load_data(spec), outdir=out, pool=pool, verbose=False)
            (out / "env.json").write_text(json.dumps({**env(), "spec": spec.to_dict(), "seconds_total": round(time.time() - t0, 1),
                                                      "n_fallback": r["n_fallback"]}, ensure_ascii=False, indent=1, default=str),
                                          encoding="utf-8")
            print(f"{name}: OOS {r['seconds']:.0f}s, total {time.time() - t0:.0f}s, fallback {r['n_fallback']}", flush=True)
    finally:
        pool.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="baseline", choices=list(SETS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(a.set, a.force)
