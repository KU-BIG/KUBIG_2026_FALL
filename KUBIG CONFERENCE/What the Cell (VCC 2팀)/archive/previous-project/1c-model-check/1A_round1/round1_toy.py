"""One-round check for the four anonymous variables in the supplied toy notebooks."""
from pathlib import Path
import json
import platform

import numpy as np
import pandas as pd

from scm_candidate_experiment import (
    Config, GENES, fit_local_model, load_original_scm, select_candidates, simulate_candidate,
)

HERE = Path(__file__).resolve().parent
SEED = 20261117
CHOICES = ("A", "C", "D")
HOLDOUT = "B"
ADDED_ROWS = 400
OBSERVED_STRENGTH = 0.5


def main():
    cfg = Config()
    toy = load_original_scm(HERE / "01_scm_simulation.ipynb")
    rng = lambda offset: np.random.default_rng(SEED + offset)
    initial = toy(n_cells=cfg.n_observational, seed=SEED).to_numpy()
    perm = rng(10000).permutation(len(initial))
    train, val = initial[perm[:cfg.n_train]], initial[perm[cfg.n_train:cfg.n_train + cfg.n_validation]]
    candidates, _, _ = select_candidates(train, val, cfg)

    assert HOLDOUT not in CHOICES
    size = len(GENES)
    score_noise = rng(40000).normal(size=(cfg.n_evaluation, size))
    eval_noise = rng(50000).normal(size=(cfg.n_evaluation, size))
    add_noise = rng(60000).normal(size=(ADDED_ROWS, size))

    def effect(cand, test, noise):
        return (simulate_candidate(cand, noise, test, 1.0)
                - simulate_candidate(cand, noise)).mean(axis=0)

    def kept(test):
        return [i for i, x in enumerate(GENES) if x != test]

    # A simple model-disagreement proxy, not the paper's acquisition function.
    scores = {
        test: float(np.array([effect(c, test, score_noise)[kept(test)]
                              for c in candidates]).var(axis=0).mean())
        for test in CHOICES
    }
    selected = {"model": max(CHOICES, key=scores.__getitem__), "random": str(rng(70000).choice(CHOICES))}
    assert HOLDOUT not in selected.values() and np.isfinite(list(scores.values())).all()

    # Holdout is computed after selection and never passed into fitting.
    truth = (toy(n_cells=cfg.n_evaluation, target=HOLDOUT, alpha=1.,
                 exogenous_noise=eval_noise).to_numpy()
             - toy(n_cells=cfg.n_evaluation, exogenous_noise=eval_noise).to_numpy()).mean(axis=0)
    mask = kept(HOLDOUT)

    def rmse(models):
        pred = np.array([effect(c, HOLDOUT, eval_noise) for c in models]).mean(axis=0)
        return float(np.sqrt(np.mean((pred[mask] - truth[mask]) ** 2)))

    before = rmse(candidates)
    rows = []
    for arm, test in selected.items():
        extra = toy(n_cells=ADDED_ROWS, target=test, alpha=OBSERVED_STRENGTH,
                    exogenous_noise=add_noise).to_numpy()
        assert extra.shape == (ADDED_ROWS, size) and np.isfinite(extra).all()
        augmented = np.vstack((train, extra))
        # Keep candidate structures and equal weights fixed in this pilot.
        updated = [{**c, "models": tuple(
            c["models"][j] if node == test else fit_local_model(augmented, j, c["parents"][j], cfg)
            for j, node in enumerate(GENES))} for c in candidates]
        rows.extend(({"arm": arm, "round": 0, "choice": "", "added_rows": 0, "holdout_rmse": before},
                     {"arm": arm, "round": 1, "choice": test, "added_rows": len(extra),
                      "holdout_rmse": rmse(updated)}))

    out = HERE / "outputs" / "round1_toy"
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    assert np.isfinite(results.holdout_rmse).all()
    assert results[results["round"] == 0].holdout_rmse.nunique() == 1
    results.to_csv(out / "round1_results.csv", index=False, float_format="%.12g")
    (out / "run_info.json").write_text(json.dumps({
        "seed": SEED, "holdout": HOLDOUT, "candidate_tests": list(CHOICES),
        "training_rows": len(train), "added_rows_per_arm": ADDED_ROWS,
        "initial_candidate_ids": [c["row"]["graph_id"] for c in candidates],
        "model_disagreement_scores": scores, "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
    }, indent=2) + "\n", encoding="utf-8")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
