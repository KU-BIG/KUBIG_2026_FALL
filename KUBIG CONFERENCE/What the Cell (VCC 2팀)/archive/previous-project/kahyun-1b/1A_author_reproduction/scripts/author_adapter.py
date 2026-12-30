"""저자 모델/손실/선택 함수를 재사용하는 작은 1회 능동학습 실행.

모델 클래스를 AST로 그대로 불러와 사용하지 않는 BayesDAG import만 분리한다.
연속 BGe score는 조작 표지를 사용하지 않으므로 이 실행은 배선 확인이며,
올바른 intervention-aware 추론 또는 논문 성능 재현이 아니다.
"""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_PLATFORM_NAME", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/mplconfig"))
sys.path.insert(0, str(ROOT / "vendor/upstream/jax-dag-gflownet"))
sys.path.insert(0, str(ROOT / "vendor/upstream"))

import ast
import copy
import hashlib
import importlib.util
import json
import platform
import time
from argparse import Namespace
from functools import partial

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import optax
import pandas as pd
from sklearn.base import BaseEstimator
from tqdm import trange
from pgmpy.factors.continuous import LinearGaussianCPD

from dag_gflownet.env import GFlowNetDAGEnv
from dag_gflownet.gflownet import DAGGFlowNet
from dag_gflownet.scores.bge_score import BGeScore
from dag_gflownet.scores.priors import UniformPrior
from dag_gflownet.utils.factories import get_scorer
from dag_gflownet.utils.gflownet import posterior_estimate
from dag_gflownet.utils.replay_buffer import ReplayBuffer
from dag_gflownet.utils.sampling import sample_from_linear_gaussian
from dag_gflownet.utils import io

SEED = 20261119
CONFIG = {"seed": SEED, "n_variables": 3, "n_observations": 128,
          "n_knockout": 32, "prefill": 32, "updates_per_fit": 12,
          "batch_size": 4, "num_envs": 2, "posterior_samples": 32,
          "rounds": 1, "device": "cpu", "acquisition": "author_edge_entropy",
          "retraining": "restart_on_augmented_data", "alpha": 1.0}


def parameter_sha(params):
    h = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(params):
        a = np.asarray(leaf)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def get_supplied_data_scorer(args):
    # 원 코드가 호출하는 'dream' 분기만 연결한다. 점수 수식은 저자 BGe 그대로이다.
    if args.graph == "dream":
        data = pd.DataFrame(args.data).copy()
        return BGeScore(data, UniformPrior()), data, None
    return get_scorer(args)


def load_author_estimator():
    path = ROOT / "vendor/upstream/active/DAG_estimator.py"
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)
             and n.name in {"DAGEstimator", "GFlowDAGEstimator"}]
    if len(nodes) != 2:
        raise RuntimeError("Expected author classes are missing")
    ns = {"__name__": "author_gflow_isolated", "BaseEstimator": BaseEstimator,
          "copy": copy, "DAGGFlowNet": DAGGFlowNet, "optax": optax,
          "jax": jax, "jnp": jnp, "np": np, "trange": trange,
          "Namespace": Namespace, "get_scorer": get_supplied_data_scorer,
          "GFlowNetDAGEnv": partial(GFlowNetDAGEnv, num_workers=0),
          "ReplayBuffer": ReplayBuffer, "posterior_estimate": posterior_estimate}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns["GFlowDAGEstimator"]


def load_acquisition():
    path = ROOT / "vendor/upstream/active/DAG_acquisition_functions.py"
    spec = importlib.util.spec_from_file_location("author_active_acquisition", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def new_model(author_class, columns):
    model = author_class("minimal_gflow", list(columns), str(ROOT / "results"), "cpu", {})
    model.prefill = CONFIG["prefill"]
    model.num_iterations = CONFIG["updates_per_fit"]
    model.batch_size = CONFIG["batch_size"]
    model.replay_capacity = 256
    model.num_envs = CONFIG["num_envs"]
    key = jax.random.PRNGKey(SEED)
    model.key, model.subkey = jax.random.split(key)
    model.exploration_schedule = jax.jit(optax.linear_schedule(
        init_value=jnp.array(0.), end_value=jnp.array(.9),
        transition_steps=max(1, model.num_iterations // 2),
        transition_begin=model.prefill))
    # ReplayBuffer.sample의 난수를 고정하며 학습 알고리즘은 바꾸지 않는다.
    rng = np.random.default_rng(SEED + 50)
    original_sample = ReplayBuffer.sample

    class SeededReplay(ReplayBuffer):
        def sample(self, batch_size, rng=rng):
            return original_sample(self, batch_size, rng=rng)

    model.init_env.__func__.__globals__["ReplayBuffer"] = SeededReplay
    losses = []
    original_step = model.gflownet.step

    def logged_step(params, state, samples):
        output = original_step(params, state, samples)
        loss = float(output[2]["loss"])
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite author loss")
        losses.append(loss)
        return output

    model.gflownet.step = logged_step
    return model, losses


def fit_and_record(author_class, data, stage, truth):
    model, losses = new_model(author_class, data.columns)
    started = time.monotonic()
    model.fit(data, max_epochs=CONFIG["updates_per_fit"])
    # 같은 키의 초기 가중치와 비교한다. 이 초기화 결과를 학습에 다시 사용하지 않는다.
    init_params = model.gflownet.model.init(model.subkey, model.replay.dummy["adjacency"], model.replay.dummy["mask"])
    changed = parameter_sha(model.params.online) != parameter_sha(init_params)
    posterior = model.sample_models(n_samples=CONFIG["posterior_samples"])
    info = {"stage": stage, "n_rows": len(data), "score_rows": model.scorer.num_samples,
            "optimizer_steps": int(model.state.steps), "finite_losses": bool(np.isfinite(losses).all()),
            "loss_first": losses[0], "loss_last": losses[-1], "parameters_changed": changed,
            "parameter_sha256": parameter_sha(model.params.online),
            "seconds": time.monotonic() - started,
            "sampled_graphs": len(posterior),
            "all_samples_are_dags": all(nx.is_directed_acyclic_graph(nx.from_numpy_array(g, create_using=nx.DiGraph)) for g in posterior),
            "expected_adjacency_disagreements": float(np.mean(np.sum(np.abs(posterior - truth), axis=(1, 2))))}
    np.save(ROOT / f"results/{stage}_posterior.npy", posterior)
    pd.DataFrame({"update": np.arange(1, len(losses) + 1), "loss": losses}).to_csv(ROOT / f"results/{stage}_loss.csv", index=False)
    io.save(ROOT / f"results/{stage}_model.npz", params=model.params.online)
    return model, posterior, info


def main():
    start = time.monotonic()
    np.random.seed(SEED)
    args = Namespace(prior="uniform", graph="erdos_renyi_lingauss", prior_kwargs={},
                     scorer_kwargs={}, num_variables=3, num_edges=2, num_samples=128)
    _, data, graph = get_scorer(args, rng=np.random.default_rng(SEED))
    truth = nx.to_numpy_array(graph, nodelist=data.columns, weight=None)
    data.to_csv(ROOT / "results/initial_observations.csv", index=False)
    pd.DataFrame(truth, index=data.columns, columns=data.columns).to_csv(ROOT / "results/true_graph.csv")
    author_class = load_author_estimator()
    first, samples, before = fit_and_record(author_class, data, "before", truth)
    acquisition = load_acquisition()
    with np.errstate(divide="ignore", invalid="ignore"):
        ranking = acquisition.edge_entropy(list(data.columns), samples, n_query=len(data.columns))
    # 저자 framework처럼 반환된 오름차순을 뒤집어 최상위를 선택한다.
    selected = int(ranking[::-1][0])
    selected_name = str(data.columns[selected])
    ko_graph = copy.deepcopy(graph)
    ko_graph.remove_edges_from(list(ko_graph.in_edges(selected_name)))
    ko_graph.remove_cpds(selected_name)
    ko_graph.add_cpds(LinearGaussianCPD(selected_name, [0.], 0., []))
    knockout = sample_from_linear_gaussian(ko_graph, CONFIG["n_knockout"], rng=np.random.default_rng(SEED + 1))
    knockout = knockout.loc[:, data.columns]
    knockout.to_csv(ROOT / "results/selected_knockout.csv", index=False)
    augmented = pd.concat([data, knockout], ignore_index=True)
    augmented.to_csv(ROOT / "results/augmented_observations.csv", index=False)
    # active/fit의 오래된 scorer 재사용을 피하고 원 신경망/손실로 전체 자료를 재학습한다.
    second, samples_after, after = fit_and_record(author_class, augmented, "after", truth)
    checks = {
        "cpu_only": all(d.platform == "cpu" for d in jax.devices()),
        "initial_score_uses_all_rows": before["score_rows"] == 128,
        "retrain_score_uses_augmented_rows": after["score_rows"] == 160,
        "both_fits_have_12_updates": before["optimizer_steps"] == after["optimizer_steps"] == 12,
        "both_parameter_sets_updated": before["parameters_changed"] and after["parameters_changed"],
        "both_losses_finite": before["finite_losses"] and after["finite_losses"],
        "both_posteriors_are_dags": before["all_samples_are_dags"] and after["all_samples_are_dags"],
        "selected_target_valid": 0 <= selected < 3,
        "knockout_target_exactly_zero": bool((knockout[selected_name] == 0).all()),
        "appended_exactly_32_rows": len(augmented) - len(data) == 32,
        "initial_rows_preserved": bool(np.array_equal(augmented.iloc[:128].values, data.values)),
        "no_alpha_sweep": CONFIG["alpha"] == 1.0,
    }
    result = {"config": CONFIG, "versions": {"python": platform.python_version(), "jax": jax.__version__, "numpy": np.__version__, "pandas": pd.__version__},
              "devices": [str(d) for d in jax.devices()], "before": before, "after": after,
              "selection": {"ascending_author_ranking": [int(x) for x in ranking], "selected_index": selected, "selected_gene": selected_name,
                            "gene_names": list(data.columns)},
              "checks": checks, "seconds": time.monotonic() - start,
              "interpretation": "작동 확인이며 수렴, 올바른 조작 추론, 선택 효율, 논문 성능을 입증하지 않는다. BGe는 추가 KO 자료를 일반 관측으로 취급한다."}
    (ROOT / "results/smoke_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not all(checks.values()):
        raise AssertionError("One or more smoke checks failed")


if __name__ == "__main__":
    main()
