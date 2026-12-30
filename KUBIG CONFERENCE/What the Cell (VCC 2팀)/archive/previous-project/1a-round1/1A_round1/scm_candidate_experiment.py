"""예비 실험 2: 초기 관측 자료에서 후보 DAG를 선정하고 조작 반응을 평가한다.

의존성: numpy, pandas, matplotlib. 원본 01 노트북은 읽기만 한다.
후보 선정 함수에는 정답 그래프나 조작 평가 자료를 전달하지 않는다.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GENES = ("A", "B", "C", "D")


@dataclass(frozen=True)
class Config:
    # 모든 시드와 그래프에 같은 예산과 학습 규칙을 적용한다.
    seeds: tuple = (20261117, 20261118, 20261119)
    n_observational: int = 4000
    n_train: int = 2400
    n_validation: int = 800
    n_evaluation: int = 6000
    max_parents: int = 2
    top_k: int = 5
    ridge: float = 1.0
    sigma_floor: float = 0.02
    rbf_centers: tuple = (-2.0, -1.0, 0.0, 1.0, 2.0)
    close_score_threshold: float = 0.05
    target: str = "B"
    alphas: tuple = (0.2, 0.5, 0.8, 1.0)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_original_scm(notebook_path):
    """원본의 지정한 상수와 함수 정의만 읽어 재사용한다. 출력/저장 셀은 실행하지 않는다."""
    document = json.loads(Path(notebook_path).read_text(encoding="utf-8"))
    constant_names = {"GENES", "N_CELLS", "SEED", "NOISE_SIGMA"}
    function_names = {"hill", "make_exogenous_noise", "simulate_scm"}
    namespace = {"np": np, "pd": pd}
    functions = {}
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = cell["source"]
        if isinstance(source, list):
            source = "".join(source)
        source = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("%"))
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name) and target.id in constant_names:
                    namespace[target.id] = ast.literal_eval(node.value)
            elif isinstance(node, ast.FunctionDef) and node.name in function_names:
                functions[node.name] = node
    missing = (constant_names - namespace.keys()) | (function_names - functions.keys())
    if missing:
        raise ValueError(f"원본 SCM 정의 누락: {missing}")
    module = ast.Module(body=[functions[name] for name in ("hill", "make_exogenous_noise", "simulate_scm")],
                        type_ignores=[])
    exec(compile(module, str(notebook_path), "exec"), namespace)
    if tuple(namespace["GENES"]) != GENES:
        raise ValueError("원본 유전자 순서가 예상과 다르다.")
    return namespace["simulate_scm"]


def topological_order(parents):
    """알려진 정답 순서를 쓰지 않고 후보 그래프 자체의 위상 순서를 구한다."""
    order = []
    while len(order) < len(GENES):
        available = [j for j, pa in enumerate(parents) if j not in order and all(p in order for p in pa)]
        if not available:
            return None
        order.append(min(available))
    return tuple(order)


def graph_label(parents):
    edges = [f"{GENES[p]}→{GENES[j]}" for j, pa in enumerate(parents) for p in pa]
    return ", ".join(edges) if edges else "연결 없음"


def enumerate_graphs(max_parents=2):
    """4변수의 가능한 방향 연결 12개를 열거한다. 검색 상한은 2**12이다."""
    arcs = tuple((p, j) for p in range(4) for j in range(4) if p != j)
    graphs = []
    for mask in range(1 << len(arcs)):
        parents = [[] for _ in GENES]
        for bit, (p, j) in enumerate(arcs):
            if mask & (1 << bit):
                parents[j].append(p)
        parents = tuple(tuple(pa) for pa in parents)
        if max(map(len, parents)) <= max_parents and topological_order(parents) is not None:
            graphs.append(parents)
    return tuple(graphs)


def raw_features(x, parents, location, scale, centers):
    """log1p 부모 입력의 RBF와 tanh, 두 부모의 곱 특징. 결과는 비선형이다."""
    if not parents:
        return np.empty((len(x), 0))
    z = (np.log1p(x[:, parents]) - location) / scale
    blocks = []
    for col in range(len(parents)):
        rbf = np.exp(-0.5 * (z[:, col, None] - centers[None, :]) ** 2)
        blocks.append(np.column_stack((np.tanh(z[:, col]), rbf)))
    features = list(blocks)
    if len(parents) == 2:
        features.append((blocks[0][:, :, None] * blocks[1][:, None, :]).reshape(len(x), -1))
    return np.column_stack(features)


@dataclass
class LocalModel:
    node: int
    parents: tuple
    input_location: np.ndarray
    input_scale: np.ndarray
    feature_location: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    sigma: float
    centers: np.ndarray

    def location(self, x):
        features = raw_features(x, self.parents, self.input_location, self.input_scale, self.centers)
        if not self.parents:
            return np.full(len(x), self.intercept)
        standardized = (features - self.feature_location) / self.feature_scale
        return self.intercept + standardized @ self.coefficients

    def nll(self, x):
        # 원래 양수 발현값의 lognormal 밀도. log(x) Jacobian을 포함한다.
        log_y = np.log(x[:, self.node])
        error = (log_y - self.location(x)) / self.sigma
        return 0.5 * error**2 + np.log(self.sigma) + 0.5 * np.log(2 * np.pi) + log_y


def fit_local_model(train, node, parents, config):
    """학습 자료만으로 모든 변환, 계수, 잡음 크기를 추정한다."""
    log_y = np.log(train[:, node])
    intercept = float(log_y.mean())
    centers = np.asarray(config.rbf_centers)
    if parents:
        log_inputs = np.log1p(train[:, parents])
        input_location = log_inputs.mean(axis=0)
        input_scale = np.maximum(log_inputs.std(axis=0), 1e-8)
        features = raw_features(train, parents, input_location, input_scale, centers)
        feature_location = features.mean(axis=0)
        feature_scale = np.maximum(features.std(axis=0), 1e-8)
        z = (features - feature_location) / feature_scale
        coefficients = np.linalg.solve(z.T @ z + config.ridge * np.eye(z.shape[1]),
                                       z.T @ (log_y - intercept))
        residual = log_y - intercept - z @ coefficients
    else:
        input_location = input_scale = feature_location = feature_scale = coefficients = np.empty(0)
        residual = log_y - intercept
    sigma = max(float(np.sqrt(np.mean(residual**2))), config.sigma_floor)
    return LocalModel(node, parents, input_location, input_scale, feature_location,
                      feature_scale, coefficients, intercept, sigma, centers)


def select_candidates(train, validation, config):
    """입력은 초기 관측 자료뿐이며, 정답 구조와 조작 자료를 사용하지 않는다."""
    train = np.asarray(train, dtype=float)
    validation = np.asarray(validation, dtype=float)
    if train.shape[1] != 4 or validation.shape[1] != 4:
        raise ValueError("관측 자료는 A/B/C/D의 4개 열이어야 한다.")
    if not ((train > 0).all() and (validation > 0).all()
            and np.isfinite(train).all() and np.isfinite(validation).all()):
        raise ValueError("초기 관측 발현은 양수이며 유한해야 한다.")
    graphs = enumerate_graphs(config.max_parents)
    cache = {}
    local_scores = {}
    for node in range(4):
        other_nodes = [j for j in range(4) if j != node]
        for count in range(config.max_parents + 1):
            for parents in itertools.combinations(other_nodes, count):
                model = fit_local_model(train, node, parents, config)
                cache[(node, parents)] = model
                local_scores[(node, parents)] = (float(model.nll(train).mean()),
                                                 float(model.nll(validation).mean()))
    rows = []
    for index, parents in enumerate(graphs):
        rows.append({
            "graph_id": f"G{index:03d}",
            "edges": graph_label(parents),
            "n_edges": sum(map(len, parents)),
            "train_nll": sum(local_scores[(node, pa)][0] for node, pa in enumerate(parents)),
            "validation_nll": sum(local_scores[(node, pa)][1] for node, pa in enumerate(parents)),
            "graph_index": index,
        })
    # 정답 일치나 조작 성능을 tie-break 기준으로 쓰지 않는다.
    scores = pd.DataFrame(rows).sort_values(
        ["validation_nll", "n_edges", "graph_id"], kind="stable"
    ).reset_index(drop=True)
    scores.insert(0, "observational_rank", np.arange(1, len(scores) + 1))
    scores["delta_validation_nll"] = scores.validation_nll - scores.validation_nll.iloc[0]
    candidates = []
    for row in scores.head(config.top_k).to_dict("records"):
        parents = graphs[row["graph_index"]]
        candidates.append({"row": row, "parents": parents,
                           "models": tuple(cache[(node, pa)] for node, pa in enumerate(parents))})
    return candidates, scores, cache


def simulate_candidate(candidate, noise, target=None, alpha=0.0):
    """학습된 후보 SCM을 위상 순서로 샘플링하고 원본과 동일하게 생성값을 억제한다."""
    if target is not None and target not in GENES:
        raise ValueError("잘못된 조작 대상")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1 or (target is None and alpha != 0):
        raise ValueError("억제율과 조작 대상을 확인해야 한다.")
    noise = np.asarray(noise, dtype=float)
    if noise.ndim != 2 or noise.shape[1] != 4 or not np.isfinite(noise).all():
        raise ValueError("잡음 배열은 유한한 (n, 4) 배열이어야 한다.")
    order = topological_order(candidate["parents"])
    if order is None:
        raise ValueError("후보 그래프에 순환이 있다.")
    x = np.zeros_like(noise)
    for node in order:
        model = candidate["models"][node]
        with np.errstate(over="raise", invalid="raise"):
            generated = np.exp(model.location(x) + model.sigma * noise[:, node])
        x[:, node] = (1 - alpha if GENES[node] == target else 1.0) * generated
    if not np.isfinite(x).all():
        raise FloatingPointError("후보 예측에 비유한 값 발생; 조용히 clipping하지 않는다.")
    return x


def run_seed(original_scm, config, seed, output_dir):
    start = time.perf_counter()
    n = config.n_observational
    initial = original_scm(n_cells=n, seed=seed).to_numpy()
    permutation = np.random.default_rng(seed + 10000).permutation(n)
    train_ids = permutation[:config.n_train]
    validation_ids = permutation[config.n_train:config.n_train + config.n_validation]
    test_ids = permutation[config.n_train + config.n_validation:]
    train, validation, test = initial[train_ids], initial[validation_ids], initial[test_ids]
    candidates, all_scores, cache = select_candidates(train, validation, config)
    # 후보를 고정한 이후에만 조작 평가 자료를 만든다.
    evaluation_noise = np.random.default_rng(seed + 20000).normal(size=(config.n_evaluation, 4))
    true_control = original_scm(n_cells=config.n_evaluation, exogenous_noise=evaluation_noise).to_numpy()
    true_conditions = {alpha: original_scm(n_cells=config.n_evaluation, target=config.target,
                                          alpha=alpha, exogenous_noise=evaluation_noise).to_numpy()
                       for alpha in config.alphas}
    # 정답 비교는 선정 완료 이후의 평가에서만 수행한다.
    true_edges = {(0, 1), (0, 2), (1, 3), (2, 3)}
    prediction_rows, summary_rows, checks = [], [], []

    def check(name, condition):
        if not bool(condition):
            raise AssertionError(name)
        checks.append({"seed": seed, "check": name, "result": "PASS"})

    check("train/validation/test indices disjoint", len(set(train_ids) | set(validation_ids) | set(test_ids)) == n
          and len(set(train_ids) & set(validation_ids)) == 0)
    check("all candidates are unique", len({c["parents"] for c in candidates}) == config.top_k)
    check("all DAGs obey parent limit", all(topological_order(c["parents"]) is not None
          and max(map(len, c["parents"])) <= config.max_parents for c in candidates))
    check("selection uses validation order", [c["row"]["graph_id"] for c in candidates]
          == all_scores.head(config.top_k).graph_id.tolist())
    for candidate in candidates:
        row = dict(candidate["row"])
        candidate_id = row["graph_id"]
        baseline = simulate_candidate(candidate, evaluation_noise)
        check(f"{candidate_id}: alpha=0 exactly equals control", np.array_equal(
            baseline, simulate_candidate(candidate, evaluation_noise, target=config.target, alpha=0)))
        test_nll = sum(float(model.nll(test).mean()) for model in candidate["models"])
        current_edges = {(p, node) for node, pa in enumerate(candidate["parents"]) for p in pa}
        row.update(seed=seed, test_nll=test_nll, exact_true_graph=current_edges == true_edges,
                   edge_edit_distance=len(current_edges.symmetric_difference(true_edges)))
        errors, effect_errors, non_target_errors = [], [], []
        for alpha in config.alphas:
            prediction = simulate_candidate(candidate, evaluation_noise, target=config.target, alpha=alpha)
            truth = true_conditions[alpha]
            predicted_mean, true_mean = prediction.mean(axis=0), truth.mean(axis=0)
            predicted_delta = predicted_mean - baseline.mean(axis=0)
            true_delta = true_mean - true_control.mean(axis=0)
            check(f"{candidate_id}: alpha={alpha} finite nonnegative predictions",
                  np.isfinite(prediction).all() and (prediction >= 0).all())
            check(f"{candidate_id}: alpha={alpha} target scaling is correct",
                  np.allclose(prediction[:, 1], (1 - alpha) * baseline[:, 1], rtol=1e-12, atol=1e-12))
            for node, gene in enumerate(GENES):
                pa = candidate["parents"][node]
                if pa:
                    lower = train[:, pa].min(axis=0)
                    upper = train[:, pa].max(axis=0)
                    outside_fraction = float(np.mean(np.any(
                        (prediction[:, pa] < lower) | (prediction[:, pa] > upper), axis=1)))
                else:
                    outside_fraction = 0.0
                prediction_rows.append({"seed": seed, "graph_id": candidate_id,
                    "observational_rank": row["observational_rank"], "alpha": alpha, "gene": gene,
                    "true_mean": true_mean[node], "predicted_mean": predicted_mean[node],
                    "mean_error": predicted_mean[node] - true_mean[node],
                    "true_delta": true_delta[node], "predicted_delta": predicted_delta[node],
                    "delta_error": predicted_delta[node] - true_delta[node],
                    "parent_outside_train_range_fraction": outside_fraction})
            errors.extend((predicted_mean - true_mean) ** 2)
            effect_errors.extend((predicted_delta - true_delta) ** 2)
            non_target_errors.extend((predicted_delta[[0, 2, 3]] - true_delta[[0, 2, 3]]) ** 2)
        row.update(mean_response_rmse=float(np.sqrt(np.mean(errors))),
                   effect_rmse=float(np.sqrt(np.mean(effect_errors))),
                   non_target_effect_rmse=float(np.sqrt(np.mean(non_target_errors))))
        summary_rows.append(row)

    # 매 시드에 대해 동일 자료의 재선정 결과가 완전히 재현되는지 검사한다.
    again, repeated_scores, _ = select_candidates(train, validation, config)
    check("candidate selection deterministic", all_scores.equals(repeated_scores)
          and [c["parents"] for c in candidates] == [c["parents"] for c in again])
    # 방향을 미리 제한하지 않은 별도 위상 순서 열거와 그래프 집합을 비교한다.
    by_order = set()
    for order in itertools.permutations(range(4)):
        allowed = tuple((order[a], order[b]) for a in range(4) for b in range(a + 1, 4))
        for mask in range(1 << len(allowed)):
            pa = [[] for _ in GENES]
            for bit, (parent, child) in enumerate(allowed):
                if mask & (1 << bit):
                    pa[child].append(parent)
            graph = tuple(tuple(sorted(p)) for p in pa)
            if max(map(len, graph)) <= config.max_parents:
                by_order.add(graph)
    check("DAG enumeration independently verified", by_order == set(enumerate_graphs(config.max_parents)))

    seed_dir = output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    all_scores.to_csv(seed_dir / "all_graph_scores.csv", index=False)
    split = np.empty(n, dtype=object)
    split[train_ids], split[validation_ids], split[test_ids] = "train", "validation", "test"
    observed = pd.DataFrame(initial, columns=GENES)
    observed.insert(0, "split", split)
    observed.to_csv(seed_dir / "initial_observations.csv", index_label="cell_id")
    serial_models = []
    for candidate in candidates:
        models = []
        for model in candidate["models"]:
            fields = asdict(model)
            models.append({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in fields.items()})
        serial_models.append({"graph_id": candidate["row"]["graph_id"],
                              "parents": candidate["parents"], "local_models": models})
    (seed_dir / "selected_models.json").write_text(json.dumps(serial_models, indent=2), encoding="utf-8")
    diagnostics = {"seed": seed, "graphs_scored": len(all_scores),
                   "local_models_fitted_per_selection": len(cache),
                   "selection_passes": 2, "runtime_seconds": time.perf_counter() - start,
                   "train_rows": len(train), "validation_rows": len(validation), "test_rows": len(test),
                   "evaluation_rows_per_condition": config.n_evaluation}
    return pd.DataFrame(summary_rows), pd.DataFrame(prediction_rows), pd.DataFrame(checks), diagnostics


def create_figures(summary, predictions, config, output_dir):
    first_seed = config.seeds[0]
    first = summary[summary.seed == first_seed]
    ids = first.graph_id.tolist()
    palette = dict(zip(ids, plt.colormaps["tab10"](np.linspace(0, 0.8, len(ids)))))
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, gene in zip(axes, GENES):
        subset = predictions[(predictions.seed == first_seed) & (predictions.gene == gene)]
        truth = subset.drop_duplicates("alpha").sort_values("alpha")
        ax.plot(100 * truth.alpha, truth.true_mean, "k-o", linewidth=2.6, label="True SCM", zorder=10)
        for graph_id in ids:
            part = subset[subset.graph_id == graph_id].sort_values("alpha")
            ax.plot(100 * part.alpha, part.predicted_mean, "--o", markersize=4,
                    label=graph_id, color=palette[graph_id], alpha=0.85)
        ax.set(title=f"Gene {gene}", xlabel="B knockdown (%)", ylabel="Mean expression (a.u.)")
        ax.grid(alpha=0.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"Intervention predictions: seed {first_seed}")
    fig.tight_layout()
    fig.savefig(output_dir / "predicted_vs_true_means.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, gene in zip(axes, ("A", "C", "D")):
        subset = predictions[(predictions.seed == first_seed) & (predictions.gene == gene)]
        truth = subset.drop_duplicates("alpha").sort_values("alpha")
        ax.plot(100 * truth.alpha, truth.true_delta, "k-o", linewidth=2.6, label="True SCM", zorder=10)
        for graph_id in ids:
            part = subset[subset.graph_id == graph_id].sort_values("alpha")
            ax.plot(100 * part.alpha, part.predicted_delta, "--o", markersize=4,
                    color=palette[graph_id], label=graph_id)
        ax.axhline(0, color="gray", linewidth=0.6)
        ax.set(title=f"Gene {gene}: change vs control", xlabel="B knockdown (%)", ylabel="Mean change (a.u.)")
        ax.grid(alpha=0.2)
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "predicted_vs_true_changes.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for marker, seed in zip(("o", "s", "^"), config.seeds):
        subset = summary[summary.seed == seed]
        ax.scatter(subset.delta_validation_nll, subset.non_target_effect_rmse, marker=marker,
                   s=65, alpha=0.8, label=f"Seed {seed}")
        for row in subset.itertuples():
            ax.annotate(str(row.observational_rank), (row.delta_validation_nll, row.non_target_effect_rmse),
                        xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Validation NLL gap from selected best (nats/cell)",
           ylabel="Non-target intervention effect RMSE (a.u.)",
           title="Observational fit vs intervention accuracy")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "observational_fit_vs_intervention_error.png", dpi=170)
    plt.close(fig)


def write_report(summary, predictions, diagnostics, config, output_dir):
    lines = ["# 예비 실험 2 결과", "", "## 수행 범위", "",
             "초기 관측 데이터의 학습/검증 분할만으로 후보 DAG를 선정한 뒤, 별도로 생성한 B 억제 반응을 평가하였다.",
             "후보 선정은 검증 NLL의 오름차순이며 조작 반응이나 정답 구조를 사용하지 않았다.", "",
             "## 설정", "",
             f"- 시드: {', '.join(map(str, config.seeds))}",
             f"- 초기 관측 표본: {config.n_observational}개 (학습 {config.n_train}, 검증 {config.n_validation}, 별도 관측 시험 {config.n_observational - config.n_train - config.n_validation})",
             f"- 조작 평가: 조건별 독립 가상 세포 {config.n_evaluation}개, B 억제율 20/50/80/100%",
             f"- 검색 상한: 방향 연결 마스크 4096개, 유전자당 최대 부모 {config.max_parents}개",
             f"- 선정 후보: 시드별 상위 {config.top_k}개, 추가 조작 자료로 재선정하지 않음",
             f"- 국소 모델: log 발현의 RBF/tanh ridge 회귀와 Gaussian 잔차; ridge={config.ridge}",
             "- 반복 최적화 없음. 국소 부모 집합을 캐시하여 계산량을 제한하였다.", "", "## 후보별 결과", "",
             "| 시드 | 관측 순위 | 후보 | 구조 | 검증 NLL | 별도 관측 NLL | 평균 반응 RMSE | 비대상 변화량 RMSE | 정답 구조 일치 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in summary.itertuples():
        lines.append(f"| {row.seed} | {row.observational_rank} | {row.graph_id} | {row.edges} | {row.validation_nll:.4f} | {row.test_nll:.4f} | {row.mean_response_rmse:.4f} | {row.non_target_effect_rmse:.4f} | {row.exact_true_graph} |")
    lines.extend(["", "NLL은 원래 발현 공간의 결합 밀도로 계산한 nats/cell이며 낮을수록 좋다. 연속 밀도이므로 음수일 수 있다.",
                  "평균 반응 RMSE는 4개 억제율과 4개 유전자에 걸친 평균 발현 예측 오차이다.",
                  "비대상 변화량 RMSE는 B를 제외한 A/C/D의 대조군 대비 변화 예측 오차이다.", "", "## 적합도가 비슷한 후보의 비교", ""])
    for seed in config.seeds:
        subset = summary[summary.seed == seed]
        close = subset[subset.delta_validation_nll <= config.close_score_threshold]
        if len(close) < 2:
            lines.append(f"- 시드 {seed}: 검증 NLL 차이 {config.close_score_threshold} 이내 후보가 {len(close)}개여서 비슷한 적합도 후보 간 비교 근거가 부족하다.")
        else:
            low, high = close.non_target_effect_rmse.min(), close.non_target_effect_rmse.max()
            lines.append(f"- 시드 {seed}: NLL 차이 {config.close_score_threshold} 이내 후보 {len(close)}개. 비대상 변화량 RMSE 범위 {low:.4f}~{high:.4f}.")
    correct = summary[summary.exact_true_graph]
    if len(correct):
        lines.extend(["", "### 정답 구조에서도 남는 오차", "",
                      f"정답 구조와 일치한 후보 {len(correct)}개의 비대상 변화량 RMSE 범위는 {correct.non_target_effect_rmse.min():.4f}~{correct.non_target_effect_rmse.max():.4f}이다.",
                      "구조가 맞아도 학습한 함수가 강한 억제로 생성된 입력을 잘 외삽하지 못할 수 있다. 따라서 후보 간 오차 차이를 구조 오류만의 효과로 해석할 수 없다.",
                      "intervention_predictions.csv의 parent_outside_train_range_fraction은 부모 입력 중 하나라도 학습 표본의 해당 변수 최소~최대 범위를 벗어난 가상 세포의 비율이다.",
                      "이 비율은 단순한 주변 범위 진단이며 공동 분포의 지지 영역이나 외삽 오류의 원인을 완전히 판별하지는 못한다."])
    lines.extend(["", "'비슷한 적합도' 기준은 결과 확인 전 고정한 요약 기준이며 통계적 동등성을 의미하지 않는다.",
                  "오차 크기를 본 뒤 후보를 교체하거나 시드를 선택하지 않았다. 차이가 작은 경우도 그대로 보고한다.", "", "## 구현 검증", "",
                  "- 독립적인 두 가지 DAG 열거 방식의 일치, 분할 비중복, 후보 선정 재현성을 확인하였다.",
                  "- 모든 후보에서 alpha=0의 대조군 일치, 대상 B의 억제 비율 일치, 유한한 예측을 확인하였다.",
                  "- 원본 01 노트북의 SHA-256 보존을 확인하였다.", "", "## 해석과 한계", "",
                  "이 실험은 관측 적합도와 조작 예측이 일치하는지 확인하는 구현 예비 실험이다. 실험 추천이나 선택 효율을 검증한 결과가 아니다.",
                  "정답 구조를 복원했다고 하더라도 이 특정 시뮬레이터와 모델 가정 아래의 결과이며 일반적인 생물학적 기전 입증은 아니다.",
                  "RBF ridge 조건부 lognormal은 원본 Hill SCM의 근사이며, 정답 그래프를 포함해도 함수 근사 오차가 남을 수 있다. 신경망이나 완전한 베이지안 모형은 아니다.",
                  "관측 범위 밖 입력, 특히 B=0에서는 외삽 오차가 클 수 있다. 높은 검증 점수만으로 이 영역의 예측을 보장할 수 없다.",
                  "모수 불확실성, 잠재 교란, 피드백과 실제 실험 잡음은 다루지 않았다. 세 시드는 같은 정답 구조에서 표본 변동만 바꾼 것이며 독립 조절망 검증은 아니다.",
                  "평가용 SCM의 동일 난수를 후보 간 공유한 것은 Monte Carlo 변동을 줄이는 장치이며 실제 세포별 대응 관측을 가정하지 않는다.",
                  "검증 NLL 순위를 사후확률로 해석하지 않으며 정답 구조 일치 여부는 후보 선정 이후에만 계산하였다.", "", "## 다음 단계", "",
                  "1. 전체 예측 차이가 구조, 함수 외삽, 잡음 근사 중 어디에서 생기는지 점검한다.",
                  "2. 후보 불확실성과 모수 불확실성의 표현 방법을 정한다.",
                  "3. 정보이득 계산과 실험 선택은 별도 구현하고, 이번 결과로 선택의 효율을 주장하지 않는다.", "", "## 실행 기록", ""])
    for item in diagnostics:
        lines.append(f"- 시드 {item['seed']}: 그래프 {item['graphs_scored']}개 평가, 선정 1회당 국소 모델 {item['local_models_fitted_per_selection']}개 학습, 재현성 확인 포함 {item['selection_passes']}회 선정, {item['runtime_seconds']:.2f}초.")
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(project_dir=None, config=None):
    project_dir = Path(project_dir or Path(__file__).resolve().parent)
    config = config or Config()
    output_dir = project_dir / "outputs" / "candidate_models"
    output_dir.mkdir(parents=True, exist_ok=True)
    notebook_path = project_dir / "01_scm_simulation.ipynb"
    before = digest(notebook_path)
    original_scm = load_original_scm(notebook_path)
    summaries, predictions, checks, diagnostics = [], [], [], []
    for seed in config.seeds:
        print(f"시드 {seed}: 후보 생성과 평가 시작", flush=True)
        summary, prediction, validation, diagnostic = run_seed(original_scm, config, seed, output_dir)
        summaries.append(summary)
        predictions.append(prediction)
        checks.append(validation)
        diagnostics.append(diagnostic)
        print(f"완료: {diagnostic['graphs_scored']}개 그래프, {diagnostic['runtime_seconds']:.2f}초", flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    prediction = pd.concat(predictions, ignore_index=True)
    validation = pd.concat(checks, ignore_index=True)
    if digest(notebook_path) != before:
        raise AssertionError("원본 노트북 변경 감지")
    summary.to_csv(output_dir / "candidate_summary.csv", index=False)
    prediction.to_csv(output_dir / "intervention_predictions.csv", index=False)
    alpha_error_rows = []
    for (seed, graph_id, alpha), frame in prediction.groupby(["seed", "graph_id", "alpha"]):
        non_target = frame[frame.gene != config.target]
        alpha_error_rows.append({"seed": int(seed), "graph_id": graph_id, "alpha": float(alpha),
                                "mean_response_rmse": float(np.sqrt(np.mean(frame.mean_error**2))),
                                "effect_rmse": float(np.sqrt(np.mean(frame.delta_error**2))),
                                "non_target_effect_rmse": float(np.sqrt(np.mean(non_target.delta_error**2)))})
    pd.DataFrame(alpha_error_rows).to_csv(output_dir / "candidate_errors_by_alpha.csv", index=False)
    validation.to_csv(output_dir / "validation_results.csv", index=False)
    metadata = {"config": asdict(config), "diagnostics": diagnostics,
                "source_notebook_sha256": before, "source_notebook_unchanged": True,
                "selection_input": "observational train and validation only",
                "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "matplotlib": matplotlib.__version__, "validation_count": len(validation)}
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    create_figures(summary, prediction, config, output_dir)
    write_report(summary, prediction, diagnostics, config, output_dir)
    return {"summary": summary, "predictions": prediction, "validation": validation,
            "metadata": metadata, "output_dir": output_dir}


if __name__ == "__main__":
    results = run_experiment()
    print(results["summary"].to_string(index=False))
    print(f"총 {len(results['validation'])}개 검증 통과")
