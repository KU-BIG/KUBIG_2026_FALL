"""저자 신경망/SG-MCMC를 유지한 프로젝트용 조작 생성 및 조건부 학습 확장.

논문 자체의 구현이 아니다. masked 방식은 조작 표적의 밀도를 제외한다.
scaled 방식은 Gaussian 기전의 변수변환과 Jacobian으로 억제율을 학습에도 반영한다.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
# 기존 가상환경은 읽기만 한다. 새 환경에 없는 패키지만 기존 설치를 재사용한다.
existing = REPO / "1A_author_reproduction/.venv/lib/python3.12/site-packages"
if existing.exists():
    sys.path.insert(0, str(existing))
sys.path.insert(0, str(ROOT / "vendor"))
# Python 3.12에서 원 코드의 distutils.util import를 제공하는 호환성 초기화이다.
# 새로운 모델 계산을 도입하지 않으며 vendor 파일은 변경하지 않는다.
import setuptools
import distutils.util
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "results/mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / "results/cache"))

import numpy as np
import pandas as pd
import torch
from functorch import vmap
from causica.datasets.dataset import Dataset
from causica.datasets.variables import Variable, Variables
from causica.models.bayesdag.bayesdag_nonlinear import BayesDAGNonLinear
import causica.models.bayesdag.bayesdag_nonlinear as nonlinear_module
from causica.utils.fast_data_loader import FastTensorDataLoader

GENES = tuple("ABCD")


def digest_tensors(items):
    h = hashlib.sha256()
    for item in items:
        a = item.detach().cpu().contiguous().numpy()
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def model_digest(model):
    return digest_tensors([model.p, *model.icgnn_params,
                           *model.helper_network.parameters(),
                           model.likelihoods["continuous"].logscale_base])


def load_scm():
    """원 노트북의 상수와 함수만 로드하고 저장 셀은 실행하지 않는다."""
    p = REPO / "1A_round1/01_scm_simulation.ipynb"
    ns = {"np": np, "pd": pd}; nodes = []
    for c in json.loads(p.read_text())["cells"]:
        if c["cell_type"] != "code": continue
        source = "\n".join(s for s in "".join(c["source"]).splitlines()
                           if not s.lstrip().startswith("%"))
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in {"GENES", "N_CELLS", "SEED", "NOISE_SIGMA"}:
                nodes.append(node)
            if isinstance(node, ast.FunctionDef) and node.name in {"hill", "make_exogenous_noise", "simulate_scm"}:
                nodes.append(node)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(p), "exec"), ns)
    return ns["simulate_scm"]


class ConditionalInterventionBayesDAG(BayesDAGNonLinear):
    """조작한 유전자의 밀도를 제외한 조건부 학습 확장이다.

조작한 유전자의 밀도를 제외하고 관측된 실제 표적값으로 자손의 기전을 학습한다.
원 신경망, 사전분포, SG-MCMC/VI 갱신 코드는 상속하며 vendor는 수정하지 않는다.
    기본 masked 방식은 부분 억제 joint likelihood나 알파 추정 모델이 아니다.
    선택적인 scaled 방식은 가정된 억제율을 Gaussian 변수변환 밀도에 넣는다.
"""
    def _create_dataset_for_bayesdag(self, dataset, config):
        data = np.asarray(dataset.train_data_and_mask[0], dtype=np.float32)
        mask = np.asarray(self.intervened_mask, dtype=np.float32)
        if data.shape != mask.shape or not np.isin(mask, [0, 1]).all():
            raise ValueError("조작 표지는 데이터와 같은 (N, 4) 이진 배열이어야 한다.")
        columns = [data, mask]
        if getattr(self, 'likelihood_mode', 'masked') == 'scaled':
            columns.append(np.asarray(self.assumed_efficiency, dtype=np.float32))
        self.augmented_train = torch.tensor(np.concatenate(columns, axis=1))
        return FastTensorDataLoader(self.augmented_train, torch.ones_like(self.augmented_train),
                                    batch_size=config["batch_size"], shuffle=True), len(data)

    def run_train(self, dataset, train_config_dict=None, report_progress_callback=None):
        writers = []; old = nonlinear_module.SummaryWriter
        def tracked(*args, **kwargs):
            w = old(*args, **kwargs); writers.append(w); return w
        nonlinear_module.SummaryWriter = tracked
        try:
            super().run_train(dataset, train_config_dict, report_progress_callback)
        finally:
            nonlinear_module.SummaryWriter = old
            for w in writers: w.flush(); w.close()
        # 저자 posterior 추출도 추가 학습을 하므로 표지를 함께 보관한다.
        self.train_data = self.augmented_train.clone()

    def data_likelihood(self, X, A_samples, dataset_size, use_param_weights=False, return_prior=False):
        raw = X[:, :self.num_nodes]
        mask = X[:, self.num_nodes:2*self.num_nodes] if X.shape[1] >= 2*self.num_nodes else torch.zeros_like(raw)
        self._current_intervention_mask = mask
        self._current_remaining = None
        if getattr(self, 'likelihood_mode', 'masked') == 'scaled' and X.shape[1] == 3*self.num_nodes:
            alpha = X[:, 2*self.num_nodes:]
            remaining = 1-mask*alpha
            if bool(((remaining == 0) & (raw != 0)).any()):
                raise ValueError('완전 억제 가정은 0이 아닌 실제 표적값과 양립하지 않는다. joint likelihood를 임의로 유한하게 만들지 않는다.')
            self._current_remaining = remaining
        try:
            return super().data_likelihood(raw, A_samples, dataset_size,
                                          use_param_weights, return_prior)
        finally:
            self._current_intervention_mask = None
            self._current_remaining = None

    def _log_prob(self, x, predict, intervention_mask=None, **kwargs):
        row_mask = getattr(self, "_current_intervention_mask", None)
        if row_mask is None or not bool(row_mask.any()):
            return super()._log_prob(x, predict, intervention_mask, **kwargs)
        remaining = getattr(self, '_current_remaining', None)
        if remaining is not None:
            # X_j=s_j*(f_j+Z_j)의 변수변환 밀도이다. s=0은 0 고정인 별도 원자이다.
            safe = torch.where(remaining > 0, remaining, torch.ones_like(remaining))
            lp = self.likelihoods['continuous'].log_prob((x/safe).unsqueeze(1)-predict)
            jac = -torch.log(safe)
            keep = remaining > 0
            if lp.dim() == 4:
                jac = jac.unsqueeze(0).unsqueeze(-2)
                keep = keep.unsqueeze(0).unsqueeze(-2)
            return ((lp+jac)*keep).sum(-1)
        # 원 Gaussian log_prob 계산을 그대로 사용하고, 합산 전 표적 항만 제외한다.
        residual = x.unsqueeze(1) - predict
        lp = self.likelihoods["continuous"].log_prob(residual)
        m = row_mask
        while m.dim() < lp.dim(): m = m.unsqueeze(0)
        # predict는 (chain, N, 1, D), 표지는 (1, N, 1, D)로 정렬한다.
        if lp.dim() == 4: m = row_mask.unsqueeze(0).unsqueeze(-2)
        return (lp * (1-m)).sum(-1)


def fit_model(data, intervention_mask, out, seed, epochs=16, chains=4,
              likelihood_mode='masked', assumed_alpha=None):
    """정답 그래프와 평가값은 받지 않는다. scaled 방식에는 가정 효율만 전달한다."""
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    variables = Variables([Variable(g, True, "continuous", lower=-10., upper=10.) for g in GENES])
    model = ConditionalInterventionBayesDAG("conditional_bayesdag", variables, str(out / "model"),
                                          torch.device("cpu"), num_chains=chains,
                                          sinkhorn_n_iter=100, lambda_sparse=1., sparse_init=True)
    model.intervened_mask = np.asarray(intervention_mask, dtype=np.float32)
    if likelihood_mode not in {'masked', 'scaled'}: raise ValueError('알 수 없는 학습 방식')
    model.likelihood_mode = likelihood_mode
    if likelihood_mode == 'scaled':
        if assumed_alpha is None: raise ValueError('scaled 방식에는 가정 억제율이 필요하다.')
        efficiency = np.broadcast_to(np.asarray(assumed_alpha, dtype=np.float32), np.shape(data)).copy()
        if not np.isfinite(efficiency).all() or not ((efficiency >= 0) & (efficiency <= 1)).all():
            raise ValueError('가정 억제율은 0~1이어야 한다.')
        model.assumed_efficiency = efficiency
        if np.any((model.intervened_mask == 1) & (efficiency == 1) & (np.asarray(data) != 0)):
            raise ValueError('완전 억제 가정과 0이 아닌 관측 표적값의 support mismatch')
    graph_args = {"num_variables": 4, "exp_edges": None, "exp_edges_per_node": None,
                  "graph_type": None, "seed": seed}
    dataset = Dataset(np.asarray(data, dtype=np.float32), np.ones_like(data), variables=variables,
                      graph_args=graph_args)
    before = model_digest(model); t = time.monotonic()
    model.run_train(dataset, {"batch_size": 32, "max_epochs": epochs,
                             "standardize_data_mean": False, "standardize_data_std": False})
    after = model_digest(model)
    assert before != after
    pd.DataFrame(data, columns=GENES).to_csv(out / "training.csv", index=False)
    pd.DataFrame(intervention_mask, columns=GENES).to_csv(out / "intervention_mask.csv", index=False)
    info = {"n_rows": len(data), "epochs": epochs, "chains": chains, "seed": seed,
            "before_sha256": before, "after_sha256": after,
            "seconds": time.monotonic()-t, "likelihood_mode": likelihood_mode,
            "alpha_in_likelihood": likelihood_mode == 'scaled',
            "conditional_target_mask": likelihood_mode == 'masked'}
    (out / "fit.json").write_text(json.dumps(info, indent=2))
    return model


def freeze_posterior(model, seed, graphs=8, samples_per_graph=128):
    """native 추출은 모델을 갱신하므로 복사본에서 한 번만 추출한다."""
    before = model_digest(model); candidate = copy.deepcopy(model)
    torch.manual_seed(seed); np.random.seed(seed)
    weighted, params, buffers = candidate.get_weighted_adj_matrix(samples=graphs)
    noise = candidate._sample_base(graphs*samples_per_graph).reshape(graphs, samples_per_graph, 4)
    snapshot = {"weighted": weighted.detach().clone(),
                "params": tuple(p.detach().clone() for p in params),
                "buffers": tuple(p.detach().clone() for p in buffers),
                "noise": noise.detach().clone(), "seed": seed}
    assert before == model_digest(model)
    assert torch.isfinite(weighted).all() and torch.isfinite(noise).all()
    return snapshot


def predict_samples(model, snapshot, target=None, alpha=0.):
    """X_j=(1-alpha)*(f_j(X_pa)+Z_j). DAG는 d번 갱신 후 정확히 전파된다."""
    if target is not None and target not in GENES: raise ValueError("알 수 없는 표적")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1: raise ValueError("억제율은 0~1")
    if target is None and alpha != 0: raise ValueError("억제할 표적이 필요하다.")
    z = snapshot["noise"]; x = torch.zeros_like(z); scale = torch.ones(4)
    if target is not None: scale[GENES.index(target)] = 1-alpha
    with torch.no_grad():
        for _ in range(4):
            mu = vmap(model.ICGNN.predict, in_dims=(0, 0, 0, 0))(
                snapshot["params"], snapshot["buffers"], x, snapshot["weighted"])
            x = (mu.reshape_as(x) + z) * scale
    if not torch.isfinite(x).all(): raise FloatingPointError("유한하지 않은 예측")
    return x.numpy()


def author_edge_scores(adjacency):
    """동일한 원 저자 함수를 AST로 로드한다. 효율 알파 입력은 원래 없다."""
    p = REPO / "1A_author_reproduction/vendor/upstream/active/DAG_acquisition_functions.py"
    utility = REPO / "1A_author_reproduction/vendor/upstream/utils.py"
    ns = {"np": np}
    for file, allowed in [(utility, {"H"}), (p, {"choose_based_on_edge_matrix", "edge_entropy"})]:
        nodes = [n for n in ast.parse(file.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in allowed]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(file), "exec"), ns)
    n = len(adjacency); probs = adjacency.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = ns["H"](np.array([probs, probs.T, (1-adjacency-adjacency.transpose(0,2,1)).mean(0)]))
        scores = ((1-h)*probs*h.sum(axis=0)).sum(axis=1)
        rank = ns["edge_entropy"](list(GENES), adjacency, n_query=4)
    assert np.array_equal(np.argsort(scores), rank)
    return scores


def rank_candidates(model, snapshot, available, assumed_alpha):
    """원 기준과 프로젝트 추가 기준을 함께 기록한다. 추가 기준은 EIG가 아니다."""
    adjacency = (snapshot["weighted"].numpy() != 0).astype(int)
    paper = author_edge_scores(adjacency)
    control = predict_samples(model, snapshot).mean(axis=1)
    records = []
    for g in available:
        # 직접 억제한 유전자 자체의 감소만으로 선택되지 않도록 비표적 반응만 사용한다.
        means = predict_samples(model, snapshot, g, assumed_alpha).mean(axis=1)
        other = [j for j in range(4) if j != GENES.index(g)]
        response = means[:, other]-control[:, other]
        score = float(response.var(axis=0, ddof=0).mean())
        records.append({"target": g, "assumed_alpha": assumed_alpha,
                        "author_edge_entropy": float(paper[GENES.index(g)]),
                        "project_response_disagreement": score})
    return pd.DataFrame(records)
