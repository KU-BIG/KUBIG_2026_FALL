"""Tests for g2s.evaluate: val functions (evaluate_val, save_val_artifacts, rank helpers) and the
official test path (OfficialEvalAdapter, _run_official_test, evaluate_test, full_gallery_recall).

The test path uses small fake datasets shaped like the official MMLandmarks query / index sets
(``.images``, ``.sample_ids``, items ``(img, label, index)``, distractors first); no test data.

Tiny 24-block CLIP on CPU, no data, no network. The CLIP here uses ``projection_dim=768`` and
the heads ``output_dim=512`` so the saved embeddings pass ``Embeddings``' default width checks
(512 / 768); everything else follows ``TINY_CLIP_CONFIG`` (AGENTS 5). Fixtures of
test_train.py are re-defined here in small form (they cannot be imported across files).
"""
from __future__ import annotations

import copy
import logging
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

import g2s.model as g2s_model
from conftest import TINY_CLIP_CONFIG
from g2s import artifacts as A
from g2s.artifacts import RANKS_COLUMNS, Embeddings, RunWriter
from g2s.config import PATH_KEYS, Config, load_config
import g2s.checkpoint as g2s_checkpoint
import g2s.evaluate as E
from g2s.evaluate import (OfficialEvalAdapter, _pessimistic_ranks, _rank_metrics, _run_official_test,
                          _similarity, evaluate_test, evaluate_val, full_gallery_recall,
                          save_val_artifacts)
from g2s.model import G2SModel
from g2s.train import (autocast_ctx, finalize_val_artifacts, info_nce, make_synthetic_data,
                       prepare_run_dir, train)

REPO = Path(__file__).resolve().parents[1]
SWEEP = REPO / "configs" / "train" / "lrsweep_shared_g4s4_lr1e-5.yaml"
IMG = TINY_CLIP_CONFIG["image_size"]
CPU = torch.device("cpu")
HEAD_DIM, CLIP_DIM = 512, 768          # Embeddings defaults (repo guide §2-1)
LOG_SCALE = torch.tensor(math.log(1 / 0.07))
RESULT_KEYS = {"val_loss", "val_r1", "val_mrr", "ranks"}


# ---------------------------------------------------------------- fixtures / helpers
@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")


@pytest.fixture
def clip768() -> CLIPVisionModelWithProjection:
    """Tiny 24-block CLIP whose visual_projection outputs 768 (= real feat_clip width)."""
    torch.manual_seed(0)
    return CLIPVisionModelWithProjection(CLIPVisionConfig(**{**TINY_CLIP_CONFIG, "projection_dim": CLIP_DIM})).eval()


def tiny_model(clip, tower: str = "shared", gd: int = 4, sd: int = 4) -> G2SModel:
    torch.manual_seed(1)                                  # head init
    return G2SModel(copy.deepcopy(clip), tower, gd, sd, output_dim=HEAD_DIM, grad_ckpt=False)


def make_batches(n: int, bs: int, seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fixed batches (last one may be smaller); satellite = flipped ground + noise; ids 100.."""
    gen = torch.Generator().manual_seed(seed)
    ground = torch.rand(n, 3, IMG, IMG, generator=gen)                          # [n, 3, H, W]
    sat = ground.flip(-1) + 0.1 * torch.randn(n, 3, IMG, IMG, generator=gen)
    lid = torch.arange(100, 100 + n, dtype=torch.int64)
    return [(ground[i:i + bs], sat[i:i + bs], lid[i:i + bs]) for i in range(0, n, bs)]


def val_ids_for(batches) -> list[tuple[int, str, str]]:
    return [(int(i), f"g{int(i)}", f"s{int(i)}") for b in batches for i in b[2]]


def reference_outputs(model, batches, precision):
    """Training-step style: only the forward under autocast; per-batch info_nce outside it."""
    model.eval()
    gs, ss, losses, sizes = [], [], [], []
    with torch.no_grad():
        for g_img, s_img, _ in batches:
            with autocast_ctx(CPU, precision):
                g, s = model(g_img, s_img)                # [B, D]
            gs.append(g.float())
            ss.append(s.float())
            losses.append((g, s))
            sizes.append(len(g))
    return torch.cat(gs), torch.cat(ss), losses, sizes


def weighted(values, sizes) -> float:
    return sum(v * b for v, b in zip(values, sizes)) / sum(sizes)


def new_writer(tmp_path) -> RunWriter:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return RunWriter(run_dir)


# ---- train() wiring (small copies of the test_train.py fixtures)
@pytest.fixture
def base_cfg(tmp_path) -> Config:
    p = tmp_path / "paths.yaml"
    p.write_text(yaml.safe_dump({k: str(tmp_path / k) for k in PATH_KEYS}), encoding="utf-8")
    return load_config(SWEEP, p, seed=427)


def make_cfg(base: Config, **over) -> Config:
    d = {**base.to_dict(), "batch_size": 16, "batch_size_val": 16, "epochs": 1, "num_workers": 0}
    mode = over.get("mode", d["mode"])
    d.update(debug=(mode == "debug"))
    if mode != "run" and "run_name" not in over:
        d["run_name"] = f"{mode}_{d['run_name']}"
    d.update(over)
    return Config(d)


@pytest.fixture
def tiny_build(clip768, monkeypatch):
    """build_model -> the 768-projection tiny CLIP (train() seeds right before the call)."""
    def fn(cfg):
        return G2SModel(copy.deepcopy(clip768), cfg.tower, cfg.g_depth, cfg.s_depth, cfg.output_dim,
                        cfg.grad_ckpt, cfg.temperature, cfg.train_projection)
    monkeypatch.setattr(g2s_model, "build_model", fn)
    return fn


def run_train(cfg, data):
    writer = RunWriter(prepare_run_dir(cfg))
    train(cfg, CPU, data, eval_fn=evaluate_val, writer=writer)
    return writer.dir


# ---------------------------------------------------------------- 1-3 rank helper
def test_ranks_identity():
    ranks = _pessimistic_ranks(torch.eye(5))
    assert ranks.dtype == np.int64 and ranks.tolist() == [1] * 5
    assert _rank_metrics(ranks) == (1.0, 1.0)


def test_ranks_known_matrix_and_permutation():
    sim = torch.tensor([[.9, .1, .2, .3],
                        [.8, .5, .1, .0],
                        [.7, .6, .4, .2],
                        [.1, .2, .3, .0]])
    ranks = _pessimistic_ranks(sim)
    assert ranks.tolist() == [1, 2, 3, 4]
    r1, mrr = _rank_metrics(ranks)
    assert r1 == 0.25 and mrr == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)

    # features: every query = e1; gallery j at angle base[perm[j]] with an arbitrary norm
    # -> rank_i = #{j : cos(angle_j) >= cos(angle_i)} = perm[i] + 1 (checks L2 normalization too)
    base = torch.tensor([0.0, 20.0, 45.0, 70.0, 89.0]) * math.pi / 180
    perm = torch.tensor([3, 0, 4, 1, 2])
    ang = base[perm]
    norms = torch.tensor([5.0, 0.3, 2.0, 7.0, 1.0])
    gallery = torch.stack([ang.cos(), ang.sin()], 1) * norms[:, None]          # [5, 2]
    query = torch.tensor([[1.0, 0.0]]).repeat(5, 1) * 3.0                      # [5, 2]
    assert _pessimistic_ranks(_similarity(query, gallery)).tolist() == (perm + 1).tolist()


def test_ranks_ties_are_pessimistic():
    ranks = _pessimistic_ranks(torch.full((6, 6), 0.3))
    assert ranks.tolist() == [6] * 6
    assert _rank_metrics(ranks) == (0.0, pytest.approx(1 / 6))

    partial = torch.tensor([[.5, .5, .2],          # tie with one other -> 2
                            [.1, .3, .3],          # tie with one other -> 2
                            [.2, .2, .2]])         # all tied -> 3
    assert _pessimistic_ranks(partial).tolist() == [2, 2, 3]

    nan_row = torch.eye(4)
    nan_row[2, 2] = float("nan")
    assert _pessimistic_ranks(nan_row).tolist() == [1, 1, 4, 1]

    # collapse: every embedding identical -> every query rank N, not 1
    same = torch.ones(7, 16)
    assert _pessimistic_ranks(_similarity(same, same * 2)).tolist() == [7] * 7


# ---------------------------------------------------------------- 4-8 evaluate_val
class SpreadModel(torch.nn.Module):
    """Fixed random linear map on pixels (satellite un-flipped): well-separated embeddings.

    A randomly initialized tiny CLIP gives nearly identical embeddings (loss ~ log B whatever
    the scale), so it cannot reveal a missing ``.exp()``; this model can.
    """

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(2)
        self.proj = torch.nn.Linear(3 * IMG * IMG, 64)

    def forward(self, ground, satellite):
        return self.proj(ground.flatten(1)), self.proj(satellite.flip(-1).flatten(1))   # [B, 64] each


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
@pytest.mark.parametrize("kind", ["tiny_clip", "spread"])
def test_val_loss_matches_info_nce(clip768, precision, kind):
    model = tiny_model(clip768) if kind == "tiny_clip" else SpreadModel()
    batches = make_batches(16, 8)
    _, _, pairs, sizes = reference_outputs(model, batches, precision)
    expected = weighted([float(info_nce(g, s, LOG_SCALE)) for g, s in pairs], sizes)
    res = evaluate_val(model, batches, CPU, precision, LOG_SCALE)
    assert res["val_loss"] == pytest.approx(expected, abs=1e-6)
    if kind == "spread":
        # a receiver that forgot .exp() (multiplier = log value) or exp'ed twice gives clearly other values
        no_exp = weighted([float(info_nce(g, s, LOG_SCALE.log())) for g, s in pairs], sizes)
        double_exp = weighted([float(info_nce(g, s, LOG_SCALE.exp())) for g, s in pairs], sizes)
        assert abs(res["val_loss"] - no_exp) > 0.1
        assert abs(res["val_loss"] - double_exp) > 0.1


def test_val_loss_weighted_uneven_last_batch(clip768):
    model = tiny_model(clip768)
    batches = make_batches(20, 8)
    assert [len(b[2]) for b in batches] == [8, 8, 4]
    _, _, pairs, sizes = reference_outputs(model, batches, "fp32")
    losses = [float(info_nce(g, s, LOG_SCALE)) for g, s in pairs]
    expected = (8 * losses[0] + 8 * losses[1] + 4 * losses[2]) / 20
    res = evaluate_val(model, batches, CPU, "fp32", LOG_SCALE)
    assert res["val_loss"] == pytest.approx(expected, abs=1e-6)
    assert abs(expected - float(np.mean(losses))) > 1e-4          # weighting actually matters here
    assert len(res["ranks"]) == 20


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_evaluate_val_return_types(clip768, precision):
    model = tiny_model(clip768)
    batches = make_batches(20, 8)
    res = evaluate_val(model, iter(batches), CPU, precision, LOG_SCALE)   # one-shot iterator is fine
    assert set(res) == RESULT_KEYS
    for k in ("val_loss", "val_r1", "val_mrr"):
        assert type(res[k]) is float
    ranks = res["ranks"]
    assert isinstance(ranks, np.ndarray) and ranks.dtype == np.int64 and ranks.shape == (20,)
    assert ranks.min() >= 1 and ranks.max() <= 20
    assert 0.0 <= res["val_r1"] <= res["val_mrr"] <= 1.0
    g, s, _, _ = reference_outputs(model, batches, precision)
    expected = _pessimistic_ranks(_similarity(g, s))
    assert np.array_equal(ranks, expected)
    assert (res["val_r1"], res["val_mrr"]) == _rank_metrics(expected)


def test_evaluate_val_no_side_effects(clip768):
    model = tiny_model(clip768)
    model.train()
    batches = make_batches(12, 8)
    before = {k: v.clone() for k, v in model.state_dict().items()}       # params + buffers
    rng_torch, rng_py, rng_np = torch.get_rng_state(), random.getstate(), np.random.get_state()
    evaluate_val(model, batches, CPU, "bf16", model.logit_scale)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert torch.equal(torch.get_rng_state(), rng_torch)
    assert random.getstate() == rng_py
    np_after = np.random.get_state()
    assert np_after[0] == rng_np[0] and np.array_equal(np_after[1], rng_np[1]) and np_after[2:] == rng_np[2:]
    assert model.training is False                       # model.train() is restored by train.py
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("precision", ["fp16", "bf32"])
def test_bad_precision(clip768, tmp_path, precision):
    model = tiny_model(clip768)
    batches = make_batches(8, 8)
    with pytest.raises(ValueError, match="precision"):
        evaluate_val(model, batches, CPU, precision, LOG_SCALE)
    writer = new_writer(tmp_path)
    with pytest.raises(ValueError, match="precision"):
        save_val_artifacts(model, batches, val_ids_for(batches), writer, CPU, precision)
    assert not (writer.dir / "val").exists()


# ---------------------------------------------------------------- 9 train() wiring
def test_train_with_real_evaluate_val(base_cfg, tiny_build, caplog):
    caplog.set_level(logging.INFO)
    cfg = make_cfg(base_cfg, mode="debug", epochs=2, batch_size_val=12)
    assert cfg.train_probe
    data = make_synthetic_data(cfg, n_train=32, n_val=20, image_size=IMG, seed=0)
    run_dir = run_train(cfg, data)
    assert "eval_fn pre-check passed" in caplog.text
    log = A.Run(run_dir).log_epoch()
    assert len(log) == 2
    for col in ("val_loss", "val_r1", "val_mrr", "trainprobe_r1", "trainprobe_mrr"):
        assert log[col].notna().all(), col
    for col in ("val_r1", "val_mrr", "trainprobe_r1", "trainprobe_mrr"):
        assert ((log[col] >= 0) & (log[col] <= 1)).all(), col
    assert (log["val_mrr"] >= 1 / 20).all()               # rank <= N
    assert (log["val_loss"] > 0).all()


# ---------------------------------------------------------------- 10-12 save_val_artifacts
@pytest.mark.parametrize("tower,gd,sd,n", [("shared", 4, 4, 20), ("separate", 2, 4, 20), ("shared", 4, 4, 6)])
def test_save_val_artifacts(clip768, tmp_path, tower, gd, sd, n):
    model = tiny_model(clip768, tower, gd, sd)
    batches = make_batches(n, 8)
    val_ids = val_ids_for(batches)
    writer = new_writer(tmp_path)
    save_val_artifacts(model, batches, val_ids, writer, CPU, "bf16")

    val_dir = writer.dir / "val"
    assert sorted(p.name for p in val_dir.iterdir()) == ["emb_ground.npz", "emb_satellite.npz", "ranks.csv"]
    g_ref, s_ref, _, _ = reference_outputs(model, batches, "bf16")      # model.forward path
    for kind, prefix, ref in (("ground", "g", g_ref), ("satellite", "s", s_ref)):
        emb = Embeddings.load(val_dir / f"emb_{kind}.npz")             # default 512 / 768 checks
        assert emb.feat_head.dtype == np.float16 and emb.feat_head.shape == (n, HEAD_DIM)
        assert emb.feat_clip.dtype == np.float16 and emb.feat_clip.shape == (n, CLIP_DIM)
        assert emb.landmark_id.dtype == np.int64 and emb.landmark_id.tolist() == [v[0] for v in val_ids]
        assert emb.image_id.dtype.kind == "U"
        assert emb.image_id.tolist() == [f"{prefix}{v[0]}" for v in val_ids]
        # encode + head == model.forward (same fp16 values)
        assert np.array_equal(emb.feat_head, ref.numpy().astype(np.float16))

    df = pd.read_csv(val_dir / "ranks.csv", dtype={"query_image_id": str, "top10_gallery_ids": str})
    assert tuple(df.columns) == RANKS_COLUMNS
    assert (df["rank_official"] == df["rank_full"]).all()
    assert df["query_image_id"].tolist() == [v[1] for v in val_ids]
    assert df["landmark_id"].tolist() == [v[0] for v in val_ids]
    res = evaluate_val(model, batches, CPU, "bf16", LOG_SCALE)
    assert df["rank_full"].tolist() == res["ranks"].tolist()

    sat_ids = [v[2] for v in val_ids]
    sim = _similarity(g_ref, s_ref).numpy()
    expected_top = np.argsort(-sim, axis=1, kind="stable")[:, :min(10, n)]   # independent of torch.sort
    for i, cell in enumerate(df["top10_gallery_ids"]):
        ids = cell.split(" ")
        assert len(ids) == min(10, n) and set(ids) <= set(sat_ids)
        assert ids == [sat_ids[j] for j in expected_top[i]]


def test_save_val_artifacts_bad_val_ids(clip768, tmp_path):
    model = tiny_model(clip768)
    batches = make_batches(10, 4)
    val_ids = val_ids_for(batches)
    writer = new_writer(tmp_path)
    with pytest.raises(ValueError, match="entries"):
        save_val_artifacts(model, batches, val_ids[:-1], writer, CPU, "fp32")
    swapped = list(val_ids)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    with pytest.raises(ValueError, match="order"):
        save_val_artifacts(model, batches, swapped, writer, CPU, "fp32")
    assert not (writer.dir / "val").exists()                            # nothing written


def test_finalize_with_save_val_artifacts(base_cfg, tiny_build):
    cfg = make_cfg(base_cfg, mode="debug", epochs=1)
    data = make_synthetic_data(cfg, n_train=32, n_val=20, image_size=IMG, seed=0)
    run_dir = run_train(cfg, data)
    assert finalize_val_artifacts(run_dir, data, CPU, cfg.precision, save_val_artifacts) is True
    val_dir = run_dir / "val"
    assert sorted(p.name for p in val_dir.iterdir()) == ["emb_ground.npz", "emb_satellite.npz", "ranks.csv"]
    assert len(Embeddings.load(val_dir / "emb_ground.npz")) == 20
    assert len(pd.read_csv(val_dir / "ranks.csv")) == 20


# ================================================================ official test path
NO_CUDA_WARN = pytest.mark.filterwarnings("ignore:.*CUDA is not available")


class FakeEvalSet(torch.utils.data.Dataset):
    """Official-style eval set: ``.images`` (paths), ``.sample_ids``, items (x, label, index)."""

    def __init__(self, x: torch.Tensor, labels, prefix: str, ext: str) -> None:
        self.x = x
        self.sample_ids = [int(v) for v in labels]
        self.images = [f"/fake/{prefix}/{prefix}{i:03d}{ext}" for i in range(len(x))]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.sample_ids[i], i


class Take(torch.nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.n = n

    def forward(self, z):
        return z[:, : self.n]


class FeatModel(torch.nn.Module):
    """G2SModel-shaped stub: ``encode`` = the input row itself ([B, 768]), heads = first 512 columns.
    Lets a test place every embedding exactly."""

    def __init__(self) -> None:
        super().__init__()
        self.ground_head = Take(HEAD_DIM)
        self.satellite_head = Take(HEAD_DIM)

    def encode(self, x, modality):
        return x.float()

    def forward(self, ground=None, satellite=None):
        return (None if ground is None else self.ground_head(self.encode(ground, "ground")),
                None if satellite is None else self.satellite_head(self.encode(satellite, "satellite")))


def vec(deg: float) -> torch.Tensor:
    """[768] unit vector at angle ``deg`` in the first two dims."""
    v = torch.zeros(CLIP_DIM)
    v[0], v[1] = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return v


def vec_set(degs, labels, prefix: str, ext: str) -> "FakeEvalSet":
    return FakeEvalSet(torch.stack([vec(d) for d in degs]), labels, prefix, ext)


def loaders(q, g, bs: int = 4, shuffle: bool = False):
    return (torch.utils.data.DataLoader(q, bs, shuffle=shuffle),
            torch.utils.data.DataLoader(g, bs, shuffle=shuffle))


def official_direct(model, q, g, precision, bs=4):
    """The official evaluate_retrieval with a non-recording adapter (reference)."""
    from mmlandmarks import metrics as M
    conf = SimpleNamespace(device=CPU, normalize_features=True, verbose=False)
    return M.evaluate_retrieval(conf, OfficialEvalAdapter(model, precision, record=False),
                                *loaders(q, g, bs), "ground", "satellite", topk=1000)


def run_core(model, q, g, tmp_path, precision="fp32", name="run", bs=4, **kw):
    run_dir = tmp_path / name
    run_dir.mkdir()
    writer = RunWriter(run_dir)
    res = _run_official_test(model, *loaders(q, g, bs), writer, CPU, precision,
                             expected_counts=(len(q), len(g)), verbose=False, **kw)
    return res, run_dir / "test"


TEST_FILES = ["emb_gallery_satellite.npz", "emb_query_ground.npz", "metrics_official.json",
              "ranks.csv", "retrieval_official.csv"]


def read_ranks(test_dir: Path) -> pd.DataFrame:
    return pd.read_csv(test_dir / "ranks.csv", dtype={"query_image_id": str, "top10_gallery_ids": str})


def tiny_clip_sets(n_dis: int = 12, q_labels=(1, 1, 2, 3, 4, 4), seed: int = 0):
    """Random images: gallery = n_dis distractors (-1) then one positive per landmark 1..4."""
    gen = torch.Generator().manual_seed(seed)
    labels_g = [-1] * n_dis + [1, 2, 3, 4]
    g = FakeEvalSet(torch.rand(len(labels_g), 3, IMG, IMG, generator=gen), labels_g, "s", ".png")
    q = FakeEvalSet(torch.rand(len(q_labels), 3, IMG, IMG, generator=gen), q_labels, "g", ".jpg")
    return q, g


# ---------------------------------------------------------------- T1-2 full_gallery_recall
def test_full_gallery_recall_values():
    ranks = [1, 2, 7, 11, 1]
    expected = {"full_R@1": 40.0, "full_R@10": 80.0}
    for r in (ranks, np.array(ranks), pd.Series(ranks), np.array(ranks, dtype=float)):
        out = full_gallery_recall(r)
        assert out == pytest.approx(expected) and list(out) == ["full_R@1", "full_R@10"]
        assert all(type(v) is float for v in out.values())
    assert full_gallery_recall(ranks, ks=(1, 5, 20)) == pytest.approx(
        {"full_R@1": 40.0, "full_R@5": 60.0, "full_R@20": 100.0})


@pytest.mark.parametrize("bad,match", [([], "non-empty"), ([[1, 2]], "1-D"), ([0, 1], "1-based"),
                                       ([-3], "1-based"), ([1.5, 2], "integers"),
                                       ([1, float("nan")], "integers"), (["1"], "integers")])
def test_full_gallery_recall_bad_input(bad, match):
    with pytest.raises(ValueError, match=match):
        full_gallery_recall(bad)
    with pytest.raises(ValueError, match="k must be"):
        full_gallery_recall([1, 2], ks=(0,))


# ---------------------------------------------------------------- T3-4 OfficialEvalAdapter
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_adapter_matches_model(clip768, precision):
    model = tiny_model(clip768).eval()
    img = make_batches(4, 4)[0][0]                                        # [4, 3, H, W]
    adapter = OfficialEvalAdapter(model, precision)
    with torch.no_grad(), autocast_ctx(CPU, precision):
        ref_g, ref_s = model(img, img)
    with torch.no_grad():
        out_g = adapter(img, None, None, None)
        out_s = adapter(None, img, None, None)
    assert len(out_g) == 4 and out_g[1:] == (None, None, None)
    assert out_s[0] is None and out_s[2:] == (None, None)
    assert torch.equal(out_g[0], ref_g) and torch.equal(out_s[1], ref_s)
    for modality, ref in (("ground", ref_g), ("satellite", ref_s)):
        rec = adapter.records[modality]
        assert len(rec["head"]) == len(rec["clip"]) == 1
        assert rec["head"][0].device.type == "cpu" and torch.equal(rec["head"][0], ref)
        assert rec["clip"][0].shape == (4, CLIP_DIM)
    with pytest.raises(ValueError, match="ground / satellite"):
        adapter(None, None, {"ids": img}, None)
    with pytest.raises(ValueError, match="precision"):
        OfficialEvalAdapter(model, "fp16")
    no_rec = OfficialEvalAdapter(model, precision, record=False)
    with torch.no_grad():
        no_rec(img, None, None, None)
    assert no_rec.records["ground"]["head"] == []


def test_adapter_module_and_autocast(clip768):
    model = tiny_model(clip768)
    adapter = OfficialEvalAdapter(model)
    assert isinstance(adapter, torch.nn.Module) and adapter.m is model
    adapter.eval()
    assert model.training is False
    adapter.train()
    assert model.training is True
    adapter.eval()
    assert {id(p) for p in adapter.parameters()} == {id(p) for p in model.parameters()}
    # autocast follows the input's device.type (cpu here) and overrides an outer autocast
    img = make_batches(2, 2)[0][0]
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        g_bf16 = adapter(img)[0]
        g_fp32 = OfficialEvalAdapter(model, "fp32")(img)[0]
    assert g_bf16.dtype == torch.bfloat16 and g_fp32.dtype == torch.float32


# ---------------------------------------------------------------- T5 official extract_features / buffer order
@NO_CUDA_WARN
def test_adapter_with_official_extract_features(clip768):
    from mmlandmarks import metrics as M
    model = tiny_model(clip768)
    q, _ = tiny_clip_sets()
    loader = torch.utils.data.DataLoader(q, 4)
    adapter = OfficialEvalAdapter(model, "bf16")
    conf = SimpleNamespace(device=CPU, normalize_features=True, verbose=False)
    feats, labels, idx = M.extract_features(conf, adapter, loader, "ground")
    assert feats.shape == (len(q), HEAD_DIM) and feats.dtype == torch.float32
    assert labels.tolist() == q.sample_ids and idx.tolist() == list(range(len(q)))
    ref = E._official_features(adapter.records["ground"]["head"], CPU)
    assert torch.equal(feats, ref)                       # our replay == official post-processing
    assert adapter.records["satellite"]["head"] == []


@NO_CUDA_WARN
def test_buffer_order_matches_sample_ids(tmp_path):
    """Each embedding carries its own label in dim 2 -> recorded rows must follow sample_ids."""
    def tagged(labels, degs):
        x = torch.stack([vec(d) for d in degs])
        x[:, 2] = torch.tensor(labels, dtype=torch.float32)
        return x
    g_labels = [-1] * 9 + [7, 3, 5]
    q_labels = [5, 3, 7, 3, 5]
    g = FakeEvalSet(tagged(g_labels, range(0, 60, 5)), g_labels, "s", ".png")
    q = FakeEvalSet(tagged(q_labels, [1, 2, 3, 4, 6]), q_labels, "g", ".jpg")
    run_core(FeatModel(), q, g, tmp_path, bs=5)                         # batches not aligned to sizes
    test_dir = tmp_path / "run" / "test"
    for kind, ds in (("query_ground", q), ("gallery_satellite", g)):
        emb = Embeddings.load(test_dir / f"emb_{kind}.npz")
        assert emb.landmark_id.tolist() == ds.sample_ids
        assert emb.feat_head[:, 2].astype(np.int64).tolist() == ds.sample_ids   # recorded order
        assert emb.feat_clip[:, 2].astype(np.int64).tolist() == ds.sample_ids
        assert emb.image_id.tolist() == [Path(p).stem for p in ds.images]
    # a shuffled loader is refused before anything runs
    writer_dir = tmp_path / "shuffled"
    writer_dir.mkdir()
    with pytest.raises(ValueError, match="dataset order"):
        _run_official_test(FeatModel(), *loaders(q, g, shuffle=True), RunWriter(writer_dir), CPU, "fp32",
                           expected_counts=None, verbose=False)
    assert not (writer_dir / "test").exists()


# ---------------------------------------------------------------- T6 _run_official_test vs official
@NO_CUDA_WARN
def test_run_official_test_matches_official(clip768, tmp_path):
    model = tiny_model(clip768)
    q, g = tiny_clip_sets()
    _, ref_metrics, ref_results = official_direct(model, q, g, "bf16")
    res, test_dir = run_core(model, q, g, tmp_path, precision="bf16")

    assert sorted(p.name for p in test_dir.iterdir()) == TEST_FILES
    run = A.Run(test_dir.parent)
    assert run.metrics_official("test") == ref_metrics                  # official metrics as-is
    retrieval = run.retrieval_official("test")
    assert list(retrieval.columns) == list(ref_results)
    assert retrieval["rank_of_first_correct"].tolist() == [int(v) for v in ref_results["rank_of_first_correct"]]
    assert retrieval["query_id"].tolist() == q.sample_ids

    official_full = np.asarray(ref_results["rank_of_first_correct"])
    df = read_ranks(test_dir)
    assert tuple(df.columns) == RANKS_COLUMNS
    assert df["rank_full"].tolist() == official_full.tolist()
    assert res["n_rank_mismatch"] == 0
    assert (df["rank_official"] <= df["rank_full"]).all()
    for k in (1, 5, 10):
        assert float(np.mean(df["rank_official"] <= k)) * 100 == pytest.approx(ref_metrics[f"Recall@{k}"])
    assert float(np.median(df["rank_full"])) == ref_metrics["Median Rank"]
    lab = dict(zip((Path(p).stem for p in g.images), g.sample_ids))
    for cell, top5 in zip(df["top10_gallery_ids"], ref_results["top5_ids"]):
        ids = cell.split(" ")
        assert len(ids) == 10 and len(set(ids)) == 10
        assert [lab[i] for i in ids[:5]] == [int(v) for v in top5]

    for k, v in ref_metrics.items():
        assert res[k] == v
    assert {k: res[k] for k in ("full_R@1", "full_R@10")} == full_gallery_recall(official_full)

    qe = run.embeddings("test", "query_ground")
    ge = run.embeddings("test", "gallery_satellite")
    assert len(qe) == len(q) and len(ge) == len(g)
    assert qe.feat_head.dtype == np.float16 and ge.feat_clip.shape == (len(g), CLIP_DIM)
    assert ge.landmark_id.tolist() == [-1] * 12 + [1, 2, 3, 4]
    with torch.no_grad(), autocast_ctx(CPU, "bf16"):
        ref_g = torch.cat([model(x, None)[0] for x, _, _ in torch.utils.data.DataLoader(q, 4)])
    assert np.array_equal(qe.feat_head, ref_g.float().numpy().astype(np.float16))


# ---------------------------------------------------------------- T7 distractor effect
@NO_CUDA_WARN
def test_distractor_effect_on_ranks(tmp_path):
    """exp2 design §11-3: positive at full rank 7 with 5 distractors above -> official rank 2."""
    g = vec_set([1, 2, 3, 4, 5, 60, 65, 70, 75, 80, 10, 7], [-1] * 10 + [1, 2], "s", ".png")  # posA 10°, posB 7°
    q = vec_set([0, 7.5], [1, 2], "g", ".jpg")
    _, _, ref_results = official_direct(FeatModel(), q, g, "fp32")
    res, test_dir = run_core(FeatModel(), q, g, tmp_path)
    df = read_ranks(test_dir)
    assert df["rank_full"].tolist() == [7, 1] == [int(v) for v in ref_results["rank_of_first_correct"]]
    assert df["rank_official"].tolist() == [2, 1]
    assert res["Recall@1"] == pytest.approx(50.0) and res["Recall@5"] == pytest.approx(100.0)
    assert res["full_R@1"] == pytest.approx(50.0) and res["full_R@10"] == pytest.approx(100.0)
    assert df["top10_gallery_ids"][0].split(" ")[:7] == ["s000", "s001", "s002", "s003", "s004", "s011", "s010"]


# ---------------------------------------------------------------- T8 ties, mismatch warning, write order
@NO_CUDA_WARN
def test_ties_follow_official_not_pessimistic(tmp_path):
    g = vec_set([0] * 11 + [90], [-1] * 10 + [1, 2], "s", ".png")      # 10 distractors tie with posA
    q = vec_set([0, 90], [1, 2], "g", ".jpg")
    _, _, ref_results = official_direct(FeatModel(), q, g, "fp32")
    res, test_dir = run_core(FeatModel(), q, g, tmp_path)
    df = read_ranks(test_dir)
    official = [int(v) for v in ref_results["rank_of_first_correct"]]
    assert df["rank_full"].tolist() == official and res["n_rank_mismatch"] == 0
    sim = _similarity(q.x[:, :HEAD_DIM], g.x[:, :HEAD_DIM])
    pessimistic = int((sim[0] >= sim[0, 10]).sum())                  # 11 items share the top score
    assert pessimistic == 11 and df["rank_full"][0] != pessimistic


@NO_CUDA_WARN
def test_rank_mismatch_warns_and_still_writes(tmp_path, monkeypatch, caplog):
    from mmlandmarks import metrics as M
    real = M.evaluate_retrieval

    def tampered(*a, **kw):
        r1, metrics, results = real(*a, **kw)
        results["rank_of_first_correct"][0] += 1
        return r1, metrics, results
    monkeypatch.setattr(M, "evaluate_retrieval", tampered)
    g = vec_set([3 * i + 0.5 for i in range(16)], [-1] * 12 + [1, 2, 3, 4], "s", ".png")
    q = vec_set(range(6), [1, 1, 2, 3, 4, 4], "g", ".jpg")
    caplog.set_level(logging.WARNING, logger="g2s.evaluate")
    res, test_dir = run_core(FeatModel(), q, g, tmp_path)
    assert res["n_rank_mismatch"] == 1
    assert "1 / 6 queries" in caplog.text and "differs" in caplog.text
    assert sorted(p.name for p in test_dir.iterdir()) == TEST_FILES
    official = A.Run(test_dir.parent).retrieval_official("test")["rank_of_first_correct"]
    df = read_ranks(test_dir)
    assert official[0] == df["rank_full"][0] + 1                       # ranks.csv keeps the recomputed rank
    assert (official[1:] == df["rank_full"][1:]).all()


@NO_CUDA_WARN
def test_official_files_written_before_recompute(tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("recompute failed")
    monkeypatch.setattr(E, "_official_ranking", boom)
    g = vec_set([5 * i for i in range(12)], [-1] * 10 + [1, 2], "s", ".png")
    q = vec_set([1, 52], [1, 2], "g", ".jpg")
    with pytest.raises(RuntimeError, match="recompute failed"):
        run_core(FeatModel(), q, g, tmp_path)
    assert sorted(p.name for p in (tmp_path / "run" / "test").iterdir()) == \
        ["metrics_official.json", "retrieval_official.csv"]


# ---------------------------------------------------------------- T9 test_targets.yaml
def write_targets(tmp_path, targets) -> Path:
    p = tmp_path / "test_targets.yaml"
    p.write_text(yaml.safe_dump({"targets": targets}), encoding="utf-8")
    return p


def test_evaluate_test_refuses_unlisted(tmp_path, monkeypatch):
    def must_not_load(*a, **kw):
        raise AssertionError("load_checkpoint called for a refused run")
    monkeypatch.setattr(g2s_checkpoint, "load_checkpoint", must_not_load)
    run_dir = tmp_path / "exp2_shared_g4s4_seed427"
    run_dir.mkdir()
    (run_dir / "ckpt_best.pt").write_bytes(b"")
    cfg = SimpleNamespace(data_root=str(tmp_path), backbone="x")
    cases = [([], "not in"),
             ([{"run": "exp2_separate_g4s4_seed427", "checkpoint": "ckpt_best.pt"}], "not in"),
             ([{"run": run_dir.name, "checkpoint": "ckpt_last.pt"}], "checkpoint")]
    for targets, match in cases:
        with pytest.raises(ValueError, match=match):
            evaluate_test(run_dir, cfg, CPU, targets_path=write_targets(tmp_path, targets))
        assert not (run_dir / "test").exists()
    with pytest.raises(ValueError, match="checkpoint"):                 # listed best, asked last
        evaluate_test(run_dir, cfg, CPU, checkpoint="ckpt_last.pt",
                      targets_path=write_targets(tmp_path, [{"run": run_dir.name, "checkpoint": "ckpt_best.pt"}]))
    (run_dir / "ckpt_best.pt").unlink()
    with pytest.raises(FileNotFoundError):                              # listed but file missing
        evaluate_test(run_dir, cfg, CPU, targets_path=write_targets(tmp_path, [{"run": run_dir.name}]))
    assert not (run_dir / "test").exists()
    # the real file lists only R0 (no regular run is tested until the team fixes targets)
    real = yaml.safe_load((REPO / "configs" / "test_targets.yaml").read_text(encoding="utf-8"))["targets"]
    assert [t["run"] for t in real] == [E.R0_TARGET_RUN]


def test_evaluate_test_listed_run_wiring(tmp_path, monkeypatch):
    run_dir = tmp_path / "exp2_shared_g4s4_seed427"
    run_dir.mkdir()
    (run_dir / "ckpt_best.pt").write_bytes(b"")
    stub = FeatModel().train()
    loaded, called = [], {}

    def fake_load(path, **kw):
        loaded.append((path, kw))
        return stub, {"config": {"precision": "fp32"}}
    monkeypatch.setattr(g2s_checkpoint, "load_checkpoint", fake_load)
    monkeypatch.setattr(E, "_official_test_loaders", lambda cfg: ("QL", "GL"))

    def spy(model, ql, gl, writer, device, precision="bf16", **kw):
        called.update(model=model, ql=ql, gl=gl, dir=writer.dir, precision=precision, kw=kw)
        return {"Recall@1": 1.0}
    monkeypatch.setattr(E, "_run_official_test", spy)
    cfg = SimpleNamespace(data_root=str(tmp_path), backbone="x", hf_cache="/hf")
    targets = write_targets(tmp_path, [{"run": run_dir.name, "checkpoint": "ckpt_best.pt"}])
    assert evaluate_test(run_dir, cfg, CPU, targets_path=targets) == {"Recall@1": 1.0}
    assert loaded == [(run_dir / "ckpt_best.pt", {"hf_cache": "/hf"})]
    assert called["model"] is stub and stub.training is False
    assert (called["ql"], called["gl"], called["dir"], called["precision"]) == ("QL", "GL", run_dir, "fp32")
    assert called["kw"] == {}                                           # default counts 18,688 / 100,539
    assert (E.N_TEST_QUERY, E.N_TEST_GALLERY) == (18_688, 100_539)


# ---------------------------------------------------------------- T10 counts
def test_count_mismatch_refused_before_writing(tmp_path):
    g = vec_set([5 * i for i in range(12)], [-1] * 10 + [1, 2], "s", ".png")
    q = vec_set([1, 52], [1, 2], "g", ".jpg")
    for i, counts in enumerate([(3, 12), (2, 13), (18_688, 100_539)]):
        run_dir = tmp_path / f"r{i}"
        run_dir.mkdir()
        with pytest.raises(ValueError, match="counts"):
            _run_official_test(FeatModel(), *loaders(q, g), RunWriter(run_dir), CPU, "fp32",
                               expected_counts=counts, verbose=False)
        assert not (run_dir / "test").exists()


# ================================================================ R0: official pretrained checkpoint
def _tiny_full_clip_config():
    from transformers import CLIPConfig
    return CLIPConfig(vision_config={**TINY_CLIP_CONFIG, "projection_dim": CLIP_DIM},
                      text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=2, vocab_size=64, max_position_embeddings=16),
                      projection_dim=CLIP_DIM)


def _fake_pretrained_clip(*args, **kwargs):
    """Stands in for CLIPModel.from_pretrained: the same tiny 'pretrained' CLIP every call."""
    from transformers import CLIPModel
    torch.manual_seed(5)
    return CLIPModel(_tiny_full_clip_config()).eval()


def pretrained_vision():
    """vision_fn: our vision tower with the same 'pretrained' weights as the official backbone."""
    v = CLIPVisionModelWithProjection(CLIPVisionConfig(**{**TINY_CLIP_CONFIG, "projection_dim": CLIP_DIM}))
    full = _fake_pretrained_clip().state_dict()
    v.load_state_dict({k: t for k, t in full.items() if k.startswith(("vision_model.", "visual_projection."))})
    return v.eval()


def other_vision():
    """vision_fn whose weights differ from the official backbone."""
    torch.manual_seed(99)
    return CLIPVisionModelWithProjection(CLIPVisionConfig(**{**TINY_CLIP_CONFIG, "projection_dim": CLIP_DIM})).eval()


@pytest.fixture
def official_model(monkeypatch):
    """Real official MmlCLIP (tiny CLIP inside), heads trained away from init so they matter."""
    from mmlandmarks.models.encoders import CLIPModel
    from mmlandmarks.models.mml_clip import MmlCLIP
    monkeypatch.setattr(CLIPModel, "from_pretrained", staticmethod(_fake_pretrained_clip))
    torch.manual_seed(6)
    m = MmlCLIP("tiny-official", output_dim=HEAD_DIM)
    with torch.no_grad():
        for p in list(m.ground_projector.parameters()) + list(m.satellite_projector.parameters()):
            p.add_(0.05 * torch.randn_like(p))
        m.logit_scale.fill_(3.9)
    return m.eval()


def save_ckpt(tmp_path, obj, name="weights_best.pth") -> Path:
    p = tmp_path / name
    torch.save(obj, p)
    return p


def expected_ignored(sd) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in sd:
        g = next((p for p in E._OFF_IGNORED if k == p or k.startswith(p)), None)
        if g is not None:
            out[g] = out.get(g, 0) + 1
    return out


# ---------------------------------------------------------------- R1 output equality (core)
def test_official_load_matches_official_forward(official_model, tmp_path):
    path = save_ckpt(tmp_path, official_model.state_dict())
    model, meta = E.load_official_checkpoint(path, vision_fn=pretrained_vision)
    x_g, x_s = make_batches(4, 4)[0][:2]
    with torch.no_grad():
        ref_g, ref_s, _, _ = official_model(x_g, x_s)
        g, s = model(x_g, x_s)
        z = model.encode(x_g, "ground")
        ref_z = official_model.image_encoder(x_g)
    torch.testing.assert_close(z, ref_z, atol=1e-5, rtol=0)
    torch.testing.assert_close(g, ref_g, atol=1e-5, rtol=0)
    torch.testing.assert_close(s, ref_s, atol=1e-5, rtol=0)
    assert not torch.allclose(g, s)                                   # the two heads really differ
    assert model.tower == "shared" and (model.g_depth, model.s_depth) == (0, 0)


# ---------------------------------------------------------------- R2 strict key / shape checks
@pytest.mark.parametrize("case,match", [
    ("missing_head", "missing keys"),
    ("missing_vision", "missing keys"),
    ("unknown_top", "unexpected keys"),
    ("unknown_vision", "unexpected keys"),
    ("shape", "shape mismatch"),
])
def test_official_load_rejects_bad_keys(official_model, tmp_path, case, match):
    sd = dict(official_model.state_dict())
    if case == "missing_head":
        del sd["ground_projector.2.bias"]
    elif case == "missing_vision":
        del sd["image_encoder.clip_model.vision_model.post_layernorm.weight"]
    elif case == "unknown_top":
        sd["extra_head.weight"] = torch.zeros(2)
    elif case == "unknown_vision":
        sd["image_encoder.clip_model.vision_model.extra.weight"] = torch.zeros(2)
    else:
        sd["satellite_projector.0.weight"] = torch.zeros(HEAD_DIM, CLIP_DIM + 1)
    with pytest.raises(RuntimeError, match=match):
        E.load_official_checkpoint(save_ckpt(tmp_path, sd), vision_fn=pretrained_vision)


# ---------------------------------------------------------------- R3 ignored keys are recorded
def test_official_load_meta_records_ignored(official_model, tmp_path):
    import hashlib
    sd = dict(official_model.state_dict())
    sd["image_encoder.clip_model.vision_model.embeddings.position_ids"] = torch.arange(5)[None]   # old transformers
    path = save_ckpt(tmp_path, sd)
    _, meta = E.load_official_checkpoint(path, vision_fn=pretrained_vision)
    ign = expected_ignored(sd)
    assert {"text_encoder.", "text_projector.", "location_encoder.", "logit_scale",
            "image_encoder.clip_model.text_model."} <= set(ign)
    assert meta["ignored"] == {**ign, "*.position_ids": 1}
    vision_keys = [k for k in sd if k.startswith(("image_encoder.clip_model.vision_model.",
                                                  "image_encoder.clip_model.visual_projection."))
                   and not k.endswith("position_ids")]
    assert meta["n_loaded"] == len(vision_keys) + 8                    # 2 heads x 2 Linear x (w, b)
    assert meta["n_loaded"] + sum(meta["ignored"].values()) == len(sd)
    assert meta["official_logit_scale"] == pytest.approx(3.9)
    assert meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta["source"] == str(path)


# ---------------------------------------------------------------- R4 backbone vs pretrained
def test_official_load_backbone_diff(official_model, tmp_path):
    path = save_ckpt(tmp_path, official_model.state_dict())
    _, same = E.load_official_checkpoint(path, vision_fn=pretrained_vision)
    model, other = E.load_official_checkpoint(path, vision_fn=other_vision)
    assert same["backbone_max_abs_diff_vs_pretrained"] == 0.0
    assert other["backbone_max_abs_diff_vs_pretrained"] > 1e-3
    x = make_batches(2, 2)[0][0]
    with torch.no_grad():                                              # weights still come from the file
        torch.testing.assert_close(model(x, None)[0], official_model(x)[0], atol=1e-5, rtol=0)


# ---------------------------------------------------------------- R5 frozen, eval
def test_official_load_frozen_eval(official_model, tmp_path):
    model, _ = E.load_official_checkpoint(save_ckpt(tmp_path, official_model.state_dict()),
                                          vision_fn=pretrained_vision)
    assert all(not p.requires_grad for p in model.parameters())
    assert not any(m.training for m in model.modules())


# ---------------------------------------------------------------- R6 evaluate_val wiring (no R0 val in evaluate_r0)
def test_official_model_runs_evaluate_val(official_model, tmp_path):
    model, _ = E.load_official_checkpoint(save_ckpt(tmp_path, official_model.state_dict()),
                                          vision_fn=pretrained_vision)
    batches = make_batches(12, 8)
    res = evaluate_val(model, batches, CPU, "bf16", model.logit_scale)
    assert set(res) == RESULT_KEYS and math.isfinite(res["val_loss"])
    g, s, _, _ = reference_outputs(model, batches, "bf16")
    assert np.array_equal(res["ranks"], _pessimistic_ranks(_similarity(g, s)))


# ---------------------------------------------------------------- R7 evaluate_r0
def r0_setup(tmp_path, official_model, targets):
    path = save_ckpt(tmp_path, official_model.state_dict())
    cfg = SimpleNamespace(output_dir=str(tmp_path / "runs"), data_root=str(tmp_path / "data"),
                          backbone="ours", num_workers=0)
    return path, cfg, write_targets(tmp_path, targets)


@NO_CUDA_WARN
def test_evaluate_r0_writes_test_files(official_model, tmp_path, monkeypatch, caplog):
    path, cfg, targets = r0_setup(tmp_path, official_model, [{"run": "R0_official", "checkpoint": "weights_best.pth"}])
    q, g = tiny_clip_sets()
    seen = {}

    def fake_loaders(c, backbone=None):
        seen["backbone"] = backbone
        return loaders(q, g)
    monkeypatch.setattr(E, "_official_test_loaders", fake_loaders)
    monkeypatch.setattr(E, "N_TEST_QUERY", len(q))
    monkeypatch.setattr(E, "N_TEST_GALLERY", len(g))
    caplog.set_level(logging.INFO, logger="g2s.evaluate")
    res = E.evaluate_r0(path, cfg, CPU, targets_path=targets, vision_fn=pretrained_vision)

    test_dir = tmp_path / "runs" / "R0_official" / "test"
    assert sorted(p.name for p in test_dir.iterdir()) == TEST_FILES
    assert seen["backbone"] == E.OFFICIAL_BACKBONE
    assert res["r0_delta_Recall@1"] == pytest.approx(res["Recall@1"] - 19.40)
    assert res["r0_delta_mAP"] == pytest.approx(res["mAP"] - 24.88)
    assert res["r0_within_tol"] is False and "R0 outside" in caplog.text   # random tiny model
    assert res["r0_load_meta"]["format"] == "plain" and res["n_rank_mismatch"] == 0
    assert not (tmp_path / "runs" / "R0_official" / "val").exists()       # test only


def test_evaluate_r0_within_tolerance(official_model, tmp_path, monkeypatch, caplog):
    path, cfg, targets = r0_setup(tmp_path, official_model, [{"run": "R0_official"}])
    monkeypatch.setattr(E, "_official_test_loaders", lambda c, backbone=None: ("QL", "GL"))
    seen = {}

    def spy(model, ql, gl, writer, device, precision="bf16", **kw):
        seen.update(precision=precision, kw=kw, dir=writer.dir)
        return {"Recall@1": 19.55, "mAP": 24.70, "n_rank_mismatch": 0}
    monkeypatch.setattr(E, "_run_official_test", spy)
    caplog.set_level(logging.INFO, logger="g2s.evaluate")
    res = E.evaluate_r0(path, cfg, CPU, targets_path=targets, vision_fn=pretrained_vision)
    assert res["r0_within_tol"] is True and "R0 within" in caplog.text
    assert seen["precision"] == "bf16" and seen["kw"] == {"expected_counts": (18_688, 100_539)}
    assert seen["dir"] == tmp_path / "runs" / "R0_official"


def test_evaluate_r0_refused_without_target(official_model, tmp_path, monkeypatch):
    def must_not_load(*a, **kw):
        raise AssertionError("checkpoint loaded for a refused R0")
    monkeypatch.setattr(E, "load_official_checkpoint", must_not_load)
    for targets, match in [([], "not in"),
                           ([{"run": "exp2_shared_g4s4_seed427"}], "not in"),
                           ([{"run": "R0_official", "checkpoint": "other.pth"}], "checkpoint")]:
        path, cfg, tpath = r0_setup(tmp_path, official_model, targets)
        with pytest.raises(ValueError, match=match):
            E.evaluate_r0(path, cfg, CPU, targets_path=tpath)
        assert not (tmp_path / "runs").exists()


# ---------------------------------------------------------------- R8 checkpoint layouts
@pytest.mark.parametrize("layout", ["plain", "state_dict", "module", "state_dict_module"])
def test_official_load_layouts(official_model, tmp_path, layout):
    sd = dict(official_model.state_dict())
    mod = {f"module.{k}": v for k, v in sd.items()}
    obj = {"plain": sd, "state_dict": {"state_dict": sd, "epoch": 7},
           "module": mod, "state_dict_module": {"state_dict": mod}}[layout]
    model, meta = E.load_official_checkpoint(save_ckpt(tmp_path, obj), vision_fn=pretrained_vision)
    assert meta["format"] == ("plain" if layout in ("plain", "module") else "state_dict")
    assert meta["module_prefix"] is layout.endswith("module")
    top = sorted(obj)
    assert meta["top_level_keys"] == top[:50] and meta["n_top_level_keys"] == len(top)
    if layout == "state_dict":
        assert meta["top_level_keys"] == ["epoch", "state_dict"]
    x = make_batches(2, 2)[0][0]
    with torch.no_grad():
        torch.testing.assert_close(model(None, x)[1], official_model(None, x)[1], atol=1e-5, rtol=0)


@pytest.mark.parametrize("obj,match", [
    ([1, 2], "must be a dict"),
    ({"model": {"a": torch.zeros(1)}, "epoch": 1}, "unknown official checkpoint layout"),
    ({"module.a": torch.zeros(1), "b": torch.zeros(1)}, "only some keys"),
])
def test_official_load_bad_layouts(tmp_path, obj, match):
    with pytest.raises(RuntimeError, match=match):
        E.load_official_checkpoint(save_ckpt(tmp_path, obj), vision_fn=pretrained_vision)
