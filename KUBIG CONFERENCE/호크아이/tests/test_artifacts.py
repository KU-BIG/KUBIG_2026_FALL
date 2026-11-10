"""Tests for g2s.artifacts (run folder format). No torch, tmp_path only."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from g2s import artifacts as A

REPO = Path(__file__).resolve().parents[1]


def make_emb(n: int = 4, distractor: bool = False, seed: int = 0) -> A.Embeddings:
    rng = np.random.default_rng(seed)
    lid = np.arange(n, dtype=np.int64)
    if distractor:
        lid[-1] = -1
    return A.Embeddings(
        feat_head=rng.standard_normal((n, A.HEAD_DIM)).astype(np.float16),
        feat_clip=rng.standard_normal((n, A.CLIP_DIM)).astype(np.float16),
        landmark_id=lid,
        image_id=np.array([f"img{i:03d}" for i in range(n)]),
    )


def make_ranks(n: int = 3, val: bool = True) -> pd.DataFrame:
    return pd.DataFrame({
        "query_image_id": [f"q{i}" for i in range(n)],
        "landmark_id": list(range(n)),
        "rank_official": [1, 2, 3][:n],
        "rank_full": [1, 2, 3][:n] if val else [1, 5, 9][:n],
        "top10_gallery_ids": [" ".join(f"g{j}" for j in range(10)) for _ in range(n)],
    })


def make_meta() -> dict:
    return {
        "git_commit": "abc123",
        "versions": {k: "0" for k in A.META_VERSION_KEYS},
        "backbone": "openai/clip-vit-large-patch14-336",
        "backbone_revision": None,
        "manifest_sha256": "f" * 64,
        "seed": 427,
        "trainable_params": 1312768,
        "peak_vram_gb": 1.5,
        "epoch_time_s": 12.0,
        "extra_key": "allowed",
    }


def assert_emb_equal(a: A.Embeddings, b: A.Embeddings) -> None:
    for k in ("feat_head", "feat_clip", "landmark_id", "image_id"):
        x, y = getattr(a, k), getattr(b, k)
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)


@pytest.fixture
def writer(tmp_path):
    return A.RunWriter(A.create_run_dir("exp2_separate_g4s4_seed427", tmp_path))


def test_round_trip(tmp_path, writer):
    cfg = {"tower": "separate", "g_depth": 4, "s_depth": 4, "seed": 427, "adam_betas": [0.9, 0.999]}
    meta = make_meta()
    writer.write_config(cfg)
    writer.write_meta(meta)
    writer.log_step({"step": 0, "epoch": 1, "loss": 6.2, "lr_head": 1e-4, "lr_bb": 1e-5, "gn_total": 0.8,
                     "gn_branch_ground": 0.3, "gn_branch_satellite": 0.4,
                     "gn_head_ground": 0.1, "gn_head_satellite": 0.2, "clipped": 0})
    writer.log_step({"step": 1, "epoch": 1, "loss": 6.0, "lr_head": 1e-4, "lr_bb": 1e-5, "gn_total": 1.2,
                     "clipped": 1})
    writer.log_epoch({"epoch": 1, "train_loss": 6.1, "val_loss": 5.9, "val_r1": 0.1, "val_mrr": 0.2,
                      "trainprobe_r1": 0.15, "trainprobe_mrr": 0.25, "peak_vram_gb": 1.5, "epoch_time_s": 12.0})
    writer.log_probe({"step": 0, "block": "block20", "cos": -0.1, "norm_g": 0.5, "norm_s": 0.6})
    writer.log_probe({"step": 0, "block": "all", "cos": 0.05, "norm_g": 0.7, "norm_s": 0.8})

    val_g, val_s = make_emb(seed=1), make_emb(seed=2)
    writer.write_embeddings("val", "ground", val_g)
    writer.write_embeddings("val", "satellite", val_s)
    val_ranks = make_ranks(val=True)
    writer.write_ranks("val", val_ranks)

    q, gal = make_emb(seed=3), make_emb(n=6, distractor=True, seed=4)
    test_ranks = make_ranks(val=False)
    metrics = {"R@1": 19.4, "R@5": 30.0, "R@10": 35.0, "mAP@1k": 24.88, "medR": 40.0}
    retrieval = pd.DataFrame({"query_id": [0, 1], "rank_of_first_correct": [7, 1], "ap": [0.5, 1.0]})
    writer.write_embeddings("test", "query_ground", q)
    writer.write_embeddings("test", "gallery_satellite", gal)
    writer.write_ranks("test", test_ranks)
    writer.write_metrics_official("test", metrics)
    writer.write_retrieval_official("test", retrieval)

    run = A.load_run("exp2_separate_g4s4_seed427", output_dir=tmp_path)
    assert run.name == "exp2_separate_g4s4_seed427"
    assert run.config == cfg
    assert run.meta == meta

    steps = run.log_step()
    assert tuple(steps.columns) == A.LOG_STEP_COLUMNS
    assert steps["loss"].tolist() == [6.2, 6.0]
    assert steps["clipped"].tolist() == [0, 1]
    assert steps["gn_branch_shared"].isna().all()          # separate run: shared column empty
    assert np.isnan(steps.loc[1, "gn_branch_ground"])      # missing key -> empty
    epochs = run.log_epoch()
    assert tuple(epochs.columns) == A.LOG_EPOCH_COLUMNS
    assert epochs.loc[0, "val_mrr"] == 0.2
    probe = run.probe_gradconflict()
    assert tuple(probe.columns) == A.PROBE_COLUMNS
    assert probe["block"].tolist() == ["block20", "all"]
    assert probe["cos"].tolist() == [-0.1, 0.05]

    assert_emb_equal(run.embeddings("val", "ground"), val_g)
    assert_emb_equal(run.embeddings("val", "satellite"), val_s)
    pd.testing.assert_frame_equal(run.ranks("val"), val_ranks)
    assert_emb_equal(run.embeddings("test", "query_ground"), q)
    assert_emb_equal(run.embeddings("test", "gallery_satellite"), gal)
    pd.testing.assert_frame_equal(run.ranks("test"), test_ranks)
    assert run.metrics_official("test") == metrics
    pd.testing.assert_frame_equal(run.retrieval_official("test"), retrieval)

    assert run.has("val") and run.has("test") and not run.has("test_korea")
    assert run.ckpt_path("best").name == "ckpt_best.pt"
    assert run.ckpt_path("last").name == "ckpt_last.pt"
    # no temp files left behind
    assert not list(tmp_path.rglob("*.tmp"))


def test_folder_layout_matches_format(tmp_path, writer):
    writer.write_embeddings("val", "ground", make_emb())
    writer.write_ranks("val", make_ranks())
    names = sorted(p.relative_to(writer.dir).as_posix() for p in writer.dir.rglob("*") if p.is_file())
    assert names == ["val/emb_ground.npz", "val/ranks.csv"]


@pytest.mark.parametrize("field,bad", [
    ("feat_head", lambda e: e.feat_head.astype(np.float32)),        # dtype
    ("feat_clip", lambda e: e.feat_clip[:, :100]),                  # column count
    ("landmark_id", lambda e: e.landmark_id[:-1]),                  # N mismatch
    ("landmark_id", lambda e: e.landmark_id.astype(np.int32)),      # dtype
    ("image_id", lambda e: e.image_id.astype(object)),              # object array
    ("feat_head", lambda e: e.feat_head[:, 0]),                     # not 2-D
])
def test_embeddings_validation(field, bad):
    e = make_emb()
    kwargs = dict(feat_head=e.feat_head, feat_clip=e.feat_clip, landmark_id=e.landmark_id, image_id=e.image_id)
    kwargs[field] = bad(e)
    with pytest.raises(ValueError):
        A.Embeddings(**kwargs)


def test_embeddings_custom_dims(tmp_path):
    e = A.Embeddings(np.zeros((2, 24), np.float16), np.zeros((2, 24), np.float16),
                     np.array([1, -1], np.int64), np.array(["a", "b"]), head_dim=24, clip_dim=24)
    e.save(tmp_path / "e.npz")
    assert_emb_equal(A.Embeddings.load(tmp_path / "e.npz", head_dim=24, clip_dim=24), e)
    with pytest.raises(ValueError):
        A.Embeddings.load(tmp_path / "e.npz")   # default 512/768 rejects it


def test_meta_missing_key(writer):
    meta = make_meta()
    del meta["manifest_sha256"]
    with pytest.raises(ValueError):
        writer.write_meta(meta)
    meta = make_meta()
    del meta["versions"]["mmlandmarks"]
    with pytest.raises(ValueError):
        writer.write_meta(meta)


def test_log_unknown_key(writer):
    with pytest.raises(ValueError):
        writer.log_step({"step": 0, "not_a_column": 1})
    with pytest.raises(ValueError):
        writer.log_epoch({"epoch": 1, "val_map": 0.1})
    with pytest.raises(ValueError):
        writer.log_probe({"step": 0, "angle": 1})


def test_official_files_rejected_on_val(writer):
    with pytest.raises(ValueError):
        writer.write_metrics_official("val", {"R@1": 1.0})
    with pytest.raises(ValueError):
        writer.write_retrieval_official("val", pd.DataFrame({"a": [1]}))


def test_ranks_validation(writer):
    with pytest.raises(ValueError):
        writer.write_ranks("val", make_ranks(val=False))                 # val needs official == full
    with pytest.raises(ValueError):
        writer.write_ranks("test", make_ranks()[list(reversed(A.RANKS_COLUMNS))])   # column order


def test_create_run_dir_twice(tmp_path):
    A.create_run_dir("r", tmp_path)
    with pytest.raises(FileExistsError):
        A.create_run_dir("r", tmp_path)


def test_missing_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        A.load_run("nope", output_dir=tmp_path)


def test_missing_test_split(tmp_path, writer):
    run = A.load_run(writer.dir.name, output_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="test_targets.yaml"):
        run.embeddings("test", "query_ground")
    with pytest.raises(FileNotFoundError, match="test_targets.yaml"):
        run.ranks("test_korea")
    with pytest.raises(FileNotFoundError, match="test_targets.yaml"):
        run.metrics_official("test")


def test_bad_split_and_kind(tmp_path, writer):
    run = A.load_run(writer.dir.name, output_dir=tmp_path)
    with pytest.raises(ValueError, match="allowed"):
        run.embeddings("train", "ground")
    with pytest.raises(ValueError, match="allowed"):
        run.embeddings("val", "query_ground")
    with pytest.raises(ValueError):
        writer.write_embeddings("test", "ground", make_emb())
    with pytest.raises(ValueError):
        run.ranks("korea")
    with pytest.raises(ValueError):
        run.ckpt_path("middle")


def test_probe_missing_is_none(tmp_path, writer):
    assert A.load_run(writer.dir.name, output_dir=tmp_path).probe_gradconflict() is None


def test_load_run_from_paths_dict(tmp_path, writer):
    run = A.load_run(writer.dir.name, paths={"output_dir": str(tmp_path)})
    assert run.dir == writer.dir


def test_load_run_from_paths_yaml(tmp_path, writer):
    p = tmp_path / "paths.yaml"
    p.write_text(f"output_dir: {tmp_path.as_posix()}\n", encoding="utf-8")
    assert A.load_run(writer.dir.name, paths=p).dir == writer.dir


def test_artifacts_does_not_import_torch():
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import g2s.artifacts; "
            "print('torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code, str(REPO)], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False", out.stderr
