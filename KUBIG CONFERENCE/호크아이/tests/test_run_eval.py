"""Tests for scripts/run_eval.py (val / test / r0 dispatch, log files, refusals). No real data.

Evaluation functions are either the real ones on a tiny CLIP with synthetic / fake data, or
spies (monkeypatched) where only the wiring matters. Small helpers are imported from
test_evaluate.py (plain functions, not fixtures).
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import logging
import re
from pathlib import Path

import pytest
import torch
import yaml
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

import g2s.evaluate as E
import g2s.model as g2s_model
import g2s.train as T
from conftest import TINY_CLIP_CONFIG
from g2s.artifacts import RunWriter
from g2s.config import PATH_KEYS, load_config
from g2s.model import G2SModel
from test_evaluate import (IMG, SWEEP, TEST_FILES, _fake_pretrained_clip, loaders, make_cfg,
                           pretrained_vision, save_ckpt, tiny_clip_sets, write_targets)

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_eval_script", REPO / "scripts" / "run_eval.py")
RE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RE)

CPU = torch.device("cpu")
LOG_NAME = re.compile(r"run_eval_(val|test|r0|korea)_\d{8}-\d{6}(_\d+)?\.log")


# ---------------------------------------------------------------- fixtures / helpers
@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "disabled")


def write_paths(tmp_path, name="paths.yaml", **over) -> Path:
    values = {k: str(tmp_path / k) for k in PATH_KEYS} | over
    p = tmp_path / name
    p.write_text(yaml.safe_dump(values), encoding="utf-8")
    return p


@pytest.fixture
def paths(tmp_path) -> Path:
    return write_paths(tmp_path)


@pytest.fixture
def cfg(paths):
    return make_cfg(load_config(SWEEP, paths, seed=427), mode="debug", epochs=1)


def make_run(cfg) -> Path:
    """Run folder with config.yaml only (enough for dispatch tests)."""
    run_dir = Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True)
    RunWriter(run_dir).write_config(cfg.to_dict())
    return run_dir


def log_files(run_dir: Path) -> list[Path]:
    d = run_dir / "logs"
    return sorted(d.iterdir()) if d.is_dir() else []


def only_log(run_dir: Path) -> str:
    files = log_files(run_dir)
    assert len(files) == 1, files
    assert LOG_NAME.fullmatch(files[0].name)
    return files[0].read_text(encoding="utf-8")


@pytest.fixture
def tiny_build(monkeypatch):
    torch.manual_seed(0)
    clip = CLIPVisionModelWithProjection(CLIPVisionConfig(**{**TINY_CLIP_CONFIG, "projection_dim": 768})).eval()

    def fn(c):
        return G2SModel(copy.deepcopy(clip), c.tower, c.g_depth, c.s_depth, c.output_dim,
                        c.grad_ckpt, c.temperature, c.train_projection)
    monkeypatch.setattr(g2s_model, "build_model", fn)


def synthetic(c, device=CPU):
    return T.make_synthetic_data(c, n_train=32, n_val=20, image_size=IMG, seed=0)


# ---------------------------------------------------------------- 1 arguments
@pytest.mark.parametrize("argv,msg", [
    (["--split", "val"], "--run is required"),
    (["--split", "test"], "--run is required"),
    (["--split", "test", "--run", "x", "--checkpoint", "w.pth"], "--checkpoint is only for --split r0"),
    (["--split", "r0"], "--checkpoint is required"),
    (["--split", "r0", "--checkpoint", "w.pth", "--run", "x"], "--run is not used"),
    (["--split", "korea"], "exactly one of --run"),
    (["--split", "korea", "--run", "x", "--checkpoint", "w.pth"], "exactly one of --run"),
    (["--split", "korea", "--run", "x", "--batch-size", "0"], "--batch-size must be >= 1"),
    (["--split", "korea", "--run", "x", "--num-workers", "-1"], "--num-workers >= 0"),
    (["--split", "test", "--run", "x", "--batch-size", "8"], "only for --split korea"),
    (["--split", "r0", "--checkpoint", "w.pth", "--num-workers", "2"], "only for --split korea"),
    (["--run", "x"], "--split"),
])
def test_parse_args_errors(argv, msg, capsys):
    with pytest.raises(SystemExit) as e:
        RE.parse_args(argv)
    assert e.value.code == 2 and msg in capsys.readouterr().err


def test_parse_args_ok():
    a = RE.parse_args(["--split", "r0", "--checkpoint", "w.pth"])
    assert (a.split, a.run, a.checkpoint, a.device, a.paths) == ("r0", None, "w.pth", "auto", "configs/paths.yaml")
    b = RE.parse_args(["--split", "val", "--run", "r", "--device", "cpu", "--paths", "p.yaml"])
    assert (b.split, b.run, b.checkpoint, b.device) == ("val", "r", None, "cpu")
    assert (a.batch_size, a.num_workers, b.batch_size, b.num_workers) == (None, None, None, None)
    k = RE.parse_args(["--split", "korea", "--run", "r"])
    assert (k.run, k.checkpoint, k.batch_size, k.num_workers) == ("r", None, 16, 0)
    k = RE.parse_args(["--split", "korea", "--checkpoint", "w.pth", "--batch-size", "4", "--num-workers", "2"])
    assert (k.run, k.checkpoint, k.batch_size, k.num_workers) == (None, "w.pth", 4, 2)


# ---------------------------------------------------------------- 2 device
def test_resolve_device():
    assert RE.resolve_device("cpu") == CPU
    assert RE.resolve_device("auto") == torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- 3 + 11(val) val end to end
def test_val_end_to_end_and_overwrite(cfg, paths, tiny_build, monkeypatch):
    run_dir = Path(cfg.output_dir) / cfg.run_name
    writer = RunWriter(T.prepare_run_dir(cfg))
    writer.write_config(cfg.to_dict())
    data = synthetic(cfg)
    T.train(cfg, CPU, data, eval_fn=E.evaluate_val, writer=writer)
    assert not (run_dir / "val").exists()
    monkeypatch.setattr(T, "make_train_data", synthetic)

    argv = ["--run", cfg.run_name, "--split", "val", "--paths", str(paths), "--device", "cpu"]
    res = RE.main(argv)
    assert sorted(p.name for p in (run_dir / "val").iterdir()) == ["emb_ground.npz", "emb_satellite.npz", "ranks.csv"]
    assert res["n_val"] == 20
    text = only_log(run_dir)
    assert "run_eval start" in text and "val artifacts written" in text and "run_eval result" in text
    assert "overwritten" not in text

    RE.main(argv)                                                      # second run: overwrite + warning
    second = log_files(run_dir)[-1].read_text(encoding="utf-8")
    assert len(log_files(run_dir)) == 2
    assert "WARNING" in second and "val results already exist and will be overwritten" in second


# ---------------------------------------------------------------- 4 + 5 path keys from --paths, test dispatch
def test_test_dispatch_uses_this_machines_paths(cfg, tmp_path, monkeypatch):
    run_dir = make_run(cfg)
    other = write_paths(tmp_path, "other.yaml", output_dir=cfg.output_dir,
                        data_root="/elsewhere/data", hf_cache="/elsewhere/hf")
    seen = {}

    def spy(rd, c, device, targets_path=None):
        seen.update(run_dir=rd, cfg=c, device=device, targets=targets_path)
        return {"Recall@1": 12.5}
    monkeypatch.setattr(E, "evaluate_test", spy)
    res = RE.main(["--run", cfg.run_name, "--split", "test", "--paths", str(other), "--device", "cpu"])
    assert res == {"Recall@1": 12.5}
    assert seen["run_dir"] == run_dir and seen["device"] == CPU and seen["targets"] == E.TEST_TARGETS
    assert seen["cfg"].data_root == "/elsewhere/data" and seen["cfg"].hf_cache == "/elsewhere/hf"
    assert (seen["cfg"].tower, seen["cfg"].seed, seen["cfg"].precision) == (cfg.tower, 427, cfg.precision)
    assert '"Recall@1": 12.5' in only_log(run_dir)


def test_val_dispatch_uses_this_machines_paths(cfg, tmp_path, monkeypatch):
    run_dir = make_run(cfg)
    other = write_paths(tmp_path, "other.yaml", output_dir=cfg.output_dir, manifest_dir="/elsewhere/manifests",
                        hf_cache="/elsewhere/hf")
    seen = {}

    def fake_data(c, device):
        seen["manifest_dir"] = c.manifest_dir
        return synthetic(c)
    monkeypatch.setattr(T, "make_train_data", fake_data)
    monkeypatch.setattr(T, "finalize_val_artifacts",
                        lambda rd, d, dev, prec, fn, hf_cache=None: seen.update(fn=fn, prec=prec, hf_cache=hf_cache) or True)
    RE.main(["--run", cfg.run_name, "--split", "val", "--paths", str(other), "--device", "cpu"])
    assert seen == {"manifest_dir": "/elsewhere/manifests", "fn": E.save_val_artifacts, "prec": cfg.precision,
                    "hf_cache": "/elsewhere/hf"}


# ---------------------------------------------------------------- 6 T23: unlisted run refused
def test_test_refused_for_unlisted_run(cfg, paths, tmp_path, monkeypatch):
    run_dir = make_run(cfg)
    monkeypatch.setattr(E, "TEST_TARGETS", write_targets(tmp_path, []))
    with pytest.raises(ValueError, match="not in"):
        RE.main(["--run", cfg.run_name, "--split", "test", "--paths", str(paths), "--device", "cpu"])
    text = only_log(run_dir)
    assert "run_eval failed" in text and "Traceback" in text and "test refused" in text
    assert not (run_dir / "test").exists()


def test_script_exit_code_nonzero(cfg, paths, tmp_path):
    """Real process: a refused test exits non-zero (this debug LR-sweep run is not in the real test_targets.yaml)."""
    import subprocess
    import sys
    run_dir = make_run(cfg)
    p = subprocess.run([sys.executable, str(REPO / "scripts" / "run_eval.py"), "--run", cfg.run_name,
                        "--split", "test", "--paths", str(paths), "--device", "cpu"],
                       capture_output=True, text=True, encoding="utf-8", cwd=REPO)
    assert p.returncode != 0 and "test refused" in p.stderr
    assert "test refused" in only_log(run_dir)


# ---------------------------------------------------------------- 7 R0 dispatch + load meta in the log
def test_r0_dispatch_logs_load_meta(paths, tmp_path, monkeypatch):
    ckpt = tmp_path / "weights_best.pth"
    ckpt.write_bytes(b"x")
    meta = {"sha256": "ab" * 32, "ignored": {"text_encoder.": 196, "logit_scale": 1},
            "official_logit_scale": 4.6052, "backbone_max_abs_diff_vs_pretrained": 0.0,
            "format": "state_dict", "module_prefix": False, "top_level_keys": ["epoch", "state_dict"]}
    seen = {}

    def spy(path, c, device, targets_path=None):
        seen.update(path=path, cfg=c, device=device, targets=targets_path)
        return {"Recall@1": 19.3, "mAP": 24.9, "r0_within_tol": True, "r0_load_meta": meta}
    monkeypatch.setattr(E, "evaluate_r0", spy)
    res = RE.main(["--split", "r0", "--checkpoint", str(ckpt), "--paths", str(paths), "--device", "cpu"])
    assert seen["path"] == ckpt and seen["targets"] == E.TEST_TARGETS
    out_dir = Path(yaml.safe_load(paths.read_text(encoding="utf-8"))["output_dir"])
    assert seen["cfg"].output_dir == str(out_dir) and seen["cfg"].backbone == E.OFFICIAL_BACKBONE
    assert seen["cfg"].num_workers == 8 and hasattr(seen["cfg"], "backbone_revision")
    assert "r0_load_meta" not in res
    text = only_log(out_dir / "R0_official")
    line = next(l for l in text.splitlines() if "R0 load meta: " in l)
    assert json.loads(line.split("R0 load meta: ", 1)[1]) == meta


# ---------------------------------------------------------------- 8 R0 end to end (tiny official model)
@pytest.mark.filterwarnings("ignore:.*CUDA is not available")
def test_r0_end_to_end(paths, tmp_path, monkeypatch):
    from mmlandmarks.models.encoders import CLIPModel
    from mmlandmarks.models.mml_clip import MmlCLIP
    monkeypatch.setattr(CLIPModel, "from_pretrained", staticmethod(_fake_pretrained_clip))
    torch.manual_seed(6)
    official = MmlCLIP("tiny-official", output_dim=512).eval()
    ckpt = save_ckpt(tmp_path, {"state_dict": official.state_dict(), "epoch": 3})
    q, g = tiny_clip_sets()
    monkeypatch.setattr(E, "TEST_TARGETS", write_targets(tmp_path, [{"run": "R0_official"}]))
    monkeypatch.setattr(E, "_pretrained_vision", lambda *a, **k: pretrained_vision())
    monkeypatch.setattr(E, "_official_test_loaders", lambda c, backbone=None: loaders(q, g))
    monkeypatch.setattr(E, "N_TEST_QUERY", len(q))
    monkeypatch.setattr(E, "N_TEST_GALLERY", len(g))

    res = RE.main(["--split", "r0", "--checkpoint", str(ckpt), "--paths", str(paths), "--device", "cpu"])
    r0_dir = Path(yaml.safe_load(paths.read_text(encoding="utf-8"))["output_dir"]) / "R0_official"
    assert sorted(p.name for p in (r0_dir / "test").iterdir()) == TEST_FILES
    assert "r0_delta_Recall@1" in res and res["n_rank_mismatch"] == 0
    text = only_log(r0_dir)
    meta = json.loads(next(l for l in text.splitlines() if "R0 load meta: " in l).split("R0 load meta: ", 1)[1])
    assert meta["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert meta["format"] == "state_dict" and meta["top_level_keys"] == ["epoch", "state_dict"]
    assert meta["ignored"]["text_encoder."] > 0 and meta["ignored"]["logit_scale"] == 1
    assert meta["official_logit_scale"] == pytest.approx(float(official.logit_scale.detach()))
    assert meta["backbone_max_abs_diff_vs_pretrained"] == 0.0
    assert "R0 outside" in text                                        # random tiny model vs README


# ---------------------------------------------------------------- 9 log file name / content / cleanup
def test_log_files_separate_and_cleaned_up(cfg, paths, monkeypatch):
    run_dir = make_run(cfg)
    monkeypatch.setattr(E, "evaluate_test", lambda *a, **k: {"Recall@1": 1.0})
    argv = ["--run", cfg.run_name, "--split", "test", "--paths", str(paths), "--device", "cpu"]
    RE.main(argv)
    RE.main(argv)
    files = log_files(run_dir)
    assert len(files) == 2 and all(LOG_NAME.fullmatch(f.name) for f in files)
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert text.count("run_eval start") == 1
        assert json.dumps(argv) in text and "git commit" in text and "device cpu" in text
        assert f"split=test run={cfg.run_name}" in text
    root = logging.getLogger()
    assert not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename).parent == run_dir / "logs"
                   for h in root.handlers)
    logging.getLogger("run_eval").info("after main")                   # not written to the old files
    assert all("after main" not in f.read_text(encoding="utf-8") for f in files)


# ---------------------------------------------------------------- 10 missing run folder / checkpoint
def test_missing_run_or_checkpoint(paths, tmp_path):
    out_dir = Path(yaml.safe_load(paths.read_text(encoding="utf-8"))["output_dir"])
    with pytest.raises(FileNotFoundError, match="run folder not found"):
        RE.main(["--run", "nope_seed427", "--split", "test", "--paths", str(paths), "--device", "cpu"])
    with pytest.raises(FileNotFoundError, match="official checkpoint not found"):
        RE.main(["--split", "r0", "--checkpoint", str(tmp_path / "none.pth"), "--paths", str(paths)])
    assert not out_dir.exists()                                        # nothing created


# ---------------------------------------------------------------- 11 test / R0 evaluated once
def _assert_refusal(err: str, test_dir: Path) -> None:
    assert "already exist" in err and "evaluated once" in err
    assert str(test_dir / "metrics_official.json") in err
    assert "팀과 상의 후" in err and "직접 다른 곳으로 옮기세요" in err


def test_test_refused_when_results_exist(cfg, paths, monkeypatch):
    run_dir = make_run(cfg)
    (run_dir / "test").mkdir()
    (run_dir / "test" / "metrics_official.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(E, "evaluate_test", lambda *a, **k: pytest.fail("evaluate_test called"))
    with pytest.raises(FileExistsError) as e:
        RE.main(["--run", cfg.run_name, "--split", "test", "--paths", str(paths), "--device", "cpu"])
    _assert_refusal(str(e.value), run_dir / "test")
    assert "팀과 상의 후" in only_log(run_dir)
    assert (run_dir / "test" / "metrics_official.json").read_text(encoding="utf-8") == "{}"   # untouched


def test_r0_refused_when_results_exist(paths, tmp_path, monkeypatch):
    ckpt = tmp_path / "weights_best.pth"
    ckpt.write_bytes(b"x")
    r0_test = Path(yaml.safe_load(paths.read_text(encoding="utf-8"))["output_dir"]) / "R0_official" / "test"
    r0_test.mkdir(parents=True)
    (r0_test / "metrics_official.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(E, "evaluate_r0", lambda *a, **k: pytest.fail("evaluate_r0 called"))
    with pytest.raises(FileExistsError) as e:
        RE.main(["--split", "r0", "--checkpoint", str(ckpt), "--paths", str(paths), "--device", "cpu"])
    _assert_refusal(str(e.value), r0_test)
    assert "run_eval failed" in only_log(r0_test.parent)


def test_no_force_option():
    with pytest.raises(SystemExit):
        RE.parse_args(["--split", "test", "--run", "x", "--force"])
    with pytest.raises(SystemExit):
        RE.parse_args(["--split", "korea", "--run", "x", "--force"])


# ================================================================ korea (small fake images only)
KOREA_GROUND = {101: 3, 102: 4, 103: 3, 104: 3}         # landmark -> ground photos
KOREA_N_DIS = 8
KOREA_SIZE = 336


def _img_path(root: Path, folder: str, img_id: str, ext: str) -> Path:
    return root / folder / img_id[0] / img_id[1] / img_id[2] / f"{img_id}{ext}"


def write_korea(root: Path, ground=None, n_dis: int = KOREA_N_DIS, sat_per_lm=None, size=KOREA_SIZE,
                seed: int = 0) -> Path:
    """Official layout with tiny solid-color images (distinct colors) and the 3 official CSVs."""
    import numpy as np
    import pandas as pd
    from PIL import Image

    ground = KOREA_GROUND if ground is None else ground
    sat_per_lm = sat_per_lm or {}
    rng = np.random.default_rng(seed)

    def save(folder, img_id, ext, sz=size):
        p = _img_path(root, folder, img_id, ext)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((sz, sz, 3), rng.integers(0, 256, 3), dtype=np.uint8)).save(p)
        return img_id

    qg = [{"landmark_id": lid, "images": " ".join(save("query/ground", f"kg{lid}{j}", ".jpg") for j in range(n))}
          for lid, n in ground.items()]
    qs = [{"landmark_id": lid, "images": " ".join(save("query/satellite", f"ks{lid}{j}", ".png")
                                                  for j in range(sat_per_lm.get(lid, 1)))}
          for lid in ground if sat_per_lm.get(lid, 1) > 0]
    ix = [{"images": save("index/satellite", f"kd{i:03d}", ".png"), "lat": 37.5, "lon": 127.0, "year": 2024}
          for i in range(n_dis)]
    pd.DataFrame(qg).to_csv(root / "query" / "mml_query_ground.csv", index=False)
    pd.DataFrame(qs, columns=["landmark_id", "images"]).to_csv(root / "query" / "mml_query_satellite.csv", index=False)
    (root / "index" / "satellite").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ix, columns=["images", "lat", "lon", "year"]).to_csv(root / "index" / "mml_index_satellite.csv",
                                                                       index=False)
    return root


@pytest.fixture
def small_transforms(monkeypatch):
    """Official get_transforms -> resize to the tiny CLIP size (the real transform makes 336x336)."""
    import mmlandmarks.data as mml_data
    import torch.nn.functional as F

    def tf(image):
        x = torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255          # [1, 3, H, W]
        return {"image": F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)[0]}
    monkeypatch.setattr(mml_data, "get_transforms", lambda *a, **k: (tf, tf))


def korea_root(paths: Path) -> Path:
    return Path(yaml.safe_load(paths.read_text(encoding="utf-8"))["korea_data_root"])


def korea_argv(paths, *extra) -> list[str]:
    return ["--split", "korea", *extra, "--paths", str(paths), "--device", "cpu", "--batch-size", "4"]


# ---------------------------------------------------------------- K1 data check
def test_korea_check_passes(tmp_path, small_transforms):
    q, g, summary = E._korea_loaders(write_korea(tmp_path / "k"), "x", 4, 0)
    assert summary == {"n_landmarks": 4, "n_query": 13, "n_gallery": 12, "n_distractors": 8}
    assert (q.batch_size, q.num_workers, g.batch_size) == (4, 0, 4)


def _drop(root, folder, img_id, ext):
    _img_path(root, folder, img_id, ext).unlink()


def _resize(root, folder, img_id, ext):
    from PIL import Image
    Image.new("RGB", (336, 300)).save(_img_path(root, folder, img_id, ext))


def _dup_index(root, *_):
    import pandas as pd
    p = root / "index" / "mml_index_satellite.csv"
    df = pd.read_csv(p)
    df.loc[1, "images"] = "ks1010"                      # same id as the landmark 101 positive
    _img_path(root, "index/satellite", "ks1010", ".png").parent.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy(_img_path(root, "query/satellite", "ks1010", ".png"), _img_path(root, "index/satellite", "ks1010", ".png"))
    df.to_csv(p, index=False)


def _orphan_sat(root, *_):
    import pandas as pd
    p = root / "query" / "mml_query_satellite.csv"
    df = pd.read_csv(p)
    df.loc[len(df)] = [999, "ks1010"]
    df.to_csv(p, index=False)


@pytest.mark.parametrize("make,mutate,match", [
    (dict(sat_per_lm={102: 0}), None, "landmark 102: 0 satellite positives"),
    (dict(sat_per_lm={102: 2}), None, "landmark 102: 2 satellite positives"),
    (dict(ground={101: 3, 102: 2}), None, "landmark 102: 2 ground photos"),
    (dict(n_dis=2), None, "gallery has 6 images, fewer than 10"),
    (dict(size=224), None, "224x224 (need 336x336)"),
    ({}, (_drop, "query/ground", "kg1031", ".jpg"), "missing file"),
    ({}, (_resize, "index/satellite", "kd003", ".png"), "336x300 (need 336x336)"),
    ({}, (_dup_index,), "gallery satellite: 1 duplicate image ids"),
    ({}, (_orphan_sat,), "landmark 999: satellite positive but no ground query"),
])
def test_korea_check_rejects(tmp_path, small_transforms, make, mutate, match):
    root = write_korea(tmp_path / "k", **make)
    if mutate:
        mutate[0](root, *mutate[1:])
    with pytest.raises(ValueError, match="Korea data check failed") as e:
        E._korea_loaders(root, "x", 4, 0)
    assert match in str(e.value)


def test_korea_layout_missing(tmp_path):
    root = write_korea(tmp_path / "k")
    (root / "index" / "mml_index_satellite.csv").unlink()
    with pytest.raises(FileNotFoundError, match="mml_index_satellite.csv"):
        E._korea_loaders(root, "x", 4, 0)


def test_korea_precision():
    assert E.korea_precision(CPU, "bf16") == "fp32"
    assert E.korea_precision(torch.device("cuda"), "bf16") == "bf16"
    assert E.korea_precision(torch.device("cuda"), "fp32") == "fp32"


# ---------------------------------------------------------------- K2 --run end to end + refusal
@pytest.mark.filterwarnings("ignore:.*CUDA is not available")
def test_korea_run_end_to_end(cfg, paths, tiny_build, small_transforms, monkeypatch):
    run_dir = Path(cfg.output_dir) / cfg.run_name
    writer = RunWriter(T.prepare_run_dir(cfg))
    writer.write_config(cfg.to_dict())
    T.train(cfg, CPU, synthetic(cfg), eval_fn=E.evaluate_val, writer=writer)
    write_korea(korea_root(paths))
    assert cfg.precision == "bf16"                                     # stored bf16 -> fp32 on CPU

    res = RE.main(korea_argv(paths, "--run", cfg.run_name))
    assert sorted(p.name for p in (run_dir / "test_korea").iterdir()) == TEST_FILES
    assert not (run_dir / "test").exists()
    assert res["korea_n_landmarks"] == 4 and res["korea_chance_R1"] == pytest.approx(25.0)
    assert res["precision"] == "fp32" and res["n_rank_mismatch"] == 0
    assert {"Recall@1", "Recall@5", "Recall@10", "mAP", "full_R@1", "full_R@10"} <= set(res)
    ranks = pd_read(run_dir / "test_korea" / "ranks.csv")
    assert len(ranks) == 13 and set(ranks["landmark_id"]) == set(KOREA_GROUND)
    assert (ranks["rank_full"] >= ranks["rank_official"]).all() and ranks["rank_official"].max() <= 4
    text = only_log(run_dir)
    assert "test_korea precision: fp32 (device cpu, checkpoint precision bf16)" in text
    assert "test_korea A (Korea landmarks only, official): Recall@1=" in text and "random R@1 = 100/N = 25.00%" in text
    assert "N=4 landmarks" in text
    assert "test_korea C' (gallery incl. 8 distractors): full_R@1=" in text
    assert "WARNING" in text and "not restricted by test_targets.yaml" in text and "is not listed" in text
    assert "batch_size=4 num_workers=0" in text

    before = (run_dir / "test_korea" / "metrics_official.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError) as e:                          # evaluated once, no --force
        RE.main(korea_argv(paths, "--run", cfg.run_name))
    assert "test_korea results already exist" in str(e.value)
    assert str(run_dir / "test_korea" / "metrics_official.json") in str(e.value)
    assert (run_dir / "test_korea" / "metrics_official.json").read_text(encoding="utf-8") == before


def pd_read(p: Path):
    import pandas as pd
    return pd.read_csv(p, dtype={"query_image_id": str, "top10_gallery_ids": str})


def test_korea_bad_data_refused_before_loading(cfg, paths, small_transforms, monkeypatch):
    import g2s.checkpoint as g2s_checkpoint
    run_dir = make_run(cfg)
    (run_dir / "ckpt_best.pt").write_bytes(b"")
    write_korea(korea_root(paths), ground={101: 3, 102: 1})
    monkeypatch.setattr(g2s_checkpoint, "load_checkpoint", lambda *a, **k: pytest.fail("checkpoint loaded"))
    with pytest.raises(ValueError, match="landmark 102: 1 ground photos"):
        RE.main(korea_argv(paths, "--run", cfg.run_name))
    assert not (run_dir / "test_korea").exists()
    assert "run_eval failed (split=korea)" in only_log(run_dir)


def test_korea_missing_ckpt(cfg, paths):
    run_dir = make_run(cfg)
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        RE.main(korea_argv(paths, "--run", cfg.run_name))
    assert not (run_dir / "test_korea").exists()


# ---------------------------------------------------------------- K3 --checkpoint (official weights)
@pytest.mark.filterwarnings("ignore:.*CUDA is not available")
def test_korea_official_end_to_end(paths, tmp_path, small_transforms, monkeypatch):
    from mmlandmarks.models.encoders import CLIPModel
    from mmlandmarks.models.mml_clip import MmlCLIP
    monkeypatch.setattr(CLIPModel, "from_pretrained", staticmethod(_fake_pretrained_clip))
    torch.manual_seed(6)
    official = MmlCLIP("tiny-official", output_dim=512).eval()
    ckpt = save_ckpt(tmp_path, {"state_dict": official.state_dict(), "epoch": 3})
    monkeypatch.setattr(E, "TEST_TARGETS", write_targets(tmp_path, []))   # not needed for korea
    monkeypatch.setattr(E, "_pretrained_vision", lambda *a, **k: pretrained_vision())
    write_korea(korea_root(paths))

    res = RE.main(korea_argv(paths, "--checkpoint", str(ckpt)))
    r0_dir = Path(yaml.safe_load(paths.read_text(encoding="utf-8"))["output_dir"]) / "R0_official"
    assert sorted(p.name for p in (r0_dir / "test_korea").iterdir()) == TEST_FILES
    assert not (r0_dir / "test").exists()
    assert "r0_load_meta" not in res and "r0_delta_Recall@1" not in res
    assert res["precision"] == "fp32" and res["korea_n_landmarks"] == 4
    text = only_log(r0_dir)
    meta = json.loads(next(l for l in text.splitlines() if "R0 load meta: " in l).split("R0 load meta: ", 1)[1])
    assert meta["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest()
    assert "test_korea precision: fp32 (device cpu, checkpoint precision bf16)" in text
    assert "run R0_official is not listed" in text

    with pytest.raises(FileExistsError, match="test_korea results already exist"):
        RE.main(korea_argv(paths, "--checkpoint", str(ckpt)))


def test_korea_official_missing_checkpoint(paths, tmp_path):
    with pytest.raises(FileNotFoundError, match="official checkpoint not found"):
        RE.main(korea_argv(paths, "--checkpoint", str(tmp_path / "none.pth")))
