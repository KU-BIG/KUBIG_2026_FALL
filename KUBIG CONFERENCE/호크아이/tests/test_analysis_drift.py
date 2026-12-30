"""Tests for g2s.analysis.drift and g2s.analysis.plots.

Tiny CLIP (24 blocks, conftest.TINY_CLIP_CONFIG) on CPU; checkpoints and run folders under
tmp_path only. The pretrained model θ0 is the same seeded tiny CLIP, patched into
``g2s.evaluate._pretrained_vision``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

from conftest import TINY_CLIP_CONFIG
from g2s import evaluate as E
from g2s.analysis import drift as D
from g2s.analysis import plots as P
from g2s.analysis import stats as S
from g2s.model import G2SModel
from test_analysis_stats import make_run
from test_run_analysis import RA, env, run_main, write_cfg  # noqa: F401  (env is a fixture)

REPO = Path(__file__).resolve().parents[1]


def _vision() -> CLIPVisionModelWithProjection:
    torch.manual_seed(0)
    return CLIPVisionModelWithProjection(CLIPVisionConfig(**TINY_CLIP_CONFIG)).eval()


@pytest.fixture
def pretrained(monkeypatch):
    calls = []

    def fake(backbone, revision, hf_cache):
        calls.append((backbone, revision, hf_cache))
        return _vision()
    monkeypatch.setattr(E, "_pretrained_vision", fake)
    return calls


def ckpt_run(out: Path, name: str, seed: int, tower: str, g: int, s: int, modify=None,
             revision: str = "rev", meta_overrides: dict | None = None):
    """Run folder + ``ckpt_last.pt`` holding the untouched trainable params of a tiny G2SModel."""
    run = make_run(out, name, seed, g=g, s=s, tower=tower)
    model = G2SModel(_vision(), tower, g, s, output_dim=16, grad_ckpt=False)
    state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    if modify is not None:
        modify(state)
    meta = {"tower": tower, "g_depth": g, "s_depth": s, "backbone": "clip", "backbone_revision": revision,
            "trainable_keys": sorted(state)}
    meta.update(meta_overrides or {})
    torch.save({"meta": meta, "state": state}, run.ckpt_path("last"))
    return run


def cfg_for(groups: dict[str, list], checkpoint: str = "last") -> dict:
    return {"analysis": "drift", "tag": "t", "split": "val",
            "runs": [r.name for rs in groups.values() for r in rs],
            "options": {"groups": [{"name": k, "runs": [r.name for r in v]} for k, v in groups.items()],
                        "checkpoint": checkpoint},
            "runtime": {"device": "cpu", "paths": {"hf_cache": "HF"}}}


def ref_norm(layer: int, two_d: bool = True) -> float:
    sd = _vision().state_dict()
    pre = f"vision_model.encoder.layers.{layer}."
    ts = [v.double().flatten() for k, v in sd.items() if k.startswith(pre) and (v.ndim == 2) == two_d]
    return float(torch.cat(ts).norm())


def rows(tmp_path: Path) -> pd.DataFrame:
    return pd.read_csv(tmp_path / "out" / "drift.csv")


@pytest.fixture
def out(tmp_path):
    (tmp_path / "out").mkdir()
    return tmp_path / "out"


# ---------------------------------------------------------------- metrics
def test_untrained_all_zero(tmp_path, out, pretrained):
    r = ckpt_run(tmp_path / "runs", "sh", 427, "shared", 2, 2)
    summary = D.run(cfg_for({"SH-L2": [r]}), [r], out)
    df = rows(tmp_path)
    assert set(df["block"]) == {"block22", "block23", "out"}
    assert (df["branch"] == "shared").all() and (df["metric"] == "relative_drift").all()
    assert np.allclose(df["value"], 0.0)
    assert pretrained == [("clip", "rev", "HF")]                       # θ0 loaded once from hf_cache
    assert summary["n_layers"] == 24 and summary["backbone_revision"] == "rev"


def test_known_change_at_one_block(tmp_path, out, pretrained):
    c = 0.01

    def mod(st):
        st["branches.shared.layers.1.mlp.fc1.weight"] += c            # layer 1 of the tail = block 23
        st["branches.shared.layers.0.mlp.fc1.bias"] += 5.0            # 1-D in a block: not counted
    r = ckpt_run(tmp_path / "runs", "sh", 427, "shared", 2, 2, mod)
    D.run(cfg_for({"SH-L2": [r]}), [r], out)
    v = rows(tmp_path).set_index("block")["value"]
    expect = c * math.sqrt(64 * 32) / ref_norm(23)
    assert v["block23"] == pytest.approx(expect, rel=1e-6)            # θ + c is rounded in float32
    assert v["block22"] == pytest.approx(0.0) and v["out"] == pytest.approx(0.0)
    assert list(rows(tmp_path)["block"]) == ["block22", "block23", "out"]   # by number, out last


def test_out_uses_layernorm_params(tmp_path, out, pretrained):
    def mod(st):
        st["branches.shared.post_layernorm.bias"] += 0.5
    r = ckpt_run(tmp_path / "runs", "sh", 427, "shared", 2, 2, mod)
    D.run(cfg_for({"SH-L2": [r]}), [r], out)
    sd = _vision().state_dict()
    n0 = float(torch.cat([sd["vision_model.post_layernorm.weight"], sd["vision_model.post_layernorm.bias"]]).double().norm())
    v = rows(tmp_path).set_index("block")["value"]
    assert v["out"] == pytest.approx(0.5 * math.sqrt(32) / n0, rel=1e-6)


@pytest.mark.parametrize("g,s,ground,satellite", [
    (2, 4, ["block22", "block23", "out"], ["block20", "block21", "block22", "block23", "out"]),
    (4, 2, ["block20", "block21", "block22", "block23", "out"], ["block22", "block23", "out"]),
])
def test_asymmetric_block_numbers(tmp_path, out, pretrained, g, s, ground, satellite):
    r = ckpt_run(tmp_path / "runs", "x", 427, "separate", g, s)
    D.run(cfg_for({"G": [r]}), [r], out)
    df = rows(tmp_path)
    rel = df[df.metric == "relative_drift"]
    assert list(rel[rel.branch == "ground"]["block"]) == ground
    assert list(rel[rel.branch == "satellite"]["block"]) == satellite
    pair = df[df.branch == "pair"]
    common = [b for b in ground if b in satellite]
    assert list(pair[pair.metric == "gs_distance"]["block"]) == common


def test_g0s4_has_no_pair(tmp_path, out, pretrained):
    r = ckpt_run(tmp_path / "runs", "x", 427, "separate", 0, 4)
    D.run(cfg_for({"G0S4": [r]}), [r], out)
    df = rows(tmp_path)
    assert set(df["branch"]) == {"satellite"}
    assert list(df["block"]) == ["block20", "block21", "block22", "block23", "out"]


@pytest.mark.parametrize("sign,cos", [(1.0, 1.0), (-1.0, -1.0)])
def test_update_cos_same_and_opposite(tmp_path, out, pretrained, sign, cos):
    key = "branches.{}.layers.3.mlp.fc2.weight"
    d = torch.randn(32, 64, generator=torch.Generator().manual_seed(1)) * 0.01

    def mod(st):
        st[key.format("ground")] += d
        st[key.format("satellite")] += sign * d
    r = ckpt_run(tmp_path / "runs", "x", 427, "separate", 4, 4, mod)
    D.run(cfg_for({"SP-L4": [r]}), [r], out)
    df = rows(tmp_path)
    pair = df[(df.branch == "pair") & (df.block == "block23")].set_index("metric")["value"]
    assert pair["update_cos"] == pytest.approx(cos, abs=1e-9)
    gs = 0.0 if sign > 0 else 2 * float(d.double().norm()) / ref_norm(23)
    assert pair["gs_distance"] == pytest.approx(gs, rel=1e-6, abs=1e-12)


def test_zero_update_cos_is_none(tmp_path, out, pretrained):
    def mod(st):
        st["branches.ground.layers.3.mlp.fc2.weight"] += 0.01          # satellite block23 unchanged
    r = ckpt_run(tmp_path / "runs", "x", 427, "separate", 4, 4, mod)
    summary = D.run(cfg_for({"SP-L4": [r]}), [r], out)
    df = rows(tmp_path)
    cos = df[(df.branch == "pair") & (df.metric == "update_cos")]
    assert cos["value"].isna().all()                                    # every block has a zero update
    g = [x for x in summary["group_summary"] if x["metric"] == "update_cos" and x["block"] == "block23"][0]
    assert g["n_seeds"] == 0 and g["mean"] is None
    json.dumps(summary, allow_nan=False)                                # JSON-safe


# ---------------------------------------------------------------- refusals
def test_e0_refused(tmp_path, out, pretrained):
    r = make_run(tmp_path / "runs", "e0", 427, g=0, s=0)
    with pytest.raises(ValueError, match="depth 0"):
        D.run(cfg_for({"E0": [r]}), [r], out)
    assert pretrained == []


def test_unknown_key_refused(tmp_path, out, pretrained):
    def mod(st):
        st["branches.shared.visual_projection.weight"] = torch.zeros(24, 32)
    r = ckpt_run(tmp_path / "runs", "sh", 427, "shared", 2, 2, mod)
    with pytest.raises(ValueError, match="no pretrained counterpart"):
        D.run(cfg_for({"SH-L2": [r]}), [r], out)


def test_shape_mismatch_refused(tmp_path, out, pretrained):
    def mod(st):
        st["branches.shared.layers.1.mlp.fc1.weight"] = torch.zeros(3, 3)
    r = ckpt_run(tmp_path / "runs", "sh", 427, "shared", 2, 2, mod)
    with pytest.raises(ValueError, match="shape"):
        D.run(cfg_for({"SH-L2": [r]}), [r], out)


def test_meta_must_match_config(tmp_path, out, pretrained):
    r = ckpt_run(tmp_path / "runs", "sh", 427, "shared", 2, 2, meta_overrides={"g_depth": 4})
    with pytest.raises(ValueError, match="g_depth"):
        D.run(cfg_for({"SH-L2": [r]}), [r], out)


def test_mixed_revision_refused(tmp_path, out, pretrained):
    a = ckpt_run(tmp_path / "runs", "a", 427, "shared", 2, 2)
    b = ckpt_run(tmp_path / "runs", "b", 428, "shared", 2, 2, revision="other")
    with pytest.raises(ValueError, match="revision"):
        D.run(cfg_for({"SH-L2": [a, b]}), [a, b], out)


def test_nan_weight_refused(tmp_path, out, pretrained):
    def mod(st):
        st["branches.shared.layers.0.self_attn.q_proj.weight"][0, 0] = float("nan")
    r = ckpt_run(tmp_path / "runs", "nanrun", 427, "shared", 2, 2, mod)
    with pytest.raises(ValueError, match=r"nanrun.*block22.*NaN"):
        D.run(cfg_for({"SH-L2": [r]}), [r], out)


def test_bad_checkpoint_option(tmp_path, out, pretrained):
    r = ckpt_run(tmp_path / "runs", "sh", 427, "shared", 2, 2)
    with pytest.raises(ValueError, match="checkpoint"):
        D.run(cfg_for({"SH-L2": [r]}, checkpoint="final"), [r], out)


def _fake(name, tower="shared", g=2, s=2, seed=427):
    return SimpleNamespace(name=name, config={"tower": tower, "g_depth": g, "s_depth": s, "seed": seed})


@pytest.mark.parametrize("groups,match", [
    ([{"name": "A", "runs": ["a"]}, {"name": "A", "runs": ["b"]}], "listed twice"),
    ([{"name": "A", "runs": ["a"]}, {"name": "B", "runs": ["a", "b"]}], "in both"),
    ([{"name": "A", "runs": ["a", "b", "zz"]}], "not in 'runs'"),
    ([{"name": "A", "runs": ["a"]}], "not in any group"),
])
def test_group_checks(groups, match):
    runs = [_fake("a"), _fake("b", seed=428)]
    with pytest.raises(ValueError, match=match):
        D._resolve_groups({"split": "val", "options": {"groups": groups}}, runs, D.OPTION_KEYS)


def test_group_structure_and_seed_checks():
    cfg = {"split": "val", "options": {"groups": [{"name": "A", "runs": ["a", "b"]}]}}
    with pytest.raises(ValueError, match="mixes structures"):
        D._resolve_groups(cfg, [_fake("a"), _fake("b", g=4, s=4, seed=428)], D.OPTION_KEYS)
    with pytest.raises(ValueError, match="repeated seed"):
        D._resolve_groups(cfg, [_fake("a"), _fake("b")], D.OPTION_KEYS)
    with pytest.raises(ValueError, match="split"):
        D._resolve_groups({**cfg, "split": "test"}, [_fake("a"), _fake("b", seed=428)], D.OPTION_KEYS)


# ---------------------------------------------------------------- figures
def test_facet_figure_one_panel_per_group(tmp_path, out, pretrained, monkeypatch):
    seen = {}
    real = P.save_figure

    def spy(fig, out_dir, name):
        seen[name] = [ax for ax in fig.axes if ax.get_visible()]
        return real(fig, out_dir, name)
    monkeypatch.setattr(P, "save_figure", spy)
    groups = {"SH-L2": [ckpt_run(tmp_path / "runs", "a", 427, "shared", 2, 2)],
              "SP-L4": [ckpt_run(tmp_path / "runs", "b", 427, "separate", 4, 4)],
              "G0S4": [ckpt_run(tmp_path / "runs", "c", 427, "separate", 0, 4)]}
    runs = [r for v in groups.values() for r in v]
    summary = D.run(cfg_for(groups), runs, out)
    axes = seen["fig_drift_relative.png"]
    assert [a.get_title() for a in axes] == ["SH-L2", "SP-L4", "G0S4"]
    assert len({a.get_ylim() for a in axes}) == 1 and len({a.get_xlim() for a in axes}) == 1
    labels = [[ln.get_label() for ln in a.get_lines()] for a in axes]
    assert labels == [["shared"], ["ground", "satellite"], ["satellite"]]
    styles = {ln.get_label(): (ln.get_color(), ln.get_linestyle()) for a in axes for ln in a.get_lines()}
    assert styles["ground"] == (P.BRANCH_COLORS["ground"], "--")
    assert styles["satellite"] == (P.BRANCH_COLORS["satellite"], ":")
    assert len(seen["fig_drift_pair.png"]) == 2
    assert summary["figures"] == ["fig_drift_relative.png", "fig_drift_pair.png"]
    for name in summary["figures"]:
        assert (out / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_save_figure_png_and_closes(tmp_path):
    import matplotlib.pyplot as plt
    P.set_style()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    path = P.save_figure(fig, tmp_path, "fig_test.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert not plt.fignum_exists(fig.number)


@pytest.mark.parametrize("name", ["drift.png", "fig_x.pdf", "fig_../x.png", "fig x.png"])
def test_save_figure_bad_name(tmp_path, name):
    import matplotlib.pyplot as plt
    P.set_style()
    fig, _ = plt.subplots()
    with pytest.raises(ValueError):
        P.save_figure(fig, tmp_path, name)
    assert not plt.fignum_exists(fig.number)
    assert list(tmp_path.iterdir()) == []


def test_colors_no_yellow_and_unknown_names():
    assert "#F0E442" not in P.PALETTE and "#F0E442" not in P.GROUP_COLORS.values()
    assert "#F0E442" not in P.BRANCH_COLORS.values()
    c = P.group_colors(["SH-L4", "new1", "new2"])
    assert c["SH-L4"] == P.GROUP_COLORS["SH-L4"]
    assert c["new1"] != c["new2"] and c["new1"] not in (c["SH-L4"],)


def test_facet_axes_hides_extra_cells():
    import matplotlib.pyplot as plt
    P.set_style()
    fig, axes = P.facet_axes(5, ncols=4)
    assert len(axes) == 5 and sum(a.get_visible() for a in fig.axes) == 5 and len(fig.axes) == 8
    plt.close(fig)
    with pytest.raises(ValueError):
        P.facet_axes(0)


# ---------------------------------------------------------------- configs
def _fake_runs_from_names(names):
    """Fake runs for option checks only (structure read from the name, test-only)."""
    out = []
    for n in names:
        tower = "shared" if "_shared_" in n else "separate"
        gs = n.split(f"_{tower}_g")[1].split("_")[0]
        g, s = gs.split("s")
        out.append(_fake(n, tower, int(g), int(s), int(n[-3:])))
    return out


def test_drift_main_config():
    cfg = RA.load_analysis_config(REPO / "configs" / "analysis" / "drift_main.yaml")
    assert cfg["split"] == "val" and cfg["options"]["checkpoint"] == "last"
    groups = D._resolve_groups(cfg, _fake_runs_from_names(cfg["runs"]), D.OPTION_KEYS)
    assert [g for g, _ in groups] == ["SH-L2", "SH-L4", "SH-L8", "SP-L2", "SP-L4", "G2S4", "G4S2", "G0S4"]
    assert len(cfg["runs"]) == 18 and all(g in P.GROUP_COLORS for g, _ in groups)


@pytest.mark.parametrize("name", ["stats_exp1", "stats_exp2", "stats_exp2val", "stats_exp3"])
def test_stats_configs(name):
    cfg = RA.load_analysis_config(REPO / "configs" / "analysis" / f"{name}.yaml")
    S._check_options(cfg, cfg["runs"])


# ---------------------------------------------------------------- end to end
def test_drift_end_to_end(env, pretrained):
    out_root = Path(env["paths"]["output_dir"])
    a = ckpt_run(out_root, "exp2_separate_g4s4_seed427", 427, "separate", 4, 4)
    b = ckpt_run(out_root, "exp1_shared_g4s4_seed428", 428, "shared", 4, 4)
    cfg = {"analysis": "drift", "tag": "t", "split": "val", "runs": [a.name, b.name],
           "options": {"groups": [{"name": "SP-L4", "runs": [a.name]}, {"name": "SH-L4", "runs": [b.name]}]}}
    summary = run_main(env, write_cfg(env, cfg))
    d = env["out_root"] / "drift" / "t"
    assert {p.name for p in d.iterdir()} == {"drift.csv", "drift_group.csv", "fig_drift_relative.png",
                                            "fig_drift_pair.png", "summary.json", "run_info.json"}
    assert summary["checkpoint"] == "last"
    assert pretrained == [("clip", "rev", env["paths"]["hf_cache"])]
    g = pd.read_csv(d / "drift_group.csv")
    assert list(g.columns) == list(D.GROUP_COLUMNS)
