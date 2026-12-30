"""Model tests on the tiny 24-block CLIP (CPU). IDs follow exp2 design §13."""
from __future__ import annotations

import copy
import math
import os
from pathlib import Path

import pytest
import torch
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

from g2s.model import G2SModel

# (tower, g_depth, s_depth) used for the equivalence test T2
T2_CASES = (
    [("shared", d, d) for d in (0, 2, 4, 8)]
    + [("separate", d, d) for d in (0, 2, 4, 8)]
    + [("separate", 2, 4), ("separate", 0, 4)]
)


def build(tiny_clip, tower, g, s, seed=0, **kw) -> G2SModel:
    """G2SModel on an independent copy of the fixture; seed set right before (head init)."""
    vision = copy.deepcopy(tiny_clip)
    torch.manual_seed(seed)
    return G2SModel(vision, tower, g, s, output_dim=16, **kw)


@pytest.fixture
def x():
    torch.manual_seed(123)
    return torch.randn(3, 3, 28, 28)   # [B, 3, H, W]


@pytest.fixture
def reference(tiny_clip, x):
    with torch.no_grad():
        return tiny_clip(pixel_values=x).image_embeds   # [B, proj]


def trainable_layer_flags(branch) -> list[bool]:
    flags = []
    for layer in branch.layers:
        req = {p.requires_grad for p in layer.parameters()}
        assert len(req) == 1, "a block must be all trainable or all frozen"
        flags.append(req.pop())
    return flags


def test_tiny_clip_has_24_encoder_layers(tiny_clip):
    assert len(tiny_clip.vision_model.encoder.layers) == 24


def test_t1_shared_g0s0_matches_hf(tiny_clip, x, reference):
    m = build(tiny_clip, "shared", 0, 0).eval()
    with torch.no_grad():
        out = m.encode(x, "ground")
    torch.testing.assert_close(out, reference, atol=1e-5, rtol=0)


@pytest.mark.parametrize("tower,g,s", T2_CASES)
def test_t2_initial_equivalence(tiny_clip, x, reference, tower, g, s):
    m = build(tiny_clip, tower, g, s).eval()
    with torch.no_grad():
        for mod in ("ground", "satellite"):
            torch.testing.assert_close(m.encode(x, mod), reference, atol=1e-5, rtol=0)


VIT_L = dict(hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16,
             image_size=336, patch_size=14, projection_dim=768)


@pytest.mark.parametrize("tower,d,expected", [
    ("shared", 0, 1_312_768),        # E0
    ("shared", 2, 26_507_264),       # SH-L2
    ("shared", 4, 51_699_712),       # SH-L4
    ("shared", 8, 102_084_608),      # SH-L8
    ("separate", 2, 51_701_760),     # SP-L2
    ("separate", 4, 102_086_656),    # SP-L4
])
def test_t3_trainable_param_counts_vit_l(tower, d, expected):
    with torch.device("meta"):
        vision = CLIPVisionModelWithProjection(CLIPVisionConfig(**VIT_L))
        m = G2SModel(vision, tower, d, d)
    n = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n == expected


def test_t4_tensor_sharing(tiny_clip):
    sh = build(tiny_clip, "shared", 4, 4)
    assert sh.branch("ground") is sh.branch("satellite")

    sp = build(tiny_clip, "separate", 4, 4)
    g_ptrs = {p.data_ptr() for p in sp.branch("ground").parameters()}
    s_ptrs = {p.data_ptr() for p in sp.branch("satellite").parameters()}
    t_ptrs = {p.data_ptr() for p in sp.trunk.parameters()}
    assert sp.branch("ground") is not sp.branch("satellite")
    assert not (g_ptrs & s_ptrs)
    assert not (t_ptrs & (g_ptrs | s_ptrs))
    assert sum(isinstance(mod, type(sp.trunk)) for mod in sp.modules()) == 1   # one trunk


def test_t5_gradient_isolation(tiny_clip, x):
    m = build(tiny_clip, "separate", 4, 4).train()
    g, _ = m(ground=x)
    g.sum().backward()
    assert all(p.grad is None for p in m.branch("satellite").parameters())
    assert all(p.grad is None for p in m.satellite_head.parameters())
    assert all(p.grad is None for p in m.trunk.parameters())
    g_trainable = [p for p in m.branch("ground").parameters() if p.requires_grad]
    assert g_trainable and all(p.grad is not None for p in g_trainable)


def test_t6_training_scope(tiny_clip):
    m = build(tiny_clip, "separate", 2, 4)
    assert m.fork == 20
    gb, sb = m.branch("ground"), m.branch("satellite")
    assert trainable_layer_flags(gb) == [False, False, True, True]
    assert trainable_layer_flags(sb) == [True, True, True, True]
    for b in (gb, sb):
        assert all(p.requires_grad for p in b.post_layernorm.parameters())          # depth > 0
        assert not any(p.requires_grad for p in b.visual_projection.parameters())   # M1
    assert not any(p.requires_grad for p in m.trunk.parameters())

    m0 = build(tiny_clip, "separate", 0, 4)
    g0 = m0.branch("ground")
    assert not any(p.requires_grad for p in g0.parameters())                       # incl. post_layernorm
    assert not any(p.requires_grad for p in m0.branch("satellite").visual_projection.parameters())

    sh = build(tiny_clip, "shared", 4, 4)
    assert not any(p.requires_grad for p in sh.branch("ground").visual_projection.parameters())


def _grads(m: G2SModel, x: torch.Tensor) -> dict[str, torch.Tensor]:
    m.train()
    g, s = m(ground=x, satellite=x)
    (g.square().sum() + s.square().sum()).backward()
    return {n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad}


def test_t8_grad_ckpt_equivalence(tiny_clip, x):
    on = _grads(build(tiny_clip, "separate", 2, 4, seed=7, grad_ckpt=True), x)
    off = _grads(build(tiny_clip, "separate", 2, 4, seed=7, grad_ckpt=False), x)
    assert on.keys() == off.keys() and on
    for n in on:
        torch.testing.assert_close(on[n], off[n], atol=1e-6, rtol=0, msg=n)


def test_t9_head_init_same_seed(tiny_clip):
    sh = build(tiny_clip, "shared", 4, 4, seed=427)
    sp = build(tiny_clip, "separate", 4, 4, seed=427)
    for head in ("ground_head", "satellite_head"):
        a, b = getattr(sh, head).state_dict(), getattr(sp, head).state_dict()
        assert a.keys() == b.keys()
        for k in a:
            assert torch.equal(a[k], b[k]), f"{head}.{k}"


@pytest.mark.parametrize("allow", [True, False])
def test_t12_input_grad_switch(tiny_clip, x, allow):
    m = build(tiny_clip, "shared", 2, 2).eval()
    m.trunk.allow_input_grad = allow
    xi = x.clone().requires_grad_(True)
    m.encode(xi, "ground").sum().backward()
    assert (xi.grad is not None) == allow


def test_logit_scale_is_fixed_buffer(tiny_clip):
    m = build(tiny_clip, "separate", 2, 4)
    assert "logit_scale" not in dict(m.named_parameters())
    assert "logit_scale" in dict(m.named_buffers())
    assert not m.logit_scale.requires_grad
    assert m.logit_scale.item() == pytest.approx(math.log(1 / 0.07))


def test_state_dict_prefixes(tiny_clip):
    sh = build(tiny_clip, "shared", 2, 2).state_dict()
    sp = build(tiny_clip, "separate", 2, 2).state_dict()
    assert any(k.startswith("branches.shared.") for k in sh)
    assert any(k.startswith("branches.ground.") for k in sp)
    assert any(k.startswith("branches.satellite.") for k in sp)
    assert not any(k.startswith("branches.shared.") for k in sp)


# ---------------------------------------------------------------- real weights (Pod only)
REAL = os.environ.get("G2S_REAL_WEIGHTS") == "1"
REPO = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not REAL, reason="real CLIP weights: set G2S_REAL_WEIGHTS=1 (Pod)")
def test_t1_real_weights_matches_official():
    """T1 with real ViT-L/14-336 weights: G2SModel(shared,0,0).encode == official CLIPImageEncoder.
    hf_cache from configs/paths.yaml; CPU; 2 images; same atol as the tiny T1."""
    from mmlandmarks.models.encoders import CLIPImageEncoder

    from g2s.config import load_config
    from g2s.model import build_model

    cfg = load_config(REPO / "configs/train/e0_shared_g0s0.yaml", REPO / "configs/paths.yaml", seed=427)
    torch.manual_seed(0)
    x = torch.randn(2, 3, cfg.img_size, cfg.img_size)          # [2, 3, 336, 336]
    ours = build_model(cfg).eval()
    official = CLIPImageEncoder(cfg.backbone, cache_dir=cfg.hf_cache).eval()
    with torch.no_grad():
        a = ours.encode(x, "ground")                           # [2, 768]
        b = official(x)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=0)


# ---------------------------------------------------------------- run_layer (signature cache)
class _Layer4x(torch.nn.Module):
    """transformers 4.x style: (h, attention_mask, causal_attention_mask) -> tuple."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden_states, attention_mask, causal_attention_mask, output_attentions=False):
        self.calls.append((attention_mask, causal_attention_mask))
        return (hidden_states * 2,)


class _Layer5x(torch.nn.Module):
    """transformers 5.x style: (h, attention_mask) -> tensor."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden_states, attention_mask, **kwargs):
        self.calls.append((attention_mask,))
        return hidden_states + 1


def test_run_layer_4x_and_5x_with_cache(monkeypatch):
    from g2s import model as M
    monkeypatch.setattr(M, "_HAS_CAUSAL_MASK", {})
    sig_calls = []
    real_signature = M.inspect.signature

    def counting_signature(fn):
        sig_calls.append(fn)
        return real_signature(fn)

    monkeypatch.setattr(M.inspect, "signature", counting_signature)
    h = torch.ones(2, 3, 4)                                     # [B, T, hidden]
    l4a, l4b, l5 = _Layer4x(), _Layer4x(), _Layer5x()
    for _ in range(3):                                          # before and after caching
        assert torch.equal(M.run_layer(l4a, h), h * 2)
        assert torch.equal(M.run_layer(l4b, h), h * 2)
        assert torch.equal(M.run_layer(l5, h), h + 1)
    assert l4a.calls == [(None, None)] * 3 and l4b.calls == [(None, None)] * 3
    assert l5.calls == [(None,)] * 3
    assert len(sig_calls) == 2                                  # once per layer class
    assert M._HAS_CAUSAL_MASK == {_Layer4x: True, _Layer5x: False}


def test_run_layer_real_hf_layer(tiny_clip):
    from g2s.model import run_layer
    layer = tiny_clip.vision_model.encoder.layers[0]
    torch.manual_seed(0)
    h = torch.randn(2, 5, 32)                                   # [B, T, hidden]
    with torch.no_grad():
        ref = layer(h, None)
        ref = ref[0] if isinstance(ref, tuple) else ref
        for _ in range(2):
            assert torch.equal(run_layer(layer, h), ref)
