"""Model tests on the tiny 24-block CLIP (CPU). IDs follow exp2 design §13."""
from __future__ import annotations

import copy
import math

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
