"""Trunk / Branch model on HF ``CLIPVisionModelWithProjection``.

Structure (fork = 24 - max(g_depth, s_depth))::

    pixel -> Trunk(embeddings, pre_layrnorm, layers[0:fork], always frozen)
          -> Branch(modality)(layers[fork:24], CLS -> post_layernorm -> visual_projection)
          -> head(modality) -> 512-d

- shared: one Branch object (state_dict prefix ``branches.shared.*``)
- separate: two Branches made with ``copy.deepcopy`` (``branches.ground.*``, ``branches.satellite.*``)
- temperature is a fixed buffer ``logit_scale`` (not a parameter), protocol T1
- ``pre_layrnorm`` is the real (misspelled) HF module name. Do not rename it.
- No autocast, device or dtype choice inside the model; train/evaluate set autocast by ``device.type``.

Spec: exp2 design §7-1, §7-2.
"""
from __future__ import annotations

import copy
import inspect
import math
from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import CLIPVisionModelWithProjection


_HAS_CAUSAL_MASK: dict[type, bool] = {}
"""Per layer class: does ``forward`` take ``causal_attention_mask`` (transformers 4.x)?"""


def _has_causal_mask(layer: nn.Module) -> bool:
    # inspect.signature is slow and was called for every block on every forward; the answer
    # depends only on the layer class, so check once per type
    cls = type(layer)
    if cls not in _HAS_CAUSAL_MASK:
        _HAS_CAUSAL_MASK[cls] = "causal_attention_mask" in inspect.signature(layer.forward).parameters
    return _HAS_CAUSAL_MASK[cls]


def run_layer(layer: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Call one HF ``CLIPEncoderLayer`` and return the hidden state tensor.

    transformers 4.x: ``(h, mask, causal_mask) -> tuple``; 5.x: ``(h, mask) -> tensor``.
    The signature check is cached per layer class. h: [B, T, hidden] -> [B, T, hidden].

    Spec: exp2 design §7-2.
    """
    out = layer(h, None, None) if _has_causal_mask(layer) else layer(h, None)
    return out[0] if isinstance(out, tuple) else out


class Trunk(nn.Module):
    """embeddings -> pre_layrnorm -> layers[0:fork]. Always frozen; runs under no_grad.

    ``allow_input_grad`` (default False) is set True only by the patch explanation
    analysis (``g2s/analysis/explain.py``).

    Spec: exp2 design §7-2.
    """

    def __init__(self, embeddings: nn.Module, pre_layrnorm: nn.Module, layers: list[nn.Module]) -> None:
        super().__init__()
        self.embeddings = embeddings
        self.pre_layrnorm = pre_layrnorm          # real HF name (typo kept)
        self.layers = nn.ModuleList(layers)
        self.requires_grad_(False)
        self.allow_input_grad = False             # True only in explain.py

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] -> [B, T, hidden] hidden states."""
        ctx = torch.enable_grad() if self.allow_input_grad else torch.no_grad()
        with ctx:
            h = self.pre_layrnorm(self.embeddings(pixel_values))   # [B, T, hidden]
            for layer in self.layers:
                h = run_layer(layer, h)
        return h


class Branch(nn.Module):
    """layers[fork:24] -> CLS -> post_layernorm -> visual_projection.

    If ``depth > 0`` only the last ``depth`` blocks and ``post_layernorm`` are trainable.
    ``visual_projection`` stays frozen unless ``train_projection`` (protocol M1; only the O1 ablation).
    Gradient checkpointing (non-reentrant) is used only for trainable blocks in training mode.

    Spec: exp2 design §7-2.
    """

    def __init__(
        self,
        layers: list[nn.Module],
        post_layernorm: nn.Module,
        visual_projection: nn.Module,
        depth: int,
        grad_ckpt: bool = True,
        train_projection: bool = False,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.post_layernorm = post_layernorm
        self.visual_projection = visual_projection   # Linear(hidden -> proj, bias=False)
        self.depth, self.grad_ckpt = depth, grad_ckpt
        self.n_frozen_lead = len(self.layers) - depth
        assert 0 <= depth <= len(self.layers)
        self.requires_grad_(False)
        if depth > 0:
            for layer in self.layers[self.n_frozen_lead:]:
                layer.requires_grad_(True)
            self.post_layernorm.requires_grad_(True)
            if train_projection:                     # protocol default False (O1 ablation only)
                self.visual_projection.requires_grad_(True)

    def forward(self, h: torch.Tensor, return_cls_per_layer: bool = False) -> Any:
        """h: [B, T, hidden] -> [B, proj] (768 for ViT-L).

        With ``return_cls_per_layer`` also returns a list of per-block CLS states, each [B, hidden].
        """
        cls = []
        frozen_ctx = torch.enable_grad() if h.requires_grad else torch.no_grad()
        with frozen_ctx:                              # frozen blocks before the trainable ones
            for layer in self.layers[: self.n_frozen_lead]:
                h = run_layer(layer, h); cls.append(h[:, 0])
        ctx = torch.enable_grad() if (self.depth > 0 or h.requires_grad) else torch.no_grad()
        with ctx:
            for layer in self.layers[self.n_frozen_lead:]:
                if self.grad_ckpt and self.training:
                    h = checkpoint(run_layer, layer, h, use_reentrant=False)
                else:
                    h = run_layer(layer, h)
                cls.append(h[:, 0])                   # [B, hidden]
            out = self.visual_projection(self.post_layernorm(h[:, 0]))   # CLS only -> [B, proj]
        return (out, cls) if return_cls_per_layer else out


def make_head(in_dim: int, out_dim: int) -> nn.Module:
    """``Linear(in_dim, out_dim) -> ReLU -> Linear(out_dim, out_dim)``. Spec: exp2 design §7-2."""
    return nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))


class G2SModel(nn.Module):
    """Ground/Satellite dual encoder built from one pretrained CLIP vision model.

    ``forward(ground, satellite)`` returns un-normalized head outputs ``(g, s)``,
    each [B, output_dim] or None.

    Spec: exp2 design §7-1, §7-2.
    """

    def __init__(
        self,
        vision: CLIPVisionModelWithProjection,
        tower: str,
        g_depth: int,
        s_depth: int,
        output_dim: int = 512,
        grad_ckpt: bool = True,
        temperature: float = 0.07,
        train_projection: bool = False,
    ) -> None:
        super().__init__()
        assert tower in ("shared", "separate")
        if tower == "shared":
            assert g_depth == s_depth, "shared tower requires g_depth == s_depth"
        vm = vision.vision_model
        L = len(vm.encoder.layers)                    # 24
        self.tower, self.g_depth, self.s_depth = tower, g_depth, s_depth
        self.fork = L - max(g_depth, s_depth)
        layers = list(vm.encoder.layers)
        self.trunk = Trunk(vm.embeddings, vm.pre_layrnorm, layers[: self.fork])
        tail, post_ln, proj = layers[self.fork:], vm.post_layernorm, vision.visual_projection
        mk = lambda t, p, q, d: Branch(t, p, q, d, grad_ckpt, train_projection)
        if tower == "shared":
            self.branches = nn.ModuleDict({"shared": mk(tail, post_ln, proj, g_depth)})
        else:
            dc = copy.deepcopy                        # without deepcopy G/S would silently share tensors
            self.branches = nn.ModuleDict({
                "ground": mk(dc(tail), dc(post_ln), dc(proj), g_depth),
                "satellite": mk(dc(tail), dc(post_ln), dc(proj), s_depth)})
        enc_dim = proj.out_features                   # 768
        self.ground_head = make_head(enc_dim, output_dim)
        self.satellite_head = make_head(enc_dim, output_dim)
        # fixed temperature: a buffer, not a trainable parameter (protocol T1)
        self.register_buffer("logit_scale", torch.tensor(math.log(1.0 / temperature)))

    def branch(self, modality: str) -> Branch:
        """Branch for ``"ground"`` or ``"satellite"`` (the same object if shared)."""
        return self.branches["shared"] if self.tower == "shared" else self.branches[modality]

    def encode(self, x: torch.Tensor, modality: str, return_cls_per_layer: bool = False) -> Any:
        """CLIP-space embedding before the head. [B, 3, H, W] -> [B, 768]."""
        return self.branch(modality)(self.trunk(x), return_cls_per_layer)

    def forward(
        self, ground: torch.Tensor | None = None, satellite: torch.Tensor | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Head outputs before L2 normalization (same as the official code). Each [B, output_dim]."""
        g = self.ground_head(self.encode(ground, "ground")) if ground is not None else None
        s = self.satellite_head(self.encode(satellite, "satellite")) if satellite is not None else None
        return g, s


def build_model(cfg: Any) -> G2SModel:
    """Load pretrained CLIP and wrap it in ``G2SModel``.

    ``cfg`` needs attribute access (``Config`` or ``types.SimpleNamespace``): backbone,
    backbone_revision, hf_cache, tower, g_depth, s_depth, output_dim, grad_ckpt,
    temperature, train_projection. The caller seeds RNGs right before this call (head init).
    Downloads weights; not called in local unit tests.

    Spec: exp2 design §7-2.
    """
    vision = CLIPVisionModelWithProjection.from_pretrained(
        cfg.backbone, revision=cfg.backbone_revision, cache_dir=cfg.hf_cache,
        attn_implementation="sdpa", dtype=torch.float32)
    return G2SModel(vision, cfg.tower, cfg.g_depth, cfg.s_depth, cfg.output_dim,
                    cfg.grad_ckpt, cfg.temperature, cfg.train_projection)
