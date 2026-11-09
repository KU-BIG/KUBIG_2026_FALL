"""Trunk / Branch model on HF ``CLIPVisionModelWithProjection``.

Structure (fork = 24 - max(g_depth, s_depth))::

    pixel -> Trunk(embeddings, pre_layrnorm, layers[0:fork], always frozen)
          -> Branch(modality)(layers[fork:24], CLS -> post_layernorm -> visual_projection)
          -> head(modality) -> 512-d

- shared: one Branch object (state_dict prefix ``branches.shared.*``)
- separate: two Branches made with ``copy.deepcopy`` (``branches.ground.*``, ``branches.satellite.*``)
- temperature is a fixed buffer ``logit_scale`` (not a parameter), protocol T1
- ``pre_layrnorm`` is the real (misspelled) HF module name. Do not rename it.

Spec: exp2 design §7-1, §7-2.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import CLIPVisionModelWithProjection


def run_layer(layer: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """Call one HF ``CLIPEncoderLayer`` and return the hidden state tensor.

    Handles the transformers 4.x (h, mask, causal_mask) -> tuple vs
    5.x (h, mask) -> tensor signature difference.

    Spec: exp2 design §7-2.
    """
    raise NotImplementedError


class Trunk(nn.Module):
    """embeddings -> pre_layrnorm -> layers[0:fork]. Always frozen, run under no_grad.

    ``allow_input_grad`` (default False) is set True only by the patch explanation
    analysis (``g2s/analysis/explain.py``).

    Spec: exp2 design §7-2.
    """

    def __init__(self, embeddings: nn.Module, pre_layrnorm: nn.Module, layers: list[nn.Module]) -> None:
        raise NotImplementedError

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] -> [B, T, 1024] hidden states."""
        raise NotImplementedError


class Branch(nn.Module):
    """layers[fork:24] -> CLS -> post_layernorm -> visual_projection.

    If ``depth > 0`` only the last ``depth`` blocks and ``post_layernorm`` are trainable.
    ``visual_projection`` stays frozen unless ``train_projection`` (protocol M1; only the O1 ablation).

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
        raise NotImplementedError

    def forward(self, h: torch.Tensor, return_cls_per_layer: bool = False) -> Any:
        """[B, T, 1024] -> [B, 768]; with ``return_cls_per_layer`` also a list of [B, 1024] CLS states."""
        raise NotImplementedError


def make_head(in_dim: int, out_dim: int) -> nn.Module:
    """``Linear(in_dim, out_dim) -> ReLU -> Linear(out_dim, out_dim)``. Spec: exp2 design §7-2."""
    raise NotImplementedError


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
        raise NotImplementedError

    def branch(self, modality: str) -> Branch:
        """Return the Branch for ``"ground"`` or ``"satellite"`` (the same object if shared)."""
        raise NotImplementedError

    def encode(self, x: torch.Tensor, modality: str, return_cls_per_layer: bool = False) -> Any:
        """768-d CLIP-space embedding before the head. [B, 3, H, W] -> [B, 768]."""
        raise NotImplementedError

    def forward(
        self, ground: torch.Tensor | None = None, satellite: torch.Tensor | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Head outputs before L2 normalization (same as the official code)."""
        raise NotImplementedError


def build_model(cfg: Any) -> G2SModel:
    """Load pretrained CLIP (``cfg.backbone``, ``cfg.backbone_revision``, ``cfg.hf_cache``, sdpa, fp32)
    and wrap it in ``G2SModel``. Caller sets the seed right before this call (head init).

    Spec: exp2 design §7-2.
    """
    raise NotImplementedError
