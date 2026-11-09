"""Training loop, loss, optimizer groups, scheduler, logging.

All code that affects training results lives in ``g2s/`` common files (H4).
This module does not import ``g2s.analysis``; probes are passed in as callbacks.

Spec: exp2 design §8, §10.
"""
from __future__ import annotations

from typing import Any, Iterable

import torch
import torch.nn as nn


def info_nce(g: torch.Tensor, s: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE in fp32 (protocol T1, T2, T13).

    g, s: [B, D] un-normalized head outputs; logit_scale: scalar buffer = log(1 / temperature).
    Must equal the official ``FullyContrastiveLoss`` with only G and S.

    Spec: exp2 design §8 Loss.
    """
    raise NotImplementedError


def param_groups(model: nn.Module, lr_head: float, lr_backbone: float, wd: float) -> list[dict[str, Any]]:
    """AdamW groups ``head_decay``, ``head_nodecay``, ``bb_decay``, ``bb_nodecay``.

    Backbone = names starting with ``branches.``; no decay for ``p.ndim < 2``
    (bias and all LayerNorm). Frozen params and the ``logit_scale`` buffer are excluded.
    Empty groups are dropped (E0 has no backbone group).

    Spec: exp2 design §8 Optimizer.
    """
    raise NotImplementedError


def make_scheduler(opt: torch.optim.Optimizer, cfg: Any, steps_per_epoch: int) -> torch.optim.lr_scheduler.LambdaLR:
    """``warmup_epochs`` linear warmup then cosine, stepped per optimizer step (protocol T9).

    Spec: exp2 design §8 Scheduler.
    """
    raise NotImplementedError


class StepContext:
    """Read-only view passed to callbacks each step: ``model``, ``g``, ``s``, ``loss``, ``step``.

    Callbacks (e.g. ``GradConflictProbe``) implement ``before_backward(ctx)`` and
    ``after_backward(ctx)`` and must not change ``.grad``, parameters or RNG state.

    Spec: exp2 design §10-1, §10-3.
    """

    def __init__(self, model: nn.Module, g: torch.Tensor, s: torch.Tensor, loss: torch.Tensor, step: int) -> None:
        raise NotImplementedError


def train(cfg: Any, device: torch.device, callbacks: Iterable[Any] = ()) -> None:
    """Run one training run and write the run folder (repo guide §2).

    Seeds random/numpy/torch right before ``build_model``; reads the fixed train
    manifest; per step: bf16 forward, fp32 loss, callbacks, backward, grad norm
    logging (before clipping), clip, ``opt.step()``, ``sched.step()``.
    Per epoch: val loss / val_mrr, train-probe, keep ``ckpt_best.pt`` by val_mrr
    (ties keep the earlier epoch). Saves ``ckpt_last.pt`` and val artifacts.

    autocast는 device.type에 맞춘다 (AGENTS 4-2): use
    ``torch.autocast(device.type, dtype=torch.bfloat16)``, never a hard-coded "cuda".

    Spec: exp2 design §10-1, §10-2.
    """
    raise NotImplementedError
