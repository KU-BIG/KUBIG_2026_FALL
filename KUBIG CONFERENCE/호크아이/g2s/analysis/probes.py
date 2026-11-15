"""Training-time probes passed to ``g2s.train.train`` as step callbacks.

Probes only read values; they must not change ``.grad``, parameters or RNG,
and must not run extra forward passes (AGENTS 4-4, exp2 test T15).
``g2s.train`` does not import this module; ``scripts/run_train.py`` builds the probe
and passes it in ``callbacks``.

Spec: exp2 design §10-3 (analysis A2).
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn.functional as F

from g2s.train import info_nce


def block_index(model: Any, names: list[str]) -> list[tuple[str, list[int]]]:
    """Group trainable branch parameter names into blocks, in branch order.

    ``layers.{i}.*`` -> ``block{fork + i}`` (absolute index of the 24 blocks),
    ``post_layernorm.*`` -> ``out``, any other module (e.g. ``visual_projection`` in the
    O1 ablation) -> its module name.
    """
    order: list[str] = []
    groups: dict[str, list[int]] = {}
    for idx, name in enumerate(names):
        parts = name.split(".")
        if parts[0] == "layers":
            block = f"block{model.fork + int(parts[1])}"
        elif parts[0] == "post_layernorm":
            block = "out"
        else:
            block = parts[0]
        if block not in groups:
            groups[block] = []
            order.append(block)
        groups[block].append(idx)
    return [(b, groups[b]) for b in order]


class GradConflictProbe:
    """Per-block cosine between Ground-path and Satellite-path gradients of a shared branch.

    Active only when ``tower == "shared"``, ``g_depth > 0``, ``every > 0`` and
    ``step % every == 0`` (``every = cfg.grad_probe_every``). G-path gradient via
    ``torch.autograd.grad`` (no accumulation into ``.grad``) before backward;
    S-path = full gradient - G-path after backward (before clipping). Writes rows
    ``step, block, cos, norm_g, norm_s`` through ``ctx.writer.log_probe`` for each block
    and for ``block="all"``.

    Spec: exp2 design §10-3.
    """

    def __init__(self, every: int) -> None:
        if isinstance(every, bool) or not isinstance(every, int) or every < 0:
            raise ValueError(f"every must be an int >= 0, got {every!r}")
        self.every = every
        self.on = False
        self.names: list[str] = []
        self.params: list[torch.nn.Parameter] = []
        self.g_path: Optional[tuple[torch.Tensor, ...]] = None

    def _active(self, ctx: Any) -> bool:
        m = ctx.model
        return m.tower == "shared" and m.g_depth > 0 and self.every > 0 and ctx.step % self.every == 0

    def before_backward(self, ctx: Any) -> None:
        self.on = self._active(ctx)
        if not self.on:
            return
        named = [(n, p) for n, p in ctx.model.branch("ground").named_parameters() if p.requires_grad]
        self.names = [n for n, _ in named]
        self.params = [p for _, p in named]
        # G path only: satellite embeddings detached (stop-gradient); graph kept for the real backward
        loss_g = info_nce(ctx.g, ctx.s.detach(), ctx.model.logit_scale)
        self.g_path = torch.autograd.grad(loss_g, self.params, retain_graph=True)

    def after_backward(self, ctx: Any) -> None:
        if not self.on:
            return
        try:
            assert self.g_path is not None
            g_flat = [gp.detach().float().flatten() for gp in self.g_path]
            s_flat = [(p.grad.detach().float() - gp.detach().float()).flatten()
                      for p, gp in zip(self.params, self.g_path)]
            blocks = block_index(ctx.model, self.names) + [("all", list(range(len(self.params))))]
            for block, idx in blocks:
                G = torch.cat([g_flat[i] for i in idx])
                S = torch.cat([s_flat[i] for i in idx])
                ctx.writer.log_probe(dict(step=ctx.step, block=block,
                                          cos=float(F.cosine_similarity(G, S, dim=0).item()),
                                          norm_g=float(G.norm().item()), norm_s=float(S.norm().item())))
        finally:
            # release references so the probe never keeps gradients alive between steps
            self.on, self.names, self.params, self.g_path = False, [], [], None
