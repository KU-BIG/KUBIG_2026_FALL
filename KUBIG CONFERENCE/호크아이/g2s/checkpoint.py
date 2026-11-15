"""Save trainable parameters + metadata, and reload with strict key checks.

Only ``requires_grad=True`` parameters are stored; frozen weights are rebuilt from the
pretrained backbone described in the metadata. Loading checks that the trainable key
set and shapes match exactly before ``load_state_dict`` is called. Never use the
official evaluation script's plain ``strict=False`` load path (protocol A5).

Optimizer / scheduler state is not saved (optional item in 04 §2-5, out of scope).

Spec: exp2 design §9; 04_repo_and_collaboration §2-5.
"""
from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import transformers

from g2s.config import Config, check_plain

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=_REPO, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def git_hash() -> str:
    """``git rev-parse HEAD`` of this repo, or ``"unknown"`` if git is unavailable."""
    out = _git("rev-parse", "HEAD")
    return out.strip() if out else "unknown"


def git_dirty() -> bool | None:
    """True if tracked files have uncommitted changes; None if git is unavailable."""
    out = _git("status", "--porcelain", "--untracked-files=no")
    return None if out is None else bool(out.strip())


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    cfg: Config,
    epoch: int,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save ``{"meta": ..., "state": trainable params on CPU}`` atomically (temp file + rename).

    meta: tower, g_depth, s_depth, backbone, backbone_revision, train_projection,
    temperature, output_dim, trainable_shapes, trainable_keys, transformers_version,
    torch_version, git_commit, git_dirty, manifest_sha256, seed, config (``cfg.to_dict()``),
    epoch, plus ``extra``. All meta values are plain types so the file loads with
    ``torch.load(weights_only=True)``. ``cfg`` must carry ``manifest_sha256``
    (add it with ``cfg.with_runtime``).

    Spec: exp2 design §9.
    """
    if cfg.get("manifest_sha256") is None:
        raise ValueError("cfg.manifest_sha256 missing: use cfg.with_runtime(manifest_sha256=...) before saving")
    extra = dict(extra or {})
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    meta = dict(tower=model.tower, g_depth=model.g_depth, s_depth=model.s_depth,
                backbone=cfg.backbone, backbone_revision=cfg.backbone_revision,
                train_projection=cfg.train_projection, temperature=cfg.temperature,
                output_dim=cfg.output_dim,
                trainable_shapes={n: list(t.shape) for n, t in state.items()},
                transformers_version=str(transformers.__version__), torch_version=str(torch.__version__),
                git_commit=git_hash(), git_dirty=git_dirty(), manifest_sha256=cfg.manifest_sha256,
                seed=cfg.seed, config=cfg.to_dict(), epoch=epoch, trainable_keys=sorted(state))
    clash = sorted(set(extra) & set(meta))
    if clash:
        raise ValueError(f"extra may not override meta keys: {clash}")
    meta.update(extra)
    check_plain(meta, "meta")

    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"meta": meta, "state": state}, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: str | Path,
    build_fn: Callable[[Config], nn.Module] | None = None,
    hf_cache: str | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from ``meta["config"]`` and load trainable params.

    - ``torch.load(weights_only=True)``
    - ``hf_cache`` replaces the stored cache path (e.g. a Pod checkpoint read locally)
    - ``build_fn`` defaults to ``g2s.model.build_model`` (pretrained CLIP + same structure)
    - raises ``RuntimeError`` if the model's trainable keys, ``meta["trainable_keys"]`` and
      the stored state keys differ (e.g. a shared checkpoint with a separate model), or if
      any shape differs; missing keys after loading may only be frozen params and buffers
    - warns (does not fail) when torch / transformers versions differ from save time

    Spec: exp2 design §9; protocol A5.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    meta, state = ckpt["meta"], ckpt["state"]
    cfg_dict = dict(meta["config"])
    if hf_cache is not None:
        cfg_dict["hf_cache"] = hf_cache
    cfg = Config(cfg_dict)
    if build_fn is None:
        from g2s.model import build_model
        build_fn = build_model
    model = build_fn(cfg)

    params = dict(model.named_parameters())
    expected = sorted(n for n, p in params.items() if p.requires_grad)
    stored, listed = sorted(state), sorted(meta["trainable_keys"])
    if expected != listed or expected != stored:
        diff = (set(expected) ^ set(stored)) | (set(expected) ^ set(listed))
        raise RuntimeError(f"trainable key mismatch ({len(diff)} keys): {sorted(diff)[:20]}")
    bad_shapes = [
        (n, list(params[n].shape), meta["trainable_shapes"].get(n), list(state[n].shape))
        for n in expected
        if not (list(params[n].shape) == meta["trainable_shapes"].get(n) == list(state[n].shape))
    ]
    if bad_shapes:
        raise RuntimeError(f"trainable shape mismatch (key, model, meta, file): {bad_shapes[:10]}")

    result = model.load_state_dict(state, strict=False)
    frozen = {n for n, p in params.items() if not p.requires_grad}
    buffers = {n for n, _ in model.named_buffers()}
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected keys: {result.unexpected_keys[:20]}")
    leftover = set(result.missing_keys) - frozen - buffers
    if leftover:
        raise RuntimeError(f"trainable keys not loaded: {sorted(leftover)[:20]}")

    for name, now in (("torch", str(torch.__version__)), ("transformers", str(transformers.__version__))):
        saved = meta.get(f"{name}_version")
        if saved != now:
            logger.warning("%s version differs: saved %s, now %s (%s)", name, saved, now, path)
    return model, meta
