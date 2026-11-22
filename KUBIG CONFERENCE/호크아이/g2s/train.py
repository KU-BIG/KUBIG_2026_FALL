"""Training loop, loss, optimizer groups, scheduler, logging.

All code that affects training results lives in ``g2s/`` common files (H4).
This module does not import ``g2s.analysis``; probes are passed in as callbacks.
Logging setup (Python ``logging`` + wandb) lives here (AGENTS 4-2).

Val evaluation is not implemented here: ``train`` receives ``eval_fn``
(``g2s.evaluate.evaluate_val``) with this contract::

    eval_fn(model, batches, device, precision, logit_scale) -> dict
        batches      iterable of (ground [B,3,H,W] float32, satellite [B,3,H,W] float32,
                     landmark_id [B] int64), positive pairs in order
        precision    cfg.precision string ("bf16" or "fp32")
        logit_scale  model.logit_scale: the LOG value log(1/temperature), the same tensor
                     passed to info_nce; the receiver applies .exp() (as info_nce does)
        returns      val_loss (float), val_r1 (float), val_mrr (float),
                     ranks (np.ndarray int, 1-based, length N, in batch order)

``eval_fn`` handles ``model.eval()`` and ``no_grad``; ``train`` calls ``model.train()``
afterwards. ``ranks`` is not used by ``train``.

Spec: exp2 design §4, §8, §10; repo guide §2.
"""
from __future__ import annotations

import contextlib
import importlib.metadata
import logging
import math
import os
import platform
import random
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from g2s import checkpoint as ckpt_lib
from g2s import data as data_lib
from g2s import model as g2s_model
from g2s.artifacts import CKPT_FILES, RunWriter, create_run_dir

logger = logging.getLogger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
"""(ground [B,3,H,W] float32, satellite [B,3,H,W] float32, landmark_id [B] int64), pos order."""

EVAL_KEYS = ("val_loss", "val_r1", "val_mrr", "ranks")
SCRATCH_PREFIXES = ("debug_", "pilot_")     # only these run folders may be replaced with --force
STEP_TIME_SKIP = 3                          # pilot: first steps excluded from step time stats (warm-up)
VERSION_PACKAGES = {"torch": "torch", "transformers": "transformers", "numpy": "numpy",
                    "albumentations": "albumentations", "mmlandmarks": "mmlandmarks"}
_GIB = 2 ** 30
_GN_GROUPS = (                              # log_step column -> parameter name prefix
    ("gn_branch_shared", "branches.shared."),
    ("gn_branch_ground", "branches.ground."),
    ("gn_branch_satellite", "branches.satellite."),
    ("gn_head_ground", "ground_head."),
    ("gn_head_satellite", "satellite_head."),
)


# ---------------------------------------------------------------- loss / optimizer / scheduler
def info_nce(g: torch.Tensor, s: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE in fp32 (protocol T1, T2, T13).

    g, s: [B, D] un-normalized head outputs; logit_scale: scalar buffer = log(1 / temperature).
    Must equal the official ``FullyContrastiveLoss`` with only G and S (and ``logit_scale.exp()``).

    Spec: exp2 design §8 Loss.
    """
    g = F.normalize(g.float(), dim=-1)                    # [B, D]
    s = F.normalize(s.float(), dim=-1)                    # [B, D]
    logits = logit_scale.float().exp() * g @ s.t()        # [B, B]
    labels = torch.arange(len(g), device=g.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def param_groups(model: nn.Module, lr_head: float, lr_backbone: float, wd: float) -> list[dict[str, Any]]:
    """AdamW groups ``head_decay``, ``head_nodecay``, ``bb_decay``, ``bb_nodecay``.

    Backbone = names starting with ``branches.``; no decay for ``p.ndim < 2``
    (bias and all LayerNorm). Frozen params and the ``logit_scale`` buffer are excluded.
    Empty groups are dropped (E0 has no backbone group).

    Spec: exp2 design §8 Optimizer.
    """
    groups: dict[str, list[nn.Parameter]] = {k: [] for k in ("head_decay", "head_nodecay", "bb_decay", "bb_nodecay")}
    for n, p in model.named_parameters():                 # shared branch params appear once
        if not p.requires_grad:
            continue
        kind = "bb" if n.startswith("branches.") else "head"
        nodecay = p.ndim < 2                              # bias, all LayerNorm
        groups[f"{kind}_{'nodecay' if nodecay else 'decay'}"].append(p)
    lr = {"head": lr_head, "bb": lr_backbone}
    return [{"params": ps, "lr": lr[k.split("_")[0]], "weight_decay": (0.0 if "nodecay" in k else wd), "name": k}
            for k, ps in groups.items() if ps]


def make_scheduler(opt: torch.optim.Optimizer, cfg: Any, steps_per_epoch: int) -> torch.optim.lr_scheduler.LambdaLR:
    """``warmup_epochs`` linear warmup then cosine, stepped per optimizer step (protocol T9).

    Spec: exp2 design §8 Scheduler.
    """
    total = cfg.epochs * steps_per_epoch
    warm = cfg.warmup_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:                    # step = 0, 1, ..., total-1
        if step < warm:
            return (step + 1) / warm
        progress = (step - warm) / max(1, total - warm)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)   # same factor for all groups


# ---------------------------------------------------------------- data
@dataclass
class TrainData:
    """Everything ``train`` reads from data. Each ``*_batches`` call restarts from the beginning.

    - ``epoch_batches(epoch)``: train batches of epoch 1..E in manifest ``pos`` order
    - ``val_batches()`` / ``trainprobe_batches()``: fixed-order eval batches (no augmentation)
    - ``val_ids``: (landmark_id, ground_id, sat_id) in val order
    Batches are ``Batch`` tuples (positive pairs in order). They are passed to ``eval_fn``
    together with ``model.logit_scale`` (log value; the receiver applies ``.exp()``, as in
    ``info_nce``).

    Spec: guide_data §6; exp2 design §10-1, §11-1.
    """

    steps_per_epoch: int
    manifest_sha256: str
    epoch_batches: Callable[[int], Iterable[Batch]]
    val_batches: Callable[[], Iterable[Batch]]
    trainprobe_batches: Callable[[], Iterable[Batch]]
    val_ids: list[tuple[int, str, str]]


def _train_manifest_path(cfg: Any) -> Path:
    # file name rule from the g2s.data docstring: train_seed{seed}_{lastsat|randsat}.parquet
    return Path(cfg.manifest_dir) / f"train_seed{cfg.seed}_{_sat_mode(cfg)}.parquet"


def _sat_mode(cfg: Any) -> str:
    return "lastsat" if cfg.last_sat_only else "randsat"


def make_train_data(cfg: Any, device: torch.device) -> TrainData:
    """Real data through the ``g2s.data`` contract (fixed manifests, guide_data §6).

    Train loaders: ``shuffle=False`` (order = manifest ``pos``), ``drop_last=cfg.drop_last``.
    Val / train-probe: ``batch_size_val``, ``drop_last=False``. ``pin_memory`` only on cuda.
    Never reads test data (H8).
    """
    from torch.utils.data import DataLoader

    train_rows = data_lib.load_train_manifest(cfg.manifest_dir, cfg.seed, _sat_mode(cfg))
    val_rows = data_lib.load_eval_manifest(cfg.manifest_dir, "val")
    probe_rows = data_lib.load_eval_manifest(cfg.manifest_dir, "train_probe")
    sha = data_lib.manifest_sha256(str(_train_manifest_path(cfg)))
    root = str(Path(cfg.data_root) / "train")             # train, val and train-probe share this root

    missing = [e for e in range(1, cfg.epochs + 1) if e not in train_rows]
    if missing:
        raise ValueError(f"train manifest has no rows for epochs {missing}")
    per_epoch = {e: (len(train_rows[e]) // cfg.batch_size if cfg.drop_last
                     else math.ceil(len(train_rows[e]) / cfg.batch_size)) for e in range(1, cfg.epochs + 1)}
    if len(set(per_epoch.values())) != 1:
        raise ValueError(f"steps per epoch differ between epochs: {per_epoch}")
    pin = device.type == "cuda"

    def loader(rows: list, train: bool, batch_size: int, drop_last: bool) -> DataLoader:
        ds = data_lib.ManifestPairDataset(root, rows, train=train, backbone=cfg.backbone, img_size=cfg.img_size)
        return DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=drop_last,
                          num_workers=cfg.num_workers, pin_memory=pin)

    return TrainData(
        steps_per_epoch=per_epoch[1],
        manifest_sha256=sha,
        epoch_batches=lambda epoch: loader(train_rows[epoch], True, cfg.batch_size, cfg.drop_last),
        val_batches=lambda: loader(val_rows, False, cfg.batch_size_val, False),
        trainprobe_batches=lambda: loader(probe_rows, False, cfg.batch_size_val, False),
        val_ids=[(int(r[0]), str(r[1]), str(r[2])) for r in val_rows],
    )


def make_synthetic_data(
    cfg: Any, n_train: int, n_val: int, image_size: int, seed: int, device: str | torch.device = "cpu"
) -> TrainData:
    """Fixed-seed random tensors with the ``TrainData`` interface. pilot·테스트 전용, 결과 비교에 쓰지 않음.

    Batches are generated lazily and directly on ``device`` with a ``torch.Generator`` on that
    device (a batch-512 pilot cannot hold all images in memory, and CPU generation + copy
    would dominate pilot wall time). The seed of each batch is fixed by (seed, split, batch
    index): the same arguments always give the same tensors on the same device (values differ
    between CPU and CUDA generators), and every epoch sees the same pairs. Landmark ids stay on
    CPU like a DataLoader's. Satellite = horizontally flipped ground + small noise, so pairs
    are learnable. ``manifest_sha256 = "synthetic"``.
    """
    device = torch.device(device)
    bs, bs_val = cfg.batch_size, cfg.batch_size_val
    n_steps = n_train // bs if cfg.drop_last else math.ceil(n_train / bs)
    if n_steps < 1:
        raise ValueError(f"n_train={n_train} gives no full batch of {bs}")

    def gen_batch(offset: int, start: int, n: int) -> Batch:
        gen = torch.Generator(device=device).manual_seed(seed * 1_000_003 + offset + start)
        shape = (n, 3, image_size, image_size)                                              # [n, 3, H, W]
        ground = torch.rand(shape, generator=gen, device=device)
        sat = ground.flip(-1) + 0.1 * torch.randn(shape, generator=gen, device=device)
        lid = torch.arange(offset + start, offset + start + n, dtype=torch.int64)           # unique ids
        return ground, sat, lid

    def batches(offset: int, n_total: int, batch_size: int, drop_last: bool) -> Iterator[Batch]:
        stop = (n_total // batch_size) * batch_size if drop_last else n_total
        for start in range(0, stop, batch_size):
            yield gen_batch(offset, start, min(batch_size, n_total - start))

    val_offset, probe_offset = 10_000_000, 20_000_000   # disjoint landmark ids per split
    return TrainData(
        steps_per_epoch=n_steps,
        manifest_sha256="synthetic",
        epoch_batches=lambda epoch: batches(0, n_train, bs, cfg.drop_last),
        val_batches=lambda: batches(val_offset, n_val, bs_val, False),
        trainprobe_batches=lambda: batches(probe_offset, n_val, bs_val, False),
        val_ids=[(val_offset + i, f"g{i}", f"s{i}") for i in range(n_val)],
    )


# ---------------------------------------------------------------- run folder
def prepare_run_dir(cfg: Any, force: bool = False) -> Path:
    """Create ``<output_dir>/<run_name>/`` (``FileExistsError`` if it exists).

    With ``force`` an existing folder is removed first, but only if the run name starts with
    ``debug_`` or ``pilot_`` and the folder sits directly under ``output_dir``; any other
    existing run folder still raises ``FileExistsError`` (no overwrite of real runs).
    """
    output_dir = Path(cfg.output_dir)
    run_dir = output_dir / cfg.run_name
    if force and run_dir.exists():
        scratch = cfg.run_name.startswith(SCRATCH_PREFIXES)
        direct = run_dir.resolve().parent == output_dir.resolve() and run_dir.name == cfg.run_name
        if scratch and direct and run_dir.is_dir():
            logger.warning("--force: removing existing %s", run_dir)
            shutil.rmtree(run_dir)
    return create_run_dir(cfg.run_name, output_dir)


# ---------------------------------------------------------------- step callbacks
@dataclass(frozen=True)
class StepContext:
    """Read-only view passed to callbacks each step.

    ``model``, ``g`` / ``s`` ([B, D] head outputs, still in the graph), ``loss`` (fp32 scalar),
    ``step`` (global, 0-based), ``epoch`` (1-based), ``writer`` (``RunWriter``).
    Callbacks (e.g. ``GradConflictProbe``) implement ``before_backward(ctx)`` and
    ``after_backward(ctx)`` and must not change ``.grad``, parameters or RNG state.

    Spec: exp2 design §10-1, §10-3.
    """

    model: nn.Module
    g: torch.Tensor
    s: torch.Tensor
    loss: torch.Tensor
    step: int
    epoch: int
    writer: Any


# ---------------------------------------------------------------- helpers
def setup_logging(level: int = logging.INFO) -> None:
    """Python logging format for run scripts (the only logging setup, AGENTS 4-2)."""
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def set_seed(seed: int) -> None:
    """Seed ``random``, ``numpy``, ``torch`` CPU and all CUDA devices (AGENTS 4-4)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _apply_cuda_globals() -> None:
    # exp2 design §4: same for every run
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def autocast_ctx(device: torch.device, precision: str) -> contextlib.AbstractContextManager:
    """bf16 autocast on ``device.type`` for ``precision == "bf16"``; no autocast for ``"fp32"``."""
    if precision == "bf16":
        return torch.autocast(device.type, dtype=torch.bfloat16)
    if precision == "fp32":
        return contextlib.nullcontext()
    raise ValueError(f"precision: {precision!r} is not one of ['bf16', 'fp32']")


def grad_norms(model: nn.Module) -> dict[str, Optional[float]]:
    """L2 norm of current ``.grad`` per log_step group (before clipping). None if a group has no grad."""
    sq: dict[str, list[torch.Tensor]] = {k: [] for k, _ in _GN_GROUPS}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        for key, prefix in _GN_GROUPS:
            if n.startswith(prefix):
                sq[key].append(p.grad.detach().float().pow(2).sum())
                break
    return {k: (math.sqrt(torch.stack(v).sum().item()) if v else None) for k, v in sq.items()}


def _check_eval_result(res: Any, where: str) -> None:
    if not isinstance(res, dict):
        raise ValueError(f"eval_fn ({where}) must return a dict, got {type(res).__name__}")
    missing = [k for k in EVAL_KEYS if k not in res]
    if missing:
        raise ValueError(f"eval_fn ({where}) result missing keys: {missing}")


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for key, pkg in VERSION_PACKAGES.items():
        try:
            out[key] = str(importlib.metadata.version(pkg))
        except importlib.metadata.PackageNotFoundError:
            out[key] = "not installed"
    return out


def _peak_vram_gb(device: torch.device) -> Optional[float]:
    return float(torch.cuda.max_memory_allocated(device) / _GIB) if device.type == "cuda" else None


def _init_wandb(cfg: Any) -> Any:
    """wandb run (project ``cfg.wandb_project``, name ``cfg.run_name``); follows ``WANDB_MODE``.
    Any failure only logs a warning and returns None (training continues)."""
    try:
        import wandb
        return wandb.init(project=cfg.wandb_project, name=cfg.run_name, config=cfg.to_dict(),
                          mode=os.environ.get("WANDB_MODE") or None)
    except Exception as e:   # wandb must never stop a run
        logger.warning("wandb init failed, continuing without wandb: %s", e)
        return None


def _wandb_log(run: Any, row: dict, step: int) -> None:
    if run is None:
        return
    try:
        run.log({k: v for k, v in row.items() if v is not None}, step=step)
    except Exception as e:
        logger.warning("wandb log failed: %s", e)


def _first_batch(batches: Iterable[Batch]) -> list[Batch]:
    for b in batches:
        return [b]
    raise ValueError("val_batches() is empty")


def _call_eval(eval_fn: Callable, model: nn.Module, batches: Iterable[Batch], device: torch.device,
               precision: str, where: str) -> dict:
    # logit_scale is the log value (buffer log(1/T), same tensor info_nce gets); eval_fn applies .exp()
    res = eval_fn(model, batches, device, precision, model.logit_scale)
    model.train()
    _check_eval_result(res, where)
    return res


# ---------------------------------------------------------------- training
def train(
    cfg: Any,
    device: torch.device,
    data: TrainData,
    eval_fn: Optional[Callable] = None,
    callbacks: Iterable[Any] = (),
    max_steps: Optional[int] = None,
    writer: Optional[RunWriter] = None,
) -> dict[str, Any]:
    """Run one training run and write the run folder (repo guide §2).

    Modes (``cfg.mode``):
    - ``run`` / ``debug``: ``eval_fn`` required. Before training, ``eval_fn`` is called once on
      the first val batch (result discarded) so an unimplemented evaluator fails before GPU time
      is spent. Per epoch: val (+ train-probe if ``cfg.train_probe``), ``log_epoch``,
      ``ckpt_best.pt`` by ``val_mrr`` (ties keep the earlier epoch); ``ckpt_last.pt`` at the end.
    - ``pilot``: ``max_steps`` required; no eval, no checkpoints, only ``log_step`` and
      ``meta.json`` (+ ``step_time_s`` stats; cuda is synchronized every step only here).
    ``max_steps`` is allowed only in debug / pilot.

    ``eval_fn(model, batches, device, cfg.precision, model.logit_scale)``: ``logit_scale`` is the
    log value log(1/T); the receiver applies ``.exp()`` (same as ``info_nce``).

    Per step: bf16 autocast forward (``torch.autocast(device.type, ...)``), fp32 loss,
    ``before_backward`` callbacks, backward, ``after_backward`` callbacks, grad norms (before
    clipping), clip, ``opt.step()``, ``sched.step()``, ``log_step``. Val artifacts (``val/``) are
    written later by ``finalize_val_artifacts``, not here. Never reads test data (H8).

    Returns ``{"model", "cfg", "best_epoch", "best_val_mrr", "global_step", "history"}``.

    Spec: exp2 design §4, §10-1, §10-2.
    """
    mode = cfg.get("mode") or ("debug" if cfg.debug else "run")
    if mode in ("run", "debug") and eval_fn is None:
        raise ValueError(f"eval_fn is required in {mode} mode")
    if mode == "run" and max_steps is not None:
        raise ValueError("max_steps is only allowed in debug or pilot mode")
    if mode == "pilot" and max_steps is None:
        raise ValueError("pilot mode requires max_steps")
    if max_steps is not None and max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    pilot = mode == "pilot"
    callbacks = list(callbacks)
    run_dir = Path(cfg.output_dir) / cfg.run_name
    writer = writer if writer is not None else RunWriter(run_dir)
    run_dir = writer.dir

    if device.type == "cuda":
        _apply_cuda_globals()
        torch.cuda.reset_peak_memory_stats(device)
    set_seed(cfg.seed)                                    # right before build_model (head init)
    model = g2s_model.build_model(cfg).to(device)
    cfg = cfg.with_runtime(manifest_sha256=data.manifest_sha256, git_commit=ckpt_lib.git_hash())
    writer.write_config(cfg.to_dict())                    # final config incl. runtime keys

    if not pilot:                                         # fail fast if the evaluator is missing
        _call_eval(eval_fn, model, _first_batch(data.val_batches()), device, cfg.precision, "pre-check")
        logger.info("eval_fn pre-check passed")

    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(param_groups(model, cfg.lr_head, cfg.backbone_lr, cfg.weight_decay),
                            betas=tuple(cfg.adam_betas), eps=cfg.adam_eps)
    sched = make_scheduler(opt, cfg, data.steps_per_epoch)
    group_lr = {g["name"]: g for g in opt.param_groups}
    wb = _init_wandb(cfg)

    best, best_epoch, global_step = -math.inf, None, 0
    history: list[dict] = []
    epoch_times: list[float] = []
    step_times: list[float] = []
    done = False
    try:
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            t_epoch = time.perf_counter()
            losses: list[float] = []
            for g_img, s_img, _ in data.epoch_batches(epoch):
                t_step = time.perf_counter()
                g_img = g_img.to(device, non_blocking=True)        # [B, 3, H, W]
                s_img = s_img.to(device, non_blocking=True)
                with autocast_ctx(device, cfg.precision):
                    g, s = model(g_img, s_img)                     # [B, D] each
                loss = info_nce(g, s, model.logit_scale)           # fp32

                ctx = StepContext(model, g, s, loss, global_step, epoch, writer)
                for cb in callbacks:
                    cb.before_backward(ctx)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                for cb in callbacks:
                    cb.after_backward(ctx)

                gn = grad_norms(model)                             # before clipping
                pre_clip = torch.nn.utils.clip_grad_norm_(trainable, cfg.clip_grad_norm)
                lr_head = group_lr["head_decay"]["lr"]
                lr_bb = group_lr["bb_decay"]["lr"] if "bb_decay" in group_lr else None
                opt.step()
                sched.step()
                if pilot:                                          # sync only in pilot (timing)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    step_times.append(time.perf_counter() - t_step)

                gn_total = float(pre_clip.item())
                loss_v = float(loss.item())
                losses.append(loss_v)
                row = dict(step=global_step, epoch=epoch, loss=loss_v, lr_head=lr_head, lr_bb=lr_bb,
                           gn_total=gn_total, clipped=int(gn_total > cfg.clip_grad_norm), **gn)
                writer.log_step(row)
                _wandb_log(wb, {f"train/{k}": v for k, v in row.items()}, global_step)
                global_step += 1
                if max_steps is not None and global_step >= max_steps:
                    done = True
                    break

            if not losses:
                raise ValueError(f"epoch {epoch} produced no batches")
            epoch_times.append(time.perf_counter() - t_epoch)
            if not pilot:
                val = _call_eval(eval_fn, model, data.val_batches(), device, cfg.precision, "val")
                probe = (_call_eval(eval_fn, model, data.trainprobe_batches(), device, cfg.precision, "trainprobe")
                         if cfg.train_probe else None)
                row = dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=float(val["val_loss"]),
                           val_r1=float(val["val_r1"]), val_mrr=float(val["val_mrr"]),
                           trainprobe_r1=float(probe["val_r1"]) if probe else None,
                           trainprobe_mrr=float(probe["val_mrr"]) if probe else None,
                           peak_vram_gb=_peak_vram_gb(device), epoch_time_s=epoch_times[-1])
                writer.log_epoch(row)
                _wandb_log(wb, {f"epoch/{k}": v for k, v in row.items()}, global_step)
                history.append(row)
                extra = {"val_loss": row["val_loss"], "val_r1": row["val_r1"], "val_mrr": row["val_mrr"]}
                if row["val_mrr"] > best:                          # ties keep the earlier epoch
                    best, best_epoch = row["val_mrr"], epoch
                    ckpt_lib.save_checkpoint(run_dir / CKPT_FILES["best"], model, cfg, epoch, extra)
                    logger.info("epoch %d: new best val_mrr %.4f", epoch, best)
                if done or epoch == cfg.epochs:
                    ckpt_lib.save_checkpoint(run_dir / CKPT_FILES["last"], model, cfg, epoch, extra)
            if done:
                break

        meta = dict(
            git_commit=cfg.git_commit, versions=_versions(), backbone=cfg.backbone,
            backbone_revision=cfg.backbone_revision, manifest_sha256=cfg.manifest_sha256, seed=cfg.seed,
            trainable_params=int(sum(p.numel() for p in trainable)), peak_vram_gb=_peak_vram_gb(device),
            epoch_time_s=None if pilot else float(np.mean(epoch_times)),
            mode=mode, run_name=cfg.run_name, device=str(device), git_dirty=ckpt_lib.git_dirty(),
            steps_per_epoch=data.steps_per_epoch, total_steps=global_step,
            best_epoch=best_epoch, best_val_mrr=None if best_epoch is None else float(best),
        )
        if pilot:
            timed = step_times[STEP_TIME_SKIP:]
            meta["step_time_s"] = {"mean": float(statistics.mean(timed)) if timed else None,
                                   "median": float(statistics.median(timed)) if timed else None,
                                   "n": len(timed), "skipped_first": STEP_TIME_SKIP}
        writer.write_meta(meta)
    finally:
        if wb is not None:
            try:
                wb.finish()
            except Exception as e:
                logger.warning("wandb finish failed: %s", e)

    return {"model": model, "cfg": cfg, "best_epoch": best_epoch,
            "best_val_mrr": None if best_epoch is None else float(best),
            "global_step": global_step, "history": history}


def finalize_val_artifacts(
    run_dir: str | Path,
    data: TrainData,
    device: torch.device,
    precision: str,
    save_fn: Callable,
    hf_cache: str | None = None,
) -> bool:
    """Reload ``ckpt_best.pt`` and write ``val/`` embeddings and ranks via ``save_fn``.

    Calls ``save_fn(model, data.val_batches(), data.val_ids, writer, device, precision)``.
    Returns True on success; if ``save_fn`` raises ``NotImplementedError`` logs a warning and
    returns False (run ``run_eval.py --split val`` later). Other exceptions propagate.

    hf_cache: this machine's HF cache, needed when the training and evaluating machines
    differ. None uses the path stored in the checkpoint.
    """
    run_dir = Path(run_dir)
    model, _ = ckpt_lib.load_checkpoint(run_dir / CKPT_FILES["best"], hf_cache=hf_cache)
    model = model.to(device)
    try:
        save_fn(model, data.val_batches(), data.val_ids, RunWriter(run_dir), device, precision)
    except NotImplementedError:
        logger.warning("val 결과 파일 미생성: 나중에 run_eval.py --split val 실행")
        return False
    return True
