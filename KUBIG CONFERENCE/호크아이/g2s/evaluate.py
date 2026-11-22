"""Val evaluation, official test evaluation adapter, embedding/rank saving.

Official metrics (``mmlandmarks.metrics.evaluate_retrieval``) are used as-is (H2).
Auxiliary metrics are separate functions.

Spec: exp2 design §11.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from g2s.artifacts import RANKS_COLUMNS, Embeddings, RunWriter
from g2s.train import Batch, autocast_ctx, info_nce

logger = logging.getLogger(__name__)

TOPK_GALLERY = 10   # ranks.csv top10_gallery_ids width (repo guide §2-2)


# ---------------------------------------------------------------- ranking helpers (shared by val functions)
def _similarity(q: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Cosine similarity of L2-normalized fp32 features. q [N, D], g [M, D] -> [N, M] fp32.

    Call outside autocast: inside it the matmul would be cast back to bf16.
    """
    q = F.normalize(q.float(), dim=-1)                    # [N, D]
    g = F.normalize(g.float(), dim=-1)                    # [M, D]
    return q @ g.t()                                      # [N, M]


def _pessimistic_ranks(sim: torch.Tensor) -> np.ndarray:
    """1-based rank of the positive (diagonal) per row, ties counted against the query.

    rank_i = #{j : not (sim[i, j] < sim[i, i])}, i.e. #{j : sim[i, j] >= sim[i, i]} without NaN
    (self included, so the minimum is 1). Pessimistic on purpose: if the model collapses and all
    embeddings become equal, an optimistic rule gives val_mrr = 1 and the broken epoch would be
    picked as best; this rule gives rank N. A NaN row also gets rank N. The diagonal and the
    compared entries come from the same matrix, so matmul rounding cannot make the positive
    lose to itself.
    """
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"similarity must be square [N, N], got {tuple(sim.shape)}")
    pos = sim.diagonal().unsqueeze(1)                     # [N, 1]
    ranks = (~(sim < pos)).sum(dim=1)                     # [N]
    return ranks.cpu().numpy().astype(np.int64)


def _rank_metrics(ranks: np.ndarray) -> tuple[float, float]:
    """(R@1, MRR) = (mean(rank == 1), mean(1 / rank)) as Python floats."""
    ranks = np.asarray(ranks, dtype=np.int64)
    return float(np.mean(ranks == 1)), float(np.mean(1.0 / ranks))


def _topk_indices(sim: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k gallery indices per row by descending similarity; ties in ascending index order
    (stable sort, deterministic). sim [N, M] -> [N, k] int64."""
    return torch.sort(sim, dim=1, descending=True, stable=True)[1][:, :k]


def _check_val_ids(lids: list[int], val_ids: Sequence[tuple[int, str, str]]) -> None:
    """``ValueError`` unless ``val_ids`` has the batches' length and landmark_id order."""
    if len(val_ids) != len(lids):
        raise ValueError(f"val_ids has {len(val_ids)} entries but batches have {len(lids)} pairs")
    expected = [int(v[0]) for v in val_ids]
    if expected != lids:
        i = next(i for i, (a, b) in enumerate(zip(expected, lids)) if a != b)
        raise ValueError(f"val_ids order differs from batches at index {i}: "
                         f"landmark_id {expected[i]} (val_ids) vs {lids[i]} (batches)")


# ---------------------------------------------------------------- val
def evaluate_val(
    model: nn.Module,
    batches: Iterable[Batch],
    device: torch.device,
    precision: str,
    logit_scale: torch.Tensor,
) -> dict[str, Any]:
    """Val loss, ``val_r1``, ``val_mrr`` and per-query ranks (G -> S, one positive each).

    Contract: ``g2s.train`` module docstring and decision_log 2026-11-14.
    - ``batches``: (ground [B,3,H,W], satellite [B,3,H,W], landmark_id [B]); the i-th ground's
      positive is the i-th satellite; the last batch may be smaller. Iterated once.
    - ``precision``: ``"bf16"`` / ``"fp32"`` (``ValueError`` otherwise). Only the forward runs
      under autocast (``device.type``); loss and similarity are computed in fp32 outside it,
      as in the training step.
    - ``logit_scale``: the LOG value log(1/T); ``info_nce`` applies ``.exp()``.
    - Sets ``model.eval()`` and uses ``no_grad``; ``train`` restores ``model.train()``.
      No random ops: RNG state is unchanged.

    ``val_loss`` = batch-size-weighted mean of per-batch ``info_nce``. Negatives are only the
    other pairs in the same ``batch_size_val`` batch, so its absolute value is not directly
    comparable with ``train_loss`` (batch 512).

    Ranking uses all N pairs at once: fp32 head outputs, L2-normalized, N x N similarity, with the
    pessimistic tie rule of ``_pessimistic_ranks`` (a collapsed model must not get val_mrr = 1).
    ``val_r1 = mean(rank == 1)``, ``val_mrr = mean(1 / rank)``.
    The same function computes ``trainprobe_*`` on the train-probe batches (N is not fixed).

    Returns ``{"val_loss": float, "val_r1": float, "val_mrr": float, "ranks": np.ndarray int64}``
    (ranks 1-based, length N, batch order).

    Spec: exp2 design §11-1; protocol T11.
    """
    autocast_ctx(device, precision)                       # validate precision before any forward
    model.eval()
    g_all: list[torch.Tensor] = []
    s_all: list[torch.Tensor] = []
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for g_img, s_img, _ in batches:
            g_img = g_img.to(device)                      # [B, 3, H, W]
            s_img = s_img.to(device)
            with autocast_ctx(device, precision):         # forward only
                g, s = model(g_img, s_img)                # [B, D] each
            b = len(g)
            loss_sum += float(info_nce(g, s, logit_scale).item()) * b   # fp32, outside autocast
            n += b
            g_all.append(g.float())
            s_all.append(s.float())
        if n == 0:
            raise ValueError("evaluate_val got no batches")
        sim = _similarity(torch.cat(g_all), torch.cat(s_all))          # [N, N] fp32
    ranks = _pessimistic_ranks(sim)                       # [N] int64, 1-based
    r1, mrr = _rank_metrics(ranks)
    return {"val_loss": loss_sum / n, "val_r1": r1, "val_mrr": mrr, "ranks": ranks}


def save_val_artifacts(
    model: nn.Module,
    batches: Iterable[Batch],
    val_ids: Sequence[tuple[int, str, str]],
    writer: RunWriter,
    device: torch.device,
    precision: str,
) -> None:
    """Write ``val/emb_ground.npz``, ``val/emb_satellite.npz`` and ``val/ranks.csv``.

    Called by ``g2s.train.finalize_val_artifacts`` with the model reloaded from ``ckpt_best.pt``.
    ``val_ids`` = (landmark_id, ground_id, sat_id) in val order; ``ValueError`` if its length or
    landmark_id order differs from ``batches`` (checked before any file is written).

    One forward per batch and modality: ``z = model.encode(x, modality)`` (feat_clip) and
    ``model.<modality>_head(z)`` (feat_head, before L2 normalization), the same path as
    ``model.forward``. Only that forward runs under autocast. Embeddings are stored as float16
    with the default widths (512 / 768) checked by ``Embeddings``.

    ``ranks.csv``: ``rank_official == rank_full`` = the same pessimistic rank as ``evaluate_val``
    (shared helper); ``top10_gallery_ids`` = top min(10, N) sat_ids by descending similarity,
    ties in ascending index order. Sets ``model.eval()``; no random ops.

    Spec: decision_log 2026-11-14; repo guide §2-1, §2-2; exp2 design §11-1.
    """
    autocast_ctx(device, precision)                       # validate precision before any forward
    model.eval()
    feats: dict[str, dict[str, list[torch.Tensor]]] = {m: {"clip": [], "head": []} for m in ("ground", "satellite")}
    lids: list[int] = []
    with torch.no_grad():
        for g_img, s_img, lid in batches:
            for modality, x in (("ground", g_img), ("satellite", s_img)):
                x = x.to(device)                          # [B, 3, H, W]
                head = model.ground_head if modality == "ground" else model.satellite_head
                with autocast_ctx(device, precision):     # forward only
                    z = model.encode(x, modality)         # [B, clip_dim]
                    h = head(z)                           # [B, head_dim]
                feats[modality]["clip"].append(z.float())
                feats[modality]["head"].append(h.float())
            lids.extend(int(i) for i in lid.tolist())
        if not lids:
            raise ValueError("save_val_artifacts got no batches")
        _check_val_ids(lids, val_ids)
        cat = {m: {k: torch.cat(v) for k, v in d.items()} for m, d in feats.items()}   # [N, *]
        sim = _similarity(cat["ground"]["head"], cat["satellite"]["head"])         # [N, N] fp32
        ranks = _pessimistic_ranks(sim)                                            # [N]
        n = len(lids)
        top = _topk_indices(sim, min(TOPK_GALLERY, n)).cpu().numpy()               # [N, k]

    lid_arr = np.asarray(lids, dtype=np.int64)
    ground_ids = [str(v[1]) for v in val_ids]
    sat_ids = [str(v[2]) for v in val_ids]
    for modality, ids in (("ground", ground_ids), ("satellite", sat_ids)):
        emb = Embeddings(
            feat_head=cat[modality]["head"].cpu().numpy().astype(np.float16),
            feat_clip=cat[modality]["clip"].cpu().numpy().astype(np.float16),
            landmark_id=lid_arr.copy(),
            image_id=np.array(ids, dtype=str),
        )
        writer.write_embeddings("val", modality, emb)

    df = pd.DataFrame({
        "query_image_id": ground_ids,
        "landmark_id": lid_arr,
        "rank_official": ranks,
        "rank_full": ranks,
        "top10_gallery_ids": [" ".join(sat_ids[j] for j in row) for row in top],
    }, columns=list(RANKS_COLUMNS))
    writer.write_ranks("val", df)
    r1, mrr = _rank_metrics(ranks)
    logger.info("val artifacts written to %s (N=%d, val_r1=%.4f, val_mrr=%.4f)", writer.dir / "val", n, r1, mrr)


class OfficialEvalAdapter(nn.Module):
    """Wrap ``G2SModel`` for the official ``extract_features``.

    The official code calls ``model(img, None, None, None)`` and reads ``out[0]`` or
    ``out[1]``; ``forward(ground, satellite, text, gps)`` returns ``(g, s, None, None)``.
    autocast는 device.type에 맞춘다 (AGENTS 4-2): bf16 autocast on the input's
    ``device.type`` inside forward, overriding the official fp16 autocast. Do not hard-code "cuda".

    Spec: exp2 design §11-2.
    """

    def __init__(self, model: nn.Module) -> None:
        raise NotImplementedError

    def forward(
        self,
        ground: torch.Tensor | None = None,
        satellite: torch.Tensor | None = None,
        text: Any = None,
        gps: Any = None,
    ) -> tuple[Any, Any, None, None]:
        raise NotImplementedError


def evaluate_test(run_dir: str | Path, cfg: Any, device: torch.device) -> dict[str, float]:
    """Official G2S test (query 18,688 -> gallery 100,539, topk 1000) for a run in ``test_targets.yaml``.

    Refuses runs not listed in ``configs/test_targets.yaml`` (protocol A4, H8).
    Writes ``test/metrics_official.json``, ``retrieval_official.csv``, ``ranks.csv``,
    ``emb_query_ground.npz``, ``emb_gallery_satellite.npz`` (repo guide §2).

    Spec: exp2 design §11-2.
    """
    raise NotImplementedError


def full_gallery_recall(rank_full: Any, ks: tuple[int, ...] = (1, 10)) -> dict[str, float]:
    """Auxiliary ``full_R@k = mean(rank_full <= k)`` using distractor-inclusive ranks
    (official ``rank_of_first_correct``). Does not replace official metrics.

    Spec: exp2 design §11-3; protocol A1, A2.
    """
    raise NotImplementedError
