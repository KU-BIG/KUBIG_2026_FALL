"""Val evaluation, official test evaluation adapter, embedding/rank saving.

Official metrics (``mmlandmarks.metrics.evaluate_retrieval``) are used as-is (H2).
Auxiliary metrics are separate functions.

Spec: exp2 design §11.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from g2s.artifacts import CKPT_FILES, RANKS_COLUMNS, Embeddings, RunWriter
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


# ---------------------------------------------------------------- official test
TEST_TARGETS = Path(__file__).resolve().parents[1] / "configs" / "test_targets.yaml"
N_TEST_QUERY, N_TEST_GALLERY = 18_688, 100_539      # exp2 design §11-2
TEST_BATCH = 512                                     # exp2 design §11-2 DataLoader batch
TEST_TOPK = 1000                                     # official mAP cutoff (protocol A1)
TEST_IMG_SIZE = (336, 336)


class OfficialEvalAdapter(nn.Module):
    """Wrap ``G2SModel`` for the official ``extract_features``.

    The official code calls ``model(img, None, None, None)`` and reads ``out[0]`` or
    ``out[1]``; ``forward(ground, satellite, text, gps)`` returns ``(g, s, None, None)``
    (head outputs before L2 normalization, the same path as ``G2SModel.forward``:
    ``encode`` then ``<modality>_head``).
    autocast는 device.type에 맞춘다 (AGENTS 4-2): ``precision="bf16"`` -> bf16 autocast on the
    input's ``device.type``, overriding the official fp16 autocast; ``"fp32"`` -> autocast
    disabled on that device type. "cuda" is not hard-coded.

    With ``record=True`` every call appends the CLIP-space output (``encode``) and the head
    output, detached and moved to CPU in their original dtype, to ``self.records[modality]``
    as one entry per call. The official loop calls the adapter once per batch in loader order,
    so the concatenated records are in loader (= dataset, for a sequential sampler) order.
    ``text`` / ``gps`` must be None.

    Spec: exp2 design §11-2; decision_log 2026-11-17.
    """

    def __init__(self, model: nn.Module, precision: str = "bf16", record: bool = True) -> None:
        super().__init__()
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"precision: {precision!r} is not one of ['bf16', 'fp32']")
        self.m = model                                    # submodule: .eval() reaches the model
        self.precision = precision
        self.record = record
        self.records: dict[str, dict[str, list[torch.Tensor]]] = {
            m: {"clip": [], "head": []} for m in ("ground", "satellite")}

    def _autocast(self, device: torch.device) -> Any:
        if self.precision == "bf16":
            return torch.autocast(device.type, dtype=torch.bfloat16)
        return torch.autocast(device.type, enabled=False)   # also switches off an outer autocast

    def _embed(self, x: torch.Tensor, modality: str) -> torch.Tensor:
        head = self.m.ground_head if modality == "ground" else self.m.satellite_head
        with self._autocast(x.device):
            z = self.m.encode(x, modality)                # [B, clip_dim]
            h = head(z)                                   # [B, head_dim]
        if self.record:
            self.records[modality]["clip"].append(z.detach().cpu())
            self.records[modality]["head"].append(h.detach().cpu())
        return h

    def forward(
        self,
        ground: torch.Tensor | None = None,
        satellite: torch.Tensor | None = None,
        text: Any = None,
        gps: Any = None,
    ) -> tuple[Any, Any, None, None]:
        if text is not None or gps is not None:
            raise ValueError("OfficialEvalAdapter supports ground / satellite only")
        g = self._embed(ground, "ground") if ground is not None else None
        s = self._embed(satellite, "satellite") if satellite is not None else None
        return g, s, None, None


def full_gallery_recall(rank_full: Any, ks: tuple[int, ...] = (1, 10)) -> dict[str, float]:
    """Auxiliary ``full_R@k = 100 * mean(rank_full <= k)`` (percent, like the official
    ``Recall@k``) using distractor-inclusive ranks (official ``rank_of_first_correct``).
    Does not replace official metrics. Keys ``full_R@<k>``.

    ``ValueError`` for empty input, non-integer ranks, ranks < 1 or k < 1.

    Spec: exp2 design §11-3; protocol A1, A2.
    """
    r = np.asarray(rank_full)
    if r.ndim != 1 or r.size == 0:
        raise ValueError(f"rank_full must be a non-empty 1-D array, got shape {r.shape}")
    if r.dtype.kind not in "iu":
        if r.dtype.kind != "f" or not np.all(np.isfinite(r)) or not np.all(r == np.round(r)):
            raise ValueError(f"rank_full must hold integers, got dtype {r.dtype}")
    r = r.astype(np.int64)
    if r.min() < 1:
        raise ValueError(f"ranks are 1-based, got min {int(r.min())}")
    out = {}
    for k in ks:
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        out[f"full_R@{int(k)}"] = float(np.mean(r <= int(k))) * 100
    return out


def _official_features(heads: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Repeat the official ``extract_features`` post-processing on recorded head outputs:
    per batch, ``F.normalize`` inside ``autocast("cuda")`` then ``.to(float32)``, then concat.
    Same dtype, batch split and ops as the official code, so the scores match it."""
    feats = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*CUDA is not available.*")
        for h in heads:
            with torch.amp.autocast("cuda"):              # literal copy of the official context
                f = F.normalize(h.to(device), dim=-1)
            feats.append(f.to(torch.float32))
    return torch.cat(feats)


def _official_ranking(
    q_feats: torch.Tensor, ql: np.ndarray, g_feats: torch.Tensor, gl: np.ndarray, k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per query, the official ranked list ``np.argsort(scores)[::-1]`` (same score op as
    ``_eval_single_query``; ties are NOT pessimistic, they follow numpy's order).

    Returns ``rank_full`` [Nq] (1-based position of the first same-landmark item, distractors
    included = official ``rank_of_first_correct``), ``rank_official`` [Nq] (same position with
    label −1 junk removed = official CMC rank) and ``top`` [Nq, k] gallery indices.
    """
    rank_full = np.empty(len(ql), dtype=np.int64)
    rank_off = np.empty(len(ql), dtype=np.int64)
    top = np.empty((len(ql), k), dtype=np.int64)
    for i in range(len(ql)):
        scores = (g_feats @ q_feats[i].unsqueeze(-1)).squeeze().cpu().numpy()   # [M]
        index = np.argsort(scores)[::-1]
        labels = gl[index]
        first = int(np.argwhere(labels == ql[i])[0][0])
        rank_full[i] = first + 1
        rank_off[i] = int(np.sum(labels[:first] != -1)) + 1
        top[i] = index[:k]
    return rank_full, rank_off, top


def _image_id(path: str) -> str:
    return Path(str(path)).stem


def _plain(v: Any) -> Any:
    """numpy scalars (also inside lists) -> Python scalars, so the CSV holds 5 not np.int64(5)."""
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v.item() if isinstance(v, np.generic) else v


def _check_sequential(loader: Any, name: str) -> None:
    if not isinstance(getattr(loader, "sampler", None), torch.utils.data.SequentialSampler):
        raise ValueError(f"{name} loader must iterate in dataset order (no shuffle / custom sampler)")


def _run_official_test(
    model: nn.Module,
    query_loader: Any,
    gallery_loader: Any,
    writer: RunWriter,
    device: torch.device,
    precision: str = "bf16",
    expected_counts: tuple[int, int] | None = (N_TEST_QUERY, N_TEST_GALLERY),
    split: str = "test",
    verbose: bool = True,
) -> dict[str, float]:
    """Run the official ``evaluate_retrieval`` (G -> S, topk 1000) and write the 5 test files.

    Loaders: official ``MMLandmarksQuerySet`` / ``MMLandmarksIndexSet`` style (``.images``,
    ``.sample_ids``, items ``(img, label, index)``), sequential order. Counts are checked
    against ``expected_counts`` before anything runs (``None`` skips the check).

    Order (one-shot evaluation, nothing may be lost):
    1. official ``evaluate_retrieval`` through ``OfficialEvalAdapter`` (records embeddings)
    2. write ``metrics_official.json`` (official ``metrics`` as-is) and
       ``retrieval_official.csv`` (official ``results``; numpy scalars as plain values)
    3. recompute the ranked lists from the recorded head outputs and compare ``rank_full``
       with the official ``rank_of_first_correct``; a difference only logs a WARNING and is
       counted in ``n_rank_mismatch``
    4. write ``ranks.csv`` (``rank_full`` = recomputed; ``rank_official`` = junk-removed
       position; ``top10_gallery_ids``) and the two npz files.

    Returns official ``metrics`` + ``full_R@1`` / ``full_R@10`` (percent, from the official
    ``rank_of_first_correct``) + ``n_rank_mismatch``. ``full_R@k`` is not written to a file.
    """
    from mmlandmarks import metrics as mml_metrics      # lazy: heavy import

    q_ds, g_ds = query_loader.dataset, gallery_loader.dataset
    _check_sequential(query_loader, "query")
    _check_sequential(gallery_loader, "gallery")
    if expected_counts is not None and (len(q_ds), len(g_ds)) != tuple(expected_counts):
        raise ValueError(f"query/gallery counts {len(q_ds)}/{len(g_ds)} != expected "
                         f"{expected_counts[0]}/{expected_counts[1]}")
    if len(g_ds) < TOPK_GALLERY:
        raise ValueError(f"gallery has {len(g_ds)} items, fewer than {TOPK_GALLERY}")

    model.eval()
    adapter = OfficialEvalAdapter(model, precision=precision, record=True)
    conf = SimpleNamespace(device=device, normalize_features=True, verbose=verbose)
    _, metrics, results = mml_metrics.evaluate_retrieval(
        conf, adapter, query_loader, gallery_loader, "ground", "satellite", topk=TEST_TOPK)

    # 2. official outputs first
    writer.write_metrics_official(split, {k: _plain(v) for k, v in metrics.items()})
    retrieval = pd.DataFrame({k: [_plain(v) for v in vals] for k, vals in results.items()})
    writer.write_retrieval_official(split, retrieval)
    official_full = np.asarray(results["rank_of_first_correct"], dtype=np.int64)

    # 3. recompute and compare
    rec = adapter.records
    ql = np.asarray(q_ds.sample_ids, dtype=np.int64)
    gl = np.asarray(g_ds.sample_ids, dtype=np.int64)
    n_rec = (sum(len(t) for t in rec["ground"]["head"]), sum(len(t) for t in rec["satellite"]["head"]))
    if n_rec != (len(ql), len(gl)):
        raise RuntimeError(f"recorded {n_rec[0]}/{n_rec[1]} embeddings for {len(ql)}/{len(gl)} items")
    if not np.array_equal(np.asarray(results["query_id"], dtype=np.int64), ql):
        raise RuntimeError("official query order differs from query dataset sample_ids")
    rank_full, rank_off, top = _official_ranking(
        _official_features(rec["ground"]["head"], device), ql,
        _official_features(rec["satellite"]["head"], device), gl, TOPK_GALLERY)
    mismatch = int(np.sum(rank_full != official_full))
    if mismatch:
        logger.warning("%d / %d queries: recomputed rank_full differs from official "
                       "rank_of_first_correct; ranks.csv uses the recomputed ranks", mismatch, len(ql))

    # 4. ranks + embeddings
    q_ids = [_image_id(p) for p in q_ds.images]
    g_ids = [_image_id(p) for p in g_ds.images]
    df = pd.DataFrame({
        "query_image_id": q_ids,
        "landmark_id": ql,
        "rank_official": rank_off,
        "rank_full": rank_full,
        "top10_gallery_ids": [" ".join(g_ids[j] for j in row) for row in top],
    }, columns=list(RANKS_COLUMNS))
    writer.write_ranks(split, df)
    for kind, modality, lids, ids in (("query_ground", "ground", ql, q_ids),
                                      ("gallery_satellite", "satellite", gl, g_ids)):
        emb = Embeddings(
            feat_head=torch.cat(rec[modality]["head"]).float().numpy().astype(np.float16),
            feat_clip=torch.cat(rec[modality]["clip"]).float().numpy().astype(np.float16),
            landmark_id=lids.copy(),
            image_id=np.array(ids, dtype=str),
        )
        writer.write_embeddings(split, kind, emb)

    out: dict[str, float] = {k: _plain(v) for k, v in metrics.items()}
    out.update(full_gallery_recall(official_full, (1, 10)))
    out["n_rank_mismatch"] = mismatch
    logger.info("%s written to %s: %s", split, writer.dir / split,
                ", ".join(f"{k}={v:.4g}" for k, v in out.items()))
    return out


def _listed_targets(run_name: str, targets_path: str | Path) -> list[dict]:
    """Entries of ``test_targets.yaml`` for ``run_name``; ``ValueError`` if there are none."""
    with Path(targets_path).open(encoding="utf-8") as f:
        targets = (yaml.safe_load(f) or {}).get("targets") or []
    listed = [t for t in targets if isinstance(t, dict) and t.get("run") == run_name]
    if not listed:
        raise ValueError(f"run {run_name!r} is not in {targets_path}; test refused (protocol A4, H8)")
    return listed


def _test_target_ckpt(run_dir: Path, checkpoint: str, targets_path: str | Path) -> Path:
    """Path of ``checkpoint`` in ``run_dir`` if (run, checkpoint) is listed in
    ``test_targets.yaml``; ``ValueError`` otherwise (protocol A4, H8)."""
    listed = _listed_targets(run_dir.name, targets_path)
    ckpts = [t.get("checkpoint", CKPT_FILES["best"]) for t in listed]
    if checkpoint not in ckpts:
        raise ValueError(f"run {run_dir.name!r} is listed with checkpoint {ckpts}, not {checkpoint!r}; "
                         "test refused (protocol A4, H8)")
    path = run_dir / checkpoint
    if not path.is_file():
        raise FileNotFoundError(f"listed checkpoint not found: {path}")
    return path


def _official_test_loaders(
    cfg: Any,
    backbone: str | None = None,
    root: str | Path | None = None,
    batch_size: int = TEST_BATCH,
    num_workers: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Official G2S query / gallery sets with the official val transforms (exp2 design §11-2).
    ``backbone`` (default ``cfg.backbone``) selects the transform normalization. ``root``
    (default ``cfg.data_root``), ``batch_size`` (default 512) and ``num_workers`` (default
    ``cfg.num_workers``, else 8) exist for the Korea evaluation; test / R0 use the defaults."""
    from mmlandmarks.data import MMLandmarksIndexSet, MMLandmarksQuerySet, get_transforms

    root = cfg.data_root if root is None else root
    val_tf, _ = get_transforms(backbone or cfg.backbone, TEST_IMG_SIZE, split="val")
    q = MMLandmarksQuerySet(f"{root}/query/ground", f"{root}/query/mml_query_ground.csv", val_tf)
    gal = MMLandmarksIndexSet(f"{root}/index/satellite", f"{root}/index/mml_index_satellite.csv",
                              f"{root}/query/satellite", f"{root}/query/mml_query_satellite.csv", val_tf)
    nw = int(getattr(cfg, "num_workers", 8)) if num_workers is None else int(num_workers)
    return (DataLoader(q, batch_size, shuffle=False, num_workers=nw),
            DataLoader(gal, batch_size, shuffle=False, num_workers=nw))


def evaluate_test(
    run_dir: str | Path,
    cfg: Any,
    device: torch.device,
    checkpoint: str = CKPT_FILES["best"],
    targets_path: str | Path = TEST_TARGETS,
) -> dict[str, float]:
    """Official G2S test (query 18,688 -> gallery 100,539, topk 1000) for a run in ``test_targets.yaml``.

    Refuses runs (or a checkpoint) not listed in ``configs/test_targets.yaml`` before loading
    anything (protocol A4, H8). ``cfg`` needs ``data_root``, ``backbone``, optional
    ``num_workers`` / ``hf_cache``. Precision comes from the checkpoint's stored config
    (default bf16). Writes ``test/metrics_official.json``, ``retrieval_official.csv``,
    ``ranks.csv``, ``emb_query_ground.npz``, ``emb_gallery_satellite.npz`` (repo guide §2)
    via ``_run_official_test``, whose return value this returns.

    Ties follow the official ``np.argsort(...)[::-1]`` order, not val's pessimistic rule
    (decision_log 2026-11-17).

    Spec: exp2 design §11-2, §11-3.
    """
    from g2s.checkpoint import load_checkpoint

    run_dir = Path(run_dir)
    ckpt = _test_target_ckpt(run_dir, checkpoint, targets_path)
    model, meta = load_checkpoint(ckpt, hf_cache=getattr(cfg, "hf_cache", None))
    model = model.to(device).eval()
    precision = dict(meta.get("config", {})).get("precision", "bf16")
    q_loader, g_loader = _official_test_loaders(cfg)
    return _run_official_test(model, q_loader, g_loader, RunWriter(run_dir), device, precision=precision)


# ---------------------------------------------------------------- R0 (official pretrained checkpoint)
# R0 = the official pretrained MmlCLIP checkpoint evaluated by our test path (protocol R0, T21).
# How R0 is authorised is decided at the team meeting (2026-11-18); everything about it is in
# R0_TARGET_RUN and _require_r0_target so it can change in one place.
OFFICIAL_BACKBONE = "openai/clip-vit-large-patch14-336"
R0_TARGET_RUN = "R0_official"                         # run name of the R0 entry in test_targets.yaml
R0_README = {"Recall@1": 19.40, "mAP": 24.88}         # official README (protocol R0)
R0_TOL = 0.3                                          # percentage points

_OFF_VISION = "image_encoder.clip_model."             # official CLIPModel inside CLIPImageEncoder
_OFF_HEADS = {"ground_projector.": "ground", "satellite_projector.": "satellite"}
# official keys R0 does not use; each group is counted in meta["ignored"], nothing else may be left over
_OFF_IGNORED = (
    "image_encoder.clip_model.text_model.",
    "image_encoder.clip_model.text_projection.",
    "image_encoder.clip_model.logit_scale",
    "text_encoder.",
    "text_projector.",
    "location_encoder.",
    "logit_scale",
)


def _unwrap_official_state(obj: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Accept a plain state_dict, ``{"state_dict": state_dict}`` and a ``module.`` prefix (DDP).

    Returns the flat state and a description: ``format`` ("plain" / "state_dict"),
    ``module_prefix`` (bool), ``top_level_keys`` (first 50, sorted), ``n_top_level_keys``.
    ``RuntimeError`` for anything else (message lists the top-level keys).
    """
    if not isinstance(obj, dict):
        raise RuntimeError(f"official checkpoint must be a dict, got {type(obj).__name__}")
    top = sorted(str(k) for k in obj)
    info: dict[str, Any] = {"top_level_keys": top[:50], "n_top_level_keys": len(top)}
    if "state_dict" in obj and isinstance(obj["state_dict"], dict):
        state, info["format"] = obj["state_dict"], "state_dict"
    elif obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        state, info["format"] = obj, "plain"
    else:
        raise RuntimeError(f"unknown official checkpoint layout; top-level keys: {top[:20]}")
    if not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise RuntimeError("official state_dict holds non-tensor values")
    prefixed = [k.startswith("module.") for k in state]
    if any(prefixed) and not all(prefixed):
        raise RuntimeError("only some keys start with 'module.'; refusing to guess")
    info["module_prefix"] = bool(prefixed) and all(prefixed)
    if info["module_prefix"]:
        state = {k[len("module."):]: v for k, v in state.items()}
    return dict(state), info


def _pretrained_vision(backbone: str, revision: str | None, hf_cache: str | None) -> nn.Module:
    """Pretrained CLIP vision tower, loaded exactly like ``g2s.model.build_model``."""
    from transformers import CLIPVisionModelWithProjection
    return CLIPVisionModelWithProjection.from_pretrained(
        backbone, revision=revision, cache_dir=hf_cache, attn_implementation="sdpa", dtype=torch.float32)


def load_official_checkpoint(
    path: str | Path,
    backbone: str = OFFICIAL_BACKBONE,
    hf_cache: str | None = None,
    revision: str | None = None,
    output_dim: int = 512,
    vision_fn: Any = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Official pretrained ``MmlCLIP`` checkpoint -> ``G2SModel("shared", 0, 0)`` (R0 only).

    Key map (strict, no ``strict=False`` path; protocol A5):
    ``image_encoder.clip_model.{vision_model.*, visual_projection.*}`` -> the CLIP vision tower,
    ``{ground,satellite}_projector.{0,2}.*`` -> ``{ground,satellite}_head.{0,2}.*``.
    Text tower, text projector, location encoder and ``logit_scale`` are ignored and counted;
    ``*.position_ids`` buffers of older transformers are ignored too. Any other key, a missing
    key or a shape difference raises ``RuntimeError`` before anything is loaded.

    ``vision_fn()`` returns the pretrained vision tower (default: HF ``backbone`` like
    ``build_model``); its weights before loading are only compared with the checkpoint
    (``meta["backbone_max_abs_diff_vs_pretrained"]``; the official backbone is frozen, so ~0 is
    expected). File: ``torch.load(weights_only=True)``; plain / ``{"state_dict": ...}`` /
    ``module.`` accepted. All parameters frozen, model in eval mode.

    ``meta``: source, sha256, format, module_prefix, top_level_keys, n_top_level_keys,
    n_loaded, ignored (group -> count), official_logit_scale (log value or None),
    backbone_max_abs_diff_vs_pretrained.

    Spec: protocol R0, A5; exp2 design T21; decision_log 2026-11-17.
    """
    import hashlib

    from g2s.model import G2SModel

    path = Path(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    state, info = _unwrap_official_state(torch.load(path, map_location="cpu", weights_only=True))

    ignored: dict[str, int] = {}
    vision_sd: dict[str, torch.Tensor] = {}
    heads_sd: dict[str, dict[str, torch.Tensor]] = {"ground": {}, "satellite": {}}
    unexpected: list[str] = []
    for k, v in state.items():
        group = next((p for p in _OFF_IGNORED if k == p or k.startswith(p)), None)
        if group is None and k.endswith(".position_ids"):
            group = "*.position_ids"
        if group is not None:
            ignored[group] = ignored.get(group, 0) + 1
        elif k.startswith(_OFF_VISION):
            vision_sd[k[len(_OFF_VISION):]] = v
        elif any(k.startswith(p) for p in _OFF_HEADS):
            p = next(p for p in _OFF_HEADS if k.startswith(p))
            heads_sd[_OFF_HEADS[p]][k[len(p):]] = v
        else:
            unexpected.append(k)
    if unexpected:
        raise RuntimeError(f"unexpected keys in official checkpoint ({len(unexpected)}): {sorted(unexpected)[:20]}")

    vision = vision_fn() if vision_fn is not None else _pretrained_vision(backbone, revision, hf_cache)
    pre = vision.state_dict()
    model = G2SModel(vision, "shared", 0, 0, output_dim=output_dim, grad_ckpt=False)
    targets = {"vision": (vision, vision_sd)} | {
        m: (model.ground_head if m == "ground" else model.satellite_head, sd) for m, sd in heads_sd.items()}
    for name, (module, sd) in targets.items():
        want = module.state_dict()
        missing, extra = sorted(set(want) - set(sd)), sorted(set(sd) - set(want))
        if missing or extra:
            raise RuntimeError(f"{name}: missing keys {missing[:20]}, unexpected keys {extra[:20]}")
        bad = [(k, list(sd[k].shape), list(want[k].shape)) for k in want if sd[k].shape != want[k].shape]
        if bad:
            raise RuntimeError(f"{name}: shape mismatch (key, checkpoint, model): {bad[:10]}")
    diff = max(float((vision_sd[k].float() - pre[k].float()).abs().max()) for k in vision_sd) if vision_sd else 0.0
    for module, sd in targets.values():
        module.load_state_dict(sd, strict=True)
    model.requires_grad_(False)
    model.eval()

    ls = state.get("logit_scale")
    meta = {
        "source": str(path), "sha256": sha, **info,
        "n_loaded": len(vision_sd) + sum(len(sd) for sd in heads_sd.values()),
        "ignored": ignored,
        "official_logit_scale": float(ls) if isinstance(ls, torch.Tensor) and ls.numel() == 1 else None,
        "backbone_max_abs_diff_vs_pretrained": diff,
    }
    logger.info("official checkpoint %s loaded: format=%s module_prefix=%s loaded=%d ignored=%s "
                "backbone diff vs pretrained=%.3g", path.name, meta["format"], meta["module_prefix"],
                meta["n_loaded"], ignored, diff)
    return model, meta


def _require_r0_target(ckpt_path: Path, targets_path: str | Path) -> None:
    """R0 runs only if ``test_targets.yaml`` lists ``run: R0_official``; an optional
    ``checkpoint`` field must equal the official file name. ``ValueError`` otherwise.
    (Provisional rule until the team meeting; change only this function and ``R0_TARGET_RUN``.)"""
    listed = _listed_targets(R0_TARGET_RUN, targets_path)
    names = [t["checkpoint"] for t in listed if t.get("checkpoint") is not None]
    if names and ckpt_path.name not in names:
        raise ValueError(f"{R0_TARGET_RUN} is listed with checkpoint {names}, not {ckpt_path.name!r}; "
                         "test refused (protocol A4, H8)")


def evaluate_r0(
    ckpt_path: str | Path,
    cfg: Any,
    device: torch.device,
    targets_path: str | Path = TEST_TARGETS,
    vision_fn: Any = None,
) -> dict[str, Any]:
    """R0: official pretrained checkpoint through our official test path (test only, bf16).

    Refused before anything is loaded unless ``_require_r0_target`` passes. Loads with
    ``load_official_checkpoint`` (backbone ``OFFICIAL_BACKBONE``; ``cfg.hf_cache`` /
    ``cfg.backbone_revision`` if present), builds the official test loaders, and writes the
    usual 5 files to ``<cfg.output_dir>/R0_official/test/`` via ``_run_official_test`` with
    the 18,688 / 100,539 count check. No val (it is unknown whether the official checkpoint
    saw our val landmarks).

    Returns ``_run_official_test``'s dict plus ``r0_delta_Recall@1`` / ``r0_delta_mAP``
    (ours − README, pp), ``r0_within_tol`` (both |delta| <= 0.3) and ``r0_load_meta``.
    Outside the tolerance is a WARNING, not an error.

    Spec: protocol R0; exp2 design T21, §11-2; decision_log 2026-10-07.
    """
    ckpt_path = Path(ckpt_path)
    _require_r0_target(ckpt_path, targets_path)
    model, meta = load_official_checkpoint(
        ckpt_path, OFFICIAL_BACKBONE, hf_cache=getattr(cfg, "hf_cache", None),
        revision=getattr(cfg, "backbone_revision", None), vision_fn=vision_fn)
    model = model.to(device).eval()
    out_dir = Path(cfg.output_dir) / R0_TARGET_RUN
    out_dir.mkdir(parents=True, exist_ok=True)
    q_loader, g_loader = _official_test_loaders(cfg, backbone=OFFICIAL_BACKBONE)
    res: dict[str, Any] = dict(_run_official_test(
        model, q_loader, g_loader, RunWriter(out_dir), device, precision="bf16",
        expected_counts=(N_TEST_QUERY, N_TEST_GALLERY)))
    deltas = {f"r0_delta_{k}": float(res[k]) - v for k, v in R0_README.items()}
    ok = all(abs(d) <= R0_TOL for d in deltas.values())
    res.update(deltas, r0_within_tol=ok, r0_load_meta=meta)
    msg = ", ".join(f"{k} {float(res[k]):.2f} vs README {v:.2f}" for k, v in R0_README.items())
    if ok:
        logger.info("R0 within ±%.1f pp: %s", R0_TOL, msg)
    else:
        logger.warning("R0 outside ±%.1f pp: %s", R0_TOL, msg)
    return res


# ---------------------------------------------------------------- Korea zero-shot evaluation
# Korea data uses the official folder / CSV layout under paths.yaml korea_data_root
# (decision_log 2026-11-09: "형식은 MMLandmarks query/index CSV와 동일"); index/satellite holds
# Korean distractors. Results go to <run_dir>/test_korea/ in the test/ format (repo guide §2).
KOREA_SPLIT = "test_korea"
KOREA_MIN_GROUND = 3                                  # ground photos per landmark, at least
KOREA_MAX_ERRORS = 30                                 # problems listed in one error message
R0_KOREA_STORED_PRECISION = "bf16"                    # the precision evaluate_r0 uses
_KOREA_LAYOUT = ("query/ground", "query/satellite", "index/satellite", "query/mml_query_ground.csv",
                 "query/mml_query_satellite.csv", "index/mml_index_satellite.csv")


def korea_precision(device: torch.device, stored: str) -> str:
    """``"fp32"`` unless ``device`` is CUDA; on CUDA the checkpoint's stored precision.
    (bf16 autocast on a laptop CPU is slow and not what the checkpoint was evaluated with.)"""
    return stored if device.type == "cuda" else "fp32"


def check_korea_data(
    q_ds: Any,
    g_ds: Any,
    min_ground: int = KOREA_MIN_GROUND,
    image_size: tuple[int, int] = TEST_IMG_SIZE,
    min_gallery: int = TOPK_GALLERY,
) -> dict[str, int]:
    """Check the Korea query / gallery sets as the official datasets read them
    (``.images`` paths, ``.sample_ids`` labels; gallery positives = labels != -1).

    Every query landmark needs exactly 1 satellite positive and >= ``min_ground`` ground photos;
    no satellite positive without ground queries; landmark_id -1 is reserved for distractors.
    Image ids (file stems) are unique within the query set and within the gallery; every file
    exists and is ``image_size``; the gallery has >= ``min_gallery`` images. All problems are
    collected and raised as one ``ValueError``.

    Returns ``n_landmarks``, ``n_query``, ``n_gallery``, ``n_distractors``.
    """
    from collections import Counter

    from PIL import Image

    errors: list[str] = []
    q_labels = [int(v) for v in q_ds.sample_ids]
    g_labels = [int(v) for v in g_ds.sample_ids]
    n_ground = Counter(q_labels)
    n_sat = Counter(v for v in g_labels if v != -1)
    if not q_labels:
        errors.append("query ground set is empty")
    if -1 in n_ground:
        errors.append(f"{n_ground[-1]} query ground images use landmark_id -1 (reserved for distractors)")
    for lid in sorted(set(n_ground) - {-1}):
        if n_sat.get(lid, 0) != 1:
            errors.append(f"landmark {lid}: {n_sat.get(lid, 0)} satellite positives (need exactly 1)")
        if n_ground[lid] < min_ground:
            errors.append(f"landmark {lid}: {n_ground[lid]} ground photos (need >= {min_ground})")
    for lid in sorted(set(n_sat) - set(n_ground)):
        errors.append(f"landmark {lid}: satellite positive but no ground query")
    for name, ds in (("query ground", q_ds), ("gallery satellite", g_ds)):
        dup = sorted(k for k, c in Counter(_image_id(p) for p in ds.images).items() if c > 1)
        if dup:
            errors.append(f"{name}: {len(dup)} duplicate image ids, e.g. {dup[:5]}")
    if len(g_ds) < min_gallery:
        errors.append(f"gallery has {len(g_ds)} images, fewer than {min_gallery}")
    want = (int(image_size[1]), int(image_size[0]))      # PIL size is (width, height)
    for p in list(q_ds.images) + list(g_ds.images):
        if not Path(p).is_file():
            errors.append(f"missing file: {p}")
            continue
        try:
            with Image.open(p) as im:
                size = im.size
        except OSError as e:
            errors.append(f"unreadable image {p}: {e}")
            continue
        if tuple(size) != want:
            errors.append(f"{p}: {size[0]}x{size[1]} (need {want[0]}x{want[1]})")
    if errors:
        shown = errors[:KOREA_MAX_ERRORS]
        more = f"\n  ... and {len(errors) - len(shown)} more" if len(errors) > len(shown) else ""
        raise ValueError(f"Korea data check failed ({len(errors)} problems):\n  - " + "\n  - ".join(shown) + more)
    return {"n_landmarks": len(n_ground), "n_query": len(q_labels), "n_gallery": len(g_labels),
            "n_distractors": g_labels.count(-1)}


def _korea_loaders(
    data_root: str | Path, backbone: str, batch_size: int, num_workers: int,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    """Official loaders on ``data_root`` (same code as test, no count check) + ``check_korea_data``."""
    if not data_root:
        raise ValueError("korea_data_root is empty in the paths file")
    root = Path(data_root)
    missing = [str(root / p) for p in _KOREA_LAYOUT if not (root / p).exists()]
    if missing:
        raise FileNotFoundError(f"Korea data layout incomplete under {root}; missing: {missing}")
    q_loader, g_loader = _official_test_loaders(
        SimpleNamespace(), backbone=backbone, root=root.as_posix(), batch_size=batch_size, num_workers=num_workers)
    summary = check_korea_data(q_loader.dataset, g_loader.dataset)
    logger.info("Korea data check passed (%s): %d landmarks, %d ground queries, gallery %d (%d distractors)",
                root, summary["n_landmarks"], summary["n_query"], summary["n_gallery"], summary["n_distractors"])
    return q_loader, g_loader, summary


def _run_korea(
    model: nn.Module, stored_precision: str, out_dir: Path, q_loader: DataLoader, g_loader: DataLoader,
    summary: dict[str, int], device: torch.device,
) -> dict[str, Any]:
    precision = korea_precision(device, stored_precision)
    logger.info("test_korea precision: %s (device %s, checkpoint precision %s)", precision, device, stored_precision)
    model = model.to(device).eval()
    res: dict[str, Any] = dict(_run_official_test(
        model, q_loader, g_loader, RunWriter(out_dir), device, precision=precision,
        expected_counts=None, split=KOREA_SPLIT))
    n = summary["n_landmarks"]
    chance = 100.0 / n                                    # A has one positive among N satellites
    res.update(korea_n_landmarks=n, korea_chance_R1=chance, korea_n_query=summary["n_query"],
               korea_n_distractors=summary["n_distractors"], precision=precision)
    logger.info("test_korea A (Korea landmarks only, official): Recall@1=%.2f Recall@5=%.2f Recall@10=%.2f "
                "mAP=%.2f | N=%d landmarks, random R@1 = 100/N = %.2f%%",
                res["Recall@1"], res["Recall@5"], res["Recall@10"], res["mAP"], n, chance)
    logger.info("test_korea C' (gallery incl. %d distractors): full_R@1=%.2f full_R@10=%.2f",
                summary["n_distractors"], res["full_R@1"], res["full_R@10"])
    return res


def evaluate_korea_run(
    run_dir: str | Path,
    cfg: Any,
    device: torch.device,
    data_root: str | Path,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    """Korea zero-shot evaluation of a run's ``ckpt_best.pt`` -> ``<run_dir>/test_korea/``.

    Not restricted by ``test_targets.yaml`` (team decision pending; the caller logs a warning).
    Data is checked (``check_korea_data``) before the checkpoint is loaded. ``cfg`` needs
    ``backbone``, optional ``hf_cache``. Precision: ``korea_precision`` with the checkpoint's
    stored precision (default bf16). Writes the 5 test-format files via ``_run_official_test``
    (split ``test_korea``, no count check) and returns its dict plus ``korea_n_landmarks``,
    ``korea_chance_R1`` (100 / N), ``korea_n_query``, ``korea_n_distractors``, ``precision``.
    """
    from g2s.checkpoint import load_checkpoint

    run_dir = Path(run_dir)
    ckpt = run_dir / CKPT_FILES["best"]
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    q_loader, g_loader, summary = _korea_loaders(data_root, cfg.backbone, batch_size, num_workers)
    model, meta = load_checkpoint(ckpt, hf_cache=getattr(cfg, "hf_cache", None))
    stored = dict(meta.get("config", {})).get("precision", "bf16")
    return _run_korea(model, stored, run_dir, q_loader, g_loader, summary, device)


def evaluate_korea_official(
    ckpt_path: str | Path,
    cfg: Any,
    device: torch.device,
    data_root: str | Path,
    batch_size: int,
    num_workers: int,
    vision_fn: Any = None,
) -> dict[str, Any]:
    """Korea zero-shot evaluation of the official pretrained checkpoint ->
    ``<cfg.output_dir>/R0_official/test_korea/``. Loaded with ``load_official_checkpoint`` like R0;
    stored precision bf16 (as ``evaluate_r0``), so fp32 on CPU. Not restricted by
    ``test_targets.yaml``. Returns ``evaluate_korea_run``'s keys plus ``r0_load_meta``."""
    ckpt_path = Path(ckpt_path)
    q_loader, g_loader, summary = _korea_loaders(data_root, OFFICIAL_BACKBONE, batch_size, num_workers)
    model, meta = load_official_checkpoint(
        ckpt_path, OFFICIAL_BACKBONE, hf_cache=getattr(cfg, "hf_cache", None),
        revision=getattr(cfg, "backbone_revision", None), vision_fn=vision_fn)
    out_dir = Path(cfg.output_dir) / R0_TARGET_RUN
    out_dir.mkdir(parents=True, exist_ok=True)
    res = _run_korea(model, R0_KOREA_STORED_PRECISION, out_dir, q_loader, g_loader, summary, device)
    res["r0_load_meta"] = meta
    return res
