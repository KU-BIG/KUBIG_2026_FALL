"""Verify completed LR sweep runs and rank them by validation MRR."""

import json
import math
from pathlib import Path

import pandas as pd
import yaml


def compare_lr_sweep(root: Path, sweep: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the validated candidate summary and epoch-wise validation curves."""
    candidates = sweep["candidates"]
    if len(candidates) < 2 or len({float(lr) for lr in candidates}) != len(candidates):
        raise ValueError("LR 후보는 서로 다른 값으로 두 개 이상 필요합니다.")
    rows, curves, configs, metas = [], [], [], []

    for lr in candidates:
        run = root / f"lrsweep_shared_g4s4_lr{lr}_seed{sweep['seed']}"
        cfg = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        epochs = pd.read_csv(run / "log_epoch.csv")
        steps = pd.read_csv(run / "log_step.csv")

        if meta["mode"] != "run":
            raise ValueError(f"{lr}: 본 실험 모드 아님")
        if meta["total_steps"] != sweep["steps"] or len(steps) != sweep["steps"]:
            raise ValueError(f"{lr}: step 수 확인 필요")
        if epochs["epoch"].tolist() != list(range(1, sweep["epochs"] + 1)):
            raise ValueError(f"{lr}: epoch 기록 확인 필요")
        if not epochs["val_mrr"].map(math.isfinite).all():
            raise ValueError(f"{lr}: 유효하지 않은 MRR 기록")
        if float(cfg["backbone_lr"]) != float(lr):
            raise ValueError(f"{lr}: config.yaml의 backbone LR 불일치")
        if meta.get("seed") != sweep["seed"]:
            raise ValueError(f"{lr}: meta.json의 seed가 설정과 다릅니다.")

        # 동점이면 앞 epoch 선택
        best = epochs.sort_values(
            ["val_mrr", "epoch"], ascending=[False, True]
        ).iloc[0]
        if int(best["epoch"]) != meta["best_epoch"]:
            raise ValueError(f"{lr}: best epoch 불일치")
        if not math.isclose(
            float(best["val_mrr"]), meta["best_val_mrr"], rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(f"{lr}: best MRR 불일치")

        for name in (
            "ckpt_best.pt", "ckpt_last.pt",
            "val/emb_ground.npz", "val/emb_satellite.npz", "val/ranks.csv"
        ):
            artifact = run / name
            if not artifact.is_file() or not artifact.stat().st_size:
                raise ValueError(f"{lr}: 결과 파일 누락 또는 빈 파일: {name}")

        rows.append({
            "LR": lr,
            "best_epoch": int(best["epoch"]),
            "best_val_MRR": float(best["val_mrr"]),
            "R@1_at_best(%)": float(best["val_r1"]) * 100,
            "last_epoch_MRR": float(epochs.iloc[-1]["val_mrr"]),
            "peak_VRAM(GiB)": meta["peak_vram_gb"],
        })
        curves.append(epochs.set_index("epoch")["val_mrr"].rename(lr))
        configs.append(cfg)
        metas.append(meta)

    # LR와 실행 이름을 제외한 조건이 같은지 확인
    ignored = {"backbone_lr", "run_name"}
    keys = set().union(*(cfg.keys() for cfg in configs)) - ignored
    for key in sorted(keys):
        values = [cfg.get(key) for cfg in configs]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"실험 조건 차이: {key} = {values}")

    for key in ("git_commit", "manifest_sha256", "seed", "versions",
                "backbone_revision", "trainable_params"):
        if any(meta.get(key) is None for meta in metas):
            raise ValueError(f"메타데이터 누락: {key}")
        values = [meta[key] for meta in metas]
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"메타데이터 차이: {key} = {values}")

    if any(meta.get("git_dirty") is not False for meta in metas):
        raise ValueError("코드 수정 상태 확인 필요")

    summary = pd.DataFrame(rows).sort_values(
        "best_val_MRR", ascending=False
    ).reset_index(drop=True)

    return summary, pd.concat(curves, axis=1)
