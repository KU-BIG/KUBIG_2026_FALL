"""Train one run: python scripts/run_train.py --config configs/train/<name>.yaml --seed 427 [--debug | --pilot].

Logic lives in g2s.train. Run name = <config stem>_seed<seed> (debug_ / pilot_ prefix).
Spec: repo guide §3-3, §4-3."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run without installing g2s

import torch  # noqa: E402

from g2s import evaluate  # noqa: E402
from g2s.analysis.probes import GradConflictProbe  # noqa: E402
from g2s.artifacts import RunWriter  # noqa: E402
from g2s.config import load_config  # noqa: E402
from g2s.train import (finalize_val_artifacts, make_synthetic_data, make_train_data,  # noqa: E402
                       prepare_run_dir, setup_logging, train)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/train/<name>.yaml")
    parser.add_argument("--seed", type=int, required=True, help="427 / 428 / 429 (protocol T15)")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = cuda if available else cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--debug", action="store_true",
                      help="2 epochs, small batch; debug_ prefix, not recorded in results.csv")
    mode.add_argument("--pilot", action="store_true",
                      help="base batch, --max-steps steps, memory/time only; pilot_ prefix, not recorded")
    parser.add_argument("--synthetic", action="store_true", help="random tensors instead of data (--pilot only)")
    parser.add_argument("--max-steps", type=int, default=None, help="stop after N steps (--debug / --pilot only)")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing debug_/pilot_ run folder (other runs are never replaced)")
    args = parser.parse_args(argv)
    if args.synthetic and not args.pilot:
        parser.error("--synthetic requires --pilot")
    if args.max_steps is not None and not (args.debug or args.pilot):
        parser.error("--max-steps requires --debug or --pilot")
    if args.pilot and args.max_steps is None:
        parser.error("--pilot requires --max-steps")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    setup_logging()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    cfg = load_config(args.config, args.paths, args.seed, debug=args.debug, pilot=args.pilot)
    run_dir = prepare_run_dir(cfg, force=args.force)
    writer = RunWriter(run_dir)
    writer.write_config(cfg.to_dict())
    if args.synthetic:
        data = make_synthetic_data(cfg, n_train=args.max_steps * cfg.batch_size, n_val=cfg.batch_size_val,
                                   image_size=cfg.img_size, seed=cfg.seed, device=device)
    else:
        data = make_train_data(cfg, device)
    callbacks = [GradConflictProbe(cfg.grad_probe_every)]
    train(cfg, device, data, eval_fn=evaluate.evaluate_val, callbacks=callbacks,
          max_steps=args.max_steps, writer=writer)
    if cfg.mode in ("run", "debug"):
        save_fn = getattr(evaluate, "save_val_artifacts", None)
        if save_fn is None:
            logging.getLogger(__name__).warning("val 결과 파일 미생성: 나중에 run_eval.py --split val 실행")
        else:
            finalize_val_artifacts(run_dir, data, device, cfg.precision, save_fn, hf_cache=cfg.hf_cache)


if __name__ == "__main__":
    main()
