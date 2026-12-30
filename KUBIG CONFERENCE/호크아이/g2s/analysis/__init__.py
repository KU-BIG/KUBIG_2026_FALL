"""Analysis modules. Read-only with respect to training (H4).

Each post-hoc analysis (complementarity, geometry, cka, explain) exposes
``run(cfg: dict, runs: list[Run], out_dir: Path) -> dict`` and reads runs only
through ``g2s.artifacts.load_run``.

Spec: repo guide §2-4.
"""
