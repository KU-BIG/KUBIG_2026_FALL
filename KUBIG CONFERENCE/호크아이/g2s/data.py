"""Data contract between data preparation and the training/eval core.

This module docstring is the in-repo copy of the data contract. Function names
and return formats are called as-is by ``train.py`` and ``evaluate.py``; change
them only after agreeing with the training-core owner.

Paths (read only from ``configs/paths.yaml``, H10):
    data_root      preprocessed 336x336 lossless PNG + official CSVs
    manifest_dir   fixed manifests

Image path rule (same as official code)::

    <root>/<modality>/<id[0]>/<id[1]>/<id[2]>/<id><ext>
    ext = ".jpg" for ground (content is PNG, name kept), ".png" for satellite

``root`` is ``{data_root}/train`` for train, val and train-probe.

Manifests (``manifest_dir``):
    train_seed{seed}_{lastsat|randsat}.parquet
        epoch int16 (1-20), pos int32, landmark_id int64, ground_id str,
        sat_id str, aug_seed int64; sorted by (epoch, pos)
    val.parquet          landmark_id, ground_id, sat_id (1,024 rows)
    train_probe.parquet  landmark_id, ground_id, sat_id (1,024 rows)
    SHA256SUMS, manifest_report.json

Augmentation uses only the official ``mmlandmarks.data.get_transforms`` with
``set_random_seed(aug_seed)`` (ground) and ``set_random_seed(aug_seed + 1)``
(satellite). No global ``random``. Output tensors must not depend on the number
of DataLoader workers.

Spec: guide_data §1, §2, §5, §6; exp2 design §6 Step 2-3.
"""
from __future__ import annotations

from typing import Optional

import csv
import hashlib
import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml
from PIL import Image, __version__ as PILLOW_VERSION

import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

Row = tuple[int, str, str, Optional[int]]
"""(landmark_id, ground_id, sat_id, aug_seed). aug_seed is None for val/train-probe."""


def img_path(root: str, modality: str, img_id: str) -> str:
    """Official image path for ``modality`` in {"ground", "satellite"}. Spec: guide_data §6."""
    suffixes = {"ground": ".jpg", "satellite": ".png"}
    if modality not in suffixes:
        raise ValueError(f"Unsupported modality: {modality}")
    if not isinstance(img_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{3,128}", img_id):
        raise ValueError(f"Invalid image ID: {img_id!r}")
    return str(Path(root).joinpath(modality, *img_id[:3], img_id + suffixes[modality]))


def load_train_manifest(manifest_dir: str, seed: int, sat_mode: str = "lastsat") -> dict[int, list[Row]]:
    """Read ``train_seed{seed}_{sat_mode}.parquet``. Returns epoch (1..20) -> rows in ``pos`` order.

    Spec: guide_data §5, §6.
    """
    if sat_mode not in ("lastsat", "randsat"):
        raise ValueError(f"Unsupported satellite mode: {sat_mode}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Manifest seed must be a nonnegative integer")
    path = Path(manifest_dir) / f"train_seed{seed}_{sat_mode}.parquet"
    table = _read_manifest(path, train=True).sort_by([("epoch", "ascending"), ("pos", "ascending")])
    columns = (column.to_pylist() for column in table.columns)
    epochs: dict[int, list[Row]] = {}
    for epoch, pos, lid, ground_id, sat_id, aug_seed in zip(*columns, strict=True):
        if not 1 <= epoch <= 20 or not 0 <= aug_seed < 2**31 - 1:
            raise ValueError(f"{path}: epoch or augmentation seed out of range")
        rows = epochs.setdefault(epoch, [])
        if pos != len(rows):
            raise ValueError(f"{path}: positions must start at zero and be contiguous in epoch {epoch}")
        rows.append((lid, ground_id, sat_id, aug_seed))
    return epochs


def load_eval_manifest(manifest_dir: str, name: str) -> list[Row]:
    """``name`` in {"val", "train_probe"}. Rows in file order, ``aug_seed`` is None. Spec: guide_data §6."""
    if name not in ("val", "train_probe"):
        raise ValueError(f"Unsupported evaluation manifest: {name}")
    table = _read_manifest(Path(manifest_dir) / f"{name}.parquet", train=False)
    columns = (column.to_pylist() for column in table.columns)
    return [(lid, ground_id, sat_id, None) for lid, ground_id, sat_id in zip(*columns, strict=True)]


def manifest_sha256(path: str) -> str:
    """Hex sha256 of a manifest file (stored in the run's meta.json). Spec: guide_data §6."""
    return _hash(Path(path))


def _manifest_schema(train: bool):
    import pyarrow as pa

    fields = [("landmark_id", pa.int64()), ("ground_id", pa.string()), ("sat_id", pa.string())]
    if train:
        fields = [("epoch", pa.int16()), ("pos", pa.int32()), *fields, ("aug_seed", pa.int64())]
    return pa.schema(fields)


def _read_manifest(path: Path, train: bool):
    import pyarrow.parquet as pq

    schema = _manifest_schema(train)
    table = pq.read_table(path, columns=schema.names)
    if not table.schema.equals(schema) or not len(table) or any(c.null_count for c in table.columns):
        raise ValueError(f"{path}: invalid manifest columns, types or null values")
    return table


class ManifestPairDataset(Dataset):
    """Ground/Satellite pairs from manifest rows with deterministic per-sample augmentation.

    ``__getitem__(i)`` returns ``(ground [3,336,336] float32, satellite [3,336,336] float32, landmark_id)``.
    ``train=True`` uses the official train transform, otherwise the val transform.

    Spec: guide_data §6; exp2 design §6 Step 3.
    """

    def __init__(self, root: str, rows: list[Row], train: bool, backbone: str, img_size: int = 336) -> None:
        from mmlandmarks.data import get_transforms

        self.root, self.rows, self.train = root, rows, train
        self.sat_tf, self.gnd_tf = get_transforms(
            backbone, (img_size, img_size), split="train" if train else "val"
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        lid, ground_id, sat_id, aug_seed = self.rows[i]
        if self.train and aug_seed is None:
            raise ValueError(f"Training manifest row {i} is missing aug_seed")
        with Image.open(img_path(self.root, "ground", ground_id)) as image:
            ground = np.array(image.convert("RGB"))
        with Image.open(img_path(self.root, "satellite", sat_id)) as image:
            satellite = np.array(image.convert("RGB"))
        if aug_seed is not None:
            self.gnd_tf.set_random_seed(aug_seed)
        ground_tensor = self.gnd_tf(image=ground)["image"]
        # Official pipelines can share transform instances. Seed each immediately
        # before applying it so one modality cannot change the other's RNG.
        if aug_seed is not None:
            self.sat_tf.set_random_seed(aug_seed + 1)
        sat_tensor = self.sat_tf(image=satellite)["image"]
        return ground_tensor, sat_tensor, lid


def _verify_worker_tensors(dataset: Dataset, batch_size: int = 4) -> int:
    """Compare all ground tensors, satellite tensors and IDs in the supplied sample."""
    serial = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    parallel = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    # Start workers before the main process applies any image transforms.
    parallel_batches = iter(parallel)
    checked = 0
    for serial_batch, parallel_batch in zip(serial, parallel_batches, strict=True):
        for field, a, b in zip(("ground", "satellite", "landmark_id"), serial_batch,
                               parallel_batch, strict=True):
            if a.dtype != b.dtype or not torch.equal(a, b):
                raise ValueError(f"T17 {field} mismatch in the batch starting at sample {checked}")
        checked += serial_batch[2].numel()
    if checked != len(dataset):
        raise ValueError(f"T17 checked {checked} samples, expected {len(dataset)}")
    return checked


def verify_manifest_workers(paths_file: str, seeds: list[int], samples_per_manifest: int = 16) -> dict:
    """Run the worker-count portion of T17 on fixed rows from existing manifests."""
    from g2s.config import DEFAULT_BASE, _read_yaml

    if samples_per_manifest < 1 or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Use a positive sample count and distinct manifest seeds")
    paths = _read_yaml(paths_file, "paths")
    cfg = _read_yaml(DEFAULT_BASE, "base config")
    root = str(Path(paths["data_root"]) / "train")
    manifest_dir = paths["manifest_dir"]
    sat_mode = "lastsat" if cfg["last_sat_only"] else "randsat"
    datasets, counts = [], {}

    def sample(name: str, rows: list[Row], train: bool) -> None:
        indices = np.linspace(0, len(rows) - 1, min(len(rows), samples_per_manifest), dtype=int)
        chosen = [rows[i] for i in indices]
        datasets.append(ManifestPairDataset(root, chosen, train, cfg["backbone"], cfg["img_size"]))
        counts[name] = len(chosen)

    for seed in seeds:
        epochs = load_train_manifest(manifest_dir, seed, sat_mode)
        sample(f"train_seed{seed}_{sat_mode}", list(chain.from_iterable(epochs.values())), train=True)
    for name in ("val", "train_probe"):
        sample(name, load_eval_manifest(manifest_dir, name), train=False)
    checked = _verify_worker_tensors(ConcatDataset(datasets))
    LOG.info("T17 worker tensor equality passed: %d pairs (workers 0 vs 4), %s", checked, counts)
    return {"pairs_checked": checked, "samples_by_manifest": counts, "workers": [0, 4]}


# Data preparation and manifest generation. The training interface is above.
# Official live directory, verified 2026-11-16. /downloads/ returns HTTP 404.
DATA_URL = "https://archive.compute.dtu.dk/files/public/projects/MMLandmarks"
CSV_FILES = {
    "train": ("mml_train.csv", "mml_train_ground.csv", "mml_train_ground_subset.csv",
              "mml_train_satellite.csv", "mml_train_text.csv", "mml_train_licenses.csv"),
    "query": ("mml_query.csv", "mml_query_ground.csv", "mml_query_satellite.csv",
              "mml_query_all_satellite.csv", "mml_query_text.csv",
              "mml_query_text_sentences.csv", "mml_query_licenses.csv"),
    "index": ("mml_index_ground.csv", "mml_index_satellite.csv"),
}
SHARDS = {("train", "ground"): 80, ("train", "satellite"): 200,
          ("query", "ground"): 4, ("query", "satellite"): 10, ("index", "satellite"): 120}
IMAGE_SIZE = 336
PNG_COMPRESSION = 6
MAX_PILOT = 1000
CHUNK = 1024 * 1024
LOG = logging.getLogger(__name__)


def _write_manifest_set(directory: Path, seeds: list[int], train, val, cfg: dict) -> list[str]:
    """Write per-seed train manifests and the shared val and train-probe tables."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    eval_schema = _manifest_schema(train=False)
    train_schema = _manifest_schema(train=True)
    ground, satellite = train._ground_imgs, train._sat_imgs

    def pair(landmark_id: int, rng: np.random.Generator) -> tuple[int, str, str]:
        choices = ground[landmark_id]
        return landmark_id, choices[rng.integers(len(choices))], satellite[landmark_id][-1]

    def write(name: str, rows: list[tuple], schema: pa.Schema) -> None:
        table = pa.Table.from_arrays(
            [pa.array(column, type=field.type) for column, field in zip(zip(*rows), schema)],
            schema=schema,
        )
        pq.write_table(table, directory / name, version="2.6", compression="snappy")

    names = []
    for seed in seeds:
        name = f"train_seed{seed}_lastsat.parquet"
        rows = []
        for epoch in range(1, cfg["epochs"] + 1):
            rng = np.random.default_rng([seed, epoch])
            for pos, index in enumerate(rng.permutation(len(train.ids))):
                lid, ground_id, sat_id = pair(train.ids[index], rng)
                aug_seed = int(rng.integers(0, 2**31 - 1))
                rows.append((epoch, pos, lid, ground_id, sat_id, aug_seed))
        write(name, rows, train_schema)
        names.append(name)

    rng = np.random.default_rng(20261007)
    write("val.parquet", [pair(lid, rng) for lid in val.ids], eval_schema)
    rng = np.random.default_rng(20261008)
    probe_ids = rng.choice(train.ids, size=1024, replace=False)
    write("train_probe.parquet", [pair(int(lid), rng) for lid in probe_ids], eval_schema)
    return names + ["val.parquet", "train_probe.parquet"]


def _check_manifest_batches(path: Path, train_ids: list[int], epochs: int, batch_size: int) -> int:
    """Check stored order, epoch coverage and landmark uniqueness for T22."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["epoch", "pos", "landmark_id"])
    epoch, pos, landmark = (table[name].to_numpy() for name in ("epoch", "pos", "landmark_id"))
    n = len(train_ids)
    if len(epoch) != n * epochs:
        raise ValueError(f"T22 {path.name}: unexpected number of rows")
    expected_ids = np.sort(train_ids)
    expected_pos = np.arange(n)
    steps = n // batch_size
    for number in range(1, epochs + 1):
        start = (number - 1) * n
        end = start + n
        if not np.all(epoch[start:end] == number) or not np.array_equal(pos[start:end], expected_pos):
            raise ValueError(f"T22 {path.name}: epoch {number} has incorrect row order")
        ids = landmark[start:end]
        for batch in range(steps):
            values = ids[batch * batch_size:(batch + 1) * batch_size]
            if np.unique(values).size != batch_size:
                raise ValueError(f"T22 {path.name}: duplicate landmark in epoch {number}, batch {batch + 1}")
        if not np.array_equal(np.sort(ids), expected_ids):
            raise ValueError(f"T22 {path.name}: epoch {number} is not a permutation of train IDs")
    return steps * epochs


def build_manifests(paths_file: str, seeds: list[int]) -> dict:
    """Generate and freeze the team manifests, checking T17 hashes and T22 first."""
    import pyarrow as pa
    from mmlandmarks.data import MMLDataset

    from g2s.checkpoint import git_hash
    from g2s.config import DEFAULT_BASE, _read_yaml

    if not seeds or len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError("Provide distinct, nonnegative seeds")
    seeds = sorted(seeds)
    paths = _read_yaml(paths_file, "paths")
    roots = {}
    for key in ("data_root", "manifest_dir"):
        value = paths.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"{key} must be an absolute path in paths.yaml")
        roots[key] = _safe(Path(value))
    root = _safe(roots["data_root"], "train")
    directory = roots["manifest_dir"]
    cfg = _read_yaml(DEFAULT_BASE, "base config")
    if not (cfg["last_sat_only"] and cfg["outdoor_only"] and cfg["drop_last"]):
        raise ValueError("This command expects the team's last-satellite, outdoor and drop-last recipe")
    dataset_args = dict(root=str(root), n_val=cfg["n_val"], seed=cfg["dataset_seed"],
                        last_sat_only=cfg["last_sat_only"], outdoor_only=cfg["outdoor_only"])

    with _lock(directory):
        train = MMLDataset(split="train", **dataset_args)
        val = MMLDataset(split="val", **dataset_args)
        if len(val.ids) != cfg["n_val"] or len(train.ids) < max(1024, cfg["batch_size"]):
            raise ValueError("CSV split has too few landmarks for the team manifests")
        if set(train.ids) & set(val.ids):
            raise ValueError("Official train and val splits overlap")
        for lid in (*train.ids, *val.ids):
            if not train._ground_imgs.get(lid) or not train._sat_imgs.get(lid):
                raise ValueError(f"Missing ground or satellite IDs for landmark {lid}")
        LOG.info("Official CSV split: %d train, %d val", len(train.ids), len(val.ids))

        with tempfile.TemporaryDirectory(prefix=".manifest-build-", dir=directory) as tmp:
            stage = Path(tmp)
            first, second = stage / "first", stage / "second"
            first.mkdir()
            second.mkdir()
            names = _write_manifest_set(first, seeds, train, val, cfg)
            _write_manifest_set(second, seeds, train, val, cfg)
            hashes = {name: _hash(first / name) for name in sorted(names)}
            for name, digest in hashes.items():
                if _hash(second / name) != digest:
                    raise ValueError(f"T17 SHA256 differs between builds: {name}")
            batches = sum(_check_manifest_batches(first / name, train.ids, cfg["epochs"], cfg["batch_size"])
                          for name in names if name.startswith("train_seed"))
            report = dict(
                seeds=seeds, n_train_landmarks=len(train.ids), n_val_landmarks=len(val.ids),
                steps_per_epoch=len(train.ids) // cfg["batch_size"], dataset_seed=cfg["dataset_seed"],
                n_val=cfg["n_val"], last_sat_only=cfg["last_sat_only"], outdoor_only=cfg["outdoor_only"],
                epochs=cfg["epochs"], batch_size=cfg["batch_size"], drop_last=cfg["drop_last"],
                git_commit=git_hash(), generator_sha256=_hash(Path(__file__)),
                numpy_version=np.__version__, pyarrow_version=pa.__version__,
                sha256=hashes, t17_manifest_sha256="passed", t22_batches_checked=batches,
            )
            _save_json(first / "manifest_report.json", report)
            (first / "SHA256SUMS").write_bytes(
                "".join(f"{digest}  {name}\n" for name, digest in hashes.items()).encode("ascii")
            )

            # Preflight before publishing anything. An interrupted publish can be
            # retried, but a different frozen file must be reviewed by the team.
            publish_names = sorted(names) + ["manifest_report.json", "SHA256SUMS"]
            targets = {name: _safe(directory, name) for name in publish_names}
            for name, target in targets.items():
                if target.exists() and _hash(target) != _hash(first / name):
                    raise ValueError(f"Existing frozen file differs: {target}; use a separate manifest_dir")
            for name, target in targets.items():
                if not target.exists():
                    os.replace(first / name, target)
                target.chmod(target.stat().st_mode & ~0o222)
        LOG.info("T17 SHA256 passed for %d files; T22 passed for %d batches", len(names), batches)
        LOG.info("Published manifests at %s; steps_per_epoch=%d", directory, report["steps_per_epoch"])
        if report["git_commit"] == "unknown":
            LOG.warning("Git commit unavailable; report includes generator SHA256")
        return report


def _safe(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts).absolute()
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes root: {path}")
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f"Symlink path refused: {path}")
    return path


@contextmanager
def _atomic(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        yield Path(name)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _save_json(path: Path, value: dict) -> None:
    with _atomic(path) as temp:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _hash(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def _lock(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    path = _safe(root, ".data-pilot.lock")
    stream = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            stream.write(b"\0")
            stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise FileExistsError("Another data preparation process holds the lock") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise FileExistsError("Another data preparation process holds the lock") from exc
        yield
    finally:
        # Keep the inode: unlinking an advisory lock permits competing owners.
        # The OS releases the lock even after SIGKILL / a Pod restart.
        stream.close()


def download_file(url: str, target: Path) -> None:
    """Resume into .part, validate ranges/length, and publish atomically."""
    target = _safe(target.parent, target.name)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = _safe(target.parent, target.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as exc:
        # A crash after the last byte but before rename leaves a complete .part.
        if offset and exc.code == 416 and exc.headers.get("Content-Range") == f"bytes */{offset}":
            os.replace(part, target)  # Caller still requires the official MD5 for tars.
            return
        raise
    with response:
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
            if not match or int(match[1]) != offset or int(match[2]) + 1 != int(match[3]):
                raise ValueError("Invalid HTTP range; refusing to append")
            expected, mode = int(match[3]), "ab" if offset else "wb"
        elif response.status == 200:
            # Range ignored: restart, never append the entire response.
            expected = int(response.headers["Content-Length"]) if "Content-Length" in response.headers else None
            mode = "wb"
        else:
            raise ValueError(f"Unexpected HTTP status {response.status}")
        with part.open(mode) as stream:
            shutil.copyfileobj(response, stream, CHUNK)
        if expected is not None and part.stat().st_size != expected:
            raise ValueError(f"Incomplete download; retry to resume: {part}")
    os.replace(part, target)


def parse_md5(text: str, tar_name: str) -> str:
    """Accept the official extensionless label or exact .tar name, no other file."""
    fields = text.strip().split()
    if len(fields) != 2 or not re.fullmatch(r"[0-9a-fA-F]{32}", fields[0]):
        raise ValueError("Expected one MD5 record with a filename")
    if fields[1].lstrip("*") not in {tar_name, Path(tar_name).stem}:
        raise ValueError(f"Checksum filename does not match {tar_name}")
    return fields[0].lower()


def verify_md5(path: Path, checksum: Path) -> str:
    """Compare the complete tar with the official published checksum."""
    expected = parse_md5(checksum.read_text(encoding="utf-8"), path.name)
    actual = _hash(path, "md5")
    if actual != expected:
        raise ValueError(f"MD5 mismatch for {path}: expected {expected}, got {actual}; file retained")
    return actual


def read_ids(path: Path, last_only: bool = False, index: bool = False) -> set[str]:
    """Parse space-separated image IDs, matching the pinned official CSV reader."""
    ids, landmarks = set(), set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        required = {"images"} if index else {"landmark_id", "images"}
        if not required <= set(rows.fieldnames or []):
            raise ValueError(f"Unexpected CSV columns: {path}")
        for row in rows:
            if not index:
                lid = int(row["landmark_id"])
                if lid in landmarks:
                    raise ValueError(f"Duplicate landmark {lid}")
                landmarks.add(lid)
            images = (row["images"] or "").split()
            if any(not re.fullmatch(r"[A-Za-z0-9_-]{3,128}", i) for i in images):
                raise ValueError(f"Unsafe image ID: {path}")
            ids.update(images[-1:] if last_only else images)
    if not ids:
        raise ValueError(f"No eligible images: {path}")
    return ids


def inspect_tar(path: Path, modality: str) -> list[tarfile.TarInfo]:
    """Validate all tar members before extraction; stop on layout drift."""
    members, seen = [], set()
    extension = ".jpg" if modality == "ground" else ".png"
    with tarfile.open(path, "r:") as archive:
        for member in archive:
            name = member.name
            while name.startswith("./"):
                name = name[2:]
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name:
                raise ValueError(f"Unsafe tar member: {member.name}")
            if member.isdir():
                if len(p.parts) > 3 or any(not re.fullmatch(r"[A-Za-z0-9_-]", s) for s in p.parts):
                    raise ValueError(f"Unexpected directory: {member.name}")
                continue
            if not member.isfile() or member.issparse():
                raise ValueError(f"Tar link/special/sparse entry refused: {member.name}")
            if (len(p.parts) != 4 or p.suffix != extension
                    or not re.fullmatch(r"[A-Za-z0-9_-]{3,128}", p.stem)
                    or p.parts[:3] != tuple(p.stem[:3])):
                raise ValueError(f"Expected a/b/c/id{extension}, got {member.name}")
            if p.stem in seen:
                raise ValueError(f"Duplicate image ID: {p.stem}")
            seen.add(p.stem)
            members.append(member)
    return members


def _png_ok(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.load()
            return im.format == "PNG" and im.mode == "RGB" and im.size == (IMAGE_SIZE, IMAGE_SIZE)
    except (OSError, ValueError):
        return False


def _convert(job: tuple[str, str, str]) -> dict:
    src, dst, receipt = map(Path, job)
    try:
        spec = {"source_sha256": _hash(src), "cv2": cv2.__version__, "pillow": PILLOW_VERSION,
                "size": IMAGE_SIZE, "compression": PNG_COMPRESSION}
        try:
            old = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            old = {}
        if (isinstance(old, dict) and all(old.get(k) == v for k, v in spec.items())
                and _png_ok(dst) and old.get("output_sha256") == _hash(dst)):
            return {"id": src.stem, "status": "skipped", "bytes": dst.stat().st_size}
        with Image.open(src) as image:
            array = np.array(image.convert("RGB"))
        array = cv2.resize(array, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR_EXACT)
        with _atomic(dst) as temp:
            Image.fromarray(array).save(temp, format="PNG", compress_level=PNG_COMPRESSION)
            if not _png_ok(temp):
                raise ValueError("PNG readback failed")
        _save_json(receipt, {**spec, "output_sha256": _hash(dst)})
        return {"id": src.stem, "status": "written", "bytes": dst.stat().st_size}
    except Exception as exc:
        return {"id": src.stem, "status": "failed", "bytes": 0, "error": str(exc)}


def verify_b4(pairs: list[tuple[Path, Path]], modality: str, backbone: str) -> dict:
    """Compare official train/val tensors; insufficient category coverage fails closed."""
    from mmlandmarks.data import get_transforms

    required = {"grayscale", "cmyk", "palette_png", "small", "extreme_aspect"}
    includes, mismatches = set(), []
    equal = {"train": True, "val": True}
    transforms = {s: get_transforms(backbone, (IMAGE_SIZE, IMAGE_SIZE), split=s)[0 if modality == "satellite" else 1]
                  for s in equal}
    for seed, (src, dst) in enumerate(pairs):
        with Image.open(src) as im:
            includes.update(_categories(im))
            a = np.array(im.convert("RGB"))
        with Image.open(dst) as im:
            b = np.array(im.convert("RGB"))
        for split, tf in transforms.items():
            tf.set_random_seed(seed)
            x = tf(image=a)["image"]
            tf.set_random_seed(seed)
            y = tf(image=b)["image"]
            if not torch.equal(x, y):
                equal[split] = False
                mismatches.append({"id": src.stem, "split": split, "seed": seed})
    approved = len(pairs) >= 300 and required <= includes and all(equal.values())
    return {"n_images": len(pairs), "includes": sorted(includes), "missing_categories": sorted(required - includes),
            "train_transform_all_equal": equal["train"], "val_transform_all_equal": equal["val"],
            "mismatches": mismatches, "cache_approved": approved,
            "status": "passed" if approved else "failed_or_incomplete"}


def prepare_pilot(paths_file: str, split: str = "train", modality: str = "ground",
                  limit: int = 1000, workers: int = 2, max_tars: int = 3,
                  offline: bool = False, fetch_only: bool = False, verify: bool = False,
                  check_source: bool = False) -> dict:
    """Prepare at most 1,000 images, or fetch/inspect only the first shard.

    This pilot keeps raw material for B4/restarts and never marks a tar fully done.
    The later full-dataset cleanup/manifest pipeline is deliberately not invoked.
    """
    if (split, modality) not in SHARDS or not 1 <= limit <= MAX_PILOT:
        raise ValueError("Unsupported split/modality or limit outside 1..1000")
    if not 1 <= workers <= 32 or not 1 <= max_tars <= SHARDS[(split, modality)]:
        raise ValueError("Invalid workers/max_tars")
    if check_source and (offline or verify):
        raise ValueError("--check-source cannot be combined with --offline or --verify")
    cfg = yaml.safe_load(Path(paths_file).read_text(encoding="utf-8"))
    roots = {}
    for key in ("data_root", "raw_tmp", "hf_cache"):
        value = cfg.get(key) if isinstance(cfg, dict) else None
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"{key} must be an absolute path in paths.yaml")
        roots[key] = _safe(Path(value))
    data, raw = roots["data_root"], roots["raw_tmp"]
    if data.is_relative_to(raw) or raw.is_relative_to(data):
        raise ValueError("data_root and raw_tmp must be separate, non-nested roots")
    os.environ["HF_HOME"] = str(roots["hf_cache"])
    stage = _safe(raw, "pilot", split, modality)
    reports = _safe(data, "_reports", "pilot", split, modality)
    counts = {"expected": limit, "selected": 0, "written": 0, "skipped": 0, "failed": 0}
    report = {"scope": "pilot", "status": "running", "source_base_url": DATA_URL,
              "split_modality": {f"{split}/{modality}": counts}, "failed_ids": [], "tars": [],
              "total_bytes": 0, "opencv_version": cv2.__version__, "pillow_version": PILLOW_VERSION,
              "cache_approved": False, "full_dataset_complete": False}
    report_path = _safe(reports, "source_check.json" if check_source else "preprocess_report.json")
    selected, pairs = set(), []
    with _lock(data):
        try:
            reports.mkdir(parents=True, exist_ok=True)
            if check_source:
                report["resources"] = []
                urls = [f"{DATA_URL}/{split}/{n}" for n in CSV_FILES[split]]
                urls += [f"{DATA_URL}/{split}/{modality}/images_000.tar"]
                for url in urls:
                    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
                        if response.status != 200:
                            raise ValueError(f"Unexpected source response {response.status}: {url}")
                        report["resources"].append({"url": url, "status": response.status,
                                                    "bytes": response.headers.get("Content-Length")})
                with urllib.request.urlopen(f"{DATA_URL}/{split}/{modality}/md5.images_000.txt", timeout=60) as response:
                    report["published_md5"] = parse_md5(response.read(4096).decode("utf-8"), "images_000.tar")
                report["status"] = "source_accessible_not_downloaded"
                LOG.info("Source accessible: %d resources and MD5; no tar downloaded. Report: %s",
                         len(report["resources"]), report_path)
                return report
            _save_json(_safe(reports, "verify_b4.json"), {"status": "not_run", "cache_approved": False})
            _safe(reports, "done_tars.txt").write_text("", encoding="utf-8")
            _safe(reports, "md5_check.txt").write_text("", encoding="utf-8")
            for name in CSV_FILES[split]:
                path = _safe(data, split, name)
                if not path.exists():
                    if offline:
                        raise FileNotFoundError(path)
                    download_file(f"{DATA_URL}/{split}/{name}", path)
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    columns = next(csv.reader(stream), [])
                if not columns or "<" in columns[0]:
                    raise ValueError(f"Invalid CSV response: {path}")
            csv_name = f"mml_{split}_{modality}{'_subset' if (split, modality) == ('train', 'ground') else ''}.csv"
            selection = _safe(data, split, csv_name)
            ids = read_ids(selection, last_only=(split, modality) == ("train", "satellite"), index=split == "index")
            report.update(eligible_in_full_csv=len(ids), selection_csv_sha256=_hash(selection))
            for number in range(1 if fetch_only else max_tars):
                if len(selected) >= limit:
                    break
                tar = _safe(stage, f"images_{number:03d}.tar")
                md5 = _safe(stage, f"md5.images_{number:03d}.txt")
                for path in (md5, tar):
                    if not path.exists():
                        if offline:
                            raise FileNotFoundError(path)
                        download_file(f"{DATA_URL}/{split}/{modality}/{path.name}", path)
                    if path == md5:
                        parse_md5(md5.read_text(encoding="utf-8"), tar.name)
                digest = verify_md5(tar, md5)
                with _safe(reports, "md5_check.txt").open("a", encoding="utf-8") as stream:
                    stream.write(f"{tar.name} {digest} OK\n")
                members = inspect_tar(tar, modality)
                entry = {"name": tar.name, "md5": digest, "images": len(members),
                         "status": "pilot_raw_retained", "bytes": tar.stat().st_size, "selected": 0}
                report["tars"].append(entry)
                LOG.info("MD5 and structure OK: %s (%d images)", tar.name, len(members))
                if fetch_only:
                    break
                jobs = []
                with tarfile.open(tar, "r:") as archive:
                    for member in members:
                        image_id = PurePosixPath(member.name).stem
                        if image_id not in ids or image_id in selected:
                            continue
                        if len(selected) >= limit:
                            break
                        rel = str(Path(*image_id[:3], image_id + (".jpg" if modality == "ground" else ".png")))
                        src = _safe(stage, "originals", rel)
                        dst = _safe(data, split, modality, rel)
                        receipt = _safe(reports, "receipts", image_id + ".json")
                        with _atomic(src) as temp:
                            with archive.extractfile(member) as source, temp.open("wb") as out:
                                shutil.copyfileobj(source, out, CHUNK)
                            if temp.stat().st_size != member.size:
                                raise ValueError(f"Truncated tar image {image_id}")
                        jobs.append((str(src), str(dst), str(receipt)))
                        selected.add(image_id)
                        entry["selected"] += 1
                if workers == 1:
                    results = list(map(_convert, jobs))
                else:
                    with ProcessPoolExecutor(max_workers=workers) as pool:
                        results = list(pool.map(_convert, jobs))
                for job, result in zip(jobs, results):
                    counts[result["status"]] += 1
                    report["total_bytes"] += result["bytes"]
                    if result["status"] == "failed":
                        report["failed_ids"].append(result)
                    else:
                        pairs.append((Path(job[0]), Path(job[1])))
                counts["selected"] = len(selected)
                _save_json(report_path, report)
            report["status"] = ("fetched" if fetch_only else "failed" if counts["failed"] else
                                "pilot_complete" if len(selected) == limit else "insufficient_images")
            if verify and not fetch_only:
                base = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/base.yaml").read_text(encoding="utf-8"))
                b4 = verify_b4(pairs, modality, base["backbone"])
                _save_json(_safe(reports, "verify_b4.json"), b4)
                report["cache_approved"] = b4["cache_approved"]
                if not b4["cache_approved"]:
                    report["status"] = "b4_failed_or_incomplete"
        except BaseException as exc:
            report["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            report["finished_at"] = datetime.now(timezone.utc).isoformat()
            report["raw_retained_bytes"] = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file()) if stage.exists() else 0
            _save_json(report_path, report)
    LOG.info("%s: %s; report: %s", report["status"], counts, report_path)
    return report


B4_CATEGORIES = {"grayscale", "cmyk", "palette_png", "small", "extreme_aspect"}
B4_GENERAL_PER_GROUP = 300
B4_CATEGORY_PER_GROUP = 10


def _categories(image: Image.Image) -> list[str]:
    found = set()
    if image.mode in ("1", "L", "LA", "I", "F") or image.mode.startswith("I;16"):
        found.add("grayscale")
    if image.mode == "CMYK":
        found.add("cmyk")
    if image.mode == "P" and image.format == "PNG":
        found.add("palette_png")
    if min(image.size) < IMAGE_SIZE:
        found.add("small")
    if max(image.size) / min(image.size) >= 4:
        found.add("extreme_aspect")
    return sorted(found)


def _full_roots(paths_file: str) -> tuple[Path, Path, Path]:
    cfg = yaml.safe_load(Path(paths_file).read_text(encoding="utf-8"))
    roots = []
    for key in ("data_root", "raw_tmp", "hf_cache"):
        value = cfg.get(key) if isinstance(cfg, dict) else None
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
        roots.append(_safe(Path(value)))
    data, raw, hf = roots
    if data.is_relative_to(raw) or raw.is_relative_to(data):
        raise ValueError("data_root and raw_tmp must be separate, non-nested roots")
    os.environ["HF_HOME"] = str(hf)
    return data, raw, _safe(data, "_reports")


def _space(path: Path, needed: int, reserve: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < needed + reserve:
        raise OSError(f"Insufficient space at {path}: free={free}, needed={needed}, reserve={reserve}")


def _remove_stage(stage: Path, raw: Path) -> None:
    # Delete only this full-mode shard, never pilot samples or shared raw_tmp.
    if not stage.resolve().is_relative_to((raw / "full").resolve()):
        raise ValueError("Cleanup outside full staging area")
    if stage.exists():
        _safe(raw, str(stage.relative_to(raw)))
        if any(p.is_symlink() for p in stage.rglob("*")):
            raise ValueError("Refusing cleanup containing symlinks")
        shutil.rmtree(stage)


def _check_outputs(data: Path, entry: dict) -> bool:
    return all((p := _safe(data, item["path"])).is_file()
               and _hash(p) == item["sha256"] and _png_ok(p)
               for item in entry["outputs"])


def _full_report(reports: Path, state: dict, status: str, error: str | None = None) -> dict:
    counts, failed, total = {}, [], 0
    for key, group in state["groups"].items():
        counts[key] = dict(expected=group["expected"], selected=0, written=0, skipped=0, failed=0)
        for entry in group["tars"].values():
            if entry["status"] != "done":
                continue
            for result in entry["results"]:
                counts[key]["selected"] += 1
                counts[key][result["status"]] += 1
                total += result["bytes"]
        failed.extend(group.get("failed_ids", []))
        counts[key]["failed"] = len(group.get("failed_ids", []))
    complete = all(f"{s}/{m}" in counts and counts[f"{s}/{m}"]["selected"] == state["groups"][f"{s}/{m}"]["expected"]
                   and state["groups"][f"{s}/{m}"].get("complete", False) for s, m in SHARDS)
    report = dict(scope="full", status=status, source_base_url=DATA_URL,
                  split_modality=counts, failed_ids=failed, total_bytes=total,
                  opencv_version=cv2.__version__, pillow_version=PILLOW_VERSION,
                  full_dataset_complete=complete and status not in ("error", "interrupted"), cache_approved=False,
                  finished_at=datetime.now(timezone.utc).isoformat())
    if error:
        report["error"] = error
    _save_json(reports / "preprocess_report.json", report)
    done = [f"{key}/{name}" for key, group in state["groups"].items()
            for name, entry in group["tars"].items() if entry["status"] == "done"]
    with _atomic(reports / "done_tars.txt") as temp:
        temp.write_text("".join(n + "\n" for n in sorted(done)), encoding="utf-8")
    return report


def prepare_full(paths_file: str, split: str = "train", modality: str = "ground",
                 workers: int = 2, max_tars: int | None = None, offline: bool = False,
                 reserve_gib: float = 5) -> dict:
    """Stream complete shards; max_tars caps newly processed shards per invocation.

    Commit a verified shard journal before cleanup, then mark done. A restart
    validates committed outputs and finishes pending cleanup without redownload.
    Rare original samples are retained even outside the experiment's CSV filter,
    but their PNG counterparts live only in the B4 collection, not the dataset.
    """
    if (split, modality) not in SHARDS or not 1 <= workers <= 32:
        raise ValueError("Invalid split/modality/workers")
    if max_tars is not None and max_tars < 1 or reserve_gib < 0:
        raise ValueError("max_tars must be positive and reserve_gib nonnegative")
    data, raw, reports = _full_roots(paths_file)
    reserve = int(reserve_gib * 1024**3)
    with _lock(data):
        state_path = _safe(reports, "full_state.json")
        state = json.loads(state_path.read_text()) if state_path.exists() else {"version": 1, "groups": {}}
        samples_path = _safe(reports, "b4_samples.json")
        samples = json.loads(samples_path.read_text()) if samples_path.exists() else {}
        key = f"{split}/{modality}"
        try:
            # A new preparation invocation invalidates any earlier approval.
            _save_json(reports / "verify_b4.json", dict(cache_approved=False, status="verification_required"))
            for name in CSV_FILES[split]:
                path = _safe(data, split, name)
                if not path.exists():
                    if offline:
                        raise FileNotFoundError(path)
                    download_file(f"{DATA_URL}/{split}/{name}", path)
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    fields = next(csv.reader(stream), [])
                if not fields or "<" in fields[0]:
                    raise ValueError(f"Invalid CSV: {path}")
            csv_name = f"mml_{split}_{modality}{'_subset' if (split, modality) == ('train', 'ground') else ''}.csv"
            selection = _safe(data, split, csv_name)
            ids = read_ids(selection, last_only=key == "train/satellite", index=split == "index")
            contract = dict(csv_sha256=_hash(selection), opencv=cv2.__version__, pillow=PILLOW_VERSION,
                            source=DATA_URL, size=IMAGE_SIZE, compression=PNG_COMPRESSION)
            group = state["groups"].setdefault(key, dict(contract=contract, expected=len(ids), tars={}))
            if group["contract"] != contract:
                raise ValueError("CSV, source or conversion version changed; refusing mixed resume")
            group["failed_ids"] = []
            processed, selected = 0, set()
            for number in range(SHARDS[(split, modality)]):
                name = f"images_{number:03d}.tar"
                stage = _safe(raw, "full", split, modality, Path(name).stem)
                entry = group["tars"].get(name)
                if entry:
                    if not _check_outputs(data, entry):
                        raise ValueError(f"Completed output missing/corrupt for {key}/{name}; restore or explicitly repair before resume")
                    for sample_key in entry["sample_keys"]:
                        sample = samples[sample_key]
                        if _hash(_safe(data, sample["original"])) != sample["original_sha256"]:
                            raise ValueError(f"Retained B4 original changed: {sample_key}")
                    if selected.intersection(entry["ids"]):
                        raise ValueError("Duplicate selected ID across shards")
                    selected.update(entry["ids"])
                    _remove_stage(stage, raw)
                    if entry["status"] != "done":
                        entry["status"] = "done"
                        _save_json(state_path, state)
                    continue
                if max_tars is not None and processed >= max_tars:
                    break
                _space(stage, 0, reserve)
                tar, md5 = stage / name, stage / f"md5.images_{number:03d}.txt"
                for path in (md5, tar):
                    if path.exists():
                        continue
                    # Reuse a retained pilot archive without deleting it.
                    pilot = _safe(raw, "pilot", split, modality, path.name)
                    if pilot.exists():
                        _space(stage, pilot.stat().st_size, reserve)
                        with _atomic(path) as temp:
                            shutil.copyfile(pilot, temp)
                    elif offline:
                        raise FileNotFoundError(path)
                    else:
                        url = f"{DATA_URL}/{split}/{modality}/{path.name}"
                        if path == tar:
                            with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
                                size = int(response.headers["Content-Length"])
                            _space(stage, size, reserve)
                        download_file(url, path)
                digest = verify_md5(tar, md5)
                with _safe(reports, "md5_check.txt").open("a", encoding="utf-8") as out:
                    out.write(f"{key}/{name} {digest} OK\n")
                members = inspect_tar(tar, modality)
                LOG.info("Full %s/%s: MD5 OK, %d members", key, name, len(members))
                # Conservative capacity for extraction, PNGs, and B4 copies.
                _space(stage, sum(m.size for m in members) * 2 + len(members) * IMAGE_SIZE**2 * 4, reserve)
                _space(data, len(members) * IMAGE_SIZE**2 * 4, reserve)
                jobs, shard_ids, pending_samples = [], [], []
                category_counts = {c: sum(c in s["categories"] for s in samples.values() if s["group"] == key) for c in B4_CATEGORIES}
                general_count = sum(s["group"] == key and s["eligible"] for s in samples.values())
                with tarfile.open(tar, "r:") as archive:
                    for member in members:
                        image_id = PurePosixPath(member.name).stem
                        eligible = image_id in ids
                        sample_key = f"{key}/{image_id}"
                        with archive.extractfile(member) as stream, Image.open(stream) as image:
                            categories = _categories(image)
                            source_mode, source_size = image.mode, image.size
                        retain = sample_key in samples or (eligible and general_count < B4_GENERAL_PER_GROUP) or any(category_counts[c] < B4_CATEGORY_PER_GROUP for c in categories)
                        if not eligible and not retain:
                            continue
                        rel = str(Path(*image_id[:3], image_id + (".jpg" if modality == "ground" else ".png")))
                        src = _safe(stage, "originals", rel)
                        with _atomic(src) as temp:
                            with archive.extractfile(member) as stream, temp.open("wb") as out:
                                shutil.copyfileobj(stream, out, CHUNK)
                            if temp.stat().st_size != member.size:
                                raise ValueError(f"Truncated image {member.name}")
                        dst = (_safe(data, split, modality, rel) if eligible else
                               _safe(reports, "b4_samples", split, modality, "converted", rel))
                        receipt = _safe(reports, "full_receipts", split, modality, image_id + ".json")
                        pilot_receipt = _safe(reports, "pilot", split, modality, "receipts", image_id + ".json")
                        if not receipt.exists() and pilot_receipt.exists():
                            with _atomic(receipt) as temp:
                                shutil.copyfile(pilot_receipt, temp)
                        jobs.append(tuple(map(str, (src, dst, receipt))))
                        if eligible:
                            if image_id in selected:
                                raise ValueError("Duplicate selected ID across shards")
                            shard_ids.append(image_id)
                        if retain:
                            original = _safe(reports, "b4_samples", split, modality, "originals", rel)
                            with _atomic(original) as temp:
                                shutil.copyfile(src, temp)
                            sample = dict(group=key, modality=modality, eligible=eligible, categories=categories,
                                          source_mode=source_mode, source_size=list(source_size),
                                          source_tar=name, source_md5=digest,
                                          original=str(original.relative_to(data)), output=str(dst.relative_to(data)),
                                          original_sha256=_hash(original))
                            pending_samples.append((sample_key, sample))
                            if sample_key not in samples:
                                general_count += int(eligible)
                                for category in categories:
                                    category_counts[category] += 1
                if workers == 1:
                    results = list(map(_convert, jobs))
                else:
                    with ProcessPoolExecutor(max_workers=workers) as pool:
                        results = list(pool.map(_convert, jobs))
                failures = [r for r in results if r["status"] == "failed"]
                group["failed_ids"] = failures
                if failures:
                    for failure in failures:
                        LOG.error("Conversion failed: %s", failure)
                    raise ValueError(f"{len(failures)} conversions failed; raw shard retained")
                for sample_key, sample in pending_samples:
                    sample["output_sha256"] = _hash(_safe(data, sample["output"]))
                    samples[sample_key] = sample
                _save_json(samples_path, samples)
                outputs = [dict(path=str(Path(job[1]).relative_to(data)), sha256=_hash(Path(job[1]))) for job in jobs]
                entry = dict(status="prepared", md5=digest, ids=shard_ids, outputs=outputs,
                             sample_keys=[k for k, _ in pending_samples],
                             results=[r for r in results if r["id"] in ids])
                group["tars"][name] = entry
                _save_json(state_path, state)
                _remove_stage(stage, raw)
                entry["status"] = "done"
                selected.update(shard_ids)
                processed += 1
                _save_json(state_path, state)
                _full_report(reports, state, "running")
                LOG.info("Committed %s/%s; selected=%d/%d", key, name, len(selected), len(ids))
            exhausted = len(group["tars"]) == SHARDS[(split, modality)]
            group["complete"] = exhausted and selected == ids
            group["missing_ids"] = sorted(ids - selected) if exhausted else []
            if exhausted and selected != ids:
                raise ValueError(f"CSV coverage incomplete: {len(ids - selected)} missing IDs")
            _save_json(state_path, state)
            return _full_report(reports, state, "group_complete" if group["complete"] else "limited_complete")
        except BaseException as exc:
            _save_json(state_path, state)
            _full_report(reports, state, "interrupted" if isinstance(exc, KeyboardInterrupt) else "error", str(exc))
            raise


def verify_full_b4(paths_file: str) -> dict:
    """Verify retained real samples across modalities; never silently waive coverage."""
    data, raw, reports = _full_roots(paths_file)
    with _lock(data):
        _save_json(reports / "verify_b4.json", dict(cache_approved=False, status="verification_running"))
        prep_path = reports / "preprocess_report.json"
        if prep_path.exists():
            prep = json.loads(prep_path.read_text())
            prep["cache_approved"] = False
            _save_json(prep_path, prep)
        samples = json.loads((reports / "b4_samples.json").read_text())
        base = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/base.yaml").read_text())
        results = {}
        for modality in ("ground", "satellite"):
            pairs = []
            for sample in samples.values():
                if sample["modality"] != modality:
                    continue
                src, dst = _safe(data, sample["original"]), _safe(data, sample["output"])
                if _hash(src) != sample["original_sha256"] or _hash(dst) != sample["output_sha256"]:
                    raise ValueError("B4 sample changed; refusing stale approval")
                pairs.append((src, dst))
            if pairs:
                results[modality] = verify_b4(pairs, modality, base["backbone"])
        includes = set().union(*(set(r["includes"]) for r in results.values()))
        n = sum(r["n_images"] for r in results.values())
        equal = {s: bool(results) and all(r[f"{s}_transform_all_equal"] for r in results.values()) for s in ("train", "val")}
        approved = n >= 300 and includes >= B4_CATEGORIES and all(equal.values()) and len(results) == 2
        report = dict(n_images=n, includes=sorted(includes), missing_categories=sorted(B4_CATEGORIES - includes),
                      train_transform_all_equal=equal["train"], val_transform_all_equal=equal["val"],
                      mismatches=[dict(modality=m, **item) for m, r in results.items() for item in r["mismatches"]],
                      by_modality=results, cache_approved=approved,
                      status="passed" if approved else "failed_or_incomplete")
        _save_json(reports / "verify_b4.json", report)
        path = reports / "preprocess_report.json"
        if path.exists():
            prep = json.loads(path.read_text())
            prep["cache_approved"] = approved
            _save_json(path, prep)
        return report
