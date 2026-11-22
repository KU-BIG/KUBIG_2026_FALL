"""Offline data preparation tests; live dataset downloads are never unit tests."""
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

from g2s.data import (DATA_URL, CSV_FILES, _convert, _lock, download_file,
                      inspect_tar, parse_md5, prepare_pilot, read_ids, verify_b4, verify_md5)


def payload(mode="RGB"):
    image = Image.fromarray(np.random.default_rng(6).integers(0, 256, (39, 47, 3), dtype=np.uint8)).convert(mode)
    stream = io.BytesIO()
    image.save(stream, format="JPEG" if mode == "CMYK" else "PNG")
    return stream.getvalue()


def make_tar(path, ids, modality="ground", extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as archive:
        for image_id in ids:
            name = "/".join([*image_id[:3], image_id + (".jpg" if modality == "ground" else ".png")])
            member = tarfile.TarInfo(name)
            data = payload()
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        if extra:
            archive.addfile(extra, io.BytesIO(b"x" * extra.size))
    checksum = path.with_name("md5." + path.stem + ".txt")
    # Actual official label omits .tar.
    checksum.write_text(hashlib.md5(path.read_bytes()).hexdigest() + "  " + path.stem)
    return checksum


def fixture_data(root, n=4, modality="ground", eligible=None):
    data, raw = root / "data", root / "raw"
    (data / "train").mkdir(parents=True)
    ids = [f"abc{i:013d}" for i in range(n)]
    for name in CSV_FILES["train"]:
        with (data / "train" / name).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["landmark_id", "images"])
            writer.writerow([1, " ".join(ids if eligible is None else eligible)])
    make_tar(raw / "pilot/train" / modality / "images_000.tar", ids, modality)
    paths = root / "paths.yaml"
    paths.write_text(yaml.safe_dump({"data_root": str(data), "raw_tmp": str(raw), "hf_cache": str(root / "hf")}))
    return str(paths), data, raw, ids


@pytest.mark.parametrize("label", ["images_000", "images_000.tar", "*images_000.tar"])
def test_official_md5_format(label):
    assert parse_md5("d681abc2e85ff72c835f073af0bbe87b  " + label, "images_000.tar") == "d681abc2e85ff72c835f073af0bbe87b"


@pytest.mark.parametrize("record", ["not-md5 images_000", "0" * 32 + " images_001", "0" * 32 + " ../images_000", "0" * 32])
def test_bad_md5_record(record):
    with pytest.raises(ValueError):
        parse_md5(record, "images_000.tar")


def test_real_base_and_checksum_corruption(tmp_path):
    assert DATA_URL == "https://archive.compute.dtu.dk/files/public/projects/MMLandmarks"
    tar = tmp_path / "images_000.tar"
    md5 = make_tar(tar, ["abc000"])
    verify_md5(tar, md5)
    tar.write_bytes(tar.read_bytes() + b"damage")
    with pytest.raises(ValueError, match="MD5 mismatch"):
        verify_md5(tar, md5)


@pytest.mark.parametrize("mode", ["RGB", "L", "P", "CMYK"])
def test_conversion_and_stale_cache(tmp_path, mode):
    src, dst, receipt = [tmp_path / n for n in ("src.jpg", "dst.jpg", "receipt.json")]
    src.write_bytes(payload(mode))
    job = tuple(map(str, (src, dst, receipt)))
    assert _convert(job)["status"] == "written"
    with Image.open(src) as im:
        expected = cv2.resize(np.array(im.convert("RGB")), (336, 336), interpolation=cv2.INTER_LINEAR_EXACT)
    with Image.open(dst) as im:
        assert im.format == "PNG"
        np.testing.assert_array_equal(np.array(im), expected)
    assert _convert(job)["status"] == "skipped"
    Image.new("RGB", (336, 336)).save(dst, format="PNG")
    assert _convert(job)["status"] == "written"
    receipt.write_text("broken")
    assert _convert(job)["status"] == "written"
    src.write_bytes(b"bad image")
    assert _convert(job)["status"] == "failed"


def test_filter_restart_multiprocessing(tmp_path):
    paths, data, raw, ids = fixture_data(tmp_path, eligible=["abc0000000000001", "abc0000000000003"])
    report = prepare_pilot(paths, limit=2, workers=2, max_tars=1, offline=True)
    assert report["status"] == "pilot_complete"
    assert sorted(p.stem for p in (data / "train/ground").rglob("*.jpg")) == [ids[1], ids[3]]
    report = prepare_pilot(paths, limit=2, workers=1, max_tars=1, offline=True)
    assert report["split_modality"]["train/ground"]["skipped"] == 2
    assert report["total_bytes"] == sum(p.stat().st_size for p in (data / "train/ground").rglob("*.jpg"))
    assert (raw / "pilot/train/ground/images_000.tar").exists()
    assert (data / "_reports/pilot/train/ground/done_tars.txt").read_text() == ""
    assert not report["cache_approved"]


def test_1000_limit(tmp_path):
    paths, data, raw, ids = fixture_data(tmp_path, n=1003)
    result = prepare_pilot(paths, workers=2, max_tars=1, offline=True)
    assert result["split_modality"]["train/ground"]["written"] == 1000
    assert len(list((data / "train/ground").rglob("*.jpg"))) == 1000


def test_last_satellite_and_shortfall(tmp_path):
    paths, data, raw, ids = fixture_data(tmp_path, modality="satellite")
    result = prepare_pilot(paths, modality="satellite", limit=2, workers=1, max_tars=1, offline=True)
    assert result["status"] == "insufficient_images"
    assert [p.stem for p in (data / "train/satellite").rglob("*.png")] == [ids[-1]]


@pytest.mark.parametrize("name,kind", [("../escape.jpg", tarfile.REGTYPE), ("/absolute.jpg", tarfile.REGTYPE),
    ("a/b/c/abc.jpg", tarfile.SYMTYPE), ("a/b/c/abc.jpg", tarfile.LNKTYPE),
    ("ground/a/b/c/abc.jpg", tarfile.REGTYPE), ("a/b/c/abc0000000000000.jpg", tarfile.REGTYPE)])
def test_unsafe_tar_writes_nothing(tmp_path, name, kind):
    paths, data, raw, ids = fixture_data(tmp_path)
    extra = tarfile.TarInfo(name)
    extra.type, extra.linkname = kind, "../../escape"
    make_tar(raw / "pilot/train/ground/images_000.tar", ids, extra=extra)
    with pytest.raises(ValueError):
        prepare_pilot(paths, limit=1, workers=1, max_tars=1, offline=True)
    assert not (data / "train/ground").exists()


def test_interrupt_and_multiple_shards(tmp_path):
    paths, data, raw, ids = fixture_data(tmp_path, n=5)
    stage = raw / "pilot/train/ground"
    make_tar(stage / "images_000.tar", ids[:2])
    make_tar(stage / "images_001.tar", ids[1:])
    calls = 0

    def interrupt(job):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return _convert(job)

    with patch("g2s.data._convert", side_effect=interrupt), pytest.raises(KeyboardInterrupt):
        prepare_pilot(paths, limit=4, workers=1, max_tars=2, offline=True)
    assert json.loads((data / "_reports/pilot/train/ground/preprocess_report.json").read_text())["status"] == "interrupted"
    report = prepare_pilot(paths, limit=4, workers=1, max_tars=2, offline=True)
    assert report["status"] == "pilot_complete"
    assert report["split_modality"]["train/ground"]["skipped"] == 1
    assert [t["selected"] for t in report["tars"]] == [2, 2]


class Response(io.BytesIO):
    def __init__(self, body=b"", status=200, headers=None):
        super().__init__(body)
        self.status, self.headers = status, headers or {}


@pytest.mark.parametrize("status", [200, 206])
def test_download_resume(tmp_path, status):
    target = tmp_path / "data.tar"
    target.with_suffix(".tar.part").write_bytes(b"abc")
    body = b"def" if status == 206 else b"abcdef"
    response = Response(body, status, {"Content-Length": str(len(body)), "Content-Range": "bytes 3-5/6"})
    with patch("urllib.request.urlopen", return_value=response):
        download_file("https://example.test", target)
    assert target.read_bytes() == b"abcdef"


def test_bad_range_and_404(tmp_path):
    target = tmp_path / "data.tar"
    part = target.with_suffix(".tar.part")
    part.write_bytes(b"abc")
    with patch("urllib.request.urlopen", return_value=Response(b"def", 206, {"Content-Range": "bytes 0-2/6"})):
        with pytest.raises(ValueError):
            download_file("https://example.test", target)
    assert part.read_bytes() == b"abc"
    with patch("urllib.request.urlopen", side_effect=HTTPError("https://example.test", 404, "missing", {}, None)):
        with pytest.raises(HTTPError):
            download_file("https://example.test", target)
    assert not target.exists()


def test_resume_completed_part(tmp_path):
    target = tmp_path / "data.tar"
    target.with_suffix(".tar.part").write_bytes(b"abc")
    with patch("urllib.request.urlopen", side_effect=HTTPError("https://example.test", 416, "range", {"Content-Range": "bytes */3"}, None)):
        download_file("https://example.test", target)
    assert target.read_bytes() == b"abc"


def test_source_check_never_downloads_tar(tmp_path):
    paths, data, raw, ids = fixture_data(tmp_path)
    def response(request, **kwargs):
        if isinstance(request, str):
            assert request.endswith("md5.images_000.txt")
            return Response(b"d681abc2e85ff72c835f073af0bbe87b  images_000")
        assert request.get_method() == "HEAD"
        assert request.full_url.startswith(DATA_URL)
        return Response(headers={"Content-Length": "806656000"})
    with patch("urllib.request.urlopen", side_effect=response), patch("g2s.data.download_file") as download:
        report = prepare_pilot(paths, check_source=True)
        download.assert_not_called()
    assert report["status"] == "source_accessible_not_downloaded"
    assert len(report["resources"]) == 7


def test_b4_incomplete_and_mismatch(tmp_path):
    src, dst, receipt = [tmp_path / n for n in ("src.jpg", "dst.jpg", "receipt.json")]
    src.write_bytes(payload())
    _convert(tuple(map(str, (src, dst, receipt))))
    report = verify_b4([(src, dst)], "ground", "openai/clip-vit-large-patch14-336")
    assert report["train_transform_all_equal"] and report["val_transform_all_equal"]
    assert not report["cache_approved"]
    Image.new("RGB", (336, 336)).save(dst, format="PNG")
    report = verify_b4([(src, dst)], "satellite", "openai/clip-vit-large-patch14-336")
    assert report["mismatches"] and not report["cache_approved"]


def test_lock_fetch_only_and_csv(tmp_path):
    paths, data, raw, ids = fixture_data(tmp_path)
    with _lock(data), pytest.raises(FileExistsError):
        prepare_pilot(paths, offline=True)
    result = prepare_pilot(paths, offline=True, fetch_only=True)
    assert result["status"] == "fetched" and not (data / "train/ground").exists()
    csv_path = data / "train/mml_train_ground_subset.csv"
    assert read_ids(csv_path) == set(ids)
    csv_path.write_text("landmark_id,images\n1,../bad\n")
    with pytest.raises(ValueError):
        read_ids(csv_path)


# Full-mode tests use small local archives, never the public dataset.
def full_fixture(root, modality="ground"):
    paths, data, raw, ids = fixture_data(root, n=4, modality=modality)
    make_tar(raw / "pilot/train" / modality / "images_000.tar", ids[:2], modality)
    make_tar(raw / "pilot/train" / modality / "images_001.tar", ids[2:], modality)
    return paths, data, raw, ids


def test_full_shard_cap_resume_cleanup(tmp_path):
    from g2s.data import prepare_full
    paths, data, raw, ids = full_fixture(tmp_path)
    with patch.dict("g2s.data.SHARDS", {("train", "ground"): 2}, clear=True):
        first = prepare_full(paths, max_tars=1, offline=True, workers=1, reserve_gib=0)
        assert first["status"] == "limited_complete"
        assert first["split_modality"]["train/ground"]["selected"] == 2
        assert not first["full_dataset_complete"]
        assert not (raw / "full/train/ground/images_000").exists()
        assert (raw / "pilot/train/ground/images_000.tar").exists()
        second = prepare_full(paths, max_tars=1, offline=True, workers=1, reserve_gib=0)
        assert second["full_dataset_complete"]
        assert second["split_modality"]["train/ground"]["selected"] == 4
        with patch("g2s.data.download_file") as dl, patch("g2s.data._convert") as convert:
            third = prepare_full(paths, offline=True, workers=1, reserve_gib=0)
            dl.assert_not_called()
            convert.assert_not_called()
        assert third["total_bytes"] == second["total_bytes"]
        assert len((data / "_reports/done_tars.txt").read_text().splitlines()) == 2
        sample = json.loads((data / "_reports/b4_samples.json").read_text())
        assert len(sample) == 4
        assert all((data / s["original"]).exists() for s in sample.values())
        # A done marker never hides a damaged output.
        (data / next(iter(sample.values()))["output"]).write_bytes(b"broken")
        with pytest.raises(ValueError, match="missing/corrupt"):
            prepare_full(paths, offline=True, workers=1, reserve_gib=0)


@pytest.mark.parametrize("phase", ["convert", "cleanup"])
def test_full_interrupt_resume(tmp_path, phase):
    from g2s.data import prepare_full
    paths, data, raw, ids = full_fixture(tmp_path)
    target = "_convert" if phase == "convert" else "_remove_stage"
    with patch.dict("g2s.data.SHARDS", {("train", "ground"): 2}, clear=True):
        with patch("g2s.data." + target, side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
            prepare_full(paths, max_tars=1, offline=True, workers=1, reserve_gib=0)
        assert not (data / "_reports/done_tars.txt").read_text().strip()
        assert (raw / "full/train/ground/images_000/images_000.tar").exists()
        result = prepare_full(paths, offline=True, workers=1, reserve_gib=0)
        assert result["full_dataset_complete"]
        assert result["split_modality"]["train/ground"]["selected"] == 4


def test_full_rare_unselected_preserved(tmp_path):
    from g2s.data import prepare_full
    paths, data, raw, ids = fixture_data(tmp_path, n=1)
    tar = raw / "pilot/train/ground/images_000.tar"
    modes = dict(zip([ids[0], "cmyk001", "gray001", "pal0001"], ["RGB", "CMYK", "L", "P"]))
    with tarfile.open(tar, "w") as archive:
        for image_id, mode in modes.items():
            payload_bytes = payload(mode)
            member = tarfile.TarInfo("/".join([*image_id[:3], image_id + ".jpg"]))
            member.size = len(payload_bytes)
            archive.addfile(member, io.BytesIO(payload_bytes))
    tar.with_name("md5.images_000.txt").write_text(hashlib.md5(tar.read_bytes()).hexdigest() + " images_000")
    with patch.dict("g2s.data.SHARDS", {("train", "ground"): 1}, clear=True):
        report = prepare_full(paths, offline=True, workers=2, reserve_gib=0)
    assert report["split_modality"]["train/ground"]["selected"] == 1
    samples = json.loads((data / "_reports/b4_samples.json").read_text())
    assert {c for s in samples.values() for c in s["categories"]} >= {"cmyk", "grayscale", "palette_png"}
    for s in samples.values():
        assert (data / s["original"]).exists()
        if not s["eligible"]:
            assert "_reports/b4_samples" in s["output"].replace("\\", "/")
    assert len(list((data / "train/ground").rglob("*.jpg"))) == 1


def test_full_contract_space_failure_and_missing_ids(tmp_path):
    from g2s.data import prepare_full
    paths, data, raw, ids = full_fixture(tmp_path)
    with patch("g2s.data.shutil.disk_usage", return_value=type("Disk", (), {"free": 0})()):
        with pytest.raises(OSError, match="Insufficient space"):
            prepare_full(paths, max_tars=1, offline=True, workers=1)
    with patch.dict("g2s.data.SHARDS", {("train", "ground"): 1}, clear=True):
        with pytest.raises(ValueError, match="coverage incomplete"):
            prepare_full(paths, offline=True, workers=1, reserve_gib=0)
    csv_path = data / "train/mml_train_ground_subset.csv"
    csv_path.write_text("landmark_id,images\n1,zzz000\n")
    with pytest.raises(ValueError, match="changed"):
        prepare_full(paths, offline=True, workers=1, reserve_gib=0)


def test_full_failed_conversion_not_committed(tmp_path):
    from g2s.data import prepare_full
    paths, data, raw, ids = full_fixture(tmp_path)
    with patch("g2s.data._convert", return_value=dict(id=ids[0], status="failed", bytes=0, error="test")):
        with pytest.raises(ValueError, match="conversions failed"):
            prepare_full(paths, max_tars=1, offline=True, workers=1, reserve_gib=0)
    report = json.loads((data / "_reports/preprocess_report.json").read_text())
    assert report["failed_ids"]
    assert (raw / "full/train/ground/images_000/images_000.tar").exists()
    assert not (data / "_reports/done_tars.txt").read_text().strip()


def test_full_b4_incomplete(tmp_path):
    from g2s.data import prepare_full, verify_full_b4
    paths, data, raw, ids = full_fixture(tmp_path)
    prepare_full(paths, max_tars=1, offline=True, workers=1, reserve_gib=0)
    report = verify_full_b4(paths)
    assert report["train_transform_all_equal"] and report["val_transform_all_equal"]
    assert not report["cache_approved"]
    assert "cmyk" in report["missing_categories"]


def test_full_cli_offline_and_argument_validation(tmp_path):
    import subprocess
    import sys
    paths, data, raw, ids = full_fixture(tmp_path)
    script = Path(__file__).resolve().parents[1] / "scripts/prepare_data.py"
    command = [sys.executable, str(script), "--paths", paths, "--full", "--max-tars", "1", "--offline", "--workers", "1", "--reserve-gib", "0"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    assert "limited_complete" in result.stderr
    assert len((data / "_reports/done_tars.txt").read_text().splitlines()) == 1
    # Argument mistakes must not accidentally launch a full download.
    import runpy
    parser = runpy.run_path(str(script))["parse_args"]
    for args in (["--full", "--limit", "1000"], ["--verify-only"], ["--full", "--fetch-only"]):
        with pytest.raises(SystemExit) as exc:
            parser(args)
        assert exc.value.code == 2


def test_full_satellite_last_only(tmp_path):
    from g2s.data import prepare_full
    paths, data, raw, ids = full_fixture(tmp_path, modality="satellite")
    with patch.dict("g2s.data.SHARDS", {("train", "satellite"): 2}, clear=True):
        report = prepare_full(paths, modality="satellite", offline=True, workers=1, reserve_gib=0)
    assert report["full_dataset_complete"]
    assert report["split_modality"]["train/satellite"]["expected"] == 1
    assert report["split_modality"]["train/satellite"]["selected"] == 1
    assert [p.stem for p in (data / "train/satellite").rglob("*.png")] == [ids[-1]]


def test_full_pilot_receipts_reused(tmp_path):
    from g2s.data import prepare_full
    paths, data, raw, ids = full_fixture(tmp_path)
    prepare_pilot(paths, limit=2, max_tars=1, workers=1, offline=True)
    report = prepare_full(paths, max_tars=1, offline=True, workers=1, reserve_gib=0)
    assert report["split_modality"]["train/ground"]["skipped"] == 2
    assert report["split_modality"]["train/ground"]["written"] == 0


def test_manifest_cli_uses_official_csv_split_and_freezes_verified_outputs(tmp_path, caplog):
    import runpy

    import pyarrow as pa
    import pyarrow.parquet as pq
    from mmlandmarks.data import MMLDataset

    from g2s.data import _check_manifest_batches

    data = tmp_path / "data"
    root = data / "train"
    root.mkdir(parents=True)
    out = tmp_path / "manifests"
    out.mkdir()  # Existing directories may already be provisioned on the volume.
    paths = tmp_path / "paths.yaml"
    paths.write_text(yaml.safe_dump(dict(data_root=str(data), manifest_dir=str(out))), encoding="utf-8")
    ids = range(1, 2052)
    tables = {
        "mml_train.csv": (["landmark_id", "lat", "lon"], [(lid, 42, -90) for lid in ids]),
        "mml_train_ground_subset.csv": (["landmark_id", "images"],
                                        [(lid, f"g{lid:04}a g{lid:04}b") for lid in ids]),
        "mml_train_satellite.csv": (["landmark_id", "images"],
                                    [(lid, f"s{lid:04}a s{lid:04}b") for lid in ids]),
        "mml_train_text.csv": (["landmark_id", "json"], [(lid, f"t{lid:04}") for lid in ids]),
    }
    for name, (header, rows) in tables.items():
        with (root / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    script = Path(__file__).resolve().parents[1] / "scripts" / "build_manifests.py"
    main = runpy.run_path(str(script))["main"]
    args = ["--seeds", "427", "428", "429", "--paths", str(paths)]
    main(args)
    report = json.loads((out / "manifest_report.json").read_text(encoding="utf-8"))
    assert report["n_train_landmarks"] == 1027
    assert report["n_val_landmarks"] == 1024
    assert report["steps_per_epoch"] == 2
    assert report["t17_manifest_sha256"] == "passed"
    assert report["t22_batches_checked"] == 120
    names = {f"train_seed{seed}_lastsat.parquet" for seed in (427, 428, 429)}
    assert set(report["sha256"]) == names | {"val.parquet", "train_probe.parquet"}
    assert len({report["sha256"][name] for name in names}) == 3
    for name, digest in report["sha256"].items():
        file = out / name
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
        assert f"{digest}  {name}" in (out / "SHA256SUMS").read_text(encoding="ascii").splitlines()
        assert file.stat().st_mode & 0o222 == 0
    dataset_args = dict(root=str(root), n_val=1024, seed=42, last_sat_only=True, outdoor_only=True)
    train = MMLDataset(split="train", **dataset_args)
    val = MMLDataset(split="val", **dataset_args)
    assert pq.read_table(out / "val.parquet")["landmark_id"].to_pylist() == val.ids
    probe = pq.read_table(out / "train_probe.parquet")["landmark_id"].to_pylist()
    assert probe == np.random.default_rng(20261008).choice(train.ids, size=1024, replace=False).tolist()
    generated = pq.read_table(out / "train_seed427_lastsat.parquet")
    assert generated.schema.types == [pa.int16(), pa.int32(), pa.int64(), pa.string(),
                                      pa.string(), pa.int64()]
    rng = np.random.default_rng([427, 1])
    lid = train.ids[rng.permutation(len(train.ids))[0]]
    assert generated.slice(0, 1).to_pylist() == [{
        "epoch": 1, "pos": 0, "landmark_id": lid,
        "ground_id": train._ground_imgs[lid][rng.integers(len(train._ground_imgs[lid]))],
        "sat_id": train._sat_imgs[lid][-1], "aug_seed": int(rng.integers(0, 2**31 - 1)),
    }]
    values = generated["landmark_id"].to_pylist()
    values[1] = values[0]
    invalid = tmp_path / "duplicate.parquet"
    pq.write_table(generated.set_column(2, "landmark_id", pa.array(values, type=pa.int64())), invalid)
    with pytest.raises(ValueError, match="duplicate landmark"):
        _check_manifest_batches(invalid, train.ids, 20, 512)

    # Refuse to overwrite a frozen artifact from a different run.
    existing = out / "val.parquet"
    existing.chmod(existing.stat().st_mode | 0o200)
    existing.write_bytes(b"existing team artifact")
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1 and "Existing frozen file differs" in caplog.text
    assert existing.read_bytes() == b"existing team artifact"


def test_dataset_reads_manifests_and_t17_matches_workers_0_and_4(tmp_path, caplog):
    import logging
    import runpy

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from mmlandmarks.data import get_transforms

    from g2s.data import (ManifestPairDataset, _manifest_schema, img_path,
                          load_eval_manifest, load_train_manifest, manifest_sha256)

    train_root = tmp_path / "data" / "train"
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    paths = tmp_path / "paths.yaml"
    paths.write_text(yaml.safe_dump(dict(data_root=str(train_root.parent),
                                         manifest_dir=str(manifests))), encoding="utf-8")
    rng = np.random.default_rng(7)
    eval_rows, train_rows = [], []
    for i in range(8):
        gid, sid = f"abc{i:03}", f"def{i:03}"
        for modality, image_id in (("ground", gid), ("satellite", sid)):
            suffix = ".jpg" if modality == "ground" else ".png"
            path = train_root.joinpath(modality, *image_id[:3], image_id + suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = rng.integers(0, 256, size=(43, 61, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(path, format="PNG")
            assert Path(img_path(str(train_root), modality, image_id)) == path
        row = dict(landmark_id=100 + i, ground_id=gid, sat_id=sid)
        eval_rows.append(row)
        train_rows.append(dict(row, epoch=1, pos=i, aug_seed=427 + i))

    for seed in (427, 428, 429):
        name = f"train_seed{seed}_lastsat.parquet"
        rows = [dict(row, aug_seed=seed + row["pos"]) for row in reversed(train_rows)]
        pq.write_table(pa.Table.from_pylist(rows, schema=_manifest_schema(train=True)), manifests / name)
    for name in ("val", "train_probe"):
        pq.write_table(pa.Table.from_pylist(list(reversed(eval_rows)), schema=_manifest_schema(train=False)),
                       manifests / f"{name}.parquet")
    table_path = manifests / "train_seed427_lastsat.parquet"
    assert manifest_sha256(str(table_path)) == hashlib.sha256(table_path.read_bytes()).hexdigest()
    rows = load_train_manifest(str(manifests), 427)[1]
    assert [r[0] for r in rows] == list(range(100, 108))
    assert load_eval_manifest(str(manifests), "val")[0] == (107, "abc007", "def007", None)
    with pytest.raises(ValueError, match="Invalid image ID"):
        img_path(str(train_root), "ground", "../outside")

    backbone = "openai/clip-vit-large-patch14-336"
    # Compare with the actual reference operation and distinct per-modality seeds.
    dataset = ManifestPairDataset(str(train_root), rows, train=True, backbone=backbone)
    sat_tf, gnd_tf = get_transforms(backbone, (336, 336), split="train")
    for index in (2, 0, 2):
        label, gid, sid, seed = rows[index]
        ground, sat, lid = dataset[index]
        for tensor, transform, modality, image_id, expected_seed in (
            (ground, gnd_tf, "ground", gid, seed), (sat, sat_tf, "satellite", sid, seed + 1),
        ):
            with Image.open(img_path(str(train_root), modality, image_id)) as image:
                array = np.array(image.convert("RGB"))
            transform.set_random_seed(expected_seed)
            assert torch.equal(tensor, transform(image=array)["image"])
            assert tensor.shape == (3, 336, 336) and tensor.dtype == torch.float32
        assert lid == label

    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_dataset_t17.py"
    main = runpy.run_path(str(script))["main"]
    with caplog.at_level(logging.INFO):
        main(["--paths", str(paths), "--samples-per-manifest", "4"])
    assert "T17 worker tensor equality passed: 20 pairs (workers 0 vs 4)" in caplog.text
