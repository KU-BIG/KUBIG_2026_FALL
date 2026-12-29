"""합성 데이터로 GPU/대회 데이터 없이 도는 스모크 테스트.   실행: pytest -q tests"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    return r.stdout


def wjsonl(p, rows):
    Path(p).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8-sig")


@pytest.fixture()
def data(tmp_path):
    d = tmp_path / "data"
    (d / "dev").mkdir(parents=True)
    (d / "labels").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(8):
        n = int(16000 * rng.uniform(1.5, 3))
        sf.write(d / "dev" / f"dev_{i:03d}.wav", (0.1 * rng.standard_normal(n)).astype("float32"), 16000, subtype="PCM_16")
        rows.append({"file_id": f"dev_{i:03d}", "label": ["real", "fake"][i % 2]})
    wjsonl(d / "labels" / "dev_labels.jsonl", rows)
    return d


def test_dev_aug_and_stress(data, tmp_path):
    run(ROOT / "01_dev_augmentation/make_dev_aug_gaussian.py", "--data-root", data, "--out", data / "dev_aug")
    assert len(list((data / "dev_aug").glob("*.wav"))) == 8
    run(ROOT / "03_detector_diagnosis/build_stress_sets.py", "--data-root", data, "--out", tmp_path / "s",
        "--sets", "chain", "hardnoise", "dc")
    assert len(list((tmp_path / "s" / "v3_chain").glob("*.wav"))) == 8


def test_codec_variants_keep_length(data):
    run(ROOT / "01_dev_augmentation/make_dev_codec_variants.py", "--data-root", data, "--expect", 0)
    for c in ("dev_codec_mp3", "dev_codec_opus", "dev_telephone"):
        for w in (data / "dev").glob("*.wav"):
            assert sf.info(w).frames == sf.info(data / c / w.name).frames


def test_integrate_and_validate(tmp_path):
    pred = tmp_path / "pred.jsonl"
    wjsonl(pred, [{"file_id": "a", "label": "real", "score": 1.0}, {"file_id": "b", "label": "fake", "score": -1.0},
                  {"file_id": "c", "label": "fake", "score": -2.0}])
    (tmp_path / "mr.txt").write_text("<Evidence><Spectral>real text</Spectral></Evidence>")
    (tmp_path / "mf.txt").write_text("<Evidence><Spectral>fake text</Spectral></Evidence>")
    ev = tmp_path / "ev.jsonl"          # c의 생성 설명은 라벨이 달라서(real) 버려지고 medoid로 대체돼야 함
    wjsonl(ev, [{"file_id": "a", "label": "real", "explanation": "<Evidence>gen a</Evidence>"},
                {"file_id": "c", "label": "real", "explanation": "<Evidence>wrong label</Evidence>"}])
    out = tmp_path / "sub.jsonl"
    run(ROOT / "06_fusion_and_integration/integrate_submission.py", "--pred", pred, "--evidence-jsonl", ev,
        "--medoid-real", tmp_path / "mr.txt", "--medoid-fake", tmp_path / "mf.txt", "--out", out)
    rows = {json.loads(l)["file_id"]: json.loads(l) for l in out.read_text().splitlines()}
    assert "gen a" in rows["a"]["explanation"]
    assert "fake text" in rows["c"]["explanation"] and "fake text" in rows["b"]["explanation"]
    assert "통과" in run(ROOT / "06_fusion_and_integration/validate_submission.py", "--sub", out)
    bad = tmp_path / "bad.jsonl"
    wjsonl(bad, [{"file_id": "a", "label": "maybe", "explanation": "no tag"}])
    r = subprocess.run([sys.executable, str(ROOT / "06_fusion_and_integration/validate_submission.py"), "--sub", str(bad)],
                       capture_output=True, text=True)
    assert r.returncode == 1


def test_fuse_and_calibrate(data, tmp_path):
    rng = np.random.default_rng(1)
    lab = {json.loads(l)["file_id"]: json.loads(l)["label"] for l in (data / "labels/dev_labels.jsonl").read_text(encoding="utf-8-sig").splitlines()}
    for m, noise in (("A", 0.5), ("B", 1.5)):
        for s in ("s1", "s2"):
            d = tmp_path / "sc" / m
            d.mkdir(parents=True, exist_ok=True)
            wjsonl(d / f"{s}.jsonl", [{"file_id": i, "score": (2 if l == "real" else -2) + noise * rng.standard_normal(),
                                       "label": "real"} for i, l in lab.items()])
    out = run(ROOT / "06_fusion_and_integration/fuse_scores.py", "--labels", data / "labels/dev_labels.jsonl",
              "--a-dir", tmp_path / "sc/A", "--b-dir", tmp_path / "sc/B", "--fit-sets", "s1", "s2", "--holdout", "s2")
    assert "선택된 가중치" in out
    out = run(ROOT / "06_fusion_and_integration/threshold_calibration.py", "--labels", data / "labels/dev_labels.jsonl",
              "--sets", f"s1={tmp_path}/sc/A/s1.jsonl", f"s2={tmp_path}/sc/A/s2.jsonl", "--candidates", "0.19", "2.8")
    assert "최악 BA" in out


def test_resolve_disagreement(tmp_path):
    for m, lab_orig in (("A", "real"), ("B", "fake")):
        d = tmp_path / m
        d.mkdir()
        for v in ("orig", "noise", "mp3", "resample"):
            flip = (m == "B" and v != "orig")          # B는 변형에서 판정이 흔들림 -> A가 채택돼야 함
            lab = ("real" if lab_orig == "fake" else "fake") if flip else lab_orig
            wjsonl(d / f"{v}.jsonl", [{"file_id": "x", "score": 1.0, "label": lab}])
    run(ROOT / "06_fusion_and_integration/resolve_disagreement.py", "--a-dir", tmp_path / "A", "--b-dir", tmp_path / "B", "--out", tmp_path / "m.jsonl")
    assert json.loads((tmp_path / "m.jsonl").read_text().splitlines()[0])["decided_by"] == "A"


def test_merge_dedup(data, tmp_path):
    (data / "train").mkdir()
    y, sr = sf.read(data / "dev" / "dev_000.wav", dtype="int16")
    sf.write(data / "train" / "train_000.wav", y, sr, subtype="PCM_16")       # dev_000과 같은 오디오
    sf.write(data / "train" / "train_001.wav", (y[::-1]).copy(), sr, subtype="PCM_16")
    wjsonl(data / "labels" / "train_labels.jsonl", [{"file_id": "train_000", "label": "real"}, {"file_id": "train_001", "label": "fake"}])
    out = run(ROOT / "06_fusion_and_integration/merge_train_dev.py", "--data-root", data, "--out", tmp_path / "m.jsonl")
    assert "중복 제거 1개" in out
