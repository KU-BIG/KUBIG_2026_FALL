"""Compare full-gallery ranks and generate blinded review artifacts."""

import csv
import random
import re
import shutil
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from PIL import Image


def build_blind_review(root: Path, data: Path, out: Path, settings: dict) -> Path:
    """Build a new review directory and return the companion ZIP path."""
    out = out.resolve()
    runs = settings["runs"]
    review = settings["blind_review"]
    if review["model_seed"] not in runs:
        raise ValueError("blind_review.model_seed must exist in runs")
    groups = ("L8_only", "L4_only", "both_top1", "neither_top1")
    if not review["groups"] or set(review["groups"]) - set(groups):
        raise ValueError("blind_review.groups must contain recognized rank categories")
    if not 1 <= review["top_k"] <= 10 or review["samples_per_group"] < 1:
        raise ValueError("top_k must be 1–10 and samples_per_group must be positive")
    if out.exists() or out.with_name(out.name + ".zip").exists():
        raise ValueError("output directory or ZIP already exists")
    out.mkdir(parents=True)
    images = out / "images"
    images.mkdir()
    summaries, pool, missing = [], defaultdict(list), set()

    def read_csv(path):
        with path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))

    def write_csv(name, columns, rows):
        with (out / name).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(rows)

    def load_ranks(name):
        path = root / name / "test" / "ranks.csv"
        by_id = defaultdict(list)
        for row in read_csv(path):
            by_id[row["query_image_id"].strip()].append(row)
        return by_id

    for seed, pair in sorted(runs.items()):
        l4 = load_ranks(pair["L4"])
        l8 = load_ranks(pair["L8"])
        counts = Counter()

        for query in sorted(l4.keys() & l8.keys()):
            if not query or len(l4[query]) != 1 or len(l8[query]) != 1:
                counts["invalid_or_duplicate"] += 1
                continue

            a, b = l4[query][0], l8[query][0]
            if not a["landmark_id"] or a["landmark_id"] != b["landmark_id"]:
                counts["landmark_mismatch"] += 1
                continue
            try:
                r4, r8 = int(a["rank_full"]), int(b["rank_full"])
                if min(r4, r8) < 1:
                    raise ValueError
            except (ValueError, TypeError):
                counts["invalid_rank"] += 1
                continue

            group = (
                "both_top1" if r4 == r8 == 1 else
                "L4_only" if r4 == 1 else
                "L8_only" if r8 == 1 else "neither_top1"
            )
            counts[group] += 1
            counts["L8_rank_up" if r8 < r4 else
                   "L8_rank_down" if r8 > r4 else "same_rank"] += 1

            if seed == review["model_seed"]:
                pool[group].append((query, a, b, r4, r8, group))

        n = sum(counts[group] for group in groups)
        if n == 0:
            raise RuntimeError(f"seed {seed}: 비교 가능한 질의 없음")

        up, same, down = (counts[k] for k in ("L8_rank_up", "same_rank", "L8_rank_down"))
        print(f"\nseed {seed} | 비교 {n:,}건 | L4에만 존재 {len(l4.keys()-l8.keys()):,}건"
              f" | L8에만 존재 {len(l8.keys()-l4.keys()):,}건")
        for group in groups:
            print(f"  {group:15s} {counts[group]:6,d} ({counts[group] / n:.2%})")
        print(f"  L8 순위 상승·동일·하락  {up:,} / {same:,} / {down:,}")
        summaries.append([
            seed, n, len(l4.keys()-l8.keys()), len(l8.keys()-l4.keys()),
            counts["invalid_or_duplicate"], counts["landmark_mismatch"], counts["invalid_rank"],
            *(counts[group] for group in groups), up, same, down,
        ])

    write_csv("summary.csv", [
        "seed", "paired_queries", "L4_only_query_ids", "L8_only_query_ids",
        "invalid_or_duplicate_ids", "landmark_mismatch", "invalid_rank",
        *groups, "L8_rank_up", "same_rank", "L8_rank_down",
    ], summaries)

    positives = defaultdict(list)
    for row in read_csv(data / "query/mml_query_satellite.csv"):
        positives[row["landmark_id"].strip()].extend(row["images"].split())

    def image_path(directory, image_id, suffix):
        if not re.fullmatch(r"[A-Za-z0-9_-]{3,128}", image_id):
            return None
        path = directory.joinpath(*image_id[:3], image_id + suffix)
        return path if path.is_file() else None

    def satellite(image_id):
        return (image_path(data / "query/satellite", image_id, ".png")
                or image_path(data / "index/satellite", image_id, ".png"))

    image_count = 0

    def figure(path, label):
        nonlocal image_count
        label = escape(label)
        if path is None:
            missing.add(label)
            return f"<figure>이미지 확인 필요<figcaption>{label}</figcaption></figure>"
        jpg = f"{image_count:04d}.jpg"
        with Image.open(path) as source:
            image = source.convert("RGB")
            image.thumbnail((280, 210))
            image.save(images / jpg, quality=86)
        image_count += 1
        return (f'<figure><img loading="lazy" src="images/{jpg}">'
                f"<figcaption>{label}</figcaption></figure>")

    rng = random.Random(review["sampling_seed"])
    sample = []
    for group in review["groups"]:
        rows = rng.sample(pool[group], min(review["samples_per_group"], len(pool[group])))
        sample.extend(rows)
        print(f"검토 표본 {group}: {len(rows)}건")
    rng.shuffle(sample)

    html = ["""<!doctype html><meta charset="utf-8">
    <title>SH-L4·SH-L8 검색 사례 검토</title>
    <style>
    body{font:16px system-ui;margin:2rem} section{border-top:1px solid #aaa;padding:1rem 0}
    .row{display:flex;flex-wrap:wrap;gap:.75rem} figure{margin:0;width:180px}
    img{width:100%;height:145px;object-fit:contain;background:#eee}
    figcaption{font-size:.85rem;overflow-wrap:anywhere}
    </style>
    <h1>SH-L4·SH-L8 검색 사례 검토</h1>
    <p>정답 위성은 해당 랜드마크의 대표 이미지 한 장이다.
    A·B의 모델명과 실제 정답 순위는 검토 후 review_key.csv에서 확인한다.</p>
    """]
    key, notes = [], []

    for i, (query, a, b, r4, r8, group) in enumerate(sample, 1):
        pair = [("L4", a), ("L8", b)]
        rng.shuffle(pair)
        ground = image_path(data / "query/ground", query, ".jpg")
        truth_id, truth = "", None
        for candidate in positives[a["landmark_id"].strip()]:
            truth = image_path(data / "query/satellite", candidate, ".png")
            if truth:
                truth_id = candidate
                break

        html.append(f"<section><h2>사례 {i:02d}</h2><div class='row'>")
        html.append(figure(ground, f"지상 질의 {query}"))
        html.append(figure(truth, f"정답 위성 예시 {truth_id or '(확인 필요)'}"))
        html.append("</div>")

        for alias, (_, row) in zip(("A", "B"), pair):
            html.append(f'<h3>{alias} · 상위 {review["top_k"]}개</h3><div class="row">')
            for pos, image_id in enumerate(row["top10_gallery_ids"].split()[:review["top_k"]], 1):
                html.append(figure(satellite(image_id), f"{alias} {pos}위 · {image_id}"))
            html.append("</div>")
        html.append("</section>")
        key.append([i, query, a["landmark_id"], truth_id, group, pair[0][0], pair[1][0], r4, r8])
        notes.append([i, "", "", ""])

    (out / "review.html").write_text("\n".join(html), encoding="utf-8")
    write_csv("review_key.csv", [
        "case", "query_image_id", "landmark_id", "example_positive_id",
        "group", "A_model", "B_model", "L4_rank_full", "L8_rank_full",
    ], key)
    write_csv("review_notes.csv", [
        "case", "similar_distractor_yes_no_unclear", "visible_clue", "notes",
    ], notes)
    (out / "missing_images.txt").write_text("\n".join(sorted(missing)), encoding="utf-8")

    bundle = shutil.make_archive(str(out), "zip", root_dir=out)
    print(f"\n이미지 경로 확인 필요: {len(missing)}건")
    return Path(bundle)
