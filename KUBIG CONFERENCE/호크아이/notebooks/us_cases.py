"""US test case sheets: which photos each model finds or misses (exploratory draft, not a report source).

Reads test/ranks.csv of the six 3-seed models. found = rank_full 1 in all 3 seeds, missed = never 1.
"""
import os
import numpy as np, pandas as pd, yaml
from PIL import Image, ImageDraw, ImageFont
P = yaml.safe_load(open("configs/paths.yaml", encoding="utf-8"))   # run from the repo root
R, D = P["output_dir"], P["data_root"]
O = os.path.join(P["analysis_dir"], "cases_us")
os.makedirs(O, exist_ok=True)
N3 = {"E0": "e0_shared_g0s0", "SH-L4": "exp1_shared_g4s4",
      "SH-L8": "exp1_shared_g8s8", "SP-L4": "exp2_separate_g4s4",
      "G2S4": "exp3_separate_g2s4", "G4S2": "exp3_separate_g4s2"}
T = {}
for m, n in N3.items():
    rs = [f"{n}_seed{s}" for s in (427, 428, 429)]
    if m == "SH-L4":
        rs[0] = "lrsweep_shared_g4s4_lr3e-5_seed427"
    T[m] = [pd.read_csv(f"{R}/{r}/test/ranks.csv", dtype={"query_image_id": str}) for r in rs]
base = T["E0"][0]
assert all((t.query_image_id == base.query_image_id).all() for ts in T.values() for t in ts)
K = {m: np.stack([t.rank_full for t in ts]) for m, ts in T.items()}
q = pd.read_csv(f"{D}/query/mml_query_satellite.csv", dtype=str)
sat = {int(a): b.split()[-1] for a, b in zip(q.landmark_id, q.images)}
A = np.concatenate(list(K.values()))
one = {m: (k == 1).all(0) for m, k in K.items()}
no = {m: (k > 1).all(0) for m, k in K.items()}
tm = [m for m in K if m != "E0"]
one["trained"] = np.all([one[m] for m in tm], axis=0)
no["trained"] = np.all([no[m] for m in tm], axis=0)
G = {"all_found": ((A == 1).all(0), "SH-L8"), "all_missed": ((A > 1000).all(0), "SH-L8")}
for g, a, b in (("exp0", "trained", "E0"), ("exp1", "SH-L8", "SH-L4"),
                ("exp2", "SP-L4", "SH-L4"), ("exp3", "G2S4", "G4S2")):
    for x, y in ((a, b), (b, a)):
        G[f"{g}_{x}_only"] = (one[x] & no[y], "SH-L8" if y == "trained" else y)
lid = base.landmark_id.to_numpy()
L = pd.DataFrame({m: (k == 1).mean(0) * 100 for m, k in K.items()}).groupby(lid).mean().round(1)
L.insert(0, "n_photos", pd.Series(lid).value_counts())
L.sort_values("SH-L8", ascending=False).to_csv(f"{O}/landmarks.csv")
for g, (m, _) in G.items():
    print(f"{g:20} photos {int(m.sum()):5d} landmarks {len(set(lid[m])):4d}")
def path(kind, i):
    e = ".jpg" if kind == "ground" else ".png"
    for part in ("query", "index"):
        p = f"{D}/{part}/{kind}/{i[0]}/{i[1]}/{i[2]}/{i}{e}"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(i)
F = ImageFont.load_default(size=15)
W, N = 300, 6
rng, log = np.random.default_rng(20261227), []
for g, (m, who) in G.items():
    idx, seen, pick = rng.permutation(np.flatnonzero(m)), set(), []
    for i in idx:
        if lid[i] not in seen and len(pick) < N:
            seen.add(lid[i]); pick.append(int(i))
    im = Image.new("RGB", (W * 3 + 20, (W + 48) * len(pick) + 26), "white")
    d = ImageDraw.Draw(im)
    d.text((5, 4), f"{g}:  ground  |  correct satellite  |  top-1 of {who} (seed 427)", "black", F)
    for r, i in enumerate(pick):
        y = 26 + r * (W + 48)
        qid = base.query_image_id[i]
        top = T[who][0].top10_gallery_ids[i].split()[0]
        for c, (k, x) in enumerate((("ground", qid), ("satellite", sat[lid[i]]), ("satellite", top))):
            a = Image.open(path(k, x)).convert("RGB").resize((W, W))
            im.paste(a, (c * (W + 10), y))
        t = "  ".join(f"{n} {int(np.median(K[n][:, i]))}" for n in K)
        d.text((5, y + W + 3), f"landmark {lid[i]}  photo {qid}", "black", F)
        d.text((5, y + W + 22), "median rank  " + t, "black", F)
        log.append((g, lid[i], qid, sat[lid[i]], top, t))
    im.save(f"{O}/cases_{g}.jpg", quality=88)
pd.DataFrame(log, columns=["group", "landmark", "photo", "correct", "top1", "ranks"]
             ).to_csv(f"{O}/cases.csv", index=False)
print("DONE", O)
