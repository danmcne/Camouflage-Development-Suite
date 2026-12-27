"""Local mismatch against kill order (preliminary; feeds step 4).

For each moth, the Lab colour distance between its mean colour and the mean colour
of the background it covered, from the logged scene and background images:
  actual   where the moth was placed
  pattern  averaged over every spot the moth could have been placed (a property of
           the pattern and the background alone, usable for automatic scoring)
  luck     actual minus pattern: how well the spot it landed on happened to suit it
Each is correlated with kill order as in first_look.py (negated: less mismatch
should mean found later). The logged colour score is shown for comparison.
Takes about a minute and a half for a 72-generation session.

    python analysis/local_mismatch.py <file in kill_log/>
"""
import json, os, sys
import cv2
import numpy as np
from load import LOG, load, label, ranks, rho_null

name = sys.argv[1]
scenes = {}
for line in open(os.path.join(LOG, name)):
    r = json.loads(line)
    if r["type"] == "scene":
        scenes[r["id"]] = r


def lab(image_id):
    return cv2.cvtColor(cv2.imread(os.path.join(LOG, "images", image_id + ".png")),
                        cv2.COLOR_BGR2LAB).astype(np.float32)


rows = []                                   # (background, generator, generation, features)
for run in load(name):
    bg, gn = label(run)
    for g in run:
        sc = scenes[g["clicks"][0]["scene"]]        # the layout as first shown
        if sc.get("shape") != "disc":
            sys.exit("square moths (session 1): not handled")
        S, B = lab(sc["id"]), lab(sc["background"])
        H, W = S.shape[:2]; yy, xx = np.mgrid[:H, :W]
        s = sc["rects"][0][2]
        k = np.zeros((s, s), np.float32); cv2.circle(k, (s // 2, s // 2), s // 2 - 2, 1, -1); k /= k.sum()
        mean_map = np.stack([cv2.filter2D(B[..., c], -1, k, borderType=cv2.BORDER_REFLECT)
                             for c in range(3)], -1)
        spots = mean_map[s // 2: H - s // 2, s // 2: W - s // 2].reshape(-1, 3)[::7]
        f = {"actual": [], "pattern": [], "luck": []}
        for x, y, s_ in sc["rects"]:                 # rect i is moth i
            disc = np.hypot(xx - (x + s_ / 2 - .5), yy - (y + s_ / 2 - .5)) < s_ / 2 - 1.5
            m = S[disc].mean(0)
            act = float(np.linalg.norm(m - B[disc].mean(0)))
            exp = float(np.linalg.norm(spots - m, axis=1).mean())
            f["actual"].append(act); f["pattern"].append(exp); f["luck"].append(act - exp)
        rows.append((bg, gn, g, f))


def corr(sel, score, keep):
    pairs = []
    for bg, gn, g, f in sel:
        idx = [i for i, m in enumerate(g["moths"]) if keep(m)]
        pairs.append(([score(g, f, i) for i in idx], [g["late"][i] for i in idx]))
    obs, null = rho_null(pairs)
    return f"{obs:+.2f} ±{np.quantile(np.abs(null), .95):.2f}"


scores = {"actual": lambda g, f, i: -f["actual"][i], "pattern": lambda g, f, i: -f["pattern"][i],
          "luck": lambda g, f, i: -f["luck"][i], "colour score": lambda g, f, i: g["moths"][i]["scores"]["color"]}
evolved = lambda m: m.get("origin") != "immigrant"
print("local mismatch vs. kill order; + means less mismatch = found later (± = 95% shuffled-kill band)")
for who, keep in [("all moths", lambda m: True), ("without random newcomers", evolved)]:
    print(f"  {who}: " + "   ".join(f"{k} {corr(rows, s, keep)}" for k, s in scores.items()))
pat = [np.corrcoef(ranks([-v for v in f["pattern"]]), ranks([m["scores"]["color"] for m in g["moths"]]))[0, 1]
       for _, _, g, f in rows]
print(f"  rank correlation within generation, pattern part vs colour score: {np.nanmean(pat):+.2f}")
print("without random newcomers, by background and by generator:")
for lab_, sel in ([(b, [r for r in rows if r[0] == b]) for b in dict.fromkeys(r[0] for r in rows)] +
                  [(n, [r for r in rows if r[1] == n]) for n in dict.fromkeys(r[1] for r in rows)]):
    print(f"  {lab_:20s} " + "   ".join(f"{k} {corr(sel, s, evolved)}" for k, s in scores.items()))
