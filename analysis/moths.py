"""One row per moth from kill-log sessions, and the kill-order tests the analyses share.

load_rows(args): each arg is "FILE[:SKIP,...]", a file in kill_log/ and the run numbers
(from 0) to leave out. Returns runs, a list of (run, scenes), and rows, one per moth:
run, generator, method, bg, gen, gid = (run, gen), moth, origin, late, and f, its measures:
those of features.py, coverage (if the palette was logged), element size (Collage)
and the app's logged scores ("logged color", ...).

FEATS maps a name to a score signed so that + means "found later" if the measure helps
(mismatches are negated). Kill order as in first_look.py: Spearman within generation,
survivors tied last, null from kills shuffled within generation.
"""
import json, os
import cv2
import numpy as np
from load import LOG, load, label, ranks, rho_null
from features import coverage, lab, moth_features

SHORT = {"multispectrial-camouflage-visual-test-made-to-order-for-us-v0-m7l9jaubkdi71": "understory",
         "stone-wall-mallorca": "stone wall", "mixed-forest-crop": "mixed forest",
         "snow-forest-crop": "snowy forest"}

FEATS = {"colour (actual)": lambda f: -f["colour"], "colour (pattern)": lambda f: -f["colour_pattern"],
         "colour (luck)": lambda f: -f["colour_luck"], "|contrast| (actual)": lambda f: -abs(f["contrast"]),
         "|contrast| (pattern)": lambda f: -abs(f["contrast_pattern"]), "coverage": lambda f: f["coverage"],
         "size": lambda f: f["size"], "lower on screen": lambda f: f["y"], "further right": lambda f: f["x"],
         "away from centre": lambda f: f["centre"], **{"logged " + n: (lambda n: lambda f: f["logged " + n])(n)
                                                       for n in ("color", "texture", "disruption", "total")},
         "rim cuts few lines": lambda f: -f["rim"]}

evolved = lambda r: r["origin"] != "immigrant"


def load_rows(args):
    runs = []
    for arg in args:
        name, _, skip = arg.partition(":")
        skip = {int(i) for i in skip.split(",") if i}
        scenes = {}
        for line in open(os.path.join(LOG, name)):
            r = json.loads(line)
            if r["type"] == "scene":
                scenes[r["id"]] = r
        for i, run in enumerate(load(name)):
            if i not in skip:
                runs.append((run, scenes))
    rows = []
    for k, (run, scenes) in enumerate(runs):
        bg = SHORT.get(label(run)[0], label(run)[0])
        method = (run[0].get("extraction") or {}).get("method")       # None in sessions 1-3
        for g in run:
            sc = scenes[g["clicks"][0]["scene"]]          # the layout as first shown
            feats = moth_features(lab(sc["id"]), lab(sc["background"]), sc["rects"])
            for i, (m, f) in enumerate(zip(g["moths"], feats)):
                p = m["params"]
                if "bg_color_idx" in p and "palette" in g:            # no palette in sessions 1-3
                    f["coverage"] = coverage(cv2.imread(os.path.join(LOG, "images", m["image"] + ".png")),
                                             g["palette"][p["bg_color_idx"]])
                if "scale_min" in p:
                    f["size"] = (p["scale_min"] + p["scale_max"]) / 2
                f.update({"logged " + n: v for n, v in m["scores"].items()})
                rows.append(dict(run=k, generator=m["gen_name"], method=method, bg=bg, gen=g["gen"],
                                 gid=(k, g["gen"]), moth=i, origin=m["origin"], late=g["late"][i], f=f))
    return runs, rows


def groups(rows, keep, sel=lambda r: True):
    """Moths of each generation that pass keep and sel, in generation order (3 or more)."""
    by = {}
    for r in rows:
        if keep(r) and sel(r):
            by.setdefault(r["gid"], []).append(r)
    return [rs for rs in by.values() if len(rs) > 2]


def corr(rows, score, keep=evolved, sel=lambda r: True):
    """Mean within-generation Spearman of score(row) with lateness, and its shuffled null."""
    return rho_null([([score(r) for r in rs], [r["late"] for r in rs]) for rs in groups(rows, keep, sel)])


def joint_fit(rows, names, keep=evolved, P=5000):
    """Print standardised coefficients of within-generation ranks fitted jointly to lateness."""
    X, Y = [], []
    for rs in groups(rows, keep):
        X.append(np.column_stack([ranks([FEATS[n](r["f"]) for r in rs]) for n in names]))
        Y.append(ranks([r["late"] for r in rs]))
    Xc = np.vstack([x - x.mean(0) for x in X]); Xc /= Xc.std(0)

    def fit(Ys):
        y = np.concatenate([v - v.mean() for v in Ys])
        return np.linalg.lstsq(Xc, y / y.std(), rcond=None)[0]

    rng = np.random.default_rng(0); obs = fit(Y)
    null = np.array([fit([rng.permutation(y) for y in Y]) for _ in range(P)])
    for j, name in enumerate(names):
        print(f"    {name:22s} {obs[j]:+.2f}  p {np.mean(np.abs(null[:, j]) >= abs(obs[j])):.4f}")
    C = np.corrcoef(Xc.T)
    print("    correlations: " + "  ".join(f"{a}~{b} {C[i, j]:+.2f}" for i, a in enumerate(names)
                                         for j, b in enumerate(names) if i < j))


def rank_score(rs, weights):
    """Weighted sum of the moths' within-generation ranks on each named measure."""
    return sum(w * (ranks([FEATS[n](r["f"]) for r in rs]) - (len(rs) - 1) / 2) for n, w in weights.items())


def combined_rho(rows, names, keep=evolved):
    """Out of sample: weights fitted on the other runs, kill order predicted on each held-out
    run. Returns per-generation correlations, their run numbers, and (mean, shuffled null)."""
    pairs = []
    for k in sorted({r["run"] for r in rows}):
        fit_on, held = groups(rows, keep, lambda r: r["run"] != k), groups(rows, keep, lambda r: r["run"] == k)
        X = np.vstack([np.column_stack([ranks([FEATS[n](r["f"]) for r in rs]) for n in names]) - (len(rs) - 1) / 2
                       for rs in fit_on])
        y = np.concatenate([ranks([r["late"] for r in rs]) - (len(rs) - 1) / 2 for rs in fit_on])
        w = dict(zip(names, np.linalg.lstsq(X, y, rcond=None)[0]))
        pairs += [(rank_score(rs, w), ranks([r["late"] for r in rs]), k) for rs in held]
    per_gen = np.array([rho_null([(x, y)], P=1)[0] for x, y, _ in pairs])
    return per_gen, np.array([k for *_, k in pairs]), rho_null([(x, y) for x, y, _ in pairs])
