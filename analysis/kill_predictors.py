"""What predicted the kills, run by run, and the predictions frozen from session 4 (preliminary).

Measures and kill order as in moths.py; "evolved" = all but the random newcomers.
Frozen before session 5 (ROADMAP, "Session 4"):
  1. on Collage runs, FROZEN (weights fitted on all of session 4, applied to within-generation
     ranks) predicts kill order better than the app's colour score alone;
  2. on other generators, lightness-spread match adds to the app's colour score.
The rim measure tests the user's remark that moths whose circle cuts across trees stand out
(then "rim cuts few lines" would be +). Session 3 onward: earlier logs lack origins.

    python analysis/kill_predictors.py FILE[:SKIP,...] ...
"""
import math, sys
import numpy as np
from load import rho_null
from moths import FEATS, corr, evolved, groups, joint_fit, load_rows, rank_score

FROZEN = {"logged color": 0.295, "colour (pattern)": 0.287, "|contrast| (pattern)": 0.156, "coverage": 0.261}

runs, rows = load_rows(sys.argv[1:])
ks = sorted({r["run"] for r in rows})
name = {k: next(f"{r['bg']}, {r['generator']}" for r in rows if r["run"] == k) for k in ks}

print("Runs (share killed in generations 1+: random newcomers, evolved moths)")
for k in ks:
    run = runs[k][0]
    rs = [r for r in rows if r["run"] == k and r["gen"] > 0]
    imm = [math.isfinite(r["late"]) for r in rs if not evolved(r)]
    evo = [math.isfinite(r["late"]) for r in rs if evolved(r)]
    print(f"  {k} {name[k]:32s} gens {len(run)}  kills/gen {np.mean([len(g['killed']) for g in run]):4.1f}"
          f"  newcomers {sum(imm)}/{len(imm)}  evolved {sum(evo)}/{len(evo)}")


def has(n):
    def ok(r):
        try: FEATS[n](r["f"]); return True
        except KeyError: return False
    return ok


print("\nKill order within generation, evolved moths; + = higher value found later (mismatches")
print("negated). ± = 95% shuffled-kill band for all runs together; then each run")
print(f"  {'':22s} {'all':>11s}" + "".join(f"{k:>7d}" for k in ks))
for n, fn in FEATS.items():
    if not any(map(has(n), rows)):
        continue
    obs, null = corr(rows, lambda r: fn(r["f"]), evolved, has(n))
    cells = "".join(f"{corr(rows, lambda r: fn(r['f']), evolved, lambda r: r['run'] == k and has(n)(r))[0]:+7.2f}"
                    if has(n)(next(r for r in rows if r["run"] == k)) else f"{'-':>7s}" for k in ks)
    print(f"  {n:22s} {obs:+.2f} ±{np.quantile(np.abs(null), .95):.2f}" + cells)

# ---- frozen prediction 1: Collage
print("\nPrediction 1, Collage runs, evolved moths: frozen combined score against the app's colour score")
col = [r for r in rows if r["generator"] == "Collage" and has("coverage")(r)]
if not col:
    sys.exit("  no Collage runs with a logged palette")
gs = groups(col, evolved)
late = [[r["late"] for r in rs] for rs in gs]
frozen = [rank_score(rs, FROZEN) for rs in gs]
colour = [[FEATS["logged color"](r["f"]) for r in rs] for rs in gs]
for label_, xs in (("frozen combined score", frozen), ("app's colour score", colour)):
    obs, null = rho_null(list(zip(xs, late)))
    print(f"  {label_:22s} {obs:+.2f} ±{np.quantile(np.abs(null), .95):.2f}"
          + "".join(f"   run {k} {rho_null([(x, y) for x, y, rs in zip(xs, late, gs) if rs[0]['run'] == k])[0]:+.2f}"
                    for k in sorted({r['run'] for r in col})))
d = np.array([rho_null([(a, y)], P=1)[0] - rho_null([(b, y)], P=1)[0] for a, b, y in zip(frozen, colour, late)])
rng = np.random.default_rng(0)
flips = np.abs((rng.choice([-1, 1], (20000, len(d))) * d).mean(1))
print(f"  difference {d.mean():+.2f}; better in {(d > 0).sum()}/{len(d)} generations, worse in {(d < 0).sum()};"
      f" p {np.mean(flips >= abs(d.mean()) - 1e-12):.3f} (signs of the per-generation differences flipped)")

# ---- frozen prediction 2: other generators
for gen in sorted({r["generator"] for r in rows} - {"Collage"}):
    print(f"\nPrediction 2, {gen} runs, evolved moths: lightness-spread match beside the app's colour score")
    joint_fit([r for r in rows if r["generator"] == gen], ["logged color", "|contrast| (pattern)"])

# ---- where the moth landed
print("\nWhere the moth landed, all runs, evolved moths (joint fit):")
joint_fit(rows, ["colour (actual)", "|contrast| (actual)", "rim cuts few lines", "lower on screen"])
