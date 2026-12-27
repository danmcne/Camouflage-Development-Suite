"""Session 4: palette methods, and what predicted the kills (preliminary).

Per moth, from the logged scene and images (and the app's own logged scores, for comparison):
  colour    Lab distance between the moth's mean colour and the background's under it
            (actual spot, pattern = averaged over all spots, luck = actual - pattern),
            as in local_mismatch.py
  contrast  the moth's lightness spread (sd of L) minus the background's over a moth-sized
            disc: actual spot and averaged over all spots. Positive: busier than the
            background. Kill order uses its size, |excess|.
  coverage  share of the moth not at its base colour (bg_color_idx), from the moth image
  size      mean element scale setting, (scale_min + scale_max) / 2
  position  centre height (down = +), left-right, distance from the canvas centre
Kill order as in first_look.py: Spearman within generation, survivors tied last, null
from kills shuffled within generation.

The palette method is the same for every moth in a generation, so methods can only be
compared between runs: 2 runs per method here, one per background, in the same order
on both. Shuffling the method labels within background gives 4! x 4! = 576 labellings,
and only 16 of them for "histogram peaks against the rest", so no p below 1/16.

    python analysis/palette_methods.py FILE[:SKIP,...] ...
    e.g. first.jsonl:1 second.jsonl   (SKIP: run numbers from 0)
"""
import itertools, math, sys
import cv2
import numpy as np
from load import label
from features import lab
from moths import FEATS, SHORT, combined_rho, corr, evolved, joint_fit, load_rows

runs, rows = load_rows(sys.argv[1:])
assert all(g["extraction"]["colors"] == g["palette"] for run, _ in runs for g in run), "palette edited after extraction"
methods = list(dict.fromkeys(r["method"] for r in rows)); bgs = list(dict.fromkeys(r["bg"] for r in rows))

# ---- 1. between runs (descriptive; method order is the same on both backgrounds)
def lab_hex(h):
    return cv2.cvtColor(np.uint8([[[int(h[i:i + 2], 16) for i in (1, 3, 5)]]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)


DELAY, BREAK = 15, 600      # s before the first kill: a slow start; beyond BREAK, a break
print("Per run: starting point and slow starts")
print("  start: Lab distance from the background's average colour to the base colour most of")
print("  generation 0 used (the hint's index; palette order is arbitrary for kmeans and perceptual),")
print(f"  and to the nearest palette colour. Slow: generations whose first kill came after {DELAY} s")
slow = {}
for k, (run, scenes) in enumerate(runs):
    g0 = run[0]; sc = scenes[g0["clicks"][0]["scene"]]
    bmean = lab(sc["background"]).reshape(-1, 3).mean(0)
    idx = max(set(m["params"]["bg_color_idx"] for m in g0["moths"]),
              key=[m["params"]["bg_color_idx"] for m in g0["moths"]].count)
    d = [float(np.linalg.norm(lab_hex(h) - bmean)) for h in g0["palette"]]
    firsts = [min(g["killed"].values()) for g in run if g["killed"]]
    slow[k] = sum(DELAY < f < BREAK for f in firsts)
    print(f"  {g0['extraction']['method']:16s} {SHORT.get(label(run)[0], label(run)[0]):11s} start {d[idx]:5.1f}"
          f"  nearest {min(d):5.1f}  slow {slow[k]}/{len(firsts)}  breaks {sum(f >= BREAK for f in firsts)}")

nkill = {(k, g["gen"]): len(g["killed"]) for k, (run, _) in enumerate(runs) for g in run}


def gen_mean(gid, key):
    if key == "kills": return nkill[gid]
    return np.mean([r["f"][key] for r in rows if r["gid"] == gid])


print("\nPer method, mean of its 2 runs, generations 0-5. kills; colour: pattern colour mismatch;")
print("contrast: pattern excess lightness spread (- = flatter than the background); coverage: share")
print("of the moth off its base colour")
for key in ("kills", "colour_pattern", "contrast_pattern", "coverage"):
    print(f"  {key}")
    for m in methods:
        ks = sorted({r["run"] for r in rows if r["method"] == m})
        vals = [np.mean([gen_mean((k, gn), key) for k in ks]) for gn in range(6)]
        print(f"    {m:16s}" + "".join(f"{v:7.2f}" for v in vals))

# exact test: histogram peaks against the rest, method labels shuffled within background
runs_by_bg = {b: sorted({r["run"] for r in rows if r["bg"] == b}) for b in bgs}
meth_of = {r["run"]: r["method"] for r in rows}
labellings = list(itertools.product(*[runs_by_bg[b] for b in bgs]))      # which run is "histogram peaks"
actual = tuple(next(k for k in runs_by_bg[b] if meth_of[k] == "histogram_peaks") for b in bgs)


def hist_gap(stat):
    """stat(run) -> number. Returns (histogram peaks minus the rest, p over the labellings)."""
    def gap(choice):
        return np.mean([stat(k) for k in choice]) - np.mean([stat(k) for b in bgs for k in runs_by_bg[b] if k not in choice])
    obs = gap(actual)
    return obs, np.mean([abs(gap(c)) >= abs(obs) - 1e-12 for c in labellings])


print(f"\nHistogram peaks minus the other three; p over the {len(labellings)} within-background labellings")
o, p = hist_gap(lambda k: slow[k]); print(f"  slow starts per run       {o:+6.2f}   p {p:.2f}")
for key in ("colour_pattern", "contrast_pattern", "coverage"):
    for gens in ((0, 1), (4, 5)):
        o, p = hist_gap(lambda k: np.mean([gen_mean((k, g), key) for g in gens]))
        print(f"  {key:17s} gens {gens[0]}-{gens[1]} {o:+6.2f}   p {p:.2f}")

# ---- 2. kill order within generation (the strong design)
feats = {n: FEATS[n] for n in FEATS if n != "rim cuts few lines"}          # the measures of session 4
print(f"\nKill order within generation, {len({r['gid'] for r in rows})} generations; + = higher value found later")
print("(mismatches negated: + = less mismatch found later). ± = 95% shuffled-kill band; * beyond the")
print(f"band corrected for the {len(feats)} features (Bonferroni)")
for who, keep in [("all moths", lambda r: True), ("without random newcomers", evolved)]:
    print(f"  {who}:")
    for name, fn in feats.items():
        obs, null = corr(rows, lambda r: fn(r["f"]), keep)
        b95, bb = np.quantile(np.abs(null), .95), np.quantile(np.abs(null), 1 - .05 / len(feats))
        print(f"    {name:22s} {obs:+.2f} ±{b95:.2f}{' *' if abs(obs) > bb else ''}")
print("  without random newcomers, by background:")
for name, fn in feats.items():
    print(f"    {name:22s}" + "".join(f" {b} {corr(rows, lambda r: fn(r['f']), evolved, lambda r: r['bg'] == b)[0]:+.2f}"
                                    for b in bgs))

print("  joint fits, without random newcomers (within-generation ranks; standardised coefficients;")
print("  p from kills shuffled within generation):")
joint_fit(rows, ["colour (actual)", "|contrast| (actual)", "coverage", "size"])
print("  the app's colour score with the image features:")
joint_fit(rows, ["logged color", "colour (actual)", "|contrast| (actual)", "coverage"])

print("\nOut of sample (weights from the other 7 runs), without random newcomers; only measures an")
print("automatic score could use, so pattern versions, not where the moth landed:")
base_names = ["logged color"]; full_names = ["logged color", "colour (pattern)", "|contrast| (pattern)", "coverage"]
for names in (base_names, ["logged total"], ["logged color", "colour (pattern)"], full_names):
    _, _, (obs, null) = combined_rho(rows, names)
    print(f"  {' + '.join(names):62s} {obs:+.2f} ±{np.quantile(np.abs(null), .95):.2f}")
base, run_id, _ = combined_rho(rows, base_names); full = combined_rho(rows, full_names)[0]
diff = full - base; rng = np.random.default_rng(1)
boot = [np.mean(np.concatenate([diff[run_id == k] for k in rng.integers(0, len(runs), len(runs))])) for _ in range(5000)]
print(f"  gain of the last over the app's colour score: {diff.mean():+.2f}, 95% interval resampling runs "
      f"{np.quantile(boot, .025):+.2f} to {np.quantile(boot, .975):+.2f}; better in {(diff > 0).sum()}/{len(diff)} generations")
# placebo: the same model with contrast and coverage replaced by random numbers
for r in rows:
    r["f"]["noise1"], r["f"]["noise2"] = rng.random(), rng.random()
FEATS["noise1"], FEATS["noise2"] = (lambda f: f["noise1"]), (lambda f: f["noise2"])
plac = []
for _ in range(20):
    for r in rows:
        r["f"]["noise1"], r["f"]["noise2"] = rng.random(), rng.random()
    plac.append(np.mean(combined_rho(rows, ["logged color", "colour (pattern)", "noise1", "noise2"])[0] - base))
print(f"  placebo (random numbers for contrast and coverage), 20 draws: gain {np.mean(plac):+.2f}, "
      f"largest {max(plac):+.2f}")

# ---- 3. random newcomers against evolved moths, generations 1+, by method
print("\nShare killed, generations 1+: random newcomers vs evolved (carried + children)")
for m in methods + ["all"]:
    rs = [r for r in rows if r["gen"] > 0 and (m == "all" or r["method"] == m)]
    imm = [math.isfinite(r["late"]) for r in rs if r["origin"] == "immigrant"]
    evo = [math.isfinite(r["late"]) for r in rs if r["origin"] != "immigrant"]
    print(f"  {m:16s} newcomers {sum(imm)}/{len(imm)} = {np.mean(imm):.2f}   evolved {sum(evo)}/{len(evo)} = {np.mean(evo):.2f}")
