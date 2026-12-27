"""First look at one session (preliminary; step 4 replaces it).

Per run: generations, kills and seconds per generation, first and last kill.
Survival by origin (random newcomers vs evolved moths) in generations 1+.
Each logged score against kill order: Spearman within generation (survivors tied
last), averaged, with a null from kills shuffled within generation; overall and
by background, generator and generation number.

    python analysis/first_look.py <file in kill_log/>
"""
import sys
from collections import defaultdict
import numpy as np
from load import load, label, rho_null

runs = load(sys.argv[1])
rng = np.random.default_rng(0)


def origin(g, m, prev_imgs):
    return m.get("origin") or ("carried" if m["image"] in prev_imgs else "new")


print(f"{'run':>3} {'background':14s} {'generator':17s} gens kills/gen s/gen first_kill last_kill")
gens = []                                    # (run, background, generator, generation)
for k, run in enumerate(runs):
    bg, gn = label(run)
    t0 = [g["time"] for g in run]
    secs = np.diff([np.datetime64(t) for t in t0]).astype(float)
    kills = [len(g["killed"]) for g in run]
    first = [min(g["killed"].values()) for g in run if g["killed"]]
    last = [max(g["killed"].values()) for g in run if g["killed"]]
    print(f"{k:3d} {bg:14s} {gn:17s} {len(run):4d} {np.mean(kills):9.1f} {np.mean(secs) if len(secs) else np.nan:5.0f}"
          f" {np.median(first):10.1f} {np.median(last):9.1f}")
    gens += [(k, bg, gn, g) for g in run]

# survival by origin, generations 1+ (kill status shuffled within generation for the null)
tally = defaultdict(lambda: [0, 0])
stat_data = []
for k, run in enumerate(runs):
    prev = set()
    for g in run:
        orig = [origin(g, m, prev) for m in g["moths"]]
        dead = np.array([i in g["killed"] for i in range(len(orig))])
        if g["gen"] > 0:
            for o, d in zip(orig, dead):
                tally[o][0] += d; tally[o][1] += 1
            stat_data.append((np.array([o == "immigrant" for o in orig]), dead))
        prev = {g["moths"][i]["image"] for i in (g["kept"] or [])}
print("\nkilled, generations 1+:", ", ".join(f"{o} {d}/{n} ({d/n:.0%})" for o, (d, n) in sorted(tally.items())))
if any(imm.any() for imm, _ in stat_data):
    def gap(rows):
        di = sum(d[imm].sum() for imm, d in rows); ni = sum(imm.sum() for imm, _ in rows)
        de = sum(d[~imm].sum() for imm, d in rows); ne = sum((~imm).sum() for imm, _ in rows)
        return di / ni - de / ne
    obs = gap(stat_data)
    null = [gap([(imm, rng.permutation(d)) for imm, d in stat_data]) for _ in range(2000)]
    print(f"immigrants minus evolved moths, share killed: {obs:+.2f}  (shuffled: 95% within ±{np.quantile(np.abs(null), .95):.2f})")

groups = [("all", lambda b, gn, g: True)]
groups += [(f"bg {b}", (lambda b: lambda bb, gn, g: bb == b)(b)) for b in dict.fromkeys(x[1] for x in gens)]
groups += [(f"style {n}", (lambda n: lambda bb, gn, g: gn == n)(n)) for n in dict.fromkeys(x[2] for x in gens)]
groups += [(f"generation {i}", (lambda i: lambda bb, gn, g: g["gen"] == i)(i)) for i in sorted({x[3]["gen"] for x in gens})]
keys = list(gens[0][3]["moths"][0]["scores"])


def table(keep_moth):
    print(f"{'':26s} n  " + "  ".join(f"{k:>16s}" for k in keys))
    for name, keep in groups:
        sel = [g for _, b, gn, g in gens if keep(b, gn, g)]
        row = []
        for key in keys:
            pairs = []
            for g in sel:
                idx = [i for i, m in enumerate(g["moths"]) if keep_moth(m)]
                pairs.append(([g["moths"][i]["scores"][key] for i in idx], [g["late"][i] for i in idx]))
            obs, null = rho_null(pairs)
            p = float((np.abs(null) >= abs(obs)).mean())
            row.append(f"{obs:+.2f} ±{np.quantile(np.abs(null), .95):.2f}{'*' if p < .05 else ' '}")
        print(f"  {name:24s} {len(sel):2d}  " + "  ".join(f"{c:>16s}" for c in row))
    print("  (± = 95% band of the shuffled-kill null; * = outside it)")


print("\nscore vs. how late a moth was killed (survivors latest); + means the score predicts the kills")
table(lambda m: True)
if any(m.get("origin") == "immigrant" for *_, g in gens for m in g["moths"]):
    print("\nthe same without the random newcomers (immigrants)")
    table(lambda m: m.get("origin") != "immigrant")
