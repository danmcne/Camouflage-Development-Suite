"""Per-generation match of the total score with kill order, with and without moths
carried over from the previous generation, and the number of distinct seeds.
Preliminary; step 4 replaces it.

    python analysis/per_generation.py <file in kill_log/> [...]
"""
import sys
import numpy as np
from load import load, label, ranks


def rho(a, b):
    a, b = ranks(a), ranks(b)
    return 0.0 if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


for f in sys.argv[1:]:
    for k, run in enumerate(load(f)):
        print(f"\n{f} run {k} ({', '.join(label(run))}): per generation rho(total), "
              "all moths / without carried-over; distinct seeds")
        prev = set(); allr = []; newr = []
        for g in run:
            n = len(g["moths"])
            tot = [m["scores"]["total"] for m in g["moths"]]
            imgs = [m["image"] for m in g["moths"]]
            new = [i for i in range(n) if g["moths"][i].get("origin", "carried" if imgs[i] in prev else "new") != "carried"]
            r_all = rho(tot, g["late"]); r_new = rho([tot[i] for i in new], [g["late"][i] for i in new])
            seeds = len({m["params"].get("seed") for m in g["moths"]})
            allr.append(r_all); newr.append((r_new, len(new)))
            print(f"  gen {g['gen']}: {r_all:+.2f} / {r_new:+.2f} (n={len(new)})   seeds {seeds:2d}/{n}")
            prev = {imgs[i] for i in (g["kept"] or [])}
        w = sum(k for _, k in newr[1:])
        if w:
            print(f"  mean over gens 1+: all {np.mean(allr[1:]):+.2f}, "
                  f"without carried-over {sum(r * k for r, k in newr[1:]) / w:+.2f}")
