"""How well could any score of the pattern alone predict the kills? (preliminary)

Identical moths (same image) often share a generation. If the pattern decided everything they
would be killed together; how far apart they are shows how much is down to where they landed,
search order and chance. The share of the kill-order variance that identical moths agree on is
the most a pattern-only score can explain; its square root is the highest correlation it can
reach. Evolved moths only. Finding one copy may help find the other, which would put the limit
too high. Needs logged origins (session 3 onward).

    python analysis/twin_limit.py FILE[:SKIP,...] ...
"""
import math, sys
import numpy as np
from load import load, label, ranks


def pattern_share(gens):
    """gens: (late, image ids) per generation. 1 - mean variance among copies of one image, with
    kill order ranked and scaled to variance 1 within each generation."""
    within = []
    for late, images in gens:
        r = ranks(late)
        z = (r - r.mean()) / (r.std(ddof=1) or 1)
        for im in set(images):
            v = z[[i for i, x in enumerate(images) if x == im]]
            if len(v) > 1:
                within.append(v.var(ddof=1))
    return 1 - float(np.mean(within))


if __name__ == "__main__":
    by = {}
    for arg in sys.argv[1:]:
        name, _, skip = arg.partition(":")
        for k, run in enumerate(load(name)):
            if str(k) in skip.split(","):
                continue
            for g in run:
                idx = [i for i, m in enumerate(g["moths"]) if m["origin"] != "immigrant"]
                images = [g["moths"][i]["image"] for i in idx]
                if len(set(images)) < len(images):
                    by.setdefault(label(run)[1], []).append(([g["late"][i] for i in idx], images))
    rng = np.random.default_rng(0); root = lambda v: math.sqrt(max(v, 0))
    for gn, gens in by.items():
        boot = [pattern_share([gens[i] for i in rng.integers(0, len(gens), len(gens))]) for _ in range(1000)]
        null = [pattern_share([(rng.permutation(l), im) for l, im in gens]) for _ in range(300)]
        s = pattern_share(gens); lo, hi = np.quantile(boot, [.025, .975])
        print(f"{gn:17s} {len(gens):3d} generations with copies: share {s:+.2f} (shuffled {np.mean(null):+.2f}); "
              f"highest possible correlation {root(s):.2f}, 95% {root(lo):.2f} to {root(hi):.2f}")
