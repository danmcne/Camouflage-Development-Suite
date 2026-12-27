"""Read a kill-log session as runs of generations.

Records come in file order: a generation, then its scene, click and selection
records. A run is the stretch of generations from one generation 0 (Seed & Run)
to the next, so one background and one generator. Sessions 1 and 2 are one run
each; session 3 has twelve, all starting again at generation 0, which is why
generations cannot be keyed by number.

Each generation is its log record plus
  clicks    its click records, in order
  kept      indices kept at Next generation (None for a run's last generation)
  killed    {moth: time of its final kill}; revived moths are not in it
  late      per moth: kill time, or inf for survivors (how late it was found)

Also the statistic the analyses share: Spearman correlation of a score with
`late` within each generation, averaged, and its null from kills shuffled
within generation.
"""
import json, math, os
import numpy as np

LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kill_log")


def load(name: str) -> list[list[dict]]:
    runs, gen = [], None
    for line in open(os.path.join(LOG, name)):       # an absolute name is used as is
        r = json.loads(line)
        if r["type"] == "generation":
            gen = dict(r, clicks=[], kept=None)
            if r["gen"] == 0 or not runs:
                runs.append([])
            runs[-1].append(gen)
        elif r["type"] in ("click", "selection"):
            assert gen is not None and r["gen"] == gen["gen"], f"{r['type']} out of place: {r}"
            if r["type"] == "click":
                gen["clicks"].append(r)
            else:
                gen["kept"] = r["kept"]
    for run in runs:
        for g in run:
            killed = {}
            for c in g["clicks"]:
                if c["action"] == "kill":
                    killed[c["moth"]] = c["t"]
                else:
                    killed.pop(c["moth"], None)
            n = len(g["moths"])
            g["killed"] = killed
            g["late"] = [killed.get(i, math.inf) for i in range(n)]
            if g["kept"] is not None:
                assert set(range(n)) - set(killed) == set(g["kept"]), \
                    f"run {runs.index(run)} gen {g['gen']}: clicks and selection disagree"
    return runs


SHORT = {"beautiful-texture-of-dry-tall-grass-close-up-selective-focus-free-photo": "dry grass",
         "free-photo-of-trees-in-snow-in-winter-forest": "snowy forest"}


def label(run: list[dict]) -> tuple[str, str]:
    """(short background name, generator) of a run."""
    bg = os.path.splitext(os.path.basename(run[0]["background"] or "none"))[0]
    return SHORT.get(bg, bg), run[0]["moths"][0]["gen_name"]


def ranks(v):
    """Ranks from 0, ties averaged."""
    v = np.asarray(v, float); rk = np.empty(len(v)); rk[np.argsort(v, kind="stable")] = np.arange(len(v))
    for u in np.unique(v):
        m = v == u; rk[m] = rk[m].mean()
    return rk


def rho_null(pairs, P=5000, seed=0):
    """pairs: (scores, late) per generation. Returns the mean within-generation Spearman
    correlation and P means with `late` shuffled within each generation."""
    rng = np.random.default_rng(seed)
    obs, null = [], np.zeros(P)
    for s, late in pairs:
        a, b = ranks(s), ranks(late)
        a -= a.mean()
        if not a.any() or b.std() == 0:
            obs.append(0.0); continue
        b -= b.mean(); scale = np.sqrt((a @ a) * (b @ b))
        obs.append(a @ b / scale)
        null += rng.permuted(np.tile(b, (P, 1)), axis=1) @ a / scale
    return float(np.mean(obs)), null / len(pairs)
