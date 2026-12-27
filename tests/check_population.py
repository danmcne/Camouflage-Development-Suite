"""
Check the evolution rules in evolution/population.py and generators/base.py:
  - generation 0 is drawn uniformly: no setting piles up on its limits;
  - mutation is heavy-tailed: usually one or two settings change, sometimes
    many; numbers mostly move a little, sometimes far; values are reflected
    at the limits, not piled on them;
  - seeds and palette indices are labels: crossover takes one parent's value,
    mutation keeps it or redraws it; true/false settings are not averaged;
  - a palette index (bg_color_idx) is drawn and redrawn over the palette's
    colours, not the schema's 0-9 (past the palette, all mean the last colour);
  - interactive selection: at most half the population is carried over, all
    of it survivors, and which survivors are carried does not depend on the
    automatic score; only survivors breed, and each of them does in time;
    if nothing survives, the next generation is fresh;
  - both modes add fresh random moths (immigrants) to later generations.
Runs in seconds on made-up populations. It checks the rules, not camouflage.

    python tests/check_population.py
"""
import copy, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evolution.population import Population
from generators import get_generator
from config.defaults import EVOLUTION

GEN     = "Procedural Noise"
PALETTE = ["#4b5320", "#8b7d6b", "#2f2f2f", "#c2b280"]
random.seed(1)


def check_uniform_start():
    pop = Population(size=400, generator_type=GEN, colors=PALETTE); pop.seed()
    schema = get_generator(GEN).get_param_schema()
    for key, spec in schema.items():
        if (not spec.get("evolvable", True) or "options" in spec or "min" not in spec
                or isinstance(spec["default"], bool) or spec.get("palette_index")):
            continue
        lo, hi = spec["min"], spec["max"]
        vals = [ind.params[key] for ind in pop.individuals]
        at_limit = sum(v in (lo, hi) for v in vals) / len(vals)
        if isinstance(spec["default"], float):
            assert at_limit == 0, f"{key}: {at_limit:.0%} of values on a limit"
            assert min(vals) < lo + 0.05 * (hi - lo) and max(vals) > hi - 0.05 * (hi - lo), key
        else:                                    # uniform integers: 2 of n values are limits
            expect = 2 / (hi - lo + 1)
            assert abs(at_limit - expect) < 0.08, f"{key}: {at_limit:.0%} on a limit, expected ~{expect:.0%}"


def check_labels():
    g = get_generator(GEN)
    schema = g.get_param_schema()
    a, b = g.default_params(), g.default_params()
    a["seed"], b["seed"] = 10, 99990
    a["bg_color_idx"], b["bg_color_idx"] = 1, 4
    flags = [k for k, s in schema.items()
             if isinstance(s["default"], bool) and s.get("evolvable", True)]
    for k in flags:
        a[k], b[k] = True, False
    seeds, flag_values = set(), set()
    for _ in range(300):
        c = g.crossover(a, b)
        assert c["seed"] in (10, 99990), c["seed"]
        assert c["bg_color_idx"] in (1, 4), c["bg_color_idx"]
        seeds.add(c["seed"]); flag_values.update(c[k] for k in flags)
    assert seeds == {10, 99990}
    assert flags and flag_values == {True, False}, "true/false settings averaged"


def check_mutation():
    g = get_generator(GEN)
    schema = g.get_param_schema()
    lo, hi = schema["persistence"]["min"], schema["persistence"]["max"]
    base = g.default_params(); base["persistence"] = hi - 0.01 * (hi - lo)
    changed, moves = [], []
    for _ in range(4000):
        m = g.mutate(base)
        changed.append(sum(m[k] != base[k] for k in base))
        if m["persistence"] != base["persistence"]:
            moves.append(m["persistence"])
    share = lambda c: sum(c(x) for x in changed) / len(changed)
    assert min(changed) >= 1, "a mutation changed nothing"
    assert share(lambda x: x == 1) > 0.4, f"one setting changed in only {share(lambda x: x == 1):.0%}"
    assert 0.03 < share(lambda x: x >= 4) < 0.4, f"4+ settings changed in {share(lambda x: x >= 4):.0%}"
    assert not any(v in (lo, hi) for v in moves), "values piled on a limit"
    step = sorted(abs(v - base["persistence"]) / (hi - lo) for v in moves)
    median, far = step[len(step) // 2], sum(s > 0.4 for s in step) / len(step)
    assert median < 0.08, f"median step {median:.2f} of the range: not mostly small"
    assert far > 0.02, f"steps over 0.4 of the range: {far:.1%}, no heavy tail"


def check_palette_index():
    n = len(PALETTE)
    pop = Population(size=800, generator_type=GEN, colors=PALETTE); pop.seed()
    vals = [ind.params["bg_color_idx"] for ind in pop.individuals]
    assert set(vals) == set(range(n)), f"generation 0 indices {sorted(set(vals))}"
    assert max(map(vals.count, range(n))) / len(vals) < 0.35, "generation 0 indices not uniform"
    g = get_generator(GEN)
    others = set(g.get_param_schema()) - {"bg_color_idx"}   # locked, so the index is always chosen
    base = g.default_params()
    for start in range(10):                                  # 3-9 all mean colour 3
        base["bg_color_idx"] = start
        for _ in range(50):
            m = g.mutate(base, locked=others, n_colors=n)["bg_color_idx"]
            assert m in range(n) and m != min(start, n - 1), (start, m)
    others = set(g.get_param_schema()) - {"bg_color_idx", "seed"}
    for _ in range(200):                     # with one colour the index cannot change, so it is never chosen
        assert g.mutate(base, locked=others, n_colors=1) != base, "a mutation changed nothing"
    for _ in range(5):                                       # breeding passes the palette size on
        pop.apply_user_selection(list(range(0, pop.size, 2)))
        assert all(ind.params["bg_color_idx"] < n for ind in pop.individuals), "index past the palette"


def check_interactive_selection():
    pop = Population(size=16, generator_type=GEN, colors=PALETTE); pop.seed()
    for i, ind in enumerate(pop.individuals):
        ind.fitness = i / 16                     # an automatic score that must be ignored
    kept      = [0, 1, 2, 4, 6, 8, 10, 12, 14, 15]
    survivors = [pop.individuals[i] for i in kept]
    killed    = [ind for i, ind in enumerate(pop.individuals) if i not in kept]
    ever_carried, ever_parent = set(), set()
    k = int(16 * EVOLUTION["immigrant_share"])
    for _ in range(60):
        p = copy.copy(pop)
        parents = []                             # every pair _child is given
        p._child = lambda pa, pb, *a, _p=p, **kw: (parents.append((pa, pb)), Population._child(_p, pa, pb, *a, **kw))[1]
        p.apply_user_selection(kept)
        assert parents and all(any(x is s for s in survivors) for pair in parents for x in pair), "a killed moth bred"
        ever_parent |= {id(x) for pair in parents for x in pair}
        carried = [ind for ind in p.individuals if any(ind is s for s in survivors)]
        assert len(p.individuals) == 16 and len(carried) == 8, len(carried)
        origins = [ind.origin for ind in p.individuals]
        assert k >= 1 and origins.count("immigrant") == k
        assert origins.count("carried") == 8 and origins.count("child") == 16 - 8 - k
        assert not any(ind is k for ind in p.individuals for k in killed)
        assert p.generation == pop.generation + 1
        ever_carried |= {id(c) for c in carried}
    assert ever_carried == {id(s) for s in survivors}, "carried-over moths chosen by score"
    assert ever_parent == {id(s) for s in survivors}, "some survivor never bred"

    p = copy.copy(pop)
    p.apply_user_selection([])
    assert len(p.individuals) == 16 and p.generation == pop.generation + 1
    assert not any(ind is old for ind in p.individuals for old in pop.individuals)
    assert {ind.origin for ind in p.individuals} == {"random"}

    p = copy.copy(pop)                            # automatic mode
    p.evolve_step()
    origins = [ind.origin for ind in p.individuals]
    assert origins.count("elite") == 2 and origins.count("immigrant") == k
    assert origins.count("child") == 16 - 2 - k


check_uniform_start()
check_labels()
check_mutation()
check_palette_index()
check_interactive_selection()
print("population check passed")
