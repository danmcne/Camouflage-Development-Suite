"""
Check analysis/load.py on a small hand-made log: two runs that both start at
generation 0 are kept apart, a revived moth counts as a survivor, a selection
that disagrees with the clicks is caught, and the within-generation correlation
gives +1 for a score that orders the kills perfectly and about 0 when shuffled.
Then analysis/features.py on made-up images: a flat moth on a striped background is
flatter than it by the stripes' spread, a colour mismatch is measured in Lab units,
coverage counts the share of a moth off its base colour, and a line crossing a moth's rim
counts more than one running beside it. Last, in simulated kills the limit of
analysis/twin_limit.py is the correlation that a perfect score of the pattern reaches.

    python tests/check_analysis.py
"""
import json, math, os, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import numpy as np
from load import load, rho_null
from features import coverage, moth_features
from twin_limit import pattern_share


def gen(g, n=4):
    return dict(type="generation", gen=g, background="/x/pine.jpg",
                moths=[dict(gen_name="Collage", scores={"total": i}) for i in range(n)])


def click(g, moth, t, action="kill"):
    return dict(type="click", gen=g, moth=moth, action=action, t=t, scene="s")


records = [gen(0), click(0, 2, 1.0), click(0, 0, 2.0), click(0, 0, 3.0, "revive"),
           dict(type="selection", gen=0, kept=[0, 1, 3]),
           gen(1), click(1, 3, 1.5),                                  # last generation: no selection
           gen(0), click(0, 1, 0.7)]                                  # second run
path = os.path.join(tempfile.mkdtemp(prefix="analysis_check_"), "log.jsonl")
with open(path, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in records)

runs = load(path)
assert [len(r) for r in runs] == [2, 1], "runs not split at generation 0"
assert runs[0][0]["killed"] == {2: 1.0}, "a revived moth still counted as killed"
assert runs[0][0]["late"] == [math.inf, math.inf, 1.0, math.inf]
assert runs[0][1]["kept"] is None and runs[1][0]["killed"] == {1: 0.7}

records[4]["kept"] = [1, 3]                                           # disagrees with the clicks
with open(path, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in records)
try:
    load(path); raise SystemExit("a selection that disagrees with the clicks was not caught")
except AssertionError:
    pass

late = [3.0, 1.0, math.inf, 2.0, 0.5, math.inf]
obs, null = rho_null([(late, late)] * 10)
assert abs(obs - 1) < 1e-9, obs
assert abs(null.mean()) < 0.02 and np.quantile(np.abs(null), .95) < 0.4, "shuffled null not centred on 0"
B = np.full((200, 300, 3), 128, np.float32)
B[:, :, 0] = np.where(np.arange(300) % 4 < 2, 50, 150)                 # stripes: L mean 100, sd 50
S = B.copy()
S[20:60, 20:60, 0] = 100                                               # moth 0: flat, right average
S[100:140, 200:240, 0] = 250                                           # moth 1: flat, far too light
f0, f1 = moth_features(S, B, [[20, 20, 40], [200, 100, 40]])
assert f0["colour"] < 2 and abs(f1["colour"] - 150) < 2, (f0["colour"], f1["colour"])
assert abs(f0["contrast"] + 50) < 3 and abs(f0["contrast_pattern"] + 50) < 3, (f0["contrast"], f0["contrast_pattern"])
assert abs(f1["colour_luck"]) < 2 and abs(f0["x"] - 40 / 300) < 1e-9 and abs(f1["y"] - 120 / 200) < 1e-9
img = np.zeros((64, 64, 3), np.uint8); img[:] = (30, 60, 90); img[:32, :32] = (200, 200, 200)
assert abs(coverage(img, "#5A3C1E") - 0.25) < 0.01, coverage(img, "#5A3C1E")  # one quadrant; #5A3C1E = BGR (30, 60, 90)
B = np.full((200, 300, 3), 128, np.float32); B[:, :, 0] = 100
B[:, 147:153, 0] = 200; B[:, 101:107, 0] = 200          # a bar through moth 0's middle, one beside moth 1
B[35:45, 35:45, 0] = 200                                # a spot wholly under moth 3: its rim cuts nothing
rims = [f["rim"] for f in moth_features(B.copy(), B, [[130, 80, 40], [60, 80, 40], [220, 140, 40], [20, 20, 40]])]
assert rims[0] > 2 * rims[1] and rims[2] < 0.01 and rims[3] < 0.01, rims   # moth 2 on a flat area
rng = np.random.default_rng(0)
for share in (0.6, 0.0):                                # 14 moths, the last two a copy of the first two
    gens, perfect = [], []
    for _ in range(2000):
        kind = [*range(12), 0, 1]; look = rng.normal(size=12)[kind]
        late = np.sqrt(share) * look + np.sqrt(1 - share) * rng.normal(size=14)
        late[late > np.sort(late)[6]] = math.inf        # half survive, tied last
        gens.append((late, kind)); perfect.append(rho_null([(look, late)], P=1)[0])
    limit = math.sqrt(max(pattern_share(gens), 0))
    assert abs(limit - np.mean(perfect)) < (0.04 if share else 0.2), (share, limit, np.mean(perfect))
print("analysis check passed")
