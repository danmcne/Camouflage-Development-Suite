"""How even is each background at the moths' size?

The spread (rms Lab distance from the average) of the mean colour under a moth-sized disc, over
all positions, with the image fitted to the canvas as the app shows it. Low: every spot is much
alike, so a moth's luck in landing should matter little. It does not see depth or foreground
objects: look at the picture too.

    python analysis/evenness.py [IMAGE ...]      (default: backgrounds/)
"""
import glob, os, sys
import cv2
import numpy as np
from features import disc_kernel
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evolution.background_manager import visible_region

W, H, SIZE = 1443, 879, 120          # canvas and moth size of sessions 4 and 5

out = []
for p in sys.argv[1:] or glob.glob(os.path.join(ROOT, "backgrounds", "*")):
    img = cv2.imread(p)
    if img is None:
        print("cannot read", p); continue
    B = cv2.cvtColor(cv2.resize(visible_region(img, W, H), (W, H), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2LAB).astype(np.float32)
    k = disc_kernel(SIZE); h = SIZE // 2
    M = np.stack([cv2.filter2D(B[..., c], -1, k) for c in range(3)], -1)[h:H - h, h:W - h].reshape(-1, 3)
    out.append((float(np.sqrt(((M - M.mean(0)) ** 2).sum(1).mean())), os.path.basename(p)))
for v, n in sorted(out):
    print(f"{v:6.1f}  {n}")
