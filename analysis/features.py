"""Per-moth measures from a logged scene (used through moths.py).

moth_features: colour mismatch (actual spot, averaged over all spots, luck), excess lightness
spread (sd of L, moth minus background, actual spot and averaged), position, and rim: how
strongly background lines cross the moth's edge where it landed (mean lightness gradient
across the rim, i.e. along its tangent, in a ring RIM px wide just outside the disc).
coverage: share of a moth image off its base colour.
"""
import math, os
import cv2
import numpy as np
from load import LOG


def lab(image_id):
    return cv2.cvtColor(cv2.imread(os.path.join(LOG, "images", image_id + ".png")),
                        cv2.COLOR_BGR2LAB).astype(np.float32)


def disc_kernel(s):
    k = np.zeros((s, s), np.float32); cv2.circle(k, (s // 2, s // 2), s // 2 - 2, 1, -1)
    return k / k.sum()


def coverage(img_bgr, base_hex, tol=6):
    """Share of the inscribed disc whose colour is more than tol (any channel) from the base colour."""
    h, w = img_bgr.shape[:2]; yy, xx = np.mgrid[:h, :w]
    disc = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2) < min(h, w) / 2
    base = np.array([int(base_hex[i:i + 2], 16) for i in (5, 3, 1)])      # BGR
    return float((np.abs(img_bgr[disc].astype(int) - base).max(-1) > tol).mean())


RIM = 4


def moth_features(S, B, rects):
    """Per-moth features from the scene S and background B (both Lab, as displayed)."""
    H, W = S.shape[:2]; s = rects[0][2]; k = disc_kernel(s)
    filt = lambda a: cv2.filter2D(a, -1, k, borderType=cv2.BORDER_REFLECT)
    mean = np.stack([filt(B[..., c]) for c in range(3)], -1)
    sd = np.sqrt(np.maximum(filt(B[..., 0] ** 2) - mean[..., 0] ** 2, 0))
    valid = (slice(s // 2, H - s // 2), slice(s // 2, W - s // 2))
    spots_mean, spots_sd = mean[valid].reshape(-1, 3)[::7], sd[valid].ravel()[::7]
    yy, xx = np.mgrid[:s, :s]; disc = np.hypot(yy - (s / 2 - .5), xx - (s / 2 - .5)) < s / 2 - 1.5
    gx, gy = (cv2.Sobel(B[..., 0], cv2.CV_32F, *d, ksize=3) / 8 for d in ((1, 0), (0, 1)))
    out = []
    for x, y, _ in rects:
        x0, y0, x1, y1 = max(x - RIM, 0), max(y - RIM, 0), min(x + s + RIM, W), min(y + s + RIM, H)
        py, px = np.mgrid[y0:y1, x0:x1]
        dy, dx = py - (y + s / 2 - .5), px - (x + s / 2 - .5)
        r = np.hypot(dx, dy); ring = (r >= s / 2) & (r < s / 2 + RIM)
        across = np.abs(gx[y0:y1, x0:x1] * -dy + gy[y0:y1, x0:x1] * dx) / np.maximum(r, 1)
        m, b = S[y:y + s, x:x + s][disc], B[y:y + s, x:x + s][disc]
        mu = m.mean(0); act = float(np.linalg.norm(mu - b.mean(0)))
        pat = float(np.linalg.norm(spots_mean - mu, axis=1).mean())
        sd_m = float(m[:, 0].std())
        out.append(dict(colour=act, colour_pattern=pat, colour_luck=act - pat,
                        contrast=sd_m - float(b[:, 0].std()), contrast_pattern=sd_m - float(spots_sd.mean()),
                        rim=float(across[ring].mean()),
                        y=(y + s / 2) / H, x=(x + s / 2) / W, centre=math.hypot((x + s / 2) / W - .5, (y + s / 2) / H - .5)))
    return out
