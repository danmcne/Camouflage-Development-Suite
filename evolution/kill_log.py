"""
Kill log: what the user saw and clicked on the Evolution tab.

Each session appends JSON lines to kill_log/<start time>.jsonl. Images go to
kill_log/images/<id>.png, where the id is a hash of the pixels, so an image
that recurs (the same background, the same scene) is stored once.

Nothing is written until the first click or selection of a generation, so
automatic runs that nobody clicks on leave no trace.

Records, in the order they are written:
  generation  the moths as generated: pattern image id, generator, params,
              scores, origin (random = fresh population; hint = small variation on
              the Generate tab's settings, generation 0 up to 2026-12-11; immigrant =
              random newcomer, child, carried = survivor shown again, elite =
              automatic-mode survivor); also background file, vision filter,
              mode, weights; palette (hex colours the moths were drawn with) and
              extraction (the last palette extraction on the Palette tab: method,
              n, source image names, the colours it gave, or null; if colours
              differ from palette, the palette was changed after it). Sessions 1
              and 2 (2026-12-10) have no origin; sessions 1-3 have no palette.
  scene       first click in a new layout: the layout as first shown (image
              id), canvas size, background-only image id, moth shape ("disc";
              records without one, as in the first session, were squares) and
              bounding boxes [x, y, size] in drawing order (later moths cover
              earlier ones). Killed moths vanish from the screen, so what was
              on screen at a click is this scene with the moths killed before
              it (and not since revived) replaced by the background.
  click       kill or revive of one moth, seconds since the generation was
              shown, and the scene it was made in
  selection   "Next generation" in interactive mode: the indices kept
"""
from __future__ import annotations
import hashlib
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np

LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "kill_log")


def _jsonable(x):
    if isinstance(x, np.generic):           return x.item()
    if isinstance(x, np.ndarray):           return x.tolist()
    if isinstance(x, (set, tuple)):         return list(x)
    return str(x)


class KillLog:
    def __init__(self, root: str = LOG_DIR):
        self._root    = root
        self._file    = None    # session file, named at the first write
        self._pending = None    # generation record not yet written
        self._gen     = None
        self._shown   = 0.0     # time.monotonic() when the generation appeared
        self._scenes: set[str] = set()

    # ── called by the evolution panel ─────────────────────────────────────────

    def generation(self, gen: int, mode: str, background: str | None,
                   vision: str, weights: dict, results: list[tuple],
                   origins: list[str], palette: list[str], extraction: dict | None):
        """A generation has been shown. results: (img, scores, gen1, p1, gen2, p2)."""
        self._gen, self._shown = gen, time.monotonic()
        self._pending = dict(
            type="generation", gen=gen,
            time=datetime.now().isoformat(timespec="seconds"),
            mode=mode, background=background, vision=vision, weights=weights,
            palette=list(palette), extraction=extraction,
            moths=list(zip(results, origins)))

    def click(self, moth: int, killed: bool, scene: np.ndarray,
              background: np.ndarray, rects: list[list[int]], shape: str):
        self._flush_generation()
        scene_id = self._image(scene)
        if scene_id not in self._scenes:
            self._scenes.add(scene_id)
            self._write(type="scene", id=scene_id, background=self._image(background),
                        canvas=[scene.shape[1], scene.shape[0]], shape=shape, rects=rects)
        self._write(type="click", gen=self._gen, moth=moth,
                    action="kill" if killed else "revive",
                    t=round(time.monotonic() - self._shown, 3), scene=scene_id)

    def selection(self, kept: list[int]):
        self._flush_generation()
        self._write(type="selection", gen=self._gen, kept=kept,
                    t=round(time.monotonic() - self._shown, 3))

    # ── storage ───────────────────────────────────────────────────────────────

    def _flush_generation(self):
        if self._pending is None: return
        rec, self._pending = self._pending, None
        rec["moths"] = [dict(image=self._image(img), scores=s, origin=origin,
                             gen_name=g1, params=p1, gen_name2=g2, params2=p2)
                        for (img, s, g1, p1, g2, p2), origin in rec["moths"]]
        self._write(**rec)

    def _image(self, img: np.ndarray) -> str:
        img = np.ascontiguousarray(img)
        h = hashlib.sha1(str((img.shape, img.dtype)).encode())
        h.update(img.data)
        iid  = h.hexdigest()[:16]
        dirn = os.path.join(self._root, "images")
        path = os.path.join(dirn, iid + ".png")
        if not os.path.exists(path):
            os.makedirs(dirn, exist_ok=True)
            tmp = os.path.join(dirn, iid + ".part.png")
            if not cv2.imwrite(tmp, img):
                raise OSError(f"could not write {tmp}")
            os.replace(tmp, path)
        return iid

    def _write(self, **rec):
        if self._file is None:
            os.makedirs(self._root, exist_ok=True)
            stamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
            self._file = os.path.join(self._root, stamp + ".jsonl")
        with open(self._file, "a") as f:
            f.write(json.dumps(rec, default=_jsonable) + "\n")

    @property
    def path(self) -> str | None:
        return self._file
