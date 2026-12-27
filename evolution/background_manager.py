"""
BackgroundManager – loads, caches, and serves background images for fitness evaluation.
"""
from __future__ import annotations
import os
import cv2
import numpy as np


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def visible_region(img: np.ndarray, W: int, H: int) -> np.ndarray:
    """The part of img that a W x H view shows when the image is scaled to cover
    the view and centred (Qt's KeepAspectRatioByExpanding, as the moth canvas
    draws it): the whole image, cut down only in the direction the shapes differ."""
    h, w = img.shape[:2]
    s = max(W / w, H / h)
    cw, ch = min(w, round(W / s)), min(h, round(H / s))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return img[y0:y0 + ch, x0:x0 + cw]


class BackgroundManager:
    def __init__(self):
        self._paths: list[str] = []
        self._cache: dict[str, np.ndarray] = {}   # path → resized BGR image
        self._active_index: int = 0

    # ── loading ───────────────────────────────────────────────────────────────

    def add_folder(self, folder: str):
        """Scan a folder and add all supported image files."""
        for fname in sorted(os.listdir(folder)):
            ext = os.path.splitext(fname)[1].lower()
            if ext in SUPPORTED_EXTS:
                full = os.path.join(folder, fname)
                if full not in self._paths:
                    self._paths.append(full)

    def add_file(self, path: str):
        if path not in self._paths:
            self._paths.append(path)

    def remove(self, index: int):
        if 0 <= index < len(self._paths):
            path = self._paths.pop(index)
            self._cache.pop(path, None)
            self._active_index = min(self._active_index, max(0, len(self._paths) - 1))

    def clear(self):
        self._paths.clear()
        self._cache.clear()
        self._active_index = 0

    # ── retrieval ─────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._paths)

    def get_image(self, index: int, size: tuple[int, int] = (512, 512)) -> np.ndarray | None:
        """Return a resized BGR image for the given index (cached)."""
        if not self._paths or index >= len(self._paths):
            return None
        path = self._paths[index]
        cache_key = f"{path}@{size[0]}x{size[1]}"
        if cache_key not in self._cache:
            img = cv2.imread(path)
            if img is None:
                return None
            img = self._resize_cover(img, size)
            self._cache[cache_key] = img
        return self._cache[cache_key]

    def get_whole(self, index: int, max_side: int = 2048) -> np.ndarray | None:
        """The image uncropped, shrunk if needed so its longer side is at most
        max_side (cached)."""
        if not self._paths or index >= len(self._paths):
            return None
        path = self._paths[index]
        cache_key = f"{path}@whole{max_side}"
        if cache_key not in self._cache:
            img = cv2.imread(path)
            if img is None:
                return None
            s = max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)),
                                 interpolation=cv2.INTER_AREA)
            self._cache[cache_key] = img
        return self._cache[cache_key]

    def get_active(self, size: tuple[int, int] = (512, 512)) -> np.ndarray | None:
        return self.get_image(self._active_index, size)

    def get_thumbnail(self, index: int, thumb: int = 96) -> np.ndarray | None:
        return self.get_image(index, (thumb, thumb))

    def set_active(self, index: int):
        self._active_index = max(0, min(index, len(self._paths) - 1))

    @property
    def active_index(self) -> int:
        return self._active_index

    @property
    def paths(self) -> list[str]:
        return list(self._paths)

    def random_image(self, size: tuple[int, int] = (512, 512)) -> np.ndarray | None:
        import random
        if not self._paths:
            return None
        return self.get_image(random.randrange(len(self._paths)), size)
        
        
    def _resize_cover(self, img, size):
        W, H = size          # your convention
        h, w = img.shape[:2] # numpy convention

        scale = max(W / w, H / h)

        new_w = int(w * scale)
        new_h = int(h * scale)

        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

        x0 = (new_w - W) // 2
        y0 = (new_h - H) // 2

        return resized[y0:y0+H, x0:x0+W]
