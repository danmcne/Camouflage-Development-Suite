"""
Abstract base class for all pattern generators, plus shared utilities.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
import copy
import math
import random
import numpy as np
import cv2


# ── shared utilities ──────────────────────────────────────────────────────────

def get_bg_params(params: dict, n_colors: int) -> tuple[int, bool]:
    """
    Read (bg_color_idx, exclude_bg_from_elements) from params with bounds checking.
    bg_color_idx: which palette index is the "background" colour.
    exclude_bg_from_elements: whether elements/shapes avoid that colour.
    """
    bg_idx  = max(0, min(int(params.get("bg_color_idx", 0)), max(0, n_colors - 1)))
    exclude = bool(params.get("exclude_bg_from_elements", False))
    return bg_idx, exclude


def apply_transparent_bg(img_bgr: np.ndarray,
                          colors: list[tuple[int, int, int]],
                          bg_idx: int = 0) -> np.ndarray:
    """
    Convert a BGR image to BGRA, making pixels that match colors[bg_idx] transparent.

    colors stores RGB tuples; in the BGR image those pixels are (B, G, R).
    Returns a BGRA uint8 array.
    """
    if not colors:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    bg_idx = max(0, min(bg_idx, len(colors) - 1))
    r0, g0, b0 = colors[bg_idx]
    bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    mask = (
        (bgra[:, :, 0] == int(b0)) &
        (bgra[:, :, 1] == int(g0)) &
        (bgra[:, :, 2] == int(r0))
    )
    bgra[mask, 3] = 0
    return bgra


def make_fg_colors(colors: list, bg_idx: int,
                   exclude: bool) -> list:
    """
    Return the foreground colour list.
    If exclude=True, omits colors[bg_idx]; otherwise returns all colors.
    Always returns at least one colour.
    """
    if exclude and len(colors) > 1:
        fg = [c for i, c in enumerate(colors) if i != bg_idx]
        return fg if fg else colors
    return colors


def toroidal_gaussian(field: np.ndarray,
                       sigma_x: float,
                       sigma_y: float) -> np.ndarray:
    """
    Gaussian blur with toroidal (wrap-around) boundary conditions.
    Works on a 2-D float32 array.
    """
    kw = max(3, int(sigma_x * 6 + 1) | 1)
    kh = max(3, int(sigma_y * 6 + 1) | 1)
    padded  = np.pad(field, ((kh, kh), (kw, kw)), mode="wrap")
    blurred = cv2.GaussianBlur(padded, (kw, kh),
                                sigmaX=sigma_x, sigmaY=sigma_y)
    return blurred[kh:-kh, kw:-kw]


def _int_range(spec: dict, n_colors: int | None = None) -> tuple[int, int]:
    """Range of an integer setting. A palette index runs over the colours actually in
    the palette when their number is known: the schema allows 0-9 and rendering clamps
    to the palette, so with 4 colours the indices 3-9 would all mean the last one."""
    if spec.get("palette_index") and n_colors is not None:
        return 0, max(n_colors - 1, 0)
    return int(spec.get("min", 0)), int(spec.get("max", 100))


def _reflect(x: float, lo: float, hi: float) -> float:
    """Fold x back into [lo, hi], as if the limits were mirrors."""
    span = hi - lo
    if span <= 0:
        return lo
    y = (x - lo) % (2 * span)
    return lo + (y if y <= span else 2 * span - y)


# ── abstract base ─────────────────────────────────────────────────────────────

class BaseGenerator(ABC):
    name: str        = "base"
    description: str = ""

    @abstractmethod
    def generate(
        self,
        width: int,
        height: int,
        colors: list[tuple[int, int, int]],
        params: dict,
    ) -> np.ndarray:
        """
        Generate a pattern image.

        Returns uint8 BGR **or BGRA** NumPy array of shape (height, width, 3|4).
        Return BGRA only when transparent_bg is enabled.
        """

    @abstractmethod
    def get_param_schema(self) -> dict:
        """
        Describe every controllable parameter for the UI auto-builder.

        Schema format:
        {
            "param_name": {
                "default":   <value>,
                "min":       <number>,   # omit for non-numeric
                "max":       <number>,
                "step":      <number>,
                "label":     "Human label",
                "tip":       "Tooltip text",
                "type":      "float"|"int"|"str"|"bool"|"folder"|"choice",
                "options":   ["a","b"],  # only for combo params
                "evolvable": True,       # False = UI-only, not mutated
            }
        }
        """

    def mutate(self, params: dict, strength: float = 0.05,
               locked: set | None = None, n_colors: int | None = None) -> dict:
        """
        Heavy-tailed mutation: mostly small changes, sometimes large ones.
          - How many settings change: each evolvable setting changes with
            probability a/n, where n counts them and a is drawn from a power law
            on 1..ceil(n/2), P(a) ~ a^-1.5 (Doerr et al. 2017, "Fast Genetic
            Algorithms"). At least one always changes.
          - How far a number moves: a Cauchy step of scale strength x range,
            reflected at the limits so values do not pile up on them.
          - A chosen label (seed, palette index) is redrawn, a chosen choice
            takes another option, a chosen flag flips.
        n_colors: palette size, the range of palette indices (see _int_range).
        """
        schema     = self.get_param_schema()
        new_params = copy.deepcopy(params)
        locked     = locked or set()
        genes = [k for k, spec in schema.items()
                 if spec.get("evolvable", True) and k not in locked and k in new_params
                 and not (spec.get("palette_index") and n_colors is not None and n_colors < 2)]
        if not genes:
            return new_params
        n      = len(genes)
        alphas = range(1, (n + 1) // 2 + 1)
        a      = random.choices(alphas, weights=[x ** -1.5 for x in alphas])[0]
        chosen = [k for k in genes if random.random() < a / n] or [random.choice(genes)]
        for key in chosen:
            spec, val = schema[key], new_params[key]
            if isinstance(val, bool):
                new_params[key] = not val
            elif "options" in spec:
                others = [o for o in spec["options"] if o != val]
                if others:
                    new_params[key] = random.choice(others)
            elif spec.get("nominal"):              # redraw, never the same label
                lo, hi = _int_range(spec, n_colors)
                if hi > lo:
                    x = random.randint(lo, hi - 1)
                    new_params[key] = x + 1 if x >= val else x
            elif isinstance(val, (int, float)):
                lo, hi = spec.get("min", 0.0), spec.get("max", 1.0)
                step = strength * (hi - lo) * math.tan(math.pi * (random.random() - 0.5))
                x = _reflect(val + step, lo, hi)
                if isinstance(val, int):
                    x = int(round(x))
                    if x == val:                 # a chosen integer always moves
                        x = int(_reflect(val + (1 if step > 0 else -1), lo, hi))
                    new_params[key] = x
                else:
                    new_params[key] = float(x)
        return new_params

    def crossover(self, params_a: dict, params_b: dict,
                  locked: set | None = None) -> dict:
        schema = self.get_param_schema()
        child  = copy.deepcopy(params_a)
        locked = locked or set()
        for key in schema:
            if key not in params_a or key not in params_b:
                continue
            if not schema[key].get("evolvable", True):
                continue
            if key in locked:
                continue
            a, b = params_a[key], params_b[key]
            numeric = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
            if numeric(a) and numeric(b) and not schema[key].get("nominal"):
                t = random.random()
                child[key] = type(a)(a * (1 - t) + b * t)
            else:
                child[key] = random.choice([a, b])
        return child

    def random_params(self, params: dict, locked: set | None = None,
                      n_colors: int | None = None) -> dict:
        """Draw every evolvable, unlocked setting uniformly over its range
        (a palette index over the n_colors colours of the palette, if given)."""
        schema     = self.get_param_schema()
        new_params = copy.deepcopy(params)
        locked     = locked or set()
        for key, spec in schema.items():
            if not spec.get("evolvable", True) or key in locked or key not in new_params:
                continue
            val = new_params[key]
            if isinstance(val, bool):
                new_params[key] = random.random() < 0.5
            elif "options" in spec:
                new_params[key] = random.choice(spec["options"])
            elif isinstance(val, float):
                new_params[key] = random.uniform(spec.get("min", 0.0), spec.get("max", 1.0))
            elif isinstance(val, int):
                new_params[key] = random.randint(*_int_range(spec, n_colors))
        return new_params

    def default_params(self) -> dict:
        return {k: v["default"] for k, v in self.get_param_schema().items()}
