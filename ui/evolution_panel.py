"""
Evolution Panel – Tab 3.

Key changes in this version:
  • candidate_chosen signal carries 6 args:
      (img, scores, gen_name1, params1, gen_name2, params2)
  • Worker uses ind.colors2 for the L2 palette when set, otherwise falls
    back to ind.colors — fixing the bug where L2 always used the L1 palette.
  • "Evolve 2-layer stack" checkbox reads L2 config (generator, params,
    blend, opacity, palette) from the generator panel via _layer2_provider.
  • _blend_bgr respects overlay alpha channel (transparent-bg fix).
"""
from __future__ import annotations
import copy
import math
import os
import random
import numpy as np
import cv2

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QSlider, QSpinBox, QRadioButton,
    QGroupBox, QFileDialog, QScrollArea,
    QProgressBar, QSizePolicy, QComboBox, QGridLayout,
    QCheckBox,
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread, QObject, QRect, QRectF
from PyQt6.QtGui import QPainter, QPixmap, QColor, QPen, QFont, QBrush

from utils.rendering import bgr_to_qpixmap, make_thumbnail, qpixmap_to_bgr
from evolution.background_manager import BackgroundManager, visible_region
from evolution.kill_log import KillLog
from config.defaults import EVOLUTION, APP
from core.vision_filters import apply_vision_filter, VISION_FILTERS


# ── Moth ──────────────────────────────────────────────────────────────────────

class Moth:
    """A round target: straight edges would give every moth away."""
    shape = "disc"
    __slots__ = ("index","pixmap","x","y","size","killed","fitness",
                 "gen_name","params","gen_name2","params2")
    def __init__(self, index, pixmap, x, y, size):
        self.index     = index
        self.pixmap    = pixmap
        self.x = x; self.y = y; self.size = size
        self.killed    = False
        self.fitness   = 0.0
        self.gen_name  = ""; self.params  = {}
        self.gen_name2 = ""; self.params2 = {}
    def rect(self):         return QRect(self.x, self.y, self.size, self.size)
    def contains(self, pt):
        r = self.size / 2
        return (pt.x() - self.x - r) ** 2 + (pt.y() - self.y - r) ** 2 <= r * r


MAX_COVER = 0.25   # warn when moths cover more of the view than this


def coverage(n: int, size: int, W: int, H: int) -> float:
    """Fraction of a W×H view covered by n discs of diameter size."""
    return n * math.pi * (size / 2) ** 2 / max(1, W * H)


def place_discs(n: int, size: int, W: int, H: int, rng: random.Random,
                tries: int = 500) -> tuple[list[tuple[int, int]], bool]:
    """
    Top-left corners for n discs of diameter size inside W×H, none overlapping.
    Each disc takes the first random spot clear of the others. If none of
    `tries` spots is clear, it takes the one farthest from the others, and the
    second value returned (crowded) is True. Random placement of discs only
    jams near 55% coverage, so below MAX_COVER there is always room.
    """
    spots, crowded = [], False
    for _ in range(n):
        best, best_gap = None, -1.0
        for _ in range(tries):
            x = rng.randint(0, max(0, W - size))
            y = rng.randint(0, max(0, H - size))
            gap = min((math.hypot(x - px, y - py) for px, py in spots), default=math.inf)
            if gap >= size:
                best = (x, y); break
            if gap > best_gap:
                best, best_gap = (x, y), gap
        else:
            crowded = True
        spots.append(best)
    return spots, crowded


def _disc(pix: QPixmap) -> QPixmap:
    """The pixmap cut to an antialiased disc, transparent outside it."""
    out = QPixmap(pix.size()); out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen); p.setBrush(QBrush(pix))
    p.drawEllipse(QRectF(out.rect()))
    p.end()
    return out


# ── Moth canvas ───────────────────────────────────────────────────────────────

class MothCanvas(QWidget):
    moth_clicked = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._bg_pixmap  = None
        self._moths: list[Moth] = []
        self._hover      = -1
        self._kill_mode  = True
        self._kills: list[int] = []   # kill order, for right-click undo
        self.view_size   = None       # (W, H) when last painted: what was on screen
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(300, 300)
        self.setMouseTracking(True)

    def set_background(self, pix): self._bg_pixmap = pix; self.update()
    def set_moths(self, moths):    self._moths = moths; self._kills = []; self.update()
    def clear_moths(self):         self._moths = [];    self._kills = []; self.update()
    def set_kill_mode(self, v):    self._kill_mode = v;    self.update()

    def scene_image(self, with_moths: bool = True) -> np.ndarray:
        """The canvas as a generation first appears (no hover or kill marks), BGR."""
        W, H = self.width(), self.height()
        pix = QPixmap(W, H)
        p = QPainter(pix)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self._paint_background(p, W, H)
        if with_moths:
            for moth in self._moths:
                p.drawPixmap(moth.rect(), moth.pixmap)
        p.end()
        return qpixmap_to_bgr(pix)

    def _paint_background(self, p, W, H):
        if self._bg_pixmap:
            sc = self._bg_pixmap.scaled(W, H,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation)
            ox = (sc.width()-W)//2; oy = (sc.height()-H)//2
            p.drawPixmap(0, 0, sc, ox, oy, W, H)
        else:
            p.fillRect(0, 0, W, H, QColor(30, 30, 30))
            p.setPen(QColor(110, 110, 110))
            p.drawText(QRect(0, 0, W, H), Qt.AlignmentFlag.AlignCenter,
                       "Add a background image\n(Backgrounds panel or menu)")

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        W, H = self.width(), self.height()
        self.view_size = (W, H)
        self._paint_background(p, W, H)

        font = QFont(); font.setPointSize(8); p.setFont(font)
        for moth in self._moths:
            if moth.killed:               # eaten moths vanish (Reynolds 2010)
                continue
            r       = moth.rect()
            hovered = moth.index == self._hover
            p.drawPixmap(r, moth.pixmap)
            if not self._kill_mode:   # in kill mode no marks: a hover outline gives hidden moths away
                col = QColor(100, 180, 255) if hovered else QColor(180, 180, 180)
                p.setPen(QPen(col, 1 if not hovered else 2)); p.drawEllipse(r)
                if hovered:
                    p.setPen(QColor(100, 180, 255))
                    sfx = f" +{moth.gen_name2}" if moth.gen_name2 else ""
                    p.drawText(r.x()+2, r.y()+r.height()+12,
                               f"inspect: {moth.fitness:.3f}{sfx}")
        p.end()

    def mouseMoveEvent(self, ev):
        pos = ev.position().toPoint()
        for m in reversed(self._moths):
            if not m.killed and m.contains(pos):
                if self._hover != m.index:
                    self._hover = m.index; self.update()
                return
        if self._hover != -1:
            self._hover = -1; self.update()

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MouseButton.RightButton:   # undo the last kill
            if self._kill_mode and self._kills:
                m = self._moths[self._kills.pop()]
                m.killed = False
                self.moth_clicked.emit(m.index)
                self.update()
            return
        pos = ev.position().toPoint()
        for m in reversed(self._moths):
            if not m.killed and m.contains(pos):
                if self._kill_mode:
                    m.killed = True
                    self._kills.append(m.index)
                self.moth_clicked.emit(m.index)
                self.update()
                return


# ── Blend helper (alpha-aware) ────────────────────────────────────────────────

def _blend_bgr(base: np.ndarray, overlay: np.ndarray,
               mode: str, opacity: float) -> np.ndarray:
    """
    Composite overlay onto base.
    overlay may be BGR or BGRA; its alpha channel is used when present.
    """
    b = base.astype(np.float32) / 255.0
    if overlay.ndim == 3 and overlay.shape[2] == 4:
        per_pixel_alpha = overlay[:, :, 3:4].astype(np.float32) / 255.0
        o = overlay[:, :, :3].astype(np.float32) / 255.0
    else:
        per_pixel_alpha = np.ones((*overlay.shape[:2], 1), dtype=np.float32)
        o = overlay.astype(np.float32) / 255.0

    if   mode == "multiply":   blended = b * o
    elif mode == "screen":     blended = 1 - (1-b) * (1-o)
    elif mode == "overlay":    blended = np.where(b < 0.5, 2*b*o, 1-2*(1-b)*(1-o))
    elif mode == "soft_light": blended = (1-2*o)*b*b + 2*o*b
    else:                      blended = o

    eff = per_pixel_alpha * opacity
    return (np.clip(b*(1-eff) + blended*eff, 0, 1) * 255).astype(np.uint8)


def _composite_for_display(img: np.ndarray) -> np.ndarray:
    """Flatten BGRA over white for thumbnail display."""
    if img.ndim == 3 and img.shape[2] == 4:
        a   = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        return (bgr * a + 255.0*(1.0-a)).clip(0, 255).astype(np.uint8)
    return img


# ── Worker ────────────────────────────────────────────────────────────────────

class _EvoWorker(QObject):
    progress = pyqtSignal(int, int)
    # (img_bgr, scores, gen_name1, params1, gen_name2, params2)
    finished = pyqtSignal(list)
    error    = pyqtSignal(str)

    def __init__(self, population, bg_manager, weights, size, vision_filter="none"):
        super().__init__()
        self._pop           = population
        self._bg            = bg_manager
        self._weights       = weights
        self._size          = size
        self._vision_filter = vision_filter
        self._abort         = False

    def abort(self): self._abort = True

    def run(self):
        try:    self._do_run()
        except Exception:
            import traceback; self.error.emit(traceback.format_exc())

    def _do_run(self):
        import time
        from generators import get_generator
        from core.fitness import composite_fitness

        try:
            from generators.recursive_fractal import set_abort
            set_abort(False)
        except Exception:
            pass

        gen      = get_generator(self._pop.generator_type)
        use_l2   = self._pop.use_layer2 and bool(self._pop.generator_type2)
        gen2     = get_generator(self._pop.generator_type2) if use_l2 else None
        results  = []
        max_depth= EVOLUTION["max_fractal_depth"]
        timeout  = EVOLUTION["individual_timeout"]

        def _hex_to_rgb(hx):
            h = hx.lstrip("#")
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

        for i, ind in enumerate(self._pop.individuals):
            if self._abort: break

            colors_rgb = [_hex_to_rgb(hx) for hx in ind.colors]

            params = copy.deepcopy(ind.params)
            if ind.generator_type == "Recursive Fractal":
                params["depth"] = min(params.get("depth", 3), max_depth)

            try:
                img = gen.generate(self._size[0], self._size[1], colors_rgb, params)
            except Exception:
                img = np.zeros((self._size[1], self._size[0], 3), dtype=np.uint8)

            # Apply digitalization if requested (same logic as main_window worker)
            try:
                from utils.image_ops import apply_digitalization, apply_diagonal_digitalization
                dlevel = int(params.get("digitalize_level", 0))
                ddiag  = bool(params.get("digitalize_diagonal", False))
                if dlevel > 0:
                    img = (apply_diagonal_digitalization(img, dlevel)
                           if ddiag else apply_digitalization(img, dlevel))
            except Exception:
                pass

            # Flatten L1 alpha before blending (L2 alpha handled in _blend_bgr)
            if img.ndim == 3 and img.shape[2] == 4:
                img = _composite_for_display(img)

            # ── Layer 2 ───────────────────────────────────────────────────────
            gen_name2 = ""; params2_out = {}
            if gen2 is not None:
                params2 = copy.deepcopy(ind.params2)
                if ind.generator_type2 == "Recursive Fractal":
                    params2["depth"] = min(params2.get("depth", 3), max_depth)

                # Use L2 palette if stored on the individual, else fall back to L1
                colors2_hex = ind.colors2 if ind.colors2 else ind.colors
                colors2_rgb = [_hex_to_rgb(hx) for hx in colors2_hex]

                try:
                    img2 = gen2.generate(self._size[0], self._size[1],
                                         colors2_rgb, params2)
                    # Apply digitalization to layer 2 as well
                    try:
                        from utils.image_ops import apply_digitalization, apply_diagonal_digitalization
                        dlevel2 = int(params2.get("digitalize_level", 0))
                        ddiag2  = bool(params2.get("digitalize_diagonal", False))
                        if dlevel2 > 0:
                            img2 = (apply_diagonal_digitalization(img2, dlevel2)
                                    if ddiag2 else apply_digitalization(img2, dlevel2))
                    except Exception:
                        pass
                    # _blend_bgr handles BGRA overlay correctly
                    img  = _blend_bgr(img, img2, ind.blend_mode2, ind.opacity2)
                except Exception:
                    pass

                gen_name2   = ind.generator_type2
                params2_out = params2

            ind.image = img

            bg = self._bg.get_active(self._size) if len(self._bg) else None
            if bg is not None:
                try:
                    # Apply animal vision filter to both images before scoring
                    vf   = self._vision_filter
                    img_v = apply_vision_filter(img, vf)
                    bg_v  = apply_vision_filter(bg,  vf)
                    scores = composite_fitness(img_v, bg_v, self._weights)
                except Exception:
                    scores = {"color":0.,"texture":0.,"disruption":0.,"total":0.}
            else:
                scores = {"color":0.,"texture":0.,"disruption":0.,"total":0.}

            ind.fitness = scores["total"]
            results.append((img.copy(), scores,
                             ind.generator_type, params,
                             gen_name2, params2_out))
            self.progress.emit(i+1, len(self._pop.individuals))

        self.finished.emit(results)


# ── Main panel ────────────────────────────────────────────────────────────────

class EvolutionPanel(QWidget):
    candidate_chosen = pyqtSignal(object, dict, str, dict, str, dict)
    wants_fullwidth  = pyqtSignal(bool)

    def __init__(self, bg_manager: BackgroundManager, parent=None):
        super().__init__(parent)
        self._bg_manager  = bg_manager
        self._population  = None
        self._palette: list[str] = []
        self._results: list[tuple] = []
        self._thread: QThread | None = None
        self._worker: _EvoWorker | None = None
        self._moth_size   = 120
        self._moths: list[Moth] = []
        self._seed_params_hint: dict | None = None
        self._extraction_provider = None   # set by MainWindow: last palette extraction
        self._seed_gen_hint:    str | None  = None
        self._locked_params: set[str] = set()
        self._locked_params2: set[str] = set()
        # Injected by main_window: callable() → L2 config dict | None
        self._layer2_provider = None
        self._vision_filter   = "none"   # active animal vision filter key
        self._kill_log        = KillLog()
        self._placement_seed  = 0        # drawn afresh for each generation shown
        self._build_ui()

    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4); root.setSpacing(4)

        # Left: backgrounds
        bg_g = QGroupBox("Backgrounds"); bg_g.setFixedWidth(165)
        bl   = QVBoxLayout(bg_g)
        afb  = QPushButton("📁 Add folder"); afb.clicked.connect(self._add_bg_folder)
        afi  = QPushButton("🖼 Add image");  afi.clicked.connect(self._add_bg_file)
        bl.addWidget(afb); bl.addWidget(afi)
        self._bg_list_widget = QWidget()
        self._bg_list_layout = QVBoxLayout(self._bg_list_widget)
        self._bg_list_layout.setSpacing(2); self._bg_list_layout.addStretch()
        bgs = QScrollArea(); bgs.setWidgetResizable(True)
        bgs.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bgs.setWidget(self._bg_list_widget)
        bl.addWidget(bgs); root.addWidget(bg_g)

        # Centre: canvas
        centre = QVBoxLayout()
        self._progress = QProgressBar(); self._progress.setVisible(False)
        self._progress.setFixedHeight(10); centre.addWidget(self._progress)
        self._moth_canvas = MothCanvas()
        self._moth_canvas.moth_clicked.connect(self._on_moth_clicked)
        centre.addWidget(self._moth_canvas, 1)
        self._status_label = QLabel("Seed a population to begin.")
        self._status_label.setStyleSheet("color:#aaa;font-size:11px;")
        centre.addWidget(self._status_label)
        cw = QWidget(); cw.setLayout(centre); root.addWidget(cw, 1)

        # Right: controls
        ctrl = QVBoxLayout(); ctrl.setSpacing(5)

        click_g = QGroupBox("Click action")
        click_l = QVBoxLayout(click_g)
        self._kill_radio    = QRadioButton("Kill mode"); self._kill_radio.setChecked(True)
        self._inspect_radio = QRadioButton("Inspect mode")
        self._kill_radio.toggled.connect(self._on_click_mode_changed)
        click_l.addWidget(self._kill_radio); click_l.addWidget(self._inspect_radio)
        ctrl.addWidget(click_g)

        mode_g = QGroupBox("Evolution mode")
        mode_l = QVBoxLayout(mode_g)
        self._mode_interactive = QRadioButton("Interactive\n(kill to discard)")
        self._mode_automatic   = QRadioButton("Automatic\n(fitness)")
        self._mode_interactive.setChecked(True)
        mode_l.addWidget(self._mode_interactive); mode_l.addWidget(self._mode_automatic)
        ctrl.addWidget(mode_g)

        gen_g = QGroupBox("Generator (L1)")
        gen_l = QVBoxLayout(gen_g)
        from generators import REGISTRY
        self._gen_combo = QComboBox()
        for nm in REGISTRY: self._gen_combo.addItem(nm)
        gen_l.addWidget(self._gen_combo)
        self._layer2_check = QCheckBox("Evolve 2-layer stack\n(Generator tab L2)")
        self._layer2_check.setToolTip(
            "Jointly evolves both generator layers using the L2 settings "
            "(generator, palette, blend, opacity) from the Generator tab. "
            "Inspect populates both layers.")
        gen_l.addWidget(self._layer2_check)
        ctrl.addWidget(gen_g)

        pop_g = QGroupBox("Population")
        pop_l = QGridLayout(pop_g)
        pop_l.addWidget(QLabel("Size:"), 0, 0)
        self._pop_spin = QSpinBox(); self._pop_spin.setRange(4, 64)
        self._pop_spin.setValue(EVOLUTION["population_size"])
        pop_l.addWidget(self._pop_spin, 0, 1)
        ctrl.addWidget(pop_g)

        moth_g = QGroupBox("Moth size")
        moth_l = QVBoxLayout(moth_g)
        self._moth_slider = QSlider(Qt.Orientation.Horizontal)
        self._moth_slider.setRange(50, 250); self._moth_slider.setValue(self._moth_size)
        self._moth_size_lbl = QLabel(f"{self._moth_size} px")
        self._moth_slider.valueChanged.connect(self._on_moth_size)
        moth_l.addWidget(self._moth_slider); moth_l.addWidget(self._moth_size_lbl)
        self._cover_lbl = QLabel(); self._cover_lbl.setWordWrap(True)
        moth_l.addWidget(self._cover_lbl)
        self._pop_spin.valueChanged.connect(lambda _: self._update_coverage())
        ctrl.addWidget(moth_g)

        w_g = QGroupBox("Fitness weights")
        wl  = QVBoxLayout(w_g)
        self._weight_sliders: dict[str, QSlider] = {}
        for key, label in [("color","Colour"),("texture","Texture"),
                            ("disruption","Disruption")]:
            rw = QHBoxLayout(); rw.addWidget(QLabel(label+":"))
            sl = QSlider(Qt.Orientation.Horizontal); sl.setRange(0, 100)
            sl.setValue(int(EVOLUTION["fitness_weights"][key]*100))
            lb = QLabel(f"{EVOLUTION['fitness_weights'][key]:.2f}"); lb.setFixedWidth(30)
            sl.valueChanged.connect(lambda v, l=lb: l.setText(f"{v/100:.2f}"))
            rw.addWidget(sl); rw.addWidget(lb)
            self._weight_sliders[key] = sl; wl.addLayout(rw)
        ctrl.addWidget(w_g)

        self._run_btn = QPushButton("▶  Seed & Run"); self._run_btn.setFixedHeight(34)
        self._run_btn.setStyleSheet(
            "QPushButton{background:#2e6b2e;color:white;font-weight:bold;border-radius:4px;}"
            "QPushButton:hover{background:#3d8a3d;}")
        self._run_btn.clicked.connect(self._on_run); ctrl.addWidget(self._run_btn)

        self._next_btn = QPushButton("⟳  Next generation")
        self._next_btn.setEnabled(False)
        self._next_btn.clicked.connect(self._on_next_gen); ctrl.addWidget(self._next_btn)

        self._stop_btn = QPushButton("⏹  Stop")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop); ctrl.addWidget(self._stop_btn)

        # ── Vision filter ──────────────────────────────────────────────────────
        vis_g = QGroupBox("Animal vision filter")
        vis_g.setToolTip(
            "Simulate how a game animal perceives the scene.\n"
            "Applied to both moth thumbnails and background display.\n"
            "When active, fitness is also evaluated through that animal's\n"
            "colour vision — evolution optimises for concealment from that animal.")
        vis_l = QVBoxLayout(vis_g)
        vis_l.setSpacing(2)
        self._vis_combo = QComboBox()
        for key, (label, _) in VISION_FILTERS.items():
            self._vis_combo.addItem(label, userData=key)
        self._vis_combo.currentIndexChanged.connect(self._on_vision_changed)
        vis_l.addWidget(self._vis_combo)
        info = QLabel("Filter applies to display\nand fitness evaluation.")
        info.setStyleSheet("color:#888;font-size:9px;")
        vis_l.addWidget(info)
        ctrl.addWidget(vis_g)

        ctrl.addStretch()
        cw2 = QWidget(); cw2.setFixedWidth(200); cw2.setLayout(ctrl)
        root.addWidget(cw2)

    # ── click mode ────────────────────────────────────────────────────────────

    def _on_click_mode_changed(self, kill_checked):
        self._moth_canvas.set_kill_mode(kill_checked)

    # ── vision filter ─────────────────────────────────────────────────────────

    def _on_vision_changed(self, _idx: int):
        self._vision_filter = self._vis_combo.currentData()
        # Refresh display immediately with current results
        self._update_canvas_bg()
        if self._results:
            self._place_moths(self._results)

    def _apply_vision(self, img_bgr: np.ndarray) -> np.ndarray:
        return apply_vision_filter(img_bgr, self._vision_filter)

    def view_background(self) -> tuple[str, np.ndarray] | None:
        """(name, BGR image): the part of the active background that moths are seen
        against on this tab, without the vision filter, for the palette."""
        img = self._bg_manager.get_whole(self._bg_manager.active_index)
        if img is None:
            return None
        c = self._moth_canvas
        W, H = c.view_size or (c.width(), c.height())
        path = self._bg_manager.paths[self._bg_manager.active_index]
        return os.path.splitext(os.path.basename(path))[0], visible_region(img, W, H)

    # ── backgrounds ───────────────────────────────────────────────────────────

    def _add_bg_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select background folder")
        if folder:
            self._bg_manager.add_folder(folder)
            self._refresh_bg_list(); self._update_canvas_bg()

    def _add_bg_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select background image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp)")
        if path:
            self._bg_manager.add_file(path)
            self._refresh_bg_list(); self._update_canvas_bg()

    def _refresh_bg_list(self):
        while self._bg_list_layout.count() > 1:
            item = self._bg_list_layout.takeAt(0)
            if item.widget(): item.widget().deleteLater()
        for i, path in enumerate(self._bg_manager.paths):
            th = self._bg_manager.get_thumbnail(i, 140)
            if th is None: continue
            pix = bgr_to_qpixmap(th)
            lbl = QLabel()
            lbl.setPixmap(pix.scaled(150, 90, Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation))
            lbl.setToolTip(path); lbl.setCursor(Qt.CursorShape.PointingHandCursor)
            idx = i
            lbl.mousePressEvent = lambda _, j=idx: self._select_bg(j)
            self._bg_list_layout.insertWidget(self._bg_list_layout.count()-1, lbl)

    def _select_bg(self, i):
        self._bg_manager.set_active(i); self._update_canvas_bg()

    def _update_canvas_bg(self):
        # The whole image: the MothCanvas paintEvent scales it with
        # KeepAspectRatioByExpanding, cropping only what the canvas's shape
        # requires. (A square request here cropped landscape images to their
        # centre square first: a third of a 16:9 photo was lost.)
        bg = self._bg_manager.get_whole(self._bg_manager.active_index)
        if bg is not None:
            bg = self._apply_vision(bg)
        self._moth_canvas.set_background(bgr_to_qpixmap(bg) if bg is not None else None)

    # ── moth size ─────────────────────────────────────────────────────────────

    def _on_moth_size(self, val):
        self._moth_size = val; self._moth_size_lbl.setText(f"{val} px")
        if self._results: self._place_moths(self._results)
        else:             self._update_coverage()

    # ── moth placement ────────────────────────────────────────────────────────

    def _place_moths(self, results):
        # Same seed within a generation (re-placing after a moth-size change),
        # a new one for every generation; own generator, so breeding is unaffected.
        rng = random.Random(self._placement_seed)
        sz = self._moth_size
        W  = max(self._moth_canvas.width(),  300)
        H  = max(self._moth_canvas.height(), 300)
        spots, crowded = place_discs(len(results), sz, W, H, rng)
        moths = []
        for i, ((img, scores, gn1, p1, gn2, p2), (x, y)) in enumerate(zip(results, spots)):
            display = _composite_for_display(img)
            display = self._apply_vision(display)   # apply animal vision filter
            th  = make_thumbnail(display, sz)
            pix = _disc(bgr_to_qpixmap(th))
            m = Moth(i, pix, x, y, sz)
            m.fitness   = scores.get("total", 0.0)
            m.gen_name  = gn1; m.params  = p1
            m.gen_name2 = gn2; m.params2 = p2
            moths.append(m)
        self._moths = moths
        self._moth_canvas.set_moths(moths)
        self._update_coverage(crowded)

    def _update_coverage(self, crowded: bool = False):
        c   = self._moth_canvas
        cov = coverage(self._pop_spin.value(), self._moth_size,
                       max(c.width(), 300), max(c.height(), 300))
        if crowded:
            text = f"Moths cover {cov:.0%} of the view: no room to keep them apart, some overlap."
        elif cov > MAX_COVER:
            text = f"Moths cover {cov:.0%} of the view, over {MAX_COVER:.0%}: use smaller or fewer moths."
        else:
            text = f"Moths cover {cov:.0%} of the view."
        warn = crowded or cov > MAX_COVER
        self._cover_lbl.setText(text)
        self._cover_lbl.setStyleSheet(
            f"color:{'#e0a030' if warn else '#888'};font-size:10px;")

    # ── moth click ────────────────────────────────────────────────────────────

    def _on_moth_clicked(self, index):
        alive  = sum(1 for m in self._moths if not m.killed)
        killed = len(self._moths) - alive
        mode   = "Kill" if self._kill_radio.isChecked() else "Inspect"
        self._status_label.setText(
            f"Gen {getattr(self._population,'generation',0)} [{mode} mode]: "
            f"{alive} alive, {killed} killed.")
        if mode == "Kill" and index < len(self._moths):
            c = self._moth_canvas
            self._kill_log.click(index, self._moths[index].killed,
                                 c.scene_image(), c.scene_image(with_moths=False),
                                 [[m.x, m.y, m.size] for m in self._moths], Moth.shape)
        if index < len(self._results):
            img, scores, gn1, p1, gn2, p2 = self._results[index]
            self.candidate_chosen.emit(img, scores, gn1, p1, gn2, p2)

    # ── evolution controls ────────────────────────────────────────────────────

    def _get_weights(self):
        return {k: sl.value()/100.0 for k, sl in self._weight_sliders.items()}

    def _get_l2_config(self):
        if not self._layer2_check.isChecked(): return None
        if self._layer2_provider is None:      return None
        return self._layer2_provider()

    def _on_run(self):
        from evolution.population import Population

        # Always read the freshest locked params directly from the generator panel
        # (covers the case where lock state changed but lock_changed signal wasn't
        # fired because no param value changed simultaneously)
        gen_panel = getattr(self, "_gen_panel_ref", None)
        if gen_panel is not None:
            self._locked_params  = gen_panel.get_locked_params()
            self._locked_params2 = gen_panel.get_locked_params2()

        gen_name = self._gen_combo.currentText()
        l2       = self._get_l2_config()

        # L2 palette: comes from the palette object inside the L2 config
        colors2_hex = []
        if l2 is not None:
            pal2 = l2.get("palette")
            if pal2 is not None:
                try:
                    colors2_hex = [
                        "#{:02x}{:02x}{:02x}".format(r, g, b)
                        for r, g, b in pal2.as_rgb()
                    ]
                except Exception:
                    colors2_hex = []

        pop = Population(
            size            = self._pop_spin.value(),
            generator_type  = gen_name,
            colors          = self._palette or [],
            base_params     = (self._seed_params_hint or {}) if self._seed_gen_hint == gen_name else {},
            use_layer2      = l2 is not None,
            generator_type2 = l2["generator"] if l2 else "",
            base_params2    = l2["params"]    if l2 else {},
            blend_mode2     = l2["blend"]     if l2 else "normal",
            opacity2        = l2["opacity"]   if l2 else 0.5,
            colors2         = colors2_hex,
            locked_params   = self._locked_params,
            locked_params2  = self._locked_params2,
        )

        # Generation 0 is drawn at random over every unlocked setting (a hint supplies only the
        # locked and non-evolvable ones): small variations on one hint started too alike.
        pop.seed()

        self._population = pop
        self._moths = []; self._moth_canvas.clear_moths()
        self._run_worker()

    def _on_next_gen(self):
        if self._population is None: return
        if self._mode_interactive.isChecked() and self._moths:
            kept = [m.index for m in self._moths if not m.killed]
            self._kill_log.selection(kept)
            self._population.apply_user_selection(kept)
        else:
            self._population.evolve_step()
        for m in self._moths: m.killed = False
        self._moth_canvas.clear_moths()
        self._run_worker()

    def _on_stop(self):
        if self._worker: self._worker.abort()
        try:
            from generators.recursive_fractal import set_abort; set_abort(True)
        except Exception: pass
        self._stop_btn.setEnabled(False)
        self._status_label.setText("Stopped.")

    def _run_worker(self):
        if self._thread and self._thread.isRunning(): return
        self._run_btn.setEnabled(False); self._next_btn.setEnabled(False)
        self._stop_btn.setEnabled(True); self._progress.setVisible(True)
        self._progress.setRange(0, self._population.size); self._progress.setValue(0)
        self._status_label.setText(f"Generation {self._population.generation}…")

        self._thread = QThread()
        self._worker = _EvoWorker(self._population, self._bg_manager,
                                  self._get_weights(), APP["preview_size"],
                                  vision_filter=self._vision_filter)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._progress.setValue)
        self._worker.finished.connect(self._on_worker_done)
        self._worker.error.connect(self._on_worker_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.error.connect(self._thread.quit)
        self._thread.start()

    def _on_worker_done(self, results):
        self._results = results
        self._placement_seed = random.randrange(2**32)
        self._update_canvas_bg(); self._place_moths(results)
        bgm = self._bg_manager
        self._kill_log.generation(
            self._population.generation,
            "interactive" if self._mode_interactive.isChecked() else "automatic",
            bgm.paths[bgm.active_index] if len(bgm) else None,
            self._vision_filter, self._worker._weights, results,
            [ind.origin for ind in self._population.individuals],
            self._population.colors,
            self._extraction_provider() if self._extraction_provider else None)
        self._run_btn.setEnabled(True); self._next_btn.setEnabled(True)
        self._stop_btn.setEnabled(False); self._progress.setVisible(False)
        best = max((s.get("total", 0) for _, s, *_ in results), default=0)
        l2_tag = " [2-layer]" if self._layer2_check.isChecked() else ""
        self._status_label.setText(
            f"Gen {self._population.generation}{l2_tag}: "
            f"{len(results)} moths, best={best:.3f}. "
            f"{'Click to kill (right-click undoes), then Next generation.'
               if self._kill_radio.isChecked() else 'Click to inspect.'}")

    def _on_worker_error(self, msg):
        self._run_btn.setEnabled(True); self._next_btn.setEnabled(False)
        self._stop_btn.setEnabled(False); self._progress.setVisible(False)
        self._status_label.setText("Worker error — see console.")
        print("=== Evolution worker error ===\n", msg)

    # ── public ────────────────────────────────────────────────────────────────

    def set_palette(self, palette):
        self._palette = list(palette)
        if self._population: self._population.colors = self._palette

    def set_seed_params(self, gen_name: str, params: dict):
        self._seed_gen_hint    = gen_name
        self._seed_params_hint = params
        if self._gen_combo.findText(gen_name) >= 0:
            self._gen_combo.setCurrentText(gen_name)

    def set_locked_params(self, locked: set[str]):
        """Called by MainWindow whenever the user toggles a lock checkbox."""
        self._locked_params = locked

    def set_locked_params2(self, locked: set[str]):
        """Called by MainWindow whenever the user toggles a layer-2 lock checkbox."""
        self._locked_params2 = locked

    def on_tab_activated(self):
        self.wants_fullwidth.emit(True); self._update_canvas_bg(); self._update_coverage()

    def on_tab_deactivated(self):
        self.wants_fullwidth.emit(False)
