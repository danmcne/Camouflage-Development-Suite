"""
Check the Evolution tab and its kill log, offscreen.

Runs Urban Geometric over a made-up wide background (coloured blotches) and checks that
  - nothing is logged before the first click;
  - the canvas shows the whole background, cut down only where its shape
    differs from the canvas's, and the Palette tab's "Evolution view" source
    is exactly that region;
  - a hint sent for another generator leaves this one's settings alone, and
    Seed & Run with a hint draws generation 0 at random over the unlocked
    settings, keeping the hint's locked and fixed ones;
  - moths are discs: the logged scene shows the clicked moth inside its disc
    and background outside every disc, and a click in a box corner misses;
  - in kill mode, hovering over a moth marks nothing on screen;
  - a killed moth vanishes from the screen and cannot be clicked again, and a
    right-click brings it back;
  - the clicks and the selection in the log match what the panel did;
  - the log records the palette and the last extraction (method, sources,
    colours), and the Palette tab records an extraction from the view;
  - Next generation carries over at most half the population, all survivors;
  - placement is new for each generation (two generation 0s differ), the same
    when re-placed within a generation, and leaves Python's global random
    generator alone;
  - moths never overlap up to 25% coverage, and the panel warns above it or
    when there is no room.
The log goes to a temporary folder. This checks the code runs correctly; the
patterns are random and say nothing about camouflage.

    python tests/check_evolution_tab.py
"""
import glob, json, os, random, shutil, sys, tempfile, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import Qt, QPoint
from PyQt6.QtTest import QTest

app = QApplication(sys.argv)
from ui.evolution_panel import EvolutionPanel, place_discs, coverage, MAX_COVER
from ui.color_panel import ColorPanel
from evolution.background_manager import BackgroundManager
from evolution.kill_log import KillLog
from utils.rendering import qpixmap_to_bgr

SIZE = 6


def wait_for_generation(panel, timeout=60):
    t0 = time.time()
    while not panel._next_btn.isEnabled():
        app.processEvents(); time.sleep(0.01)
        assert time.time() - t0 < timeout, "generation did not finish"


def disc(shape, x, y, s, margin=1.5):
    """Masks of pixels well inside and well outside the disc in box (x, y, s)."""
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    d = np.hypot(xx - (x + s / 2 - 0.5), yy - (y + s / 2 - 0.5))
    return d < s / 2 - margin, d > s / 2 + margin


def layout(panel):
    return [[m.x, m.y, m.size] for m in panel._moths]


def overlaps(spots, size):
    return sum(np.hypot(a[0] - b[0], a[1] - b[1]) < size
               for i, a in enumerate(spots) for b in spots[i + 1:])


def check_placement():
    W, H, n = 1443, 879, 16                      # session 1's canvas and population
    size = int(2 * np.sqrt(0.24 * W * H / (n * np.pi)))
    assert coverage(n, size, W, H) <= MAX_COVER
    rng = random.Random(0)
    for _ in range(200):
        spots, crowded = place_discs(n, size, W, H, rng)
        assert not crowded and overlaps(spots, size) == 0, "moths overlap below 25% coverage"
        assert all(0 <= x <= W - size and 0 <= y <= H - size for x, y in spots)
    spots, crowded = place_discs(n, 300, W, H, rng)    # ~90% coverage: cannot fit
    assert crowded


def check_hint_start(bgm):
    """Generation 0 from a Collage hint with count locked (drawn only, not rendered)."""
    from generators import get_generator
    panel = EvolutionPanel(bgm)
    panel.set_palette(["#4b5320", "#8b7d6b", "#2f2f2f", "#c2b280"])
    hint = get_generator("Collage").default_params()
    hint.update(bg_color_idx=0, tint_strength=0.8, count=40, placement_mode="grid",
                shape_folder=os.path.join(ROOT, "collage_patterns", "confetti_pattern"))
    panel.set_seed_params("Collage", hint)
    panel.set_locked_params({"count"})
    panel._pop_spin.setValue(40)
    panel._run_worker = lambda: None
    panel._on_run()
    inds = panel._population.individuals
    assert len(inds) == 40 and {i.origin for i in inds} == {"random"}, {i.origin for i in inds}
    assert all(i.params["count"] == 40 and i.params["placement_mode"] == "grid"
               and i.params["shape_folder"] == hint["shape_folder"] for i in inds), "lost a locked or fixed setting"
    for k in ("bg_color_idx", "tint_strength"):
        share = np.mean([i.params[k] == hint[k] for i in inds])
        assert share < 0.5, f"{k}: {share:.0%} of generation 0 kept the hint's value"
    assert len({i.params["bg_color_idx"] for i in inds}) == 4, "generation 0 missed a palette colour"
    panel.deleteLater()


def check_view(bgm):
    """A wide canvas, like the full-width tab: the old square load cut off the sides."""
    panel = EvolutionPanel(bgm); panel.resize(1800, 650); panel.show(); app.processEvents()
    panel._update_canvas_bg(); app.processEvents()
    canvas = panel._moth_canvas
    W, H = canvas.width(), canvas.height()
    assert W > 1.4 * H and canvas.view_size == (W, H), (W, H, canvas.view_size)
    name, view = panel.view_background()
    whole = cv2.imread(bgm.paths[0])
    assert name == "wide" and view.shape[1] == whole.shape[1], "the view lost the image's sides"
    assert abs(view.shape[1] / view.shape[0] - W / H) < 0.01, "the view's shape is not the canvas's"
    thumb = lambda im: cv2.resize(im, (96, round(96 * H / W)), interpolation=cv2.INTER_AREA).astype(int)
    diff = np.abs(thumb(view) - thumb(canvas.scene_image(with_moths=False))).mean()
    assert diff < 2, f"the canvas shows another part of the background (mean difference {diff:.1f})"
    cp = ColorPanel(); cp.view_provider = panel.view_background
    cp._on_add_view()
    paths = cp.image_viewer.get_source_images()
    assert len(paths) == 1 and np.array_equal(cv2.imread(paths[0]), view), "palette source is not the view"
    cp._on_extraction_requested("perceptual", 4)
    ex = cp.last_extraction(0)
    assert ex and ex["method"] == "perceptual" and ex["n"] == 4, ex
    assert ex["sources"] == [os.path.basename(paths[0])] and ex["colors"] == list(cp.get_palette(0)), ex
    assert cp.last_extraction(1) is None, "extraction recorded for the other layer"
    cp._layer_tabs.setCurrentIndex(1); cp._on_extraction_requested("median_cut", 3)
    assert cp.last_extraction(1)["method"] == "median_cut" and cp.last_extraction(0) == ex, \
        "an extraction for layer 2 recorded as layer 1's"
    panel.close()


def main():
    log_dir = tempfile.mkdtemp(prefix="kill_log_check_")
    bgm = BackgroundManager()
    blotches = np.random.default_rng(0).integers(0, 256, (16, 24, 3), np.uint8)
    wide = os.path.join(log_dir, "wide.png")                 # wider than tall, so a square load shows
    cv2.imwrite(wide, cv2.resize(blotches, (1200, 800), interpolation=cv2.INTER_CUBIC))
    bgm.add_file(wide)
    check_hint_start(bgm)
    check_view(bgm)
    panel = EvolutionPanel(bgm)
    panel._kill_log = KillLog(log_dir)
    palette = ["#4b5320", "#8b7d6b", "#2f2f2f", "#c2b280"]
    panel.set_palette(palette)
    extraction = dict(method="kmeans", n=4, sources=["x-view.png"], colors=palette)
    panel._extraction_provider = lambda: extraction
    panel.set_seed_params("Collage", {"placement_mode": "random", "shape_folder": ""})
    panel._gen_combo.setCurrentText("Urban Geometric")       # a hint for another generator
    panel._pop_spin.setValue(SIZE)
    panel.resize(1100, 750); panel.show(); app.processEvents()

    panel._on_run(); wait_for_generation(panel)
    assert not glob.glob(os.path.join(log_dir, "*.jsonl")), "wrote before any click"
    assert all(ind.params["placement_mode"] == "tiled" and "shape_folder" not in ind.params
               for ind in panel._population.individuals), "a Collage hint leaked into Urban Geometric"

    # placement: apart, stable within a generation, global generator untouched
    first, state = layout(panel), random.getstate()
    assert overlaps([(x, y) for x, y, _ in first], first[0][2]) == 0, "moths overlap"
    warned = lambda: any(w in panel._cover_lbl.text() for w in (f"over {MAX_COVER:.0%}", "no room"))
    assert "%" in panel._cover_lbl.text() and not warned(), panel._cover_lbl.text()
    panel._place_moths(panel._results)
    assert layout(panel) == first, "re-placing moved the moths"
    assert random.getstate() == state, "placement reseeded the global generator"

    canvas = panel._moth_canvas
    top = panel._moths[-1]                       # drawn last, so never covered
    centre = top.rect().center()
    assert top.contains(centre) and not top.contains(QPoint(top.x + 1, top.y + 1))

    app.processEvents()                          # let the layout settle before the reference image
    scene_before = canvas.scene_image()
    QTest.mouseMove(canvas, centre); app.processEvents()
    assert canvas._hover == top.index, "hover not registered, so the next line tests nothing"
    assert np.array_equal(qpixmap_to_bgr(canvas.grab()), scene_before), \
        "hovering marks a moth in kill mode"
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=centre)      # kill
    shown = qpixmap_to_bgr(canvas.grab())
    inside, outside = disc(shown.shape, top.x, top.y, top.size)
    assert np.array_equal(shown[outside], scene_before[outside])
    assert not np.array_equal(shown[inside], scene_before[inside]), "killed moth still drawn"
    QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=centre)     # undo
    assert not top.killed
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=centre)      # kill again
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=centre)      # hits what is beneath, if anything
    assert top.killed, "a vanished moth was clicked"
    beneath = [m.index for m in panel._moths if m.killed and m is not top]

    kept      = [m.index for m in panel._moths if not m.killed]
    survivors = [panel._population.individuals[i] for i in kept]
    shown_results = panel._results
    panel._on_next_gen(); wait_for_generation(panel)
    carried = [ind for ind in panel._population.individuals
               if any(ind is s for s in survivors)]
    assert len(panel._population.individuals) == SIZE
    assert len(carried) == min(len(kept), SIZE // 2), (len(carried), len(kept))

    (path,) = glob.glob(os.path.join(log_dir, "*.jsonl"))
    recs = [json.loads(line) for line in open(path)]
    img = lambda iid: cv2.imread(os.path.join(log_dir, "images", iid + ".png"))

    assert [r["type"] for r in recs] == \
        ["generation", "scene"] + ["click"] * (3 + len(beneath)) + ["selection"], recs
    gen, scene, clicks, sel = recs[0], recs[1], recs[2:-1], recs[-1]

    assert len(gen["moths"]) == len(shown_results) == SIZE
    assert gen["palette"] == palette and gen["extraction"] == extraction, "palette or extraction not logged"
    assert {m["origin"] for m in gen["moths"]} == {"random"}
    for m, (pattern, scores, *_) in zip(gen["moths"], shown_results):
        assert np.array_equal(img(m["image"]), pattern) and m["scores"] == scores
    assert [c["action"] for c in clicks] == ["kill", "revive", "kill"] + ["kill"] * len(beneath)
    assert [c["moth"] for c in clicks] == [top.index] * 3 + beneath
    assert {c["scene"] for c in clicks} == {scene["id"]}
    assert all(0 <= a["t"] <= b["t"] for a, b in zip(clicks, clicks[1:]))
    assert sel["kept"] == kept and top.index not in kept
    assert scene["shape"] == "disc" and scene["rects"] == first

    shot, bg = img(scene["id"]), img(scene["background"])
    x, y, s = scene["rects"][top.index]
    inside, _ = disc((s, s), 0, 0, s)
    assert np.array_equal(shot[y:y+s, x:x+s][inside], qpixmap_to_bgr(top.pixmap)[inside]), \
        "scene does not show the clicked moth in its disc"
    off_moths = np.ones(shot.shape[:2], bool)
    for x, y, s in scene["rects"]:
        off_moths &= disc(shot.shape, x, y, s)[1]
    assert np.array_equal(shot[off_moths], bg[off_moths]), \
        "scene differs from the background outside the discs"
    assert not np.array_equal(shot, bg)

    # a new generation 0 gets a new placement
    panel._on_run(); wait_for_generation(panel)
    assert panel._population.generation == 0 and layout(panel) != first, \
        "generation 0 placed the moths in the same spots again"

    # big moths: the panel warns
    panel._moth_slider.setValue(250); app.processEvents()
    c = panel._moth_canvas
    assert coverage(SIZE, 250, c.width(), c.height()) > MAX_COVER
    assert warned(), panel._cover_lbl.text()

    shutil.rmtree(log_dir)
    print(f"evolution tab check passed ({len(recs)} records)")


check_placement()
main()
