# Roadmap: evolving camouflage against a person's eye

Started 2026-12-10. Read this first when picking the work up again.

## Goal

Find out which automatic fitness score, if any, predicts which moths the user kills first,
across backgrounds and styles of camouflage. Then let that score (or a model learned from the
user's kills) drive automatic evolution, with the user checking now and then.

The user's own observation (April 2026): interactive evolution gives good camouflage in about
10 generations, and the Collage generator does best. The automatic fitness in
`core/fitness.py` has never been tested against a person.

## Where we are

The work of 10–12 December 2026 was published as one commit. The session logs (`kill_log/`) and the
background photos (`backgrounds/`) are not in the repository: the photos are other people's and
their licences have not been checked.

| Date | What | Where |
|---|---|---|
| 2026-12-10 | Git snapshot of the tool as it was | |
| 2026-12-10 | Kill logging; fixed `qpixmap_to_bgr` (it ignored Qt's row padding) | |
| 2026-12-10 | Session 1: 5 generations, 53 clicks | session 1 log |
| 2026-12-10 | Fixes 1–6 (below), with checks | |
| 2026-12-10 | Session 2: 10 generations after fixes 1–6, 71 clicks (Procedural Noise, antlers) | session 2 log |
| 2026-12-10 | Moths never overlap; panel shows coverage and warns above 25% | |
| 2026-12-10 | Work paused here at the user's request | |
| 2026-12-10 | Step 2: heavy-tailed mutation, random immigrants, origin of each moth logged | |
| 2026-12-10 | Session 3 (step 3): 4 backgrounds × 3 styles, 6 generations each, 664 clicks | session 3 log |
| 2026-12-10 | No hover outline in kill mode; hints no longer leak into other generators; analysis split into runs; local mismatch | |
| 2026-12-11 | Background colour index drawn over the palette's colours, not 0–9 | |
| 2026-12-11 | Canvas shows the whole background (was cut to its centre square); palette from the evolution view | |
| 2026-12-11 | The user's cropped forest backgrounds: `pine-forest-2-crop`, `mixed-forest-crop`, `salamanpera-forest-crop`, `snow-forest-crop`, `dry-grass-crop` (originals beside them) | `backgrounds/` |
| 2026-12-11 | Log records each generation's palette and the last extraction (method, sources, colours) | |
| 2026-12-11 | Session 4: the four palette methods × 2 backgrounds, confetti Collage, 6 generations each; analysed (findings below) | session 4 logs: 4a (run 1; run 2 a mistake), 4b (runs 1–7) |
| 2026-12-11 | Session 4 analysed: `analysis/palette_methods.py`, per-moth measures in `analysis/features.py` | |
| 2026-12-11 | Generation 0 drawn at random over every unlocked setting, also with a hint (was: small variations on the hint) | |
| 2026-12-11 | Session 5: Collage and Procedural Noise on two forest crops, perceptual palette, random generation 0; analysed (`analysis/kill_predictors.py`, shared code in `analysis/moths.py`) | session 5 log |
| 2026-12-12 | Limit on any pattern-only score (`analysis/twin_limit.py`), evenness of backgrounds (`analysis/evenness.py`); two readings of session 5 corrected | |
| next | "Proposed plan" below, awaiting the user | |

Session 1 was recorded before fixes 1–6: square moths, killed moths left on screen, selection
mixed with the automatic score, repeating positions. Keep it as its own condition; do not pool
it with later sessions. Its scene records have no `shape` field.

## Steps

1. **Fixes 1–6.** Done 2026-12-10; see the next section.
2. **Mutation and diversity.** Done 2026-12-10 (`generators/base.py` `mutate`,
   `evolution/population.py` `_immigrants`). Prompted by session 2's population converging on 2
   layouts (seeds) by generation 7. As built:
   - how many settings change: each with probability a/n, a from a power law on 1..ceil(n/2),
     P(a) ~ a^-1.5 (Doerr et al. 2017); at least one; a chosen setting always changes (labels
     are redrawn to a different value, choices take another option, flags flip);
   - how far a number moves: Cauchy step, scale `mutation_strength` = 0.05 of the range
     (was a Gaussian of 0.15 on every setting), reflected at the limits;
   - immigrants: `immigrant_share` = 1/8 of each later generation (2 of 16) are fresh random
     moths, in both modes;
   - each moth's origin is logged (random, hint, immigrant, child, carried, elite): immigrants
     are a built-in baseline, random patterns judged beside evolved ones.
   The constants (power 1.5, scale 0.05, 1/8) are conventional choices, untested here.
   Proposed before building:
   - mutate each setting with some probability instead of every setting every time;
   - heavy-tailed step sizes (mostly small, sometimes large; Doerr et al. 2017; Cauchy steps for
     real numbers), reflecting at the limits instead of clipping;
   - 2–3 random newcomers ("random immigrants") per generation: keeps late generations diverse
     and supplies the fresh patterns that carry most information for step 4.
3. **Collect data.** Done 2026-12-10 as session 3 (6 generations per pair, 72 in all; Collage
   with confetti shapes, except scratches on dry grass). Planned as: 4 backgrounds (pine forest, dry grass, stone wall, snowy forest) × 3 styles
   (Procedural Noise, Collage, one geometric: Digital Camo or Urban Geometric) = 12 pairs. For
   each pair: palette extracted from that background, one seed, 5 generations. About 60
   generations, roughly 50 minutes at session 1's pace. Reseed often: generation 0 carries most of
   the information.
4. **Compare scores against the kills.** Rescore offline from the logged images. Candidates:
   colour (with fixed patches), texture, disruption, their composite, GabRat, local versions
   against the background under each moth, features from a pretrained network.
   Start from session 3's result: where a moth landed matters about as much as its pattern, so
   score each moth at its actual position (to explain the kills) and averaged over all positions
   (a pattern score automatic mode can use), and compare every candidate both ways.
   - Measure: rank correlation between score and kill order within each generation (survivors
     tied last), or a rank-ordered logit.
   - Controls: kills shuffled within generation (null); moth position as a confounder; whole
     sessions held out.
   - Then check whether the best score holds in each of the 12 pairs; add rounds only where it
     doesn't.
5. **Learned model of the user's kills** (surrogate fitness; Eiben & Smith §14.2.3). A pretrained
   network with a small classifier on top, trained on the kill log, judged on held-out sessions
   against step 4's scores. If it wins, automatic mode runs on it and the user judges every few
   generations to correct it. Needs PyTorch (CPU, ~200 MB) and a small pretrained network
   (10–50 MB): ask before downloading. Probably ~100 generations of data.
6. **Optional, later:** an adversarial predator (Reynolds 2023 style), only if checked against the
   user's kills; CMA-ES or Bayesian optimisation for automatic mode once a validated score exists.

### How many generations (from step 4's design)

About 15 comparisons per generation of 16 moths. 80% power at the 5% level (Fisher z):

| Question | ρ≈0.3 | ρ≈0.2 | ρ≈0.1 |
|---|---|---|---|
| Does a score predict kills at all? | ~6 generations | ~15 | ~55 |

Which of two scores matches better: a gap of 0.2 in ρ needs ~15 generations and a gap of 0.1 needs
~60, when the two scores correlate at 0.4 (colour vs texture in session 1). About 20 generations
against the shuffled control will show which column we are in.

## Fixes 1–6 (done 2026-12-10)

1. **Interactive selection used the automatic score.** `apply_user_selection` passed survivors to
   `evolve_step`, which chose the 2 carried-over moths and every tournament winner by automatic
   fitness. Fix: survivors breed equally; up to half the population is carried over unchanged and
   shown again beside new children (Reynolds 2010: cohorts half survivors, half new). If every
   moth is killed, the next generation is a fresh random one.
2. **Square moths.** Straight edges are the strongest cue there is (Reynolds 2010, p. 1).
   Fix: round moths, antialiased, clicked only inside the disc.
3. **Generation 0 piled up at the limits.** Settings were drawn from a wide Gaussian around the
   defaults and clipped: 51% of session 1's generation-0 values sat exactly on a limit.
   Fix: draw each setting uniformly over its range.
4. **The seed was mutated like a number.** A Gaussian step of ~15,000 is just a new layout, so
   every child got a fresh arrangement; crossover averaged two seeds. Fix: seeds and the palette
   index (`bg_color_idx`) are labels (`"nominal": True` in the schema): inherited from one
   parent, occasionally redrawn at random ("random resetting", Eiben & Smith p. 55).
   Found while doing it: crossover also averaged true/false settings (Python counts `True` as
   1), so a blend of True and False came out True almost always. Now one parent's value is taken.
5. **Moth positions repeated.** Placement was seeded with the generation number, so every
   generation 0 used the same 16 spots. It also reset Python's global random generator, so the
   breeding that followed drew the same random numbers in every session. Fix: a fresh
   placement seed per generation, kept if the moth size changes, with its own generator.
6. **Killed moths stayed on screen, faded and crossed.** Reynolds removed eaten prey because
   earlier ones "might interfere with finding the nth most conspicuous prey" (p. 5). Fix: killed
   moths disappear; right-click undoes the last kill.

Carried-over survivors reappear with the same pattern image, so the log's image ids give
repeat judgements of the same pattern: a measure of how consistent the user's eye is.

Not yet addressed:
- 7, the colour score samples random patches (noise ~0.007 against a spread of 0.013–0.023
  between moths in late generations). Belongs with step 4.
- The README says automatic evolution picks backgrounds at random; `random_image()` in
  `evolution/background_manager.py` exists but nothing calls it.
- A moth shows the whole 512-px tile scaled down (to 120 px by default), so pattern features
  appear about 4× smaller on a moth than in the generated image.
- The first click of a generation lags ~0.3 s while the log writes its images.
- Resizing the window does not re-place the moths: they keep their positions while the
  background rescales, and moths can end up off-screen if the window shrinks.
- Changing moth size or vision filter mid-generation re-places the moths and forgets the kills
  on screen (as before the fixes). The log keeps the kills, but the selection then counts those
  moths as survivors. Avoid doing it during data sessions, or carry the kill state over.
- About 13% of children (59 of 460 in session 3, about one per generation) are pixel-identical to
  a moth of the previous generation. In most, the only setting that changed has no effect here:
  a setting of another placement mode (field settings in 'random' mode, `jitter` outside tiled
  mode), `exclude_bg_from_elements`, or `bg_color_idx`. Three Urban Geometric children differed
  in every setting yet matched another moth pixel for pixel; not examined. (`bg_color_idx`
  no longer contributes: fixed 2026-12-11, see Decisions.)
- The live scores (in the log and the inspect label) compare each pattern with the central
  square of the background image, cover-cropped to the pattern's size, not with the area the
  moths are seen against. Sessions 1–3 scores are of that kind. Step 4 rescores against the
  logged scene backgrounds; change the live scores only if automatic mode is to use them.
- The palette was not logged in sessions 1–3 (the pattern images carry the colours). Logged
  from 2026-12-11, with the last extraction, so runs can be grouped by extraction method.
- Dead files: `evolution/population.py.bak`, `generators/recursive_fractal-old.py`.

## Findings, session 3 (preliminary; `analysis/first_look.py`, `analysis/local_mismatch.py`)

The hover outline (and the score under it) was on in kill mode in sessions 1–3; a moth could be
found by sweeping the mouse. Removed after session 3 at the user's request.

- 27–54 s per generation (Procedural Noise slowest); 7–12 kills per generation.
- Evolution beats random by the user's eye: in generations 1+, random newcomers were killed 81%
  of the time (97/120), evolved moths 52% (carried over 48%, new children 56%). Gap +0.29, null
  band ±0.10. Caveat: a newcomer also looks unlike the rest of its generation.
- Logged scores against kill order (as in session 2's table; 72 generations, band ±0.06):

  | | colour | texture | disruption | total |
  |---|---|---|---|---|
  | All moths | +0.20 | +0.24 | −0.23 | +0.10 |
  | Without newcomers | +0.13 | +0.11 | −0.13 | +0.07 |

  Disruption runs backwards on every background and style (high disruption score = found
  early), so the weighted total is worse than colour or texture alone. Without newcomers the
  scores roughly halve: they mostly tell random from evolved. Procedural Noise: colour +0.04,
  total −0.12; Collage: colour +0.33, total +0.28. Dry grass: no score predicts among evolved
  moths. Session 2's question is partly answered: with newcomers and reseeding the scores do
  match beyond chance after generation 0, but weakly (ρ about 0.1).
- Local mismatch (Lab distance between a moth's mean colour and the background it covers),
  without newcomers:

  | | ρ |
  |---|---|
  | where the moth landed | +0.30 |
  | averaged over every spot it could land on (the pattern's part) | +0.17 |
  | the spot's luck (difference of the two) | +0.19 |
  | logged colour score, for comparison | +0.13 |

  Mostly lightness (lightness alone +0.29). Best on pine forest and snowy forest (+0.40–0.46 where
  it landed), weakest on dry grass and stone wall (+0.15). Luck carries most of it on pine and
  snow (+0.37, +0.32), where lightness changes sharply at moth scale, and none on the stone wall. The pattern's part agrees with the
  colour score only at r = +0.31, and beats it by 0.04, which is within noise. So position luck
  is as large as anything the pattern explains: kills judge pattern plus placement, and a score
  that ignores placement has a ceiling well below 1.
- Urban Geometric: the shape (`primitive`) never settled on pine forest (3–4 shapes in every
  generation, survivors spread across them); it settled on hexagons on the stone wall, mostly
  triangles on snow, offset grid on grass. Children whose shape differed from most survivors were
  killed no more often (45/72) than the rest (52/81), so shape switching is not what held it back;
  on pine no shape was better to the user's eye. A shape can be fixed with its lock in the
  Generate tab.
- The user, after the session (2026-12-11):
  - Pine forest has a bright area in the upper left; elsewhere a dark moth does pretty well.
    Snowy forest's lower quarter or so is bright snow, not bright mixed with dark wood or green.
    The moths are fairly large compared with the image and are never covered by any part of it.
    "Perhaps I need to find better images."
  - The stone wall is quite uniform, with disruptions about moth size (single rocks).
  - Dry grass: what works is a nearly uniform colour with very light striping for texture;
    Procedural Noise doesn't work for that at all. Collage with scratch shapes matches the grass's
    lines better than confetti.
  - Urban Geometric with hexagons worked pretty well on the wall (triangles didn't); triangles
    may have worked better in the snowy forest. "The method of camouflage, the primitives used,
    seems to matter quite a lot."
  - If the colour matches, the confetti Collage tends to work quite well when tuned.
  These fit the numbers: luck is large exactly on the two backgrounds with a big bright zone, and
  absent on the wall, whose structure is moth-sized everywhere.
- Found after session 3: the canvas never showed the whole background. The panel loaded it as a
  2048-px square (a centre-square crop), and the canvas then cut that to its own shape: of the
  2800×1575 grass photo only the central 1575×960 was visible, about a third. So in sessions 1–3
  the moths were seen against the image's centre, while the palette came from the whole photo.
  Fixed 2026-12-11.

## Session 4: palette methods (2026-12-11)

- 8 good runs: kmeans, histogram_peaks, median_cut, perceptual, in that order, first on the
  multispectral test image (woodland understory: mixed plants and dead leaves), then on
  `stone-wall-mallorca`. Each: 8 colours extracted from the evolution view of its own background
  only, palette never edited, confetti Collage hint, generations 0–5. The log checks all of this.
- Excluded: run 2 of log 4a (histogram_peaks, 1 generation; its sources
  included a leftover snow-forest view). The user reported it as a mistake.
- Caveat for any analysis: the method order was the same on both backgrounds, so practice or
  fatigue falls on the methods in the same order. There was also a long pause
  inside the understory's median-cut generation 4, so its first-kill time means nothing.
- The user, after the session:
  - Histogram peaks came out almost black and white on the understory: "really bad". The same
    happened on the stone wall: it seems to give high contrast. Even so, it did "okay"
    (understory) and "pretty well" by generation 5: "when the confetti cover well and are the
    right size it does quite well".
  - The backgrounds were of fairly uniform quality, so any location skew is "probably mostly me".
  - The final patterns differ by method, but the user recalls no big difference in quality by
    generation 5. Histogram peaks would probably lose out in the first couple of generations for
    being too high-contrast.
  - Reading: by generation 5, coverage and element size matter more than which palette method
    was used. This bears on step 4's grain-size match.

### Findings (`analysis/palette_methods.py 4a.jsonl:1 4b.jsonl`, ~45 s)

Kill order within generation, 48 generations, without random newcomers (95% band ±0.08; all
starred ones survive a Bonferroni correction for 14 measures):

| measure | ρ | note |
|---|---|---|
| app's colour score (logged) | +0.46 | session 3, same basis: +0.13 overall, +0.20 on Collage |
| app's total score | +0.44 | session 3: +0.07 overall, +0.19 on Collage |
| app's disruption score | −0.21 | reversed: higher score, found sooner (session 3: −0.13 overall, −0.01 on Collage) |
| app's texture score | +0.17 | |
| coverage (share of the moth off its base colour) | +0.35 | more cover, found later |
| colour mismatch, where it landed / averaged over spots / luck | +0.32 / +0.32 / +0.04 | luck ≈ 0 on both: these backgrounds have no big bright zones (session 3: +0.19) |
| lightness spread mismatch, where it landed / averaged | +0.31 / +0.31 | moths were mostly flatter than the background (−10 to −24 L units) |
| element size | +0.12 | nothing once coverage is known (joint fit −0.05, p 0.27) |
| screen position (down, right, from centre) | +0.00, −0.06, −0.08 | no search-pattern skew |

- Colour, lightness spread and coverage each carry their own information: in a joint fit all
  stay clear of the shuffled null (p < 0.0002), also alongside the app's colour score.
- Out of sample (weights fitted on 7 runs, tested on the 8th, rotated), using only measures an
  automatic score could compute: app's colour score alone +0.46; plus colour mismatch, lightness
  spread and coverage +0.53. Gain +0.07, 95% interval over runs +0.03 to +0.11; better in 27/48
  generations. Placebo (random numbers in place of spread and coverage): gain −0.01, largest
  +0.00 in 20 draws.
- Random newcomers killed 93% (74/80), evolved moths 42% (233/560); similar under every method
  (newcomers 80–100%, evolved 36–46%). Evolution worked about equally well with all four palettes.
- Methods, between runs (2 per method; histogram peaks against the rest can reach p = 1/16 at
  best): no difference in outcome is detectable. Histogram-peaks moths stayed closer to the
  background's lightness spread (gens 4–5: +8.7 L units over the rest, p 0.06), and flatness is
  what got moths killed, which fits the user's view that its contrast stopped hurting by gen 5.
- Slow starts: 9 of 48 generations had the first kill after 15–35 s, then kills 1–2 s apart; 6
  of the 9 were histogram peaks (3 per background; p 0.06, the smallest possible). The user: on a
  few generations they paused for a while; the first
  couple of kills are usually very easy, so the first-kill delay means little. The kill clock
  starts when the moths appear, so the generation wait is not in it; from the log's timestamps
  that wait was 9.5–17 s (median 12), about half of it the texture score's per-pixel Python loop
  (`core/fitness.py` `_radial_profile`, ~0.4 s a moth).
- The app's disruption score (checked after the user suggested that many small confetti score
  high on disruption but blend into one blob at display size): it is not higher for small
  confetti (with element size +0.15, count −0.09, coverage −0.11, within generation). It tracks
  poor colour match (−0.30 with the colour score); with colour score, lightness spread and
  coverage in the same fit its own effect nearly vanishes (−0.08, p 0.05). The blob part holds:
  moths flatter than the background at display size were found sooner. The user: what works
  better is a kind of multi-scale disruption. For step 4: measure at display size and across
  scales.
- Frozen for session 5 (fitted on all 8 runs, applied to within-generation ranks, signs as in
  the script: mismatches negated): 0.295 app's colour score + 0.287 colour (pattern) + 0.156
  |contrast| (pattern) + 0.261 coverage. Prediction: on session 5's Collage runs it beats the
  app's colour score alone (session 4, out of sample: +0.53 vs +0.46); on other generators,
  lightness-spread match adds to the colour score.
- Design flaw found: generation 0 starts almost wholly from the hint's base colour index (0), and
  what sits at index 0 depends on the method (histogram peaks and median cut put the most common
  bin first; kmeans and perceptual are in arbitrary cluster order). Distance from the background's
  average to that starting colour ran from 7 (perceptual, wall) to 132 (histogram peaks, wall).
  So the methods' generation-0 differences are mostly this ordering, not the palettes. On the
  understory, histogram peaks had no colour within 80 of the background's average (the others:
  within 16).

## Session 5: Collage and Procedural Noise on forest crops (2026-12-11)

- Runs (7 generations each, perceptual palette, 8 colours, generation 0 random, nothing locked):
  mixed forest Noise, mixed forest Collage, snowy forest Collage, snowy forest Noise, in that
  order (alternated as proposed).
- The user, after the session:
  - Procedural Noise doesn't look good on the mixed forest. Maybe the trees are too much in the
    foreground: where the circles cut foreground trees, the moths are very visible.
  - Again the bottom part of the snowy forest makes the patterns stand out: the user trimmed the
    snow but not the trunks.
  - In the snowy forest, overwhites would basically work if one were standing at some depth in
    the forest rather than painted over it, "but that doesn't mean that overwhites would be
    better".

### Findings (`analysis/kill_predictors.py` on session 5, ~35 s)

Evolved moths, kill order within generation; all runs ±0.10 (95%), a single run about ±0.2.

| measure | all | mixed Noise | mixed Collage | snowy Collage | snowy Noise |
|---|---|---|---|---|---|
| colour mismatch where it landed | +0.30 | +0.20 | +0.26 | +0.40 | +0.33 |
| colour, pattern part / luck | +0.18 / +0.16 | −0.06 / +0.19 | +0.29 / −0.00 | +0.39 / +0.13 | +0.08 / +0.33 |
| lightness spread match (pattern) | +0.20 | +0.02 | +0.24 | +0.25 | +0.28 |
| coverage | +0.13 | +0.05 | +0.05 | +0.40 | +0.02 |
| app's colour score | +0.25 | +0.12 | +0.44 | +0.46 | −0.02 |
| app's disruption score | −0.07 | −0.16 | +0.01 | −0.13 | −0.00 |
| lower on screen | −0.19 | +0.03 | −0.08 | −0.23 | −0.48 |
| rim cuts few lines (new) | −0.17 | −0.07 | −0.07 | −0.05 | −0.47 |

- Prediction 1 (frozen): not confirmed. On the two Collage runs the frozen combined score gave
  +0.48, the app's colour score +0.45: difference +0.03, better in 9 of 14 generations, p 0.47.
  Session 4's gain from coverage and spread did not clearly carry over to new backgrounds; the
  app's colour score itself replicated on Collage (+0.44, +0.46; session 4 +0.46).
- Prediction 2 (frozen): confirmed. On Noise, lightness-spread match adds to the app's colour
  score (+0.17, p 0.02), and the colour score itself predicts nothing there (+0.07, p 0.36; session
  3 Noise +0.04). On Noise, colour mattered through where the moth landed (luck +0.19, +0.33),
  not through the pattern.
- Placement mattered again (colour luck +0.16 overall; on the understory and wall +0.04). Snowy
  forest: moths lower on the screen were found sooner (−0.23 Collage, −0.48 Noise), the band the
  user pointed to; session 3's snowy forest the same (−0.54 to −0.70 in all three styles).
- The rim measure (background lines crossing the moth's edge, for the user's remark on foreground
  trees) does not support the remark. Its sign was first misread here: −0.47 on snowy forest Noise
  (−0.50 to −0.63 in session 3's) means moths whose edge cut MORE lines were found LATER; probably
  they avoided the plain snow. On the mixed forest, where the remark was made, −0.07 in both
  runs. It averages over the whole rim, so it may miss one trunk edge. Not settled.
- Random newcomers killed 88% (42/48), evolved moths 51% (170/336). Mixed forest Noise: 60% of
  evolved moths killed, the most, and nothing predicts its kill order well: consistent with
  "doesn't look good" (all conspicuous).
- Corrected 2026-12-12: this section first said that scores predicted best on surfaces (wall,
  understory) and worse on scenes with depth. That mixed up background and generator. With
  Collage alone the app's colour score gave +0.46 on the understory and wall and +0.44, +0.46 on
  the forest crops; the overall figure fell in session 5 because half its runs were Noise.
  What does go with the background is placement luck: about 0 on the wall in every style
  (−0.01 to +0.02, sessions 3 and 4), +0.20 to +0.45 on session 3's pine and snowy forest. What
  counts is evenness at the moths' size, not whether the picture has depth.

## Limits and backgrounds (2026-12-12)

- Identical moths in one generation show how much the pattern decides (`analysis/twin_limit.py`;
  in simulated kills its limit matches what a perfect score reaches). Highest possible
  correlation for a pattern-only score: Collage, sessions 4–5: 0.77 (95% 0.66 to 0.85), where the
  app's colour score reaches 0.46. Noise, sessions 3–5: 0.64 (0.37 to 0.79), where it reaches
  0.04. Geometric: too few copies to say. Finding one copy may help find the other, which would
  put these limits too high.
- Evenness (`analysis/evenness.py`, lower is more even): stone wall 11, dry-grass-crop 12,
  salamanpera-forest-crop 15, pine-forest-2-crop 17, mixed-forest-crop 19, snow-forest-crop 24,
  understory 25, session 3's snowy forest 35 and pine forest 37 (whole picture; session 3 showed
  only the centre). Placement luck roughly follows it, but the understory had little luck (+0.08).
  It does not see foreground objects: salamanpera is full of trunks wider than a moth.

## Proposed plan (2026-12-12, awaiting the user)

1. Step 4 offline, on the 148 generations logged in sessions 3–5; no new kills needed. Candidates:
   lightness-spread match, GabRat, and texture and disruption measured at display size and at
   several scales (the user's multi-scale idea). Main target: a score that works on Noise and
   Geometric as well as Collage. Hold out whole sessions.
2. A small learned score first: a weighted sum of those measures fitted to the kills, before
   PyTorch. A pretrained network only if it beats that on held-out sessions.
3. The deciding test: evolve automatically under each rival score, then put the winners in one
   scene, e.g. 4 each from the app's total, the new score, the user's own evolved moths and random
   ones. Which group survives? About 10 scenes show a kill-share gap of 0.3. A score that
   predicts kills among moths bred by hand can still be exploited when evolution optimises it, so
   correlation alone does not settle the goal. Uses the groups design below.
4. Housekeeping: leave the disruption score out of the total until redesigned; compare against the
   visible background, not its central square; speed up the texture score (~6 s a generation).
5. Further ideas: two-layer moths (large shapes under confetti, Layer 2 already exists) and kills at
   two display sizes, both for multi-scale disruption; whether unusual moths survive longer than
   common ones (search image; Bond & Kamil 2002), testable on the logs; depth in the display.

## Next: methods and palette methods side by side (proposed 2026-12-11, not built)

The user: the method of camouflage and its primitives seem to matter a lot, and confetti Collage
does well when the colours match; the user also wonders which palette extraction method is best.
Both questions are answered most directly by moths of different kinds in the same scene.

- Groups ("demes", Reynolds 2010): each generation shows k groups with a fixed number of moths
  each, e.g. 4 × 4. A group is a generator with its settings and a palette. Each group breeds
  only from its own survivors, with its own immigrants; a group killed out is reseeded.
- Compare one thing at a time: methods with one palette, or the four extraction methods (K-means,
  histogram peaks, median cut, perceptual) on one generator, each extracted from the evolution
  view. Patterns already carry their own colours (`CamoPattern.colors`), so a per-group palette
  needs no new rendering.
- Log the group of each moth and the group's definition; measure kill share per group within
  generation, with kills shuffled within generation as the null.
- Size: with 4 moths per group per generation, a kill-share gap of 0.3 between two groups shows
  in about 10 generations, a gap of 0.15 in about 40 (80% power, two proportions). The
  newcomer-vs-evolved gap in session 3 was 0.29.
- Caveat: a group's kill share mixes how good the method can get with how fast it evolves.
- Urban Geometric ran with placement 'field_driven' on pine and grass but 'random' on stone wall
  and snow: placement mode does not evolve and was taken from the last hint, which for the later
  runs was a Collage one. Fixed after session 3 (a hint applies only to its own generator).

## Findings, session 2 (preliminary; `analysis/first_look.py`, `analysis/per_generation.py`)

- About 42 s per generation; 5–10 kills per generation; right-click undo never used.
- Carried-over survivors survived the next round more often than new children: 44/68 (65%)
  against 39/76 (51%). Expected direction, not yet beyond chance (Fisher p = 0.13).
- Before the overlap fix, 1–8 pairs of moths overlapped per generation at only 14% coverage.
- Distinct seeds per generation fell from 16 to 2 by generation 7: later generations are
  near-copies (fix 4 keeps a parent's seed 92.5% of the time).
- Logged scores against kill order (Spearman within generation, survivors tied last, 5000
  within-generation shuffles):

  | | colour | texture | disruption | total |
  |---|---|---|---|---|
  | Session 1, 5 generations | +0.54 | +0.64 | −0.30 | +0.52 |
  | Session 2, 10 generations | −0.08 | +0.11 | −0.03 | +0.00 |
  | Session 2, generation 0 only | +0.61 | +0.59 | −0.49 | +0.26 |

  Shuffled-kill 95% band: ±0.23 (session 1), ±0.16 (session 2). Session 1's match is not
  caused by its score-chosen carry-over: without carried-over moths it is +0.49. Positive means
  the score ranks the moths you kill last as best camouflaged.
- Open question: why the match vanished in session 2 after generation 0. Candidates: later
  generations were near-copies (few layouts), so little pattern difference for any score to
  see and position may decide kills; round moths; vanishing kills; chance. Two sessions on one
  background and one style cannot separate these. Step 2's newcomers and reseeding every 5
  generations (step 3) should.
- To ask the user: generation 9's first kill came at 66 s (others 2–11 s). A pause, or hard
  to find?

## Findings, session 1 (none use the kills except the consistency check)

- About 50 s per generation: ~21 s clicking, ~29 s generating (Procedural Noise).
- Within-generation spread of the total score fell 5–8× after generation 0 (texture 30×).
- Rescoring one pattern 20 times: colour score SD ~0.007, total ~0.003.
- Within generations, colour vs disruption r = −0.78, texture vs disruption −0.55,
  colour vs texture 0.42. The composite multiplies them, so they partly cancel.

## Decisions

- 2026-12-10: the log stores the scene as first shown plus each click, not a recording; nothing
  is written until the first click of a generation.
- 2026-12-10: a network should first learn the user's kills (surrogate), not compete against
  the patterns (adversary); see references. Proposed; the user has not decided.
- 2026-12-10: the user approved fixes 1–6; mutation and immigrants (step 2) not yet.
- 2026-12-10: the user said go ahead with step 2.
- 2026-12-10: the user: moths must never overlap, with a warning if they cover more than 25%
  of the view. Done: random placement keeping centres a diameter apart; at 25% there is always
  room (random disc placement jams near 55%).
- 2026-12-10: the user: no highlight on hover in kill mode, since it gives hidden moths away.
  Done; inspect mode keeps its outlines.
- 2026-12-11: the user approved fixing `bg_color_idx`. It ran 0–9 while rendering clamps it to
  the palette, so with 4 colours 7 of 10 values meant the last colour: generation 0 was skewed
  toward it and most redraws changed nothing. Now a setting marked `"palette_index": True` is
  drawn and redrawn over the palette's actual colours (`n_colors`, passed by the population and
  the hint seeding); with one colour it is not mutated.
- 2026-12-11: the user: take the palette from what is visible on the Evolution tab. Done: the
  canvas now loads the background whole; the Palette tab's "🧬 Evolution view" adds the visible
  region (unfiltered, at the size last painted on the Evolution tab) as a source image, so any of
  the four extraction methods and the colour picker work on it. Clear the other sources first
  to extract from the view alone.
- 2026-12-11: the user: the canvas must crop to fill itself, and people may also want colours
  from the whole image. Both hold: the canvas scales to cover and trims the overflowing direction,
  centred; "Add images…" still extracts from whole images.
- 2026-12-11: the user, on the session 4 findings: generation 0 should be diverse, not minor
  changes from whatever the Generate tab holds; locks keep their values. Done: Seed & Run
  always draws generation 0 like a fresh population (`Population.seed`); the hint supplies
  only locked and non-evolvable settings (origin "random", no longer "hint"). In session 4 the
  user killed most of generation 0, which was nearly all one base colour, leaving any with a
  different one to diversify the population.
- 2026-12-11: the user: compare methods and palette methods side by side "when possible",
  noting that some methods may suit some backgrounds better, though confetti Collage seems
  good anyway. Design above; not built yet.
- 2026-12-10: up to half the population is carried over (Reynolds' half survivors, half new);
  the user kills a variable number, so without a cap a light round would show mostly old moths.

## Running and checking

- Run: `python main.py`, in an environment with `requirements.txt` installed.
- Checks: `python tests/check_evolution_tab.py` (Evolution tab and log,
  offscreen, ~15 s), `python tests/check_population.py` (selection,
  first draw, label settings, mutation and immigrants, ~1 s) and
  `python tests/check_analysis.py` (the analysis loader, per-moth measures and the limit, ~8 s). Each fix was planted back as a bug and the
  matching check failed.
- Log format: docstring of `evolution/kill_log.py`.
- First-look analysis: `python analysis/first_look.py <file in kill_log/>`,
  `analysis/per_generation.py <files>` and `analysis/local_mismatch.py <file>` (~1.5 min).
  `analysis/load.py` splits a log into runs (a run starts at each generation 0).
  Session 4: `analysis/palette_methods.py FILE[:SKIP] ...` (~45 s); session 3 onward:
  `analysis/kill_predictors.py FILE[:SKIP] ...` (~35 s; shared code in `analysis/moths.py`,
  measures in `analysis/features.py`) and `analysis/twin_limit.py FILE[:SKIP] ...`. Backgrounds:
  `analysis/evenness.py`.

## References

Papers and books:

- Reynolds, C. (2010). *Interactive evolution of camouflage*. ALife XII.
  The same idea as this tool: humans click the 5 most conspicuous of 10 disc-shaped prey;
  eaten prey erased (p. 5); cohorts half survivors, half new; demes; ~5000 clicks a run;
  15–30 min a sitting; risk of the user "gaming" the task (p. 6); proposes synthetic predators.
- Harrington, K., Freeman, J. & Pollack, J. (2014). *Coevolution in hide and seek: camouflage
  and vision*. ALife 14. Saliency-model predators: on simple backgrounds
  prey and predators stayed "engaged while drifting away from their environment" (p. 7).
- Eiben, A. E. & Smith, J. E. (2015). *Introduction to Evolutionary Computing*, 2nd ed.
  Random resetting p. 55; random immigrants pp. 190–191; interactive EAs ch. 14, user fatigue
  p. 216, surrogate fitness models pp. 218–219.

Web:

- Reynolds, C. (2023). *Coevolution of Camouflage*. ALIFE 2023. https://arxiv.org/abs/2304.11793
  CNN predator (3.2M parameters, pretrained on synthetic "find the conspicuous disk", learning
  during its life) against evolving textures; ~3.5 h a run on a laptop CPU; about 1 run in 2–3
  succeeds on hard backgrounds; no human test.
- Fennell, J. et al. (2021). *The Camouflage Machine*. Evolution 75(3):614–624,
  doi:10.1111/evo.14162. Networks trained on human detection data predict untested patterns; a
  GA optimises the prediction; best result harder for people to find than a military pattern.
- Talas, L. et al. (2020). *CamoGAN*. Methods in Ecology and Evolution 11(2),
  doi:10.1111/2041-210x.13334. GAN arms race between prey pattern and predator.
- Hancock, G. & Troscianko, J. (2022). *CamoEvo*. Evolution, doi:10.1111/evo.14476.
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9314924/ ImageJ toolbox for human-predator
  camouflage evolution; 10–30 generations at 1–2 min each.
- Troscianko, J., Skelhorn, J. & Stevens, M. (2017). *Quantifying camouflage: how to predict
  detectability from appearance*. BMC Evol. Biol. 17:7.
  https://pmc.ncbi.nlm.nih.gov/articles/PMC5217226 GabRat (Gabor edge-disruption ratio) was the
  best predictor of human capture times.
- Doerr, B., Le, H. P., Makhmara, R. & Nguyen, T. D. (2017). *Fast Genetic Algorithms*. GECCO,
  doi:10.1145/3071178.3071301. https://arxiv.org/abs/1703.03334 Power-law mutation rates.
- Bond, A. B. & Kamil, A. C. (2002). *Visual predators select for crypticity and polymorphism
  in virtual prey*. Nature 415:609–613. Blue jays hunting digital moths (cited by Reynolds 2010).
