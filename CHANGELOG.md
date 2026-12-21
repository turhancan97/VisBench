# Changelog

All notable changes to VisBench are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versioning is
[semantic](https://semver.org/spec/v2.0.0.html).

Each released section is written to be pasted straight into a GitHub release,
so it stands on its own rather than assuming you have read the ones above it.

## [Unreleased]

### Added

- **`--backbone module:attr` on the CLI** (#188). `visbench run`, `show` and
  `cache clear` accept `module:attr` or `path/to/file.py:attr`, naming a
  `CustomBackbone` or a factory returning one, so your own model can be probed
  from the shell. The name must be distinct (a registered name or the default
  `"custom"` is refused), since a collision would replace another model's
  column on a board. It is constructed before `run()` seeds, as the Python
  escape hatch is, and a test pins that both paths train an identical head.

### Fixed

- **A probe loaded from an artifact could not be saved again.** The dense,
  detection and instance-segmentation probes record their head recipe in
  `fit()`, which a loaded probe never runs, so `save_probe` (and therefore
  `push_probe`) refused it as unfitted. `load_probe` now restores the recipe
  from the artifact. Found while republishing the Hub heads in 25c; no number
  changes. A save → load → save test pins it.

## [0.29.0] — 2026-12-18

**A measurement release: eleven boards re-measured, and the dense boards no
longer rank a backbone's feature scale.**

The linear dense heads were fitted on raw features at one fixed learning rate,
so a backbone's feature *scale* could move its rank (24b showed two columns
swap places when moved onto each other's scale). This release standardises
features per channel before the head on nine dense boards, at a learning rate
chosen per board on a held-out slice of the training split, and resamples every
dense target onto its image (they sat a sub-pixel off). All eleven affected
boards were re-run and re-swept at five seeds.

- **Upgrading**: **these eleven boards' numbers change**, and their records
  carry a `+std` protocol (nine boards) and `target_resample: pil_nearest`, so
  they never share a ranking with 0.28.1's. `--target-resample torch_nearest`
  reproduces any earlier cell exactly. The schema is unchanged at v9. Two
  published readings are withdrawn; see `CORPUS_FINDINGS.md`. Six standardised
  boards reproduce to about three decimals rather than ~1e-7, so quote them to
  three (`orientation` to 0.1 deg).

### Changed

- **Eleven boards re-measured: the dense boards are standardised, and every
  dense target sits on its image** (#172, #173, step 25b-2). Nine dense boards
  (`depth`, `generic_segmentation`, `semantic_segmentation`, `scene_parsing`,
  `edge`, `keypoints2d`, `occlusion_edge`, `corner`, `orientation`) now run
  with features standardised before the linear head, at the learning rate
  25b-1 chose for each, and protocol `<name>+std`. `surface_normal` and
  `instance_segmentation` keep their protocol, with targets aligned. All 154
  cells were re-run and re-swept at five seeds. **These boards' numbers
  change**: scores rise on all nine standardised boards, `mae_vitb16` loses
  `occlusion_edge` to `dinov2_vitb14`, five last places move, and the swept
  boards separate better (174 of 208 adjacent pairs ordered, up from 152).
  Two published readings are withdrawn (`scene_parsing` ranking with the VOC
  board over its own frames; the weakest VOC pair reading shared images), and
  six standardised boards reproduce to a measured floor rather than ~1e-7:
  quote them to three decimals, `orientation` to 0.1 deg. The old cells stay in
  the append-only corpus; `SUPERSEDED_PROTOCOLS` decides which one a board
  shows. Details in `CORPUS_FINDINGS.md`.

- **Dense targets now land exactly on their images** (#173). Before, every
  dense target was resized with torch's left-aligned nearest-neighbour while
  its image went through PIL's centre-aligned resize, so targets sat a
  sub-pixel off (1.6% of a VOC label map moved). Targets are now resampled
  with PIL's nearest-neighbour by default (`target_resample="pil_nearest"`,
  `--target-resample`). **`torch_nearest` reproduces every published cell**:
  its fingerprint equals the published one on all nine affected boards, while
  the aligned default gets a new one, so the two never share a board. No
  published number moves until the boards are re-run (25b-2). Oracle ceilings
  change by at most 0.01 (`results/controls/target_alignment.json`).
- **No Slurm file hard-codes a node to avoid any more** (#194). Four excluded
  `dgx1` from when it was degraded (2026-09); two excluded `dgx2` from when its
  NFS stalled (2026-11-25), and the healthy node has swapped since. The new
  `slurm/node_check.sbatch` times `import torch` on a node: on 2026-11-27, 2 s
  on `dgx1` against 70 s on `dgx2`. Pass the slow one as `--exclude` on the
  command line. A test keeps excludes out of the files.
- **`SAVE_DIR=` on `scripts/build_corpus.sh`, and
  `scripts/publish_saved_probes.py`** (25c). Republishing into Hub repositories
  that are already public cannot be done "private first" in place, because
  `--push-to` uploads straight into an existing repository. Heads are now saved
  locally, checked (each run reproduces its corpus cell within the board's
  measured floor, and loads back with no `task=`), and uploaded only with
  `--publish`.

### Added

- **An opt-in feature standardiser for the ten dense probes** (#172, step 25a):
  `--standardize` on the CLI, `standardize=True` in Python. Every feature
  channel is mapped to mean 0 and standard deviation 1 before the head, using
  statistics computed once on the training split. It exists because step 24b
  showed the linear dense boards read a backbone's feature *scale*: multiplying
  two columns' features by a constant reversed their order on three boards. With
  it on, a constant rescaling cannot move a score, which a fast test and a GPU
  control (`results/controls/scale_control_std.jsonl`) both check. **Off by
  default, and no published number moves.** A standardised run records
  `standardize: true` and a `+std` protocol suffix, so it never shares a ranking
  with a raw one. The statistics travel inside a saved probe, and the flag is
  refused with `--finetune-blocks`. The control also found that standardised
  features **underfit at probe3d's ten-epoch, 5e-4 schedule** (`train_loss`
  rises on five of seven boards, and `surface_normal` worsens from 38° to
  52-57°). Re-running the boards (25b) therefore starts by choosing a schedule
  for standardised features.
- **A learning rate per dense board for standardised features** (step 25b-1,
  `results/controls/lr_sweep.jsonl`). Each rate is chosen on a fixed held-out
  slice of the training split, one per board and shared by every backbone. At
  rates of 2e-3 to 2e-2, standardised features beat raw on nine of ten boards.
  `surface_normal` does not at any rate, and stays raw (#201). No published
  number moves.

- **An explainer video's source**, under `video/`: a 3.5-minute Manim film with
  Kokoro-82M narration and subtitles, for ML researchers. It covers probing, the
  disagreeing boards, the seed sweeps, the feature-scale control and the timm
  double crop. Every number on screen is read from the corpus and controls
  through `video/extract_data.py`, which asserts the counts the narration says.
  Narration and picture are locked to the audio clock, and a scene refuses to
  render if anything leaves the frame or covers the subtitles. Rendered files
  are gitignored, and the folder is excluded from the sdist. Not part of the
  package. **Published on YouTube** (https://www.youtube.com/watch?v=giKxewO0-lo), linked from the README
  and embedded on the docs landing page.

### Fixed

- **A wrong sentence about the image-level probes.** The 24b write-up, the
  roadmap and the scale-control script said the classification probes
  standardise features before fitting. They can, but every published
  classification-family cell ran with `standardize=False`. Corrected in all
  three places; no number changes.
- **probe3d's arXiv link pointed at an unrelated paper.** Every citation of
  El Banani et al. (CVPR 2024) carried `arXiv:2404.08476`, which is a NeurIPS
  paper on uncertainty quantification; probe3d is
  [`2404.08636`](https://arxiv.org/abs/2404.08636). Corrected in the README,
  `NOTICE`, `.zenodo.json`, `visbench/__init__.py` and seven module docstrings.
  No measurement or code path changes. Releases up to 0.28.1 on PyPI and Zenodo
  keep the wrong link, since an archived version cannot be edited.

## [0.28.1] — 2026-11-25

**A bug-fix release: every published probe head now loads with the one line
its model card shows.**

`load_probe_from_hub(repo, backbone=backbone)` raised `TypeError` for
`detection`, `semantic_segmentation` and `instance_segmentation`, because
their constructors require `num_classes` and the loader never read it back
from the artifact, where it was already stored. On 0.28.0 and earlier, pass
`task=visbench.get_probe(name, num_classes=...)` instead. The release also
completes the Hub set to 32 public heads: sixteen probes, each against
DINOv2-S/14 and DINOv2-B/14.

- **Upgrading**: no number changes, and the schema is unchanged at v9.

### Fixed

- **`load_probe` / `load_probe_from_hub` can rebuild every probe from its
  artifact.** With no `task=`, the loader called `visbench.get_probe(name)`.
  That raised `TypeError` for `detection`, `semantic_segmentation` and
  `instance_segmentation`, whose constructors require `num_classes`. So the
  one-line load printed on every model card failed for those heads, four of
  them public since 2026-08-07. The value was already stored in the artifact's
  `task_params`, and every required constructor argument is now read from
  there. A test rebuilds all twenty probes this way, so a future probe that
  doesn't record a required argument fails in CI rather than on a user's
  machine.
- `scripts/publish_collection.py` listed only the ten probes from the first
  push, and refused to collect the heads of the seven trained probes added
  since. It now lists all seventeen, pinned against `list_probes()` by a test.

### Added

- **Twelve more trained heads on the Hub**: `fine_grained_classification`,
  `vehicle_classification`, `instance_segmentation`, `scene_parsing`,
  `orientation` and `relative_pose`, each against DINOv2-S/14 and DINOv2-B/14.
  That makes thirty-two public heads. Each was pushed private, checked to
  reproduce its corpus cell and to load back through the Hub, then made
  public. `scene_classification`'s heads were deleted unpublished: its DINOv2 cells are
  among the four that today's pipeline does not reproduce.

## [0.28.0] — 2026-11-25

**A fourteenth backbone, and a finding about what three dense boards rank.**

`clip_convnext_base` has `convnext_base`'s architecture, trained with CLIP on
LAION-2B. Before it, every CNN in the corpus was ImageNet-1k supervised, so
"CNN" and "supervised on IN1k" could not be told apart. Its board (24b) answers
that differently per board, and a control run alongside it shows that three
linear dense boards rank feature *scale* as well as representation.

- **It leads `scene_classification` and `vehicle_classification`**, both
  previously led by `siglip_vitb16`. It comes last on `generic_segmentation`
  and `orientation`. The corpus is now twenty boards of fourteen backbones
  (280 cells).
- **The dense linear heads are not scale-invariant.** Moving the two ConvNeXts
  onto each other's feature scale reverses that pair on
  `generic_segmentation`, `semantic_segmentation` and `depth`, by 50-190 seed
  deviations. A seed sweep cannot detect this, and the fourteen columns
  already span 9.7x in scale. Read a placement on those three boards with the
  control beside it (`results/controls/README.md`).
- **Readings re-measured at fourteen columns.** 152 of 208 adjacent pairs are
  ordered and none reverses. 15 of 16 correlational claims hold on every
  re-fit. `detection` is the one board that ranks by neither objective nor
  grid.
- **Upgrading**: no existing number changes. The new column adds records, and
  the schema is unchanged at v9.

### Added

- **`clip_convnext_base`, a fourteenth backbone** (24a): `convnext_base`'s
  architecture trained with CLIP on LAION-2B (`convnext_base.clip_laion2b`).
  Every CNN in the corpus was ImageNet-1k supervised, so "CNN" and
  "supervised on IN1k" moved together on every board; this row varies objective
  and data at fixed architecture. Registered at 224px like every other column,
  although its checkpoint is 256px native. Verified on the real weights: a 7x7
  grid at 1024 channels, `pooled` equal to the mean of `dense`, all four stages
  extractable, and the full frame kept under CLIP's normalisation. **No board
  yet** — the corpus run is 24b.
- `tests/test_backbone_guide.py`: every registered backbone must be named in
  `docs/guides/backbones.md`, which had been missing `dino_vitb8` since it was
  added.
- **`clip_convnext_base`'s board** (24b): twenty cells, one per probe, so the
  corpus is twenty boards of fourteen backbones (280 cells), and every seed
  sweep carries the new column at five seeds. **It leads `scene_classification`
  and `vehicle_classification`**, both taken from `siglip_vitb16`, and comes
  last on `generic_segmentation` and `orientation`. Against `convnext_base`,
  the same architecture supervised on ImageNet-1k, the CLIP objective is ahead
  on the localised high-level boards, `occlusion_edge` and `relative_pose`, and
  behind on Imagenette and the linear dense boards. Read the next entry before
  quoting the dense half of that.
- **The feature-scale control** (24b; `results/controls/scale_control.jsonl`,
  `scripts/run_scale_control.py`, `scripts/analyse_scale_control.py`,
  `slurm/scale_control.sbatch`). The linear dense heads fit raw features at a
  fixed learning rate. Multiplying the two ConvNeXt columns' features onto each
  other's scale removes nothing a linear head could use, yet it **reverses
  that pair on `generic_segmentation`, `semantic_segmentation` and `depth`**.
  It moves `edge` the other way and leaves `surface_normal` and `orientation`
  alone. A gate at ×1 reproduces every published cell. A seed sweep cannot see
  this effect, because every seed shares the scale.
- `scripts/measure_feature_scale.py` and `results/controls/feature_scale.json`:
  the fourteen columns span 9.7x in feature scale. Holding the feature grid
  fixed, scale still tracks the two semantic boards, and no geometry or
  low-level board.
- `scripts/merge_sweep_refit.py --add` appends a new column to the live seed
  sweeps. It refuses a backbone a sweep already holds, and a column whose seeds
  differ from the existing ones.

### Changed

- **Readings re-measured at fourteen columns** (24b). Coefficients on the probe
  pages and the overview were re-read. Several quoted totals moved: 152 of 208
  adjacent pairs are ordered, 56 tied and none reversed, and 20 of 187 board
  pairs change sign under a re-fit. The high-level tier is still two clusters
  on every re-fit, but the localised one is looser.
  `semantic_segmentation`/`scene_classification` fell from +0.582 to +0.349,
  and about half of that comes from the new column's feature scale.
  `semantic_segmentation` and `scene_parsing` now correlate with the feature
  grid more than with pretraining size, partly through that same fitting
  artefact. `detection` is the one board that ranks by neither.
- `clip_convnext_base`'s `orientation` cell was re-run before the board was
  read. Its first run sat outside the board's seed-0 tolerance against its own
  sweep, with a different fit, so the run that reproduces was appended and the
  tolerance left unchanged.

### Fixed

- `docs/probes/high-level/vehicle_classification.md` said every row reaches
  `train_top1` 0.985 or better. That has been false since 23a re-ran
  `convnext_base`, which reaches 0.979.

### Found

- **The held-out `scene_classification` sweep stays held out, and the reason is
  now pinned down** (23d). Re-sweeping its four non-timm columns reproduces the
  committed sweep bit for bit, so the sweep is deterministic and the four
  published cells from 2026-09-10 are what today's pipeline does not reproduce.
  23b had read the opposite. One consequence is visible on the board:
  `dinov2_vits14` and `dino_vitb8` should be quoted as tied, because the board
  mixes cells from two pipeline states. No published number moves.

## [0.27.0] — 2026-10-14

**Nine of the thirteen corpus columns were measured on a frame cropped twice.
This release corrects the corpus, and published numbers move.**

Every timm backbone (`convnext_base`, both ResNets and six ViTs) re-cropped an
image the dataset had already cropped, so its features covered the central
87.5-95% of a frame whose dense targets span all of it. The release measures
the effect (22c), makes the full frame the default and re-runs all 180 affected
board cells (23a), re-fits every seed sweep on the corrected boards (23b), and
re-reads every number the documentation quotes (23c).

- **Four boards change leader**, all to `dino_vitb8`: `edge`,
  `generic_segmentation`, `keypoints2d` and `orientation`. The
  `generic_segmentation` change is a tie under a re-fit.
- **The corrected boards are more orderable**: 143 of 192 adjacent pairs are
  ordered at five seeds, against 126, and **no pair reverses**, against three.
- **`detection` is the one board that scores lower full-frame** — measured, not
  explained.
- **Upgrading**: a timm number from an earlier release is not comparable with
  one from this release; the backbone key now ends `/crop1`. To reproduce an
  earlier cell, pass `TimmBackbone(..., crop_pct=None, name=...)` under a
  distinct name. The schema is unchanged at v9.

### Found

- **Every timm backbone re-crops the image a dataset has already cropped.**
  VisBench datasets resize and centre-crop to 224; DINOv2 and open_clip then
  resize and crop to the same size, which is a no-op. A timm backbone applies
  its checkpoint's eval transform — resize to `224 / crop_pct`, crop 224 — so at
  `crop_pct` 0.875-0.95 its features cover the central 87.5-95% of a frame
  whose dense target and correspondence homography span all of it. That is
  `convnext_base`, both ResNets and all six timm ViTs. Found while scoping a
  fourteenth column, and confirmed by pushing a column-encoded image through
  each backbone's real `preprocess`.

### Added

- **`TimmBackbone(crop_pct=..., name=...)`**. Added by 22c as an opt-in that
  removes the second crop; **23a made the full frame the default** (below).
- **The control** (`results/controls/crop_control.jsonl`,
  `scripts/run_crop_control.py`, `slurm/crop_control.sbatch`,
  `scripts/analyse_crop_control.py`): the nine timm columns on four boards
  without the second crop, under each cell's exact published command, behind a
  gate that reproduces the published cells (deltas 0.0 to 1.9e-05).
- `tests/scripts/test_board_coefficients_quoted.py` recomputes the coefficients
  the shipped pages and the vehicle docstring quote, through
  `analyse_board_correlates.py`, and fails when a page drifts from the corpus.
  Checked against the cropped corpus: it fails on 20 of its 22 cases.

### What it measured

- **The timm ViTs were understated by up to 32%**: +10-32% on `edge`, +10-20%
  on `correspondence`, +4-8% on `generic_segmentation`, within ±2.4% on
  `depth`. The CNNs move by −3/+4%.
- **Two of the four boards change leader**, both to `dino_vitb8`:
  `generic_segmentation` (from `dinov2_vitb14`) and `edge` (from `mae_vitb16`).
- **The finest grid pays most**, which **retracts most of the 15a/15b reading
  that a linear board cannot see feature resolution**: `dino_vitb8`'s gap over
  `dino_vitb16` on `edge` is +0.0985 without the crop, against +0.0007
  published.

### Changed — the corpus is corrected (23a)

- **`TimmBackbone` defaults to `crop_pct=1.0`**: preprocessing is now a no-op on
  a dataset-cropped image, as it already was for DINOv2 and open_clip. The
  cache key gains `/crop1` (`timm/convnext_base/fb_in1k/224/crop1`), so no
  cropped feature can be served in its place. `crop_pct=None` restores the
  checkpoint's crop and reproduces a pre-23a cell; it, and any other
  non-default value, requires a distinct `name`.
- **All 180 timm cells re-run and appended** (598 records, still 260 board
  cells). `SUPERSEDED_KEYS` in `visbench.results.leaderboard` lets each
  `.../crop1` record replace its old key under the same name — only for the
  nine listed pairs; any other key change still raises. Every cell was gated
  before the merge (`scripts/analyse_crop_control.py --rerun`): corrected key,
  V100, a training block, and the 36 cells overlapping 22c's control within
  1e-4.
- **Four boards change leader, all to `dino_vitb8`**: `edge`,
  `generic_segmentation`, `keypoints2d`, `orientation`. `mae_vitb16` is now
  first on three boards, not five; `resnet18` is last on nine. Board orderings
  otherwise mostly hold (Spearman +0.93 to +1.00 before against after).
- **`detection` scores lower without the crop** (timm ViTs −6%, CNNs −12.5%),
  under an identical configuration — the one board that moves the other way.
  Measured, not explained.
- **The seed sweeps are read against the boards they were fitted on**, through
  the new `leaderboard.pinned_to_keys`. `test_resolution_control.py` now reads
  the board as rendered rather than every record, and `generic_segmentation`
  is no longer a DINOv2-B lead.

### Changed — the seed sweeps re-fitted on the corrected boards (23b)

- **The nine timm columns of all seventeen sweeps were re-fitted under
  `/crop1`** — 765 runs, five seeds each, every seed-0 row reproducing its 23a
  cell within the board's tolerance (`relative_pose` and the four
  classification boards exactly). The new `scripts/merge_sweep_refit.py`
  splices them in, replacing a column's rows rather than appending beside them,
  and archives the cropped sweeps unchanged under `results/controls/pre23a/`.
- **The corrected boards are more orderable, and none reverses**: 143 of 192
  adjacent pairs ordered, 49 tied, 0 reversed, against 126, 63 and 3. All three
  reversals were on the cropped boards. A threshold on the gap could not sort
  12 of 16 boards (11 before).
- **Placements**: 18 of 20 first places and 15 of 20 last places survive a
  re-fit (17 and 13). `edge`'s lead is now solid (t = +24.9, a coin flip at
  +0.11 before), and **`generic_segmentation`'s new `dino_vitb8` lead is a tie**
  with `dinov2_vitb14` (t = +0.66), so that leader change is within re-fit
  noise.
- **Correlations**: 15 of 16 claims still hold on every re-fit, and the
  vehicle "closest partner" superlative still fails (its two partners read
  +0.874 apiece on the seed-mean boards). `scene_parsing` now ranks by neither
  objective nor grid on every seed rather than four of five.
- **The "not biased high" check is calibrated against a measured null**: the
  published draws sit at a mean percentile of 0.57, and any one seed read as
  the published draw gives 0.44-0.56. 22b's 0.45-0.55 band had never been
  measured against that scatter.

### Changed — the prose re-read on the corrected corpus (23c)

- **Every number the documentation quotes about the nine corrected columns is
  re-read**: board-pair coefficients, tier means, structural correlations,
  scores, ranks and tables, on the probe pages, the overview, the reading guide,
  the vehicle docstring and example, and `CORPUS_FINDINGS.md`. 23a had moved all
  of them and the generated tables were the only part updated. Findings entries
  that are dated narratives keep the values their step measured and gain a
  "re-read on the corrected corpus" block.
- **Readings that changed, not just numbers**:
  - `relative_pose` agrees with its own mid-level tier slightly more than with
    low-level (+0.678 against +0.630); it was the other way round, so it ranks
    with *geometry* rather than with low-level geometry. Its near-orthogonality
    to the image-level boards stands.
  - The reading guide said a finer grid is "close to invisible" on the linear
    boards. On the corrected boards `dino_vitb8` beats `dino_vitb16` on all five
    low-level boards (`edge` +0.0985, `corner` +0.0864), and the page says so.
  - On `semantic_segmentation`, holding the pretraining data fixed no longer
    leaves the grid correlation at exactly 0.000 (+0.300 over the eight
    ImageNet-1k backbones), and dropping DINOv2 leaves +0.240, not +0.071.
    Pretraining still beats the grid on that board.
  - `instance_segmentation`'s box and mask halves agree at +0.912, not +0.986;
    the box half still ranks with geometry.
  - Three superlatives went to boards added since they were written: CUB's
    strongest partner, the highest high-level pair, and semantic
    segmentation's nearest neighbour.
- Some numbers were wrong before 23a as well: the detection page had the CLIP
  pair the wrong way round, and the vehicle example misquoted its own
  coefficient.

### Fixed

- `analyse_correlation_seeds.py` refuses a sweep set that holds one backbone
  under two keys, instead of pinning a zero-shot board to whichever it read
  last.
- Earlier text said every sweep's seed-0 `train_loss` was identical to its
  published cell's. It agrees to three significant figures on every board but
  `orientation`, where it differs by up to 1.6e-3 relative (7.7e-4 on the
  cropped sweep) — the board's known ill-conditioning, now stated.
- `PairDataset`'s docstring said matching `image_size` made preprocessing a
  geometric no-op. It is one for DINOv2 and open_clip only, and now says so.

## [0.26.0] — 2026-10-10

**The published readings audited against the seed sweeps — which placements,
and which correlations, a re-fit actually supports.**

This release changes **no measurement**: no record, board or rendered table
moves, and the schema is unchanged at v9. It is the third such release after
v0.7.0 and v0.16.0. What it changes is which of the published *readings* may be
quoted as results. Two audits point the committed five-seed sweeps at the prose.
**17 of 20 first places and 13 of 20 last places survive a paired re-fit**
(22a). **15 of 16 correlational claims hold on every re-fit** (22b). One
published claim is withdrawn: `vehicle_classification`'s "closest partner is the
place board" was a single draw and ties on the seed-mean boards. Neither audit
needed a GPU, and each ships its script and a test pinning the counts the prose
quotes.

### Added

- **The rankings audited against the seed sweeps** (22a).
  `scripts/analyse_placements.py` applies 20b/20c/21b's paired re-fits to the
  two placements the prose actually quotes — first and last — across all twenty
  boards. **17 of 20 first places and 13 of 20 last places survive.** Three
  leads do not: `edge` at **t = +0.11**, as close to a coin flip as this corpus
  gets, `fine_grained_classification` at +1.64 and `occlusion_edge` at +2.15,
  against a critical value of 2.776. One published *last* place is outright
  **reversed** (`relative_pose`, −3.06 — one of 20a's three known reversals,
  which is a check on the script rather than a new result).
- **Last place is the weaker half of a claim that reads as though both halves
  were equal**, and the asymmetry is structural: scores compress at the bottom
  of most of these boards, where a leader more often has room above the field.
- **`mae_vitb16` is first on five boards and three of those survive.** The
  *pattern* the corpus entry describes is untouched — the boards it leads
  solidly (`orientation`, `relative_pose`, `surface_normal`) are exactly the
  ones the pattern is about. **What weakens is the arithmetic, not the
  reading**, which is the opposite of how these corrections have usually gone.

**No published number moves and no board's rendered order changes.** What
changes is which of those orders may be quoted as a result.

- **The correlations audited against the same sweeps** (22b).
  `scripts/analyse_correlation_seeds.py` re-reads every correlational claim in
  `CORPUS_FINDINGS.md` — each a single draw, since the corpus holds one seed per
  cell — on each board's five committed seeds, at no GPU cost. A board-pair rho
  moves by a median **0.110** under a re-fit and 23 of 187 pairs change sign,
  but **none of the 84 published at |rho| ≥ 0.5** does, and the published draws
  are not biased high (mean percentile 0.50 in their own ranges).
- **15 of the 16 claims tested hold on every re-fit**: the two-cluster split of
  `high_level`, `fine_grained_classification` and `scene_classification` ranking
  with `detection`, `scene_parsing`'s question-over-data reading, the instance
  board (both halves) ranking with mid-level geometry, `relative_pose`'s
  near-orthogonality to the high-level tier, the shared-dataset rebuttal, and
  every tier mean above the cross-tier mean.

### Changed

- **`vehicle_classification`'s "closest partner is the place board" is
  withdrawn.** The published +0.901 against CUB's +0.863 is one draw; on the
  seed-mean boards both read **+0.879**, and the place board leads in 84% of
  re-fits. Rewritten as "the subordinate board is no closer than the place
  board", which survives, in `CORPUS_FINDINGS.md`, the board's docs page and
  `CLAUDE.md`. **A margin survives a re-fit; a superlative between two
  near-equal numbers does not.**
- **Two structural details moved.** "The worst fit sits on the coarsest grid on
  11 of 12 boards" is seed 0, the top of an 8-11 range; the sign it summarises
  holds on 60 of 60 board-seeds. And `scene_parsing` is a third grid-reading
  board where pretraining scale beats the grid, on four seeds of five — the
  statement predated that board.
- `docs/probes/overview.md` still quoted the pre-tie-fix twelve-backbone grid
  coefficients (+0.958/+0.867/+0.818); it now quotes the current ones.
- `CLAUDE.md` said "405 only for the file" two lines after saying the file has
  418 records.

### Fixed

- **The leader claim was stale in both files this project calls authoritative
  and current in all three that were guarded.** `CORPUS_FINDINGS.md` — which
  `CLAUDE.md` names as the file to read before quoting any board — and
  `CLAUDE.md` itself both said "first on five of the eighteen boards and last on
  four"; it is twenty and five. `CORPUS_FINDINGS.md` additionally *claimed* the
  count was already pinned by `tests/test_docs_counts.py`, and it was not. Both
  files are now covered by that guard.
- **The board-total idiom could not simply be extended to cover them**, and the
  reason is worth keeping: `N of the M boards` is **structurally identical** for
  a total and for a subset, and `CORPUS_FINDINGS.md` is full of the second kind
  ("nine of the eleven boards whose head reads one vector per patch"). Adding
  the file wholesale produced three false positives against correct prose. Only
  the leader claim, anchored on a backbone name and both halves at once, is safe
  there. **An idiom can only be applied to a file whose prose cannot spell a
  subset the same way.**
- **A "reaches something" assertion cannot tell you it missed most of them.**
  `tests/results/test_placement_claims.py` first matched one of three claims and
  passed, because the other two wrap onto an indented continuation line and
  `" ".join` then puts three spaces where the pattern had one. It now asserts
  every file that quotes the counts is reached *by name*.
- `docs/guides/reading-a-board.md` said "the whole point of nineteen boards"
  where there are twenty.

## [0.25.0] — 2026-09-21

**The twentieth probe, on a split we had to pin ourselves — and the seed study
finished.**

`vehicle_classification` takes the corpus from 247 board cells to **260**:
twenty boards, thirteen backbones each. The schema is unchanged at v9, and **no
number on the nineteen existing boards moves.** Two things are worth reading
before the detail. The Stanford Cars copy this was measured on is **not** the
official 8,144/8,041 split — eleven train images are the same photograph filed
under two class labels — so the board runs a cleaned, committed
**8,125/8,026** split that VisBench defines and says it defines; numbers on it
are **not comparable with published Stanford Cars results**. And the probe was
built to isolate *granularity* and did not: its closest partner is the **place**
board, not the other subordinate one.

Alongside it, the seed study that began in v0.24.0 is complete — every trained
board now carries a separability verdict — and the board that would not
reproduce is explained.

### Added

- **The twentieth board is swept, and the separability totals now have a guard**
  (21b). `vehicle_classification` re-fitted at five seeds across all thirteen
  backbones: **7 of its 12 adjacent pairs are ordered, 5 tied, none reversed**.
  Over sixteen swept boards the corpus totals **126 of 192 pairs ordered, 63
  tied, 3 reversed**, and on **11 of 16** boards the largest unordered gap
  exceeds the smallest ordered one. No published number moves.
- **The board reproduces its published cells exactly** — all thirteen seed-0
  rows at delta 0.0 with an identical `train_loss`, so it joins `relative_pose`
  and the other two image-level classification boards in the exact group and
  needs no tolerance entry. Nothing like `scene_classification`'s amplification
  appears here, on a board that shares its head and its metric.
- **A board's spread does not predict how many of its pairs are ordered.** The
  three image-level classification boards each order **exactly 7 of 12** while
  their spreads run from 0.0415 to 0.4250 — a ten-fold range and the same
  verdict, because the per-row scatter grows with the spread rather than
  staying put. Three boards agreeing at n=12 pairs is a coincidence rather than
  a law, but it points where the rest of this control does: the quantity a gap
  must beat is the board's own noise, which the spread does not report.

### Fixed

- **The separability totals were quoted in three files with nothing checking
  them**, which is this project's most repeated failure — a guard on a total is
  not a guard on the count beside it — arriving a third time.
  `tests/results/test_sweep_totals.py` recomputes ordered/tied/reversed and the
  thresholdless-board count from the committed sweeps and pins `CLAUDE.md`,
  `CORPUS_FINDINGS.md` and `results/controls/README.md` against them. It
  matches three idiom shapes, because one of those files writes the totals as
  **table rows** and heads the section with the board count spelled as a
  **word** — the same anchor that let three stale numbers reach PyPI in 0.23.0.
  Calibrated by reproducing all fifteen previously published per-board rows.
- **`scripts/merge_controls.sh` republished a deliberately held-out sweep.** It
  derives the probe list from the parts present, and `scene_classification`'s
  parts are still in the archive, so merging wrote
  `results/controls/seeds/scene_classification.jsonl` — a sweep that does not
  reproduce its own board, landing where every consumer reads it as that
  board's measured noise. This is *`parts/` is an archive, not a queue* in a
  second file: a merge dedups by exact line, which cannot see a record kept out
  on purpose. Held-out sweeps are now refused by name. The gate in
  `tests/results/test_seed_sweeps.py` did catch it, loudly, but only after the
  file was written.

- **`vehicle_classification` — the twentieth probe: which car model, not which
  car** (21a). The fourth question asked by one linear-probe implementation and
  the second at subordinate granularity, on a VisBench-pinned Stanford Cars
  split. The corpus goes from 247 board cells to **260** — twenty boards,
  thirteen backbones each — the schema is unchanged at v9, and **no number on
  the nineteen existing boards moves**.
- **It separates granularity from what the classification family shares.** Both
  Cars and CUB ask for subordinate categories inside one basic-level class, so
  granularity was the property this probe was built to isolate — and its closest
  partner is the **place** board (`scene_classification` **+0.901**) rather than
  the other subordinate one (+0.863). Mean rho +0.525 against high-level, +0.149
  against mid-level, **−0.190** against low-level.
- **`siglip_vitb16` leads at 0.8603**, where it is fifth on CUB, ahead of both
  DINOv2 rows; `supervised_vitb16` is twelfth of thirteen. ImageNet-1k holds car
  classes but none at *model* granularity.
- **It was measured before it was built**, against the standard relative depth
  was rejected on: a candidate that merely reproduces an existing board's
  ordering is a copy. Cars reads +0.863 against CUB, where a dozen existing
  board pairs in this corpus are *more* correlated than that.

### Fixed

- **The Stanford Cars copy on this machine is not the official split**, and the
  probe would have shipped an uncitable board without saying so. Train holds
  8,148 images against the official 8,144, **eleven of them the same photograph
  filed under two class directories**; test has seven more such pairs; one image
  is blank; and `train.txt`/`test.txt` index a different directory again
  (`train_cars_augmented`, 195,456 images). `scripts/stage_cars_split.py` pins a
  cleaned **8,125/8,026** split under one rule — no image appears twice, under
  any label — with every exclusion named in `data/cars_split_manifest.json` and
  recomputed from the dataset by a test. The probe's docstring, its docs page
  and the board's flags all state that **numbers on it are not comparable with
  published Stanford Cars results**.

### Changed

- **Why `scene_classification` alone failed to reproduce its board, measured**
  (20d). 20c held that sweep out because eleven of its thirteen seed-0 rows miss
  their published cells with a *different fit*, leaving the silicon as the last
  hypothesis. It is refuted: **five boards published in the same 2026-09-10
  batch all reproduce today**, so the machine underneath cannot be what moved.
  What moved is **nothing identifiable** — perturbing that board's cached
  features across a **thousand-fold** range moves `resnet50` by 0.0044 to 0.0069,
  the same amount at every size, while `mae_vitb16` moves 0.00000 to 0.00016 and
  is one of the two rows that *do* reproduce. A trigger rather than a dose,
  which is 19b's result on a different head, metric and dataset.
- **The board gets a separability verdict after all, and it survives the
  disagreement**: 8 of 12 adjacent pairs ordered, 4 tied, none reversed, with
  the two configurations differing on **2 of 78 pairs — both pairs the sweep
  calls tied**. The sweep stays held out of `results/controls/seeds/`, because
  it still does not reproduce its board.
- `scripts/measure_scene_noise.py` and `results/controls/scene_noise.json` are
  committed; `--gate-only` re-checks in 30 s that the script still measures the
  published board, and `tests/results/test_scene_noise_study.py` pins that the
  committed study passed that gate. **No published number moves.**

## [0.24.0] — 2026-09-19

**The release that measured which rows of its own boards may be ordered — and
found that a third of them may not.**

No probe is added, no metric changes, the schema is unchanged at v9, and **no
number on any of the nineteen boards moves.** What this release adds is a
statement about how far a board's ordering can be trusted, made by re-fitting
**every trained board at five seeds** across all thirteen backbones and testing
adjacent rows pairwise rather than by their gap.

**119 of 180 adjacent pairs are ordered, 58 are tied, and 3 are reversed** —
the board's own order being the minority outcome across seeds. A third of the
pairs on these boards cannot be ordered from the published cell alone, and how
large that fraction is depends on the board: `occlusion_edge` orders **4** of
its twelve pairs against **11 of 12** for `generic_segmentation`.

**A gap threshold cannot substitute for the measurement.** On **10 of 15**
boards the largest *unordered* gap is bigger than the smallest *ordered* one, so
no threshold could sort those pairs even in principle; common-mode noise, which
would cancel in a difference, runs 2-17% and is the majority on no board.

**This release also corrects itself.** The first half of the work swept three
boards, found no reversal, and concluded the reversals seen on `relative_pose`
were a property of its nonlinear head. The second half swept the rest and found
one on `surface_normal` — a linear board, ten epochs. The published claim is now
that reversals are **rare and marginal**, not absent: three in 180 pairs, all at
|t| 2.90-3.15 against a 2.776 critical value at n=5.

**One board is held out rather than reported.** `scene_classification`'s sweep
does not reproduce its published cells and carries a *different fit*, so it
describes some adjacent configuration and its spread is not that board's noise.
Different data, nondeterministic training and changed features are each ruled
out by measurement; what is left is the silicon, which its pre-v9 records do not
state.


### Changed

- **Every trained board is now swept, and 20b's own conclusion does not
  survive** (20c). Twelve more boards at five seeds x thirteen backbones, 780
  records, so the corpus totals **119 of 180 adjacent pairs ordered, 58 tied,
  3 reversed**. 20b swept three boards, found no reversal and concluded the
  pose reversals "do not generalise -- they were a property of the pose head".
  **`surface_normal` reverses** — a linear board, ten epochs, nothing like
  `PoseHead`: the board shows `siglip_vitb16` ahead of `convnext_base` by
  0.0376 degrees where five seeds put `convnext_base` ahead by **0.157**
  (t −2.90). The corrected claim is that reversals are **rare and marginal**,
  not absent: all three sit at |t| 2.90-3.15 against a 2.776 critical value.
- **How much of a board is unorderable is a property of the board.**
  `occlusion_edge` orders **4** of its twelve adjacent pairs, `edge` and
  `detection` five, against **11 of 12** for `generic_segmentation` and
  `scene_parsing` — so the corpus-wide third is an average, not a rate. On
  **10 of 15** boards the largest unordered gap exceeds the smallest ordered
  one, and common-mode is 2-17%, the majority on no board.
- **A sweep's tolerance is a measured floor, listed per board.** All fourteen
  swept boards reproduce their published cells, but *exactly* only three; the
  nine dense boards land at 1.7e-07 to 2.9e-05 and `detection`,
  `instance_segmentation` and `orientation` at 9.2e-04 to **2.5e-02**, the
  three whose metric is not smooth in the prediction. Every one of those runs
  reported a `train_loss` identical to its published cell's.
- **`scene_classification` is held out**, in
  `results/controls/scene_classification_seeds.jsonl` rather than
  `results/controls/seeds/`. Eleven of its thirteen seed-0 rows do not
  reproduce their published cells (worst **−0.0102**) **and carry a different
  fit**, so its sweep describes some adjacent configuration and its spread is
  not this board's noise. Different data, nondeterministic training and changed
  features are each ruled out by measurement; what is left is the silicon,
  which those pre-v9 records do not state. **No published number moves.**

### Added

- **Seed sweeps generalised from one board to any board** (20b). `20a` re-fitted
  `relative_pose` at five seeds and found two of its published "tie" pairs
  reversed — but that is the only board here whose head is not a linear map, so
  the finding could have been a property of that head. Three boards chosen to be
  unlike it and unlike each other were swept the same way, thirteen backbones at
  five seeds: `classification` (saturated, image-level), `corner` (dense,
  low-level) and `detection` (localised, discrete metric). **195 records in
  `results/controls/seeds/`, and no published number moves.**
- **The reversals do not generalise — and the instrument still does.** None of
  the three boards has a reversed pair. What all three do have is pairs that
  cannot be ordered at all: 7/5, 7/5 and **5/7** ordered-to-tied out of twelve
  adjacent pairs, so **twenty of the forty-eight pairs across the four swept
  boards are not separable**. On every one of the three the largest *unordered*
  gap is bigger than the smallest *ordered* one (2.0x, 1.5x, 2.5x), where on
  pose a threshold would at least have sorted the pairs — so **no threshold on
  the gap can even sort these**. Common-mode is 8%, 8% and 17%.
- **What "the sweep reproduces the board" means is itself per board**, and the
  fit is what says so. All thirteen seed-0 rows reproduce on every sweep, but
  exactly only for `classification` and `relative_pose`; `corner` lands at
  2.6e-07 and `detection` at **1.2e-03** — with a `train_loss` identical to its
  published cell's in every case, so the metric moved and the configuration did
  not. That is schema v8 earning its place, and it measures `detection`'s
  three-decimal rule over thirteen rows rather than two.
- `scripts/analyse_seeds.py` (probe-agnostic: the metric and its direction come
  from `HEADLINE_METRICS` and `metric_direction`), `slurm/seed_sweep.sbatch`,
  and `SEEDS=` in `scripts/build_corpus.sh` — a sweep re-fits the **published**
  flags rather than a second copy of them. `SEEDS>1` is **refused** against a
  corpus path and against `PUSH_TO`: `seed` is not in `comparability_key`, so
  sweep rows merged into the corpus would be rankable rows inside the board's
  own group, and five seeds pushing to one repository would leave whichever
  finished last.

### Fixed

- `scripts/build_corpus.sh` exited **1** on a successful run whose results file
  did not yet exist — `[[ -f "$RESULTS" ]] && wc -l` was the script's last
  command, so `set -e` made a missing file the exit status. Invisible while
  `RESULTS` was always the committed corpus.

## [0.23.0] — 2026-09-18

**The release that measures the noise it had been asserting, and retires the
instrument built on it.**

No probe is added, no metric changes, the schema is unchanged at v9, and **no
number on any of the nineteen boards moves.** What moves is how one board may be
read. `relative_pose` shipped in v0.21.0 with a reading rule — whole degrees,
and a list of adjacent pairs too close to call — and that rule was calibrated
against a single comparison. This release measures the quantity it was
calibrated against, twice, and the rule does not survive either measurement.

**The board's degree of scatter is a trigger, not a dose.** It shipped as a
dose-response: 1e-5 in the features, amplified by thirty epochs of the MLP into
0.93 degrees. Perturbing the features across a *thousand-fold* range moves the
score by the same amount at every size, and changing only the seed moves it as
much again — 0.72 degrees on `mae_vitb16` and **2.23** on `clip_vitb16`. About a
degree holds; what was wrong is why. The degree is the width of this fit's
run-to-run scatter, and any disturbance at all reaches it.

**A gap threshold is then the wrong instrument, and widening it would be
worse.** All thirteen backbones were re-fitted at five seeds in the published
configuration, and **two of the five pairs the published tie list names come out
the other way round**: `dinov2_vitb14` beats `dino_vitb16` by 0.80 and
`clip_vitb32` beats `resnet18` by **2.08**, against published gaps of 0.04 and
0.12 in the opposite direction. Widening the one-degree threshold to the
measured spread would have called two solidly ordered pairs tied and still
missed the reversal — pairs 1.58 apart are ordered while a pair 0.12 apart
reverses — because only 11% of the seed variance is common-mode, so a gap is one
draw of a quantity whose spread is unrelated to it. When runs are repeatable,
**re-run both rows under the same seeds and test the paired difference**.

**The gate that makes such a sweep mean anything is free.** The corpus cells
were run at seed 0, so the sweep's own seed-0 rows have to reproduce them: all
thirteen did, at delta 0.0. A sweep that could not do that would be measuring a
different configuration and saying nothing about the published board.

### Changed

- **The `relative_pose` board's noise is measured rather than asserted**, and
  the explanation published with it was wrong in a specific way. The board
  shipped quoting one comparison — the same cell at 22.6984 and 21.7695 — and
  reading it as a dose-response: 1e-5 in the features, amplified by thirty
  epochs of the MLP into 0.93 degrees. Repeating it gives −1.10 and −0.68 on two
  backbones, so **about a degree holds**; but perturbing the features across a
  thousand-fold range moves the score by the same amount at every size, and
  changing only the seed moves it as much again. The degree is the width of the
  fit's run-to-run scatter, reached by any disturbance at all. **No number on
  any board moves** and the whole-degree reading rule is unchanged — what
  changes is why, plus one new caveat: the tie list is calibrated to what
  separates two published cells, which share a seed, not to a re-fit.
- The extraction-batch-size mechanism behind that scatter is now **measured**
  (the same 455 frames at batch 32 and 64 differ by 2.38e-05) rather than
  inferred from a later probe whose caches happened to agree.
- `scripts/measure_pose_noise.py` and `results/controls/pose_noise.json` are
  committed; `--summarise` reprints the study.
- **The `relative_pose` board's tie list is re-derived from a seed sweep**, and
  the rule it rested on is retired. All thirteen backbones were re-fitted at
  five seeds in the published configuration (`results/controls/pose_seeds.jsonl`,
  65 records; every seed-0 row reproduces its published cell at delta 0.0).
  The published list named the right five pairs, but **two of them are not ties
  — the board's order is the minority outcome**: across seeds `dinov2_vitb14`
  beats `dino_vitb16` by 0.80 and `clip_vitb32` beats `resnet18` by **2.08**,
  against published gaps of 0.04 and 0.12 the other way.
- **A gap threshold turns out to be the wrong instrument**, so the rule is now
  a pointer at the sweep rather than a number. Widening the one-degree
  threshold to the measured median range would have called two solidly ordered
  pairs tied and still missed the reversal — pairs 1.58 apart are ordered while
  a pair 0.12 apart is reversed by 2.08, and only 11% of the seed variance is
  common-mode. **No published number moves.**
- `scripts/build_pose_seed_sweep.sh` and `scripts/analyse_pose_seeds.py` are
  committed.

### Fixed

- **The README's status line was stale in three ways at once**, and this is the
  second release running to fix it. It said v0.21.0 after v0.22.0 shipped, and
  it still described the corpus as **234 board cells** across eighteen boards
  where the leaderboard renders **247** across nineteen. The README is package
  metadata, so all three went to PyPI with v0.22.0 and could only be corrected
  by this release.
- **The guard that exists to catch exactly that could not see two of the
  three** (`tests/test_docs_counts.py`). Its board-total idiom was anchored on
  `boards, twelve` and so stopped matching the moment a thirteenth backbone
  made the front page say `boards, thirteen backbones each`; and no test had
  ever read the version out of the README, although a version bump is the one
  edit every release makes. Both are pinned now — the board-cell *count* too,
  read off `LEADERBOARD.md` rather than out of prose, since that is the number
  that went stale without anything noticing.

## [0.22.0] — 2026-09-18

**The release where a probe's twin asks the opposite question and gets the
opposite answer.**

A nineteenth probe, `scene_parsing`: every pixel of an indoor scene in forty
NYU40 classes, on the canonical 795/654 split. The corpus goes from 234 board
cells to **247** — nineteen boards, thirteen backbones each — the schema is
unchanged at v9, and **no number on the eighteen existing boards moves**.

It is the same implementation `semantic_segmentation` runs. What differs is the
question: VOC's twenty classes are objects on a background, NYU40's are a room,
and most of these pixels are *stuff* — wall, floor, ceiling — rather than
things. A distinct probe **name** rather than a dataset flag, for the reason
`scene_classification` is one.

**Its board ranks with the semantic boards, against the boards it shares images
with.** Mean rho +0.553 against the seven high-level boards and +0.136 against
the four low-level ones — and it reads the *identical* frames `depth` and
`surface_normal` read while correlating with them at +0.533 and +0.423, against
**+0.852** with a VOC board that shares no image with it. On this pair of boards
the question dominates the data, which complements the split control rather than
contradicting it.

**The label convention was measured before any code was written.** The maps
carry 0–39 and 255, and which is void decides whether the probe trains on
anything: 255 is 88.5% of *border* pixels against 13.7% of interior ones — the
depth-projection margin — while 0 shows the inverse pattern and is `wall`. So it
is VOC's shape, needing no new loader and no fifth validity convention. The
other common convention for this dataset would have discarded a fifth of every
image, and neither version raises.


### Added

- **`scene_parsing` — the nineteenth probe: every pixel of an indoor scene, in
  forty classes** (19a). NYUv2-40 on the canonical 795/654 split, which is the
  same implementation `semantic_segmentation` runs asking a different question:
  VOC's twenty classes are objects on a background, NYU40's are a room, and most
  of these pixels are *stuff* — wall, floor, ceiling — rather than things. A
  distinct probe **name** rather than a dataset flag, for the reason
  `scene_classification` is: a second dataset under the same task name would not
  merge with the VOC board, it would make that board unrenderable. The corpus
  goes from 234 board cells to **247**, nineteen boards.

  **It ranks with the semantic boards against the boards it shares images
  with.** Mean rho **+0.553** against high-level, +0.414 against mid-level,
  **+0.136** against low-level — strongest with `fine_grained_classification`
  (+0.868) and `semantic_segmentation` (+0.852), near zero with `orientation`
  (−0.022), `keypoints2d` (−0.027) and `retrieval` (−0.038). It reads the
  *identical frames* `depth` and `surface_normal` read and correlates with them
  at +0.533 and +0.423, against +0.852 with a VOC board sharing no image with
  it: on this pair of boards the question dominates the data, which is the
  complement of the split control rather than a contradiction of it.

  **The label convention was measured, not assumed.** The maps carry 0–39 and
  255, and which is void decides whether the probe trains on anything: 88.5% of
  *border* pixels are 255 against 13.7% of interior ones — the depth-projection
  margin — while value 0 shows the inverse pattern and is `wall`, 21.4% of all
  pixels. So it is VOC's shape exactly, and needs no new loader and **no fifth
  validity convention**.

### Fixed

- **The README's status line said v0.20.0 after v0.21.0 shipped.** The release
  commit moves the version in the three files a test pins — `pyproject.toml`,
  `visbench/__init__.py`, `CITATION.cff` — and nothing reads the prose on the
  front page, so the stale line went to PyPI with the release and can only be
  corrected by the next one.


## [0.21.0] — 2026-09-17

**The release that departs from a linear head, and measures what that costs.**

An eighteenth probe, `relative_pose`: two views of one rigid scene and the
rigid transform between the cameras, under probe3d's pairwise protocol on NAVI.
The corpus goes from 221 board cells to **234** — eighteen boards, thirteen
backbones each — the schema is unchanged at v9, and **no number on the
seventeen existing boards moves**.

It is the first VisBench board whose head is **not a linear map**. Every other
board is quoted with the least expressive head that can express the task,
because then a gap between two backbones is a gap between two representations;
in practice that has always come out an affine layer or a 1x1 convolution.
A single affine map cannot express pairwise pose — it sits at or near chance
for all thirteen backbones — so this board ships with probe3d's MLP **and with
the linear run committed beside it**, because the honest form of "we used a
bigger head" is a measurement of what the smaller one did.

Three things this probe does that no other one here does. Its score travels
with a **floor** rather than a ceiling: pairs are drawn within 120 degrees, so
predicting a constant already scores about 67 and a backbone landing there is
*at chance* rather than weak. Its **training pair count is protocol** and sits
in the comparability key, because the error has not converged in it. And it is
the first board close to **orthogonal** to the semantic tier — mean rho +0.099
against the seven high-level boards against +0.701 against the low-level ones —
so a pose number is close to independent evidence about a backbone.

**Read it to whole degrees.** Two extractions of the same frames differ by
~1e-5 in the feature vectors, and thirty epochs of a 1,536-dimensional MLP
amplify that into about a degree of rotation error; against one cache it
reproduces bit for bit. Five adjacent pairs on the board are ties, and the
rendered caveat says so.


### Added

- **NAVI and the pose geometry — the dataset and metric halves of relative
  camera pose** (16a-1). `NaviPoseDataset` presents the *unique frames* its
  pairs refer to and puts the pairing in `labels()` as indices into itself,
  which is the move `TwoAFCDataset` makes for triplets; at eight partners per
  training anchor the split is 50,519 pairs over 8,217 frames, so pairing by
  presentation would extract every frame eight times to hold one copy of it.
  `visbench.metrics.pose` carries the quaternion maths, the geodesic rotation
  error, the accuracy thresholds and the **no-feature floor**. No task, no
  registration, no records: the head arrives in 16a-2 and is judged by a scorer
  that was already cross-checked, which is the order step 6c used for
  detection.

  Three things the class treats as protocol rather than configuration, each
  measured rather than assumed:

  - **The pair count.** Rotation error keeps falling as partners are added and
    the ordering only settles from two partners on, so two pose numbers are
    comparable only if they drew the same pairs. Every sampler parameter is in
    `describe()` and folded into the fingerprint, so two pair counts cannot
    land in one comparability group.
  - **Validation stays at one partner** however high `partners` goes, and its
    fingerprint is identical either way. It is the yardstick the floor is
    measured on; growing both halves would change the measurement and the thing
    measured at once.
  - **Millimetres become metres at the loader.** Omitting that does not read as
    a units bug — it reads as every backbone scoring *worse than a constant*,
    because an MSE loss over `[quat, trans]` then optimises a translation four
    orders of magnitude larger than the quaternion.

  The shipped class reproduces the parked pre-measurement exactly: 6,477
  training pairs at one partner, 50,519 at eight, 1,740 validation pairs
  either way, and a no-feature floor of **66.94** / **66.85** degrees.

- **`PoseHead` and `RelativePoseTask` — the probe, and the first board here
  whose head is not a linear map of the features** (16a-2). `DPTHead` has been
  nonlinear since v0.2 and is a control rather than a board; every head a
  published board actually uses is an affine layer or a 1x1 convolution. probe3d's pairwise protocol:
  concatenate two frames' *pooled* features, regress `[quat, trans]` under MSE,
  score the geodesic rotation error. Registered as a head (`pose`) but **not
  yet as a probe** — a probe name is load-bearing in a dozen fixed tables a
  test pins equal to `list_probes()`, so registration ships with the board, the
  CLI row and the viewer in 16a-3. `visbench.run()` and `load_probe()` both
  take a constructed task, which is what the end-to-end proof runs through.

  Four decisions inside it, each recorded rather than assumed:

  - **The head departs from `hidden_dim=0` and the record says so.** A single
    affine map underfits this task — `train_loss` 40x the MLP's, a margin over
    the floor of 2.7-3.5 degrees against 24.5-42.6, and an ordering that nearly
    inverts the MLP's top two. `hidden_dims=()` reaches that control by name
    and `task_params["head"]` says which produced a number.
  - **The floor travels with the score** as `floor_*`, through the mechanism
    `ceiling_*` already uses. A backbone at 66 degrees is *at chance*, not
    weak, and the score alone cannot say which.
  - **`train_pairs` is in `task_params`**, and therefore in the comparability
    key: the scored split is the validation one, which says nothing about how
    many pairs the head was fitted on — and that is the parameter this probe
    has not converged in.
  - **The fitted floor is in `probe_state()`.** It is the one piece of state
    that does not change a prediction, which is exactly why it is easy to lose
    — a reloaded probe without it scores identically and can no longer say
    whether that score beats a constant. Two hub tests pin the round trip.

  Also `examples/pose.py`, which prints the margin over the floor rather than
  the score, and refuses to let a run at chance read as a result.

  **Proved end to end on NAVI against the parked pre-measurement**, at the
  pinned protocol (eight partners, 50,519 training pairs, 1,740 validation),
  three seeds per backbone, with the six records committed as
  `results/controls/pose_protocol.jsonl`:

  | backbone | shipped | vs floor | seed range | parked |
  | --- | --- | --- | --- | --- |
  | `mae_vitb16` | 21.84 | +45.01 | 0.21 | 24.29 |
  | `clip_vitb16` | 40.50 | +26.35 | 0.41 | 42.34 |

  **The floor reads 66.85 in every record — the parked value to the digit** —
  which is what says the shipped dataset drew the pairs the pre-measurement
  drew. Of the two changes between them, the **EXIF fix moves neither row
  beyond seed noise** (−1.38 on `mae` against seed ranges near 1.0, −0.02 on
  `clip`; it was a correctness fix, not a numbers fix) while **per-epoch
  reshuffling moves both in the same direction and cuts the seed range three to
  five times**. The two middle rows of the parked ordering were left to 16a-3's
  board rather than run twice.

- **`relative_pose` is registered — the eighteenth probe** (16a-3), with its
  CLI row, its `visbench show` renderer, its gallery figure, its documentation
  page and its board. Registration is what makes a probe *reachable*, and it is
  not a one-line change: adding the decorator turned **16 tests red at once**,
  each naming a table that has to agree with `list_probes()` — the headline
  metric, the CLI spec, the drawable-target table, both corpus shell arrays, the
  probe total in seven user-facing files, the figure gallery, the generated
  board tables and three analysis scripts' copies of the headline table.

  Three things the registration itself changed:

  - **The leaderboard learned a second context prefix.** `CONTEXT_PREFIX` was
    the single string `"ceiling_"`. A `floor_*` metric it does not recognise is
    not refused — it is *skipped*, so the floor this probe is read against would
    have quietly not appeared on its own board. It is `CONTEXT_PREFIXES` now,
    and the docstring says what the pair means: a context metric qualifies a
    score from either side, and ranking on either would rank the split.
  - **The accuracy metrics are parametrised names**, `rotation_acc@15deg`
    rather than `rotation_acc_15`, so the leaderboard directs them by stem. An
    exact name nobody listed is dropped from a board rather than refused, which
    is the failure the parametrised table was added for.
  - **The gallery gained a fourth kind of figure.** Two views of one rigid
    scene cannot come from a single redistributable photograph, so the pair is
    *made*: rotating a frame about its centre is exactly a camera rotation about
    the optical axis, giving a degenerate but **exact** pose. The first render
    drew the same scene twice — pairs are built scene by scene and each scene
    yields both directions — which no test would have caught and looking at the
    figure did.

  **Its board is the first here that is close to orthogonal to the semantic
  boards.** Thirteen cells, `floor_rotation_error_deg` **66.8464** in every
  record — the floor is a property of the draw, so thirteen identical floors is
  what says all thirteen backbones were scored on the same pairs — and **nothing
  is at chance**: the rows span 22.70 (`mae_vitb16`) to 43.14 (`clip_vitb32`)
  and every one clears the floor by 23.7 to 44.2 degrees. Mean Spearman is
  **+0.701** against the low-level boards, **+0.642** against its own mid-level
  tier and **+0.099** against the seven high-level ones, five of which sit
  within ±0.12 of zero. The corpus goes from 221 board cells to **234**.

  **The linear control ships beside it** (`results/controls/pose_linear.jsonl`,
  `scripts/build_pose_linear_control.sh`). The same thirteen backbones on the
  same features with one affine map score **62.94–65.99**, clearing the floor by
  **0.85 to 3.91 degrees** against the MLP's 23.7 to 44.2, with `train_loss`
  flat at 25x the MLP's — a linear head is at or near chance here for every
  backbone, and its ordering is not the MLP's (Spearman +0.681, `mae_vitb16`
  third rather than first). That is what the departure from `hidden_dim=0` costs
  and buys, measured rather than argued.

  **Read it to whole degrees.** The `mae_vitb16` cell run against a second
  extraction of the same frames scores **21.77** where the board says **22.70**
  — every recorded field identical, both on a V100, the floor identical to four
  decimals. The two caches' feature vectors differ by up to 1.1e-05 and thirty
  epochs of a 1,536-dimensional MLP amplify that into about a degree; against
  the same cache it reproduces bit for bit. Five adjacent pairs on the board are
  therefore ties, and the board's own caveat says so.

### Fixed

- **Two claims that went stale at v0.20.0, found by the counts guard forcing
  the lines around them to be touched.** `mae_vitb16` is first on **five** of
  the eighteen boards and last on four; the published "six of the seventeen"
  was measured at twelve backbones and was already wrong at thirteen, because
  `dino_vitb8` took `corner` and `correspondence` off it. And three pretraining
  coefficients on the `semantic_segmentation` page were twelve-backbone values
  (+0.689 / +0.858 / +0.752, now +0.707 / +0.811 / +0.761) — the ordering the
  page argues from is unchanged, which is how that kind of staleness lasts.
  `tests/test_docs_counts.py` now recomputes the leader count from the corpus,
  where before it pinned only the number of boards in the same sentence.

- **NAVI's EXIF orientation is applied, and 327 of its 8,217 frames need it.**
  All 327 carry a half-turn tag, and the camera poses describe the image with
  that tag applied — checked in the one scene where tagged and untagged frames
  sit together, where the tagged cameras' up vectors are 0.7 to 22.8 degrees
  from the untagged mean against the 180 the other convention would give.
  Reading them as stored supervises 4.0% of the release against its own
  negation, silently. `scripts/premeasure_pose.py` did exactly that, so the
  tables it parked in `visbench/tasks/low_level/README.md` were measured on
  4.0% different pixels; the script now reads its pairs out of
  `NaviPoseDataset` rather than from a second copy of the loader, which is what
  let the two diverge.

- **A cache warmed by that script was not warm for the library.** The feature
  cache keys on the pooling *string*, and the two paths asked different
  questions: the script asked for `"default"` where `visbench.run()` asks for
  the `"cls"` it resolves to, so the same tensors were written under two keys
  and the first probe run re-extracted all 8,215 frames. The script now
  resolves pooling the way `run()` does. Measured on the way: NAVI extraction
  runs at about **3 frames/s** single-threaded on its 12-megapixel JPEGs, so a
  pose board is decode-bound — roughly an hour per backbone against a couple of
  minutes to fit the head.

## [0.20.0] — 2026-09-17

**The release that broke a confound, and then found that the boards it
publishes cannot see what it broke.**

A thirteenth backbone, `dino_vitb8`, and the corpus goes from 204 board cells
to **221** — seventeen boards, thirteen backbones each, schema unchanged at v9,
and **no published value moves**.

It was added to settle one question. Feature resolution is the strongest
structural correlate of nearly every dense board, and until now every fine-grid
backbone in the corpus was also a DINOv2 — so "grid" and "the DINOv2 recipe"
could not be told apart. The existing control, `dinov2_vitb14_196`, could only
ever *lower* DINOv2's grid. `dino_vitb8` raises a **non**-DINOv2's: same
objective, data, width and depth as `dino_vitb16`, 784 tokens against 196.

**The answer reverses the obvious reading, and the first draft of it was
wrong.** Quadrupling the grid moves the published **linear** boards by a
rounding error or the wrong way — which reads as "resolution does not matter"
and was written up that way. The same five probes with a **DPT** head improve
**5 of 5**, by one to two orders of magnitude more. The ceilings say why: they
rise every time, and the share a linear head recovers of them falls every time.
So resolution is causal about what a representation **carries** and close to
invisible in what VisBench **reports**.

That claim then stopped resting on one sibling pair. Correlating token count
against each of the five boards twice — once with the published linear score,
once with the DPT score on the same features — across **all ten ViTs** makes
the grid correlation stronger under a DPT head on **4 of 5** probes (mean rho
+0.388 against **+0.701**; `keypoints2d` +0.096 against **+0.775**), and the
gap is largest exactly where the linear head recovers least of its own oracle
(Spearman **−0.900**).

**Never quote a linear board as evidence that resolution does not help.** That
rule is now in the public board-reading guide, which previously carried only
the control that could lower a grid.

Also here: a guard that control records cannot reach the corpus, after a merge
nearly re-imported three records a previous re-run had deliberately held out.

### Added

- **The resolution finding widened from one sibling pair to all ten ViTs**
  (`scripts/analyse_dpt_control.py --grid`). The `dino_vitb8` board showed that
  quadrupling the feature grid at fixed objective, data, width and depth moves
  the published linear boards by a rounding error and the DPT rows by one to
  two orders of magnitude more — on **n=2**. The DPT control already held a DPT
  score beside every linear one for ten ViTs spanning 49, 196, 256 and 784
  tokens, so the same question can be asked at n=10 over data already
  committed, with no new run.

  Correlate token count against each of the five boards twice, once with the
  published linear score and once with the DPT score on the same features, and
  **the grid correlation is stronger under the DPT head on 4 of 5 probes**,
  mean rho **+0.388 → +0.701**. `keypoints2d` moves +0.096 → **+0.775**: the
  difference between "this board does not rank by resolution" and "this board
  ranks by resolution and its head cannot read it".

  **The mechanism is visible in the same table.** Average each probe's linear
  score as a share of its own oracle across the ten backbones, and it runs
  opposite to how much the correlation moves — Spearman **−0.900**. `corner`
  already recovers 77.6% linearly and does not move at all (+0.000);
  `keypoints2d` recovers 35.5% and moves most (+0.679). n=5 probes, so that is
  a mechanism which fits rather than one established.

  The ViT group only: a CNN's DPT run reads a finer map than its linear one, so
  its two rows are not two readings of one grid. `TOKENS` is copied from
  `analyse_board_correlates.STRUCTURE` for the reason that file copies
  `HEADLINE_METRICS`, and a test pins the copy against both the source table
  and the backbones the control actually ran.

- **A guard that control records never reach the corpus**
  (`tests/results/test_controls_stay_out_of_the_corpus.py`). `results/controls/`
  holds records deliberately kept out of `results/corpus/visbench.jsonl`, and
  one merge nearly put three of them in: `scripts/merge_corpus.sh` merges
  everything in `results/corpus/parts/`, that directory still held the
  2026-09-10 files from the schema-v8 `training` re-run, and three of those are
  the A100 `fine_grained_classification` cells the re-run **held out** because
  publishing them drops `convnext_base` below `resnet50` on the CUB board.

  **The script's own protection is blind to this by construction.** It
  deduplicates by exact JSON line, which stops a record already *in* the corpus
  being added twice and does nothing about one deliberately kept *out*. A guard
  inside the merge could not help either: it would read the same `parts/`
  directory it is merging, and a directory containing an excluded record is
  self-consistent — the same shape as the corpus-matrix guard that could not see
  its own short probe list.

  So the guard asserts the **outcome**, not the route, at two strengths of
  match: exact JSON line (what a re-merge produces byte for byte) and
  `(task, backbone, timestamp)` (what a re-serialised or re-schema'd copy
  produces, which the exact check misses — verified by simulating both). Both
  were checked against all six control files before being allowed to reject
  anything.

  `merge_corpus.sh` now documents that `parts/` is an archive rather than a
  queue, and shows the staging-directory recipe that merges only one step's
  parts. No measurement changes.

- **`dino_vitb8`, a thirteenth backbone and its seventeen-cell board — added
  to break one confound, and it broke in the direction that costs something.**
  `vit_base_patch8_224.dino`: the same objective, pretraining set, width and
  depth as `dino_vitb16` at a patch of 8, so **784 tokens against 196** — the
  finest grid in the corpus and the only fine one that is not a DINOv2.

  **Why it was added.** Feature resolution is the strongest correlate of nearly
  every dense board, and until now *the only backbones carrying a fine grid
  were the two DINOv2s* — so grid size, the DINOv2 objective and LVD-142M
  pretraining moved as one variable. The existing resolution control could only
  lower a grid (DINOv2 at 196px) and said so in as many words: "it is one-sided
  because nothing else here can be raised." This raises the other side.

  **What it found, in two halves that say opposite-looking things.** On the
  published *linear* boards, quadrupling the grid at fixed objective, data,
  width and depth gains **+0.2861 on `correspondence`** — where a match can
  only land on a patch centre, so the grid genuinely is the floor — and moves
  every other dense board by a rounding error or the wrong way: `edge` +0.0007,
  `occlusion_edge` −0.0060, `detection` −0.0186, `keypoints2d` −0.0283.

  **The ceilings say why.** A ceiling is computed from the target and the grid
  with no weights involved, so it must rise with resolution, and does. The
  share a *linear* head recovers **falls every time, five of five**: `edge`
  78.9% → 65.1%, `corner` 82.7% → 72.5%, `keypoints2d` 42.7% → 31.0%,
  `occlusion_edge` 56.9% → 48.3%, `orientation` 56.8% → 31.9%.

  **The DPT control reverses the obvious conclusion**
  (`results/controls/dpt_head.jsonl`, 5 cells added). With a DPT head the same
  finer grid helps **5 of 5** rather than 3 of 5, by one to two orders of
  magnitude more — `edge` +0.1365, `keypoints2d` +0.1520, `corner` +0.0933,
  `occlusion_edge` +0.0237, `orientation` +2.96 deg — and that head sits at
  88–97% of the ceiling at *both* grids. So the resolution correlation **is**
  causal about what the representation makes available, and is simply
  **invisible to the readout VisBench reports**: one affine map per patch
  extracts a falling share of a growing target and the two cancel.

  Quoting a linear board as evidence that resolution does not help is therefore
  a mistake — one this changelog entry made in its first draft, before the
  control was run. It is the sharpest case of the DPT control's standing
  lesson: a head decides not just the ordering but whether an effect is visible
  at all. `CORPUS_FINDINGS.md` carries the reading and the caveats, including
  that the controlled half rests on a single sibling pair.

  Corpus **360 → 379 records**, `LEADERBOARD.md` **204 → 221 cells**, 17 boards
  at 13 backbones each; the DPT control goes 55 → 60 records and the split
  control 24 → 26, so both again cover every corpus backbone. No existing
  measurement changes.

## [0.19.0] — 2026-09-16

**The release that measured a probe and declined to build it — and corrected
two things it had already published.**

No probe, no backbone, no metric, and **no board value moves**: the corpus is
still 17 probes x 12 backbones, 204 cells, schema v9. What changes is what the
project *says*, in three places where it had drifted from what it measured.

Relative camera pose is measured end to end and deliberately left unbuilt. It
**ranks** four ViT-B/16s that differ only in objective, it **cannot** use
`LinearHead`, and its **pair count is a protocol parameter** rather than a
tuning knob — three answers that together make the build a decision rather than
a guess. The first reading of the same data said the opposite and was
overfitting at n<=d; the correction is in this release too, because a committed
write-up that has been refuted steers the next reader wrong.

Alongside it: the documentation says how many probes there are again — it had
said "sixteen" for five releases after the seventeenth shipped — and a test now
keeps it true; and `semantic_segmentation`'s reference page re-derives
correlations that were computed against a thirteen-board corpus before the
2026-09-13 tie fix.

v0.7.0 and v0.16.0 are the precedent for shipping a release that moves no
measurement; v0.14.0 is the precedent for one whose content is a refusal. This
is both.

### Added

- **Relative camera pose, measured — it ranks, and it needs a nonlinear head.**
  `scripts/premeasure_pose.py`, with the write-up in
  `visbench/tasks/low_level/README.md`. No probe, no registration, no records,
  no board, and **no published number moves** — this is a measurement that
  decides whether a probe is worth building, not a probe.

  It is cheaper than the roadmap's "harder" tier implied, because probe3d's
  pairwise head reads **pooled** features — no grid, no streaming — and NAVI is
  on this machine.

  **Against a floor of 66.85 deg** (predicting the training mean, no features),
  with eight partners per training anchor — 50,519 training pairs against 1,740
  validation pairs — all four ViT-B/16s that differ only in objective and
  recipe clear it decisively: `mae_vitb16` 24.29, `dino_vitb16` 31.41,
  `sam_vitb16` 37.39, `clip_vitb16` 42.34, i.e. **+24.5 to +42.6 deg**, with
  every adjacent pair 5-7x the widest seed range apart. That is the hardest
  case this corpus offers, and it separates all four.

  **The first reading of the same data said the opposite, and why is the
  lesson.** At one partner per anchor — 6,477 training pairs against a
  1,536-dimension head input — `clip` and `sam` cleared the floor by 0.31 and
  0.24, inside their own seed ranges, and it was written up as "a detector for
  masked reconstruction" rather than a ranking. That was **overfitting at
  n≈d**, with `train_loss` ~1e-3 beside a validation error pinned at the floor.
  Adding partners moved those two rows by 29.3 and 24.3 deg. **Before
  concluding that a probe fails to separate, check the training-pair count
  against the head's input width**: a candidate measured where the head cannot
  generalise is indistinguishable from one that does not rank.

  **The curve never flattens, and the pairing rule runs out before it does.**
  Five points from 6,477 to 92,521 training pairs, floor stable within 0.13
  deg: the ordering holds over four consecutive points, but the spread
  compresses from 25.68 to 16.87 because the weaker rows gain faster than
  `mae` does — so part of what a small-sample run reads as "MAE encodes pose
  far better" is **data efficiency**, not representation. The last doubling is
  the first to decelerate and adds only 1.83x pairs rather than 2x, because
  anchors run out of eligible views. **A pose board would have to pin its pair
  count as protocol**, the way `corner` pins its frame set — two people's
  numbers are comparable only if they drew the same pairs. Separation relative
  to noise is also *worse* at sixteen partners than at eight (2.2-2.6x against
  5.7-8.2x), so the largest pair count is not automatically the best row.

  **`LinearHead` cannot express it**, on the same 50,519 pairs: it underfits
  (`train_loss` 0.0725-0.0732, flat across all four backbones and 40x the
  MLP's), clears the floor by only 2.7-3.5 deg, and its residual ordering does
  not reproduce the MLP's — `clip` goes last to nominally first, 0.02 deg ahead
  of `mae` at seed ranges of 0.03 and 0.13. So a pose board would depart from
  `hidden_dim=0` deliberately or not at all. It is the sharpest form yet of the
  DPT control's lesson: there a *stronger* head reordered 24 of 174 pairs, here
  a *weaker* one destroys the ranking.

  **`spread / noise` has now misled in both directions** — 12.4x carried
  entirely by one strong row at one partner, 3.2x carried entirely by one weak
  row on the linear table. Quote the per-row margin over the floor and the
  adjacent gaps; the spread summarises neither.

  Two traps this line paid for, both of which printed a plausible table rather
  than failing. **NAVI translation is in millimetres and the reference divides
  by 1000** — omit it and MSE over `[quat, trans]` optimises translation alone,
  every backbone lands *worse* than the floor, and the tell is that a trained
  head cannot lose to a constant unless the loss is not optimising the scored
  term. And **the sibling project's 28.2 deg spread was quoted as evidence that
  pose "clearly ranks something"** when, against this floor, its own weakest
  two rows are at chance — reading a range as signal without its floor, while
  writing the script that measures the floor.

### Changed

- **The documentation says how many probes there are again, and a test now
  keeps it that way.** `instance_segmentation` shipped as the seventeenth probe
  in 0.17.0 and the front page went on saying "Sixteen probes" for five
  releases: `README.md` (whose status line also still read v0.17.0),
  `docs/index.md`, `docs/probes/overview.md` and two probe pages quoting a
  thirteen-board corpus. `docs/roadmap.md` had no entry for the seventeenth
  probe at all and still listed instance segmentation as an open candidate.
  Nothing failed, because the counts that are *generated* — `LEADERBOARD.md`
  and every board table — were right the whole time; only the prose around
  them drifted. `tests/test_docs_counts.py` pins the present-tense totals in
  eight user-facing files against `list_probes()` and `LEADERBOARD.md`'s
  rendered sections. It is keyed to the idioms that carry a *total*, so a
  subset count stays ordinary prose, and `CHANGELOG.md`, `ENGINEERING_LOG.md`
  and `docs/roadmap.md` are excluded by name: a count stated as of a release is
  correct history.

- **`semantic_segmentation`'s reference page re-derives its correlations, and
  two of the sentences carrying its finding do not survive.** The page's
  numbers were computed against a thirteen-board corpus before the 2026-09-13
  tie fix, and both moved them — grid +0.545 → **+0.496**, pretraining scale
  +0.615 → **+0.689**, the `generic_segmentation` control +0.958 → **+0.878**.

  **The finding itself gets stronger**: this board still does not rank by
  feature resolution, and dropping the two DINOv2 rows now leaves **+0.071**
  rather than +0.212, with the pretraining data held fixed still exactly
  **0.000**. What fails is the framing. "The one dense board" is now two —
  `detection` is a second exception (pretraining +0.752 against grid +0.649) —
  and "the highest of all thirteen boards" is third of seventeen. That
  superlative was also the wrong *shape* of claim: **a coefficient's rank among
  boards is a fact about which boards are in the corpus**, where which property
  wins on a given board is not.

  The wider corpus makes a third thing visible: **a small grid coefficient was
  never the test.** `keypoints2d` (+0.481) and `orientation` (+0.511) straddle
  this board's +0.496 and are grid-ranked, because on them nothing else comes
  close. No published number changes and no probe is re-run:
  `CORPUS_FINDINGS.md` keeps the superseded entry as dated and annotates it
  with what the same commands return now.

## [0.18.0] — 2026-09-11

**The release where the records learned to describe themselves — and audited
the corpus on the way.**

Two fields, no new probe, and **no measurement moves**. Every trained board now
records how its *fit* went, and every run records what *machine* it ran on.
Both exist because the corpus was asked a question it could not answer, and
both were added the way this schema always grows: additively, so every existing
record still reads.

Getting the first of them into the corpus meant re-running 96 cells, which
doubled as a reproducibility audit five releases after those records were
written. **The corpus reproduces in full — 96 of 96.** Along the way the
re-run caught a cluster node that was returning plausible wrong numbers while
reporting success, and *only the new fit diagnostics could tell*: every bad
cell carried a visibly worse fit beside its worse score, with an identical
seed, fingerprint and parameters. A saturated board could not have revealed it,
which is the argument for keeping one that is not.

The corpus goes from 264 records to **360**, still 204 board cells over
seventeen boards. Schema moves **v8 → v9**, so a v0.17.0 install cannot read a
record written by this one; records written before it read unchanged here.

### Added

- **Schema v9: a record says what it ran on.** Every other field describes the
  *experiment* — which model, which data, which settings — and none described
  the machine. That absence cost real work twice in two days: a node began
  returning plausible wrong numbers while reporting success, and finding which
  cells came off it meant diffing every value against the corpus; then three
  cells disagreed across two GPU generations and had to be held out behind a
  written-up rule, because "this ran on an A100 and that on a V100" existed
  only in a shell history. `hardware` records `{device, torch, gpu}`, read from
  the backbone's **resolved** device for the reason `pooling` is recorded
  resolved.

  **It is recorded and never grouped.** Putting it in `comparability_key` would
  give every GPU its own group, so a board whose cells came off two nodes would
  stop rendering — and the measured answer is the opposite: such cells
  reproduce to six decimals, so they belong on one board. Tests pin that two
  records differing only in hardware group together, and that a pre-v9 record
  (`hardware: None`) groups with a v9 one, since keying on it would split the
  corpus by age as well as by machine.

  Additive as always: every existing record reads back unchanged with
  `hardware: None`. **No number moves and nothing needs re-running** — `None`
  here dates a record rather than describing a run, because unlike `finetune`
  and `training` there is no run for which "no hardware" is the right answer.

### Changed

- **The eight trained boards that predated schema v8 now carry `training`**, so
  the corpus can say whether a probe **underfitted** — which understates a
  backbone — or whether the representation does not carry the answer. Those are
  opposite conclusions from the same low score, and until now fourteen boards
  could be asked and only six could answer. 96 cells re-run; the corpus goes
  from 264 records to **360**, still 204 board cells over seventeen boards.
  Schema is unchanged at v8.

  **It doubled as a reproducibility audit of the corpus, and the corpus
  passed**: 93 of the 96 cells reproduced the value they were re-running, four
  boards to 1e-7 or better and `classification` bit-identically, five releases
  after the records were written.

  **The three that did not reproduce were held back, then closed on a V100.**
  They are `fine_grained_classification` on `convnext_base`, `dino_vitb16` and
  `dinov2_vitb14`. Publishing the A100 values would have dropped
  `convnext_base` below `resnet50` — a ranking change caused by a variable no
  record carries, since the schema has never recorded which GPU produced a
  number — so the rule the re-run followed was **replace a published record
  only where the re-run reproduces it.** Once `dgx2` left `DRAIN` they were
  re-run on a V100 and **each reproduced its published value to six decimals**,
  so they merged: the corpus reproduces in full and every board carries
  `training`. Their A100 records stay in
  `results/controls/hardware_a100.jsonl` as the evidence, because the
  three-way comparison is the finding — `convnext_base` reaches `train_top1`
  1.000000 on a V100 against 0.989156 twice on an A100, so **the disagreement
  is a fit that does not interpolate, not a metric that wobbles.**

- **`detection`'s `clip_vitb16` and `clip_vitb32` are a tie**, correcting a
  published claim. `CORPUS_FINDINGS.md` had recorded their 0.0008 gap as
  "verified rather than lucky" because both rows reproduced exactly across two
  runs on one machine; re-run, `clip_vitb16` came back at 0.1885 and the two
  swapped. Exact reproduction on one machine only ever evidenced stability on
  that machine. Six detection cells move at the fourth decimal and one at the
  third, which is the precision that board is already quoted to.

### Added

- **`scripts/analyse_training_diagnostics.py`** — reads the new field across
  every board: each backbone's fit beside its score, whether a board is
  *saturated* (every `train_top1` at 1.0000, so its whole spread is
  generalisation), and whether any cell's loss sits apart from its board's
  distribution. Never a ranking; a probe that fits its training data perfectly
  has said nothing yet about a backbone.
- **`scripts/preflight_regroup.py`** — asks, with no GPU and no backbone,
  whether re-running a board would land its records in the *same* comparability
  group. When it would not the board does not disagree with itself, it stops
  rendering, because `board_for` refuses a task with more than one group.
- **`VISBENCH_PROBES` on `slurm/corpus.sbatch`**, so a slice of the matrix can
  be re-run with the array's count guard still live.
- **`results/controls/hardware_a100.jsonl`** — the three cells above, with what
  `train_top1` says about each.

### Fixed

- The split control's one open question, recorded in `results/controls/README.md`
  as unanswerable: the published `detection` board **does** underfit relative to
  the full split, on 12/12 backbones (mean `train_loss` 1.3500 against 1.3071).

## [0.17.0] — 2026-09-09

**A seventeenth probe, and a control that changed how a board may be read.**

`instance_segmentation` asks which *object* a pixel belongs to, over the same
1,449 VOC images `semantic_segmentation` scores — two boards on identical
pixels answering different questions. The corpus goes from 252 records / 192
board cells to **264 / 204**, and `LEADERBOARD.md` renders seventeen boards.
Schema stays at **v8**; no existing measurement moves.

The reading that came with it is the more consequential half. The new board
ranks with the *mid-level geometry* boards rather than its own high-level tier,
and the split control (`results/controls/detection_split.jsonl`) traced that to
the **split** rather than the probe: run `detection` on the same images and it
changes cluster too. So a cluster is a property of a board **as configured**,
and the standing rule is now **never quote a cluster as a property of a
task**. No published number changes — the reading does.

### Added

- **The split control: a board's cluster membership is partly a property of its
  *split*** (`results/controls/detection_split.jsonl`, 24 records, 12
  backbones x 2 configs). 14a-4 showed `instance_segmentation` ranking with the
  mid-level geometry boards rather than its own tier, and that the mask branch
  was not responsible — the `box_map_50` half of the same runs agrees with the
  mask half at +0.986. This settles what is.

  **Run `detection` on the instance probe's 1464/1449
  `ImageSets/Segmentation` images instead of its own 600 `Main` frames — same
  probe, same head, same losses, same matcher, same metric — and it changes
  cluster.** `occlusion_edge` **+0.965**, mean **+0.784** against mid-level and
  **+0.018** against high, where the published board reads +0.804 with
  `semantic_segmentation` and +0.483 with `occlusion_edge`.

  | pair | rho | what varies |
  | --- | --- | --- |
  | detection(seg, full) vs the instance board | **+0.958** | box provenance and the mask branch only |
  | detection(seg, full) vs detection(seg, 600) | +0.818 | training size |
  | detection(seg, 600) vs the published board | +0.818 | which images |
  | detection(seg, full) vs the published board | **+0.510** | both |

  So **once images and size match, the two probes rank the same board**: VOC's
  hand-drawn XML boxes against boxes derived from the instance mask, plus the
  entire mask branch, are worth about 0.04 of rho. Neither half of the data
  explains it alone and the two compound. 14a-4's negative claim becomes
  positive: **it is the split, not the probe.** `mae_vitb16` shows it plainly —
  **0.1296** on the published detection board, tenth of twelve, against
  **0.3371** on the segmentation split, where it is **first**.

  **No published number moves.** What was contingent was always the reading, and
  the standing rule that follows is: **never quote a cluster as a property of a
  *task*** — it is a property of a board as configured. The two-cluster
  structure and mid/low coherence are untouched; which side a board falls on is
  what is contingent. `CORPUS_FINDINGS.md` now carries that caveat *at* the
  two-cluster finding rather than only in the new entry.

  `scripts/build_split_control.sh` holds the flags,
  `slurm/split_control.sbatch` the array,
  `scripts/analyse_split_control.py` the reading, and
  `tests/scripts/test_split_control_scripts.py` pins the two-file matrix, that
  only the split and the limit differ from `probe_detection`, and that no record
  can reach the corpus — a `task=detection` record over another split would make
  the published board *unrenderable*.

### Fixed

- **The control this answers was documented as something impossible to run**,
  and checking beat assuming. `CORPUS_FINDINGS.md` had called for "the instance
  probe's own head on `ImageSets/Main` at `--limit 600`". `SegmentationObject`
  covers **2913 images only**, so **141 of the first 600 `Main` train stems have
  an instance mask** and the other 459 have no target at all. The direction had
  to invert — the *published* probe onto the *new* probe's images, which
  `Annotations/` supports for every devkit image (17125 XMLs) — and that is also
  the better experiment, since `detection`'s baseline is the one already
  published.

- **`scripts/merge_controls.sh` routed two hardcoded groups**, so a third
  control merged into nothing. It takes a `detection_split` line now; the header
  no longer claims it serves the DPT control alone.

### Changed

- **One question the corpus cannot answer, recorded rather than guessed at.**
  Whether the published detection board *underfits* relative to the full-split
  config is unanswerable: those records **predate schema v8 and carry
  `training: null`** — precisely the gap v8 was added to close, surfacing on the
  records older than it. Inside the control the full config fits better than the
  600-frame one on **all twelve** backbones (mean `train_loss` 1.3071 against
  1.4012), so the size half of the effect coincides with a fitting difference;
  that is not extended to the published board and is not claimed.

### Added

- **The instance-segmentation board: the probe is registered, and it is the
  seventeenth** (14a-4). `visbench.get_probe("instance_segmentation")`,
  `visbench run instance_segmentation` and `visbench show
  instance_segmentation` all exist; the corpus goes from 252 records / 192 board
  cells to **264 / 204**, and `LEADERBOARD.md` renders seventeen boards.

  **The board ranks.** Spread **0.2148** on `mask_map_50` over twelve
  backbones — `dinov2_vitb14` 0.2861 down to `convnext_base` 0.0713 — and it
  reproduces no other board's ordering (0 of 136 pairs rank identically), which
  is the test relative depth ordering failed. Only one adjacent pair is
  inseparable (`siglip_vitb16` 0.1491 against `supervised_vitb16` 0.1486), so
  **quote it to three decimals**, as `detection` is quoted.

  **A high-level board whose four strongest partners are all mid-level:**
  `occlusion_edge` +0.958, `surface_normal` +0.930, `generic_segmentation`
  +0.909, `depth` +0.902, against `semantic_segmentation` +0.378 and `retrieval`
  −0.217 — mean +0.821 against mid-level, **+0.238 against its own tier**. The
  sharpest case yet of `high_level` being a folder rather than a quantity to
  average over.

  **The obvious explanation for that is wrong, and was checked rather than
  asserted.** "Mask AP measures outlines, so it ranks with geometry" predicts
  the box half ranking somewhere else; `box_map_50` comes from the same runs and
  the two halves agree at **+0.986**, both topped by `occlusion_edge`. So the
  box half alone already ranks with the geometry cluster, while inheriting every
  line of its implementation from `detection`, whose board sits at +0.804 with
  `semantic_segmentation`. What is left is the *data* —
  `ImageSets/Segmentation` entire against `ImageSets/Main` at `--limit 600`. The
  control that would separate "which images" from "how many" is named in
  `CORPUS_FINDINGS.md` rather than run, and the claim kept is the negative one:
  **two probes sharing an implementation and a dataset family can rank
  differently, and the output type is not what does it.**

  **`visbench show instance_segmentation` draws a new renderer**, the fifth:
  one colour per instance, blended over the crop, with the class as text and the
  box as a thin outline. The colours are **arbitrary and not matched between the
  target and prediction panels** — an instance index is only annotation order,
  so matching them would draw a correspondence the protocol never claims.
  Colouring by *class* would be stable and would hide the one thing this probe
  measures that `semantic_segmentation` cannot: two touching objects of the same
  class would merge into one blob. Magenta is VOC's void, drawn last.

  The gallery figure is **real human annotation**, not a prediction: Open Images
  annotates instances separately, which is exactly what this probe needs, so it
  joins `detection` and both segmentations in that tier rather than the
  prediction-only tier the four geometry probes fall back to.

### Changed

- **An already-published finding's argument was retired by this board, and the
  conclusion re-derived on different evidence.** "The board clustering is not an
  artefact of shared datasets" rested on there being exactly two boards on the
  identical 1449 VOC images, whose pair was the weakest of the three VOC pairs,
  plus `generic_segmentation`'s nearest neighbour reading a different dataset.
  `instance_segmentation` reads those same images and is `generic_segmentation`'s
  **nearest neighbour of all** at +0.909. The test pinning the old form failed
  exactly as its own message predicted it would.

  The conclusion survives on stronger evidence: the three same-image pairs span
  **+0.378 to +0.909**, and the weakest of all six VOC pairs is a same-image
  one, so identical pixels are **not sufficient**; `generic_segmentation`
  reaches +0.881/+0.867/+0.853 on NYUv2 and Taskonomy, so they are **not
  necessary**. `test_sharing_images_is_not_what_makes_two_boards_agree` now pins
  those two negatives and deliberately does *not* pin a mechanism — agreement is
  not monotonic in the grid-correlation gap, and over-pinning is what retired
  the previous formulation.

- **`SAME_IMAGES` replaces a hardcoded pair** in
  `scripts/analyse_board_correlates.py`. The same-images annotation was
  `{"semantic_segmentation", "generic_segmentation"}` inline, so a third member
  silently stopped it covering the section it annotates — two of the three pairs
  would have printed unmarked.

### Fixed

- **An instance colour blended into the magenta invalid marker**, found by
  rendering the gallery page and looking at it — the fifth gallery bug found
  that way and the fifth not caught by a test. VOC's palette does not *contain*
  `INVALID_RGB`, which is what the existing exactness test asserts, but index 13
  `(192, 0, 128)` is 190 away in L1 and blends at `alpha=0.5` over a pale animal
  into something the eye reads as magenta. `_instance_palette()` drops any row
  within 255 of the marker, and `tests/viz/test_instances.py` asserts the
  *distance* rather than equality — blending is a step no earlier colouriser
  had.

- **`examples/segment_instances.py` claimed the probe was unregistered**, which
  14a-4 made false. It also now states why its own number differs from the
  board's: it constructs the backbone itself, the house style for `examples/`,
  and `run()` seeds before constructing one from a name — DINOv2-S reads 0.2641
  here and **0.2696** on the board, every recorded field identical. The board is
  the number to quote.

### Added

- **The instance-segmentation probe, proved end to end on DINOv2-S** (14a-3).
  `InstanceHead` (registered as `"instance"`) and `InstanceSegmentationTask`,
  plus `examples/segment_instances.py`. The **probe is deliberately not
  registered**: a probe name is load-bearing across a dozen fixed tables and
  adding it belongs with the board that gives them something to say (14a-4), so
  it is constructed directly for now, as `RelativeDepthTask` is. Nothing in the
  corpus moves.

  **Measured on DINOv2-S over VOC val** (1,464 train / 1,449 val, the same
  images `semantic_segmentation` scores): `mask_map_50` **0.2641**,
  `mask_map_50_95` 0.1006, `box_map_50` 0.2847, `train_mask_loss` 0.4719. That
  is 40% of the calibrated 0.6666 oracle — the fraction `keypoints2d` reaches,
  which this project already notes still ranks backbones. Whether *this* board
  ranks is 14a-4's question and cannot be answered from one backbone.

  **The mask branch is one 1x1 convolution over RoI-aligned features**, where
  Mask R-CNN's is four 3x3 convolutions and a deconvolution on an FPN. RoIAlign
  carries no parameters, so the only learned thing between a backbone's features
  and a predicted mask is that convolution — the argument that keeps
  `LinearHead` the head a dense number is quoted with. Class-agnostic, one
  channel, since the class is already decided by the detection branch. The
  record says `protocol: "visbench_anchor_free_instance"`, which claims neither
  Mask R-CNN's protocol nor VOC's own.

  **Everything about the boxes is inherited unchanged** — the FCOS-style
  assignment, the focal and GIoU losses, the distance decode, per-class NMS and
  the `grid_hw` bookkeeping — because a second copy of any of it would be a
  second thing to keep in step with a published board.

  Four decisions worth not re-deriving:

  - **Both branches live in one module.** A mask convolution held beside the
    head would sit outside `head.state_dict()`, so a saved probe would load its
    boxes and predict blank masks — 9a's `grid_hw` bug, one artifact round-trip
    later.
  - **The mask branch trains on ground-truth boxes and predicts on detected
    ones**, recorded as `mask_train_boxes: "ground_truth"`. The boxes come from
    the head being trained, so early epochs would supply RoIs containing no
    object. `box_map_50` is reported beside `mask_map_50` so a low score is
    attributable to outlines or to localisation.
  - **Target and prediction go through the same RoIAlign**, making their
    alignment structural rather than tested — the `recall@1px = 0.003` failure
    is what that costs when it is not. Void pixels become a per-pixel loss
    *weight* rather than a label, the label-map convention.
  - **The mask bias starts at zero, not at the focal prior.** A RoI is a
    detected object's box, so roughly half its pixels are foreground; copying
    the dense classification branch's `-log((1-pi)/pi)` would start every mask
    empty.

### Fixed

- **A memory claim in this step's own docstring was wrong by three orders of
  magnitude**, corrected before merge. It read "~5 MB and ~160 MB over VOC val"
  for holding a split's mask predictions; that was *per-image* arithmetic
  labelled as a total. The real cost at the 74.4 detections an image DINOv2-S
  decodes is **5.4 GB** as `bool` and **21.6 GB** as `float32` — which makes the
  bool choice load-bearing rather than tidy, and makes `max_detections` and
  `score_threshold` the levers when it does not fit. Multiply a memory claim
  out before writing it down.

### Added

- **Mask AP — instance segmentation's metric, as the detection protocol with
  the overlap swapped** (14a-2). `visbench.metrics.instance` ships
  `instance_metrics` (`mask_map_50`, `mask_map_50_95`, `classes_scored`),
  `mask_average_precision` and `masks_from_instance_map`; `mask_iou` joins
  `box_iou`. Still no probe and no board — nothing in the corpus moves.

  **`average_precision` now takes `shapes="boxes"|"masks"`**, keys of a listed
  `SHAPE_KINDS` table giving the annotation key, the coercion and the overlap.
  So `VOCevaldet.m`'s matching — best-overlap first, difficult and claimed state
  consulted second, **no fallback to the second-best shape** — has one
  implementation rather than two, and a mask AP is comparable with this
  codebase's own box AP. A parallel matcher would be the duplicated-`_row`
  failure arriving on a number instead of a picture.

  **The table exists for its guard.** Annotations carrying the *other* geometry
  are refused by name; without that, masks scored as boxes read an absent key,
  coerce it to empty and report **0.0** — indistinguishable from a detector
  finding nothing. An annotation carrying *both* is accepted, since
  `VOCInstanceDataset.target` returns masks and derived boxes together.

  **`sweep_average_precision` overlaps once per class and re-tallies per
  threshold**, because the best-matching shape and its overlap do not depend on
  the threshold — the `argmax` precedes every comparison — while `claimed` does
  and is rebuilt each time. That is what makes mask mAP usable: 20 classes x 10
  thresholds over VOC val went from recomputing every 224x224 IoU ten times to
  **7 seconds**. Both mAP functions come through it.

### Changed

- **Box AP is bit-identical after that refactor**, and this was checked rather
  than assumed: **4800 values over 400 random splits** against the pre-refactor
  implementation, with **exact** equality, run twice — once after the geometry
  seam and again after the sweep split. `detection` is a published board, and
  "the existing tests still pass" is a weaker claim than "no number moved".

### Fixed

- Nothing. Two calibrations are pinned instead, both on real VOC val and one in
  the fast suite: **perfect predictions score exactly 1.0000** (the check 6c-2
  used for box AP, without which no lower number is attributable to a probe),
  and the **oracle at a 16x16 grid scores mask mAP@50 0.6666**. The sharpest of
  the new tests is that **rectangle masks score exactly as their boxes** — a
  rectangle's pixel IoU *is* its half-open box IoU — so any divergence between
  the mask and box paths fails on a number rather than a shape.

### Added

- **`VOCInstanceDataset` — per-instance mask targets, the first step toward a
  real instance-segmentation probe** (14a-1). Reads VOC2012's
  `SegmentationObject` (2913 instance masks) on the **official 1464/1449
  segmentation splits**, which are the same images the `semantic_segmentation`
  board already scores, so the two boards will read identical pixels.
  `target()` returns `masks` `(N, H, W)` bool, `labels` `(N,)`, `boxes` `(N, 4)`
  and `ignore` `(H, W)`, plus `num_original`. No probe, no metric and no board
  yet — nothing in the corpus moves.

  **Why VOC rather than COCO, measured rather than assumed.** A dense probe
  reads one feature vector per patch, so the question is whether instances
  survive the feature grid at all. Over all 1449 val images at 224px on a 16x16
  grid: the median instance covers **16.92 patches** against COCO's **2.27**,
  87.7% cover at least one, and **zero of 3207 instance pairs share a grid
  cell**. That last number is the one that matters — no patch is contested, so
  a per-patch head can carry instance information even though the instance
  *index* is only annotation order and can never be a stable output channel.

  **Ceiling and floor, from a mask-AP harness calibrated at exactly 1.0000 on
  perfect predictions** (the check 6c-2 used for box AP): the **oracle** — every
  ground-truth mask pooled to the grid and upsampled, i.e. a perfect per-patch
  predictor — scores mask **mAP@50 0.6666** and **mAP@75 0.4857**, while the
  cheapest shortcut, connected components of the semantic mask, reaches a mean
  best-IoU of only **0.1376** because it over-segments 3207 instances into
  21819 components. A wide usable band is what the relative-depth candidate
  lacked.

  Three loader decisions, each silent when wrong:

  - **An instance's class is read from `SegmentationClass` at that instance's
    own pixels, and the lookup is exact rather than a vote.** All 6934
    instances in train and val carry exactly one class at purity 1.000000, so a
    mixed instance means the two annotation files disagree and `target()`
    raises. A majority vote would return a confident class for broken
    annotation.
  - **The class is read before the crop.** An instance cropped away then
    resolves and is simply dropped, where a post-crop lookup would raise for an
    image whose annotation is perfectly valid — and `num_original` keeps "no
    instances" distinguishable from "all instances dropped".
  - **Boxes are derived from the cropped mask**, so a box cannot disagree with
    the mask it describes. That *deletes* the rescale-and-shift hazard
    `visbench/data/detection.py` is built to guard, rather than re-testing it.

  The palette rule is inherited rather than re-implemented:
  `load_instance_map` goes through `load_label_map`, which reads mode `P` with
  no conversion and refuses an `RGB` file. A test proves the trap is real by
  asserting that `convert("L")` returns 90 where the annotation says instance 2.

### Fixed

- **Nothing, but one finding is recorded and deliberately not acted on.**
  `DenseFolderDataset` resamples every dense target with
  `torch.nn.functional.interpolate(mode="nearest")`, which is left-aligned,
  while the *image* is resized by PIL, which is centre-aligned — so every dense
  target sits a sub-pixel from its image. Measured on VOC: the two crops of one
  instance map differ on **1.7%** of pixels (1.5% for a semantic map), always at
  object boundaries, and on 28 of 60 images a one-pixel roll fits better than
  none, so it is an offset rather than a shift.

  `VOCInstanceDataset` keeps the shared convention on purpose. The new probe
  reads the same 1449 images as `semantic_segmentation`, and diverging for one
  probe would trade that comparability for a fractional alignment gain; the
  measured cost is oracle mask mAP@50 **0.6666** through the torch path against
  **0.6638** through a PIL one. Changing it is a decision about five published
  boards, not about one loader.

### Fixed

- **The depth ramp's luminance is non-decreasing, and 0.16.1 shipped calling it
  "strictly monotonic".** The stronger word was in `colour.py`'s module
  docstring, in `docs/guides/visualising.md` ("rises monotonically from end to
  end"), and in the name of the test that checks it
  (`test_luminance_increases_all_the_way_along_the_ramp`). Measured over the
  256 samples the test uses: luminance rises 24.3 to 229.2 with **5 ties in 255
  steps**. The ramp covers about 205 of the 255 available uint8 levels, so
  repeats are *forced* by quantisation — strict monotonicity is unreachable at
  that sample count rather than merely absent.

  **The test was right the whole time**, asserting `np.diff(...) >= 0` plus a
  rising endpoint, which is also all the argument needs: a ramp whose luminance
  never reverses adds hue to the picture without adding structure, so the grey
  panel stays recoverable as the luminance channel. Only the prose around it
  overstated. Each site now says "never reverses", the test is renamed to what
  it asserts, and its docstring records the tie count and says explicitly that
  tightening the predicate to `> 0` would fail and would assert a property
  nothing here requires — that tidy-up is how the stronger wording got in.

  No pixel changes: the anchors, the `DisplayRange`, the `NaN` handling and the
  magenta distance are all untouched, and `magnitude` is still grey. **0.16.1's
  own changelog section is left as written**, since it records what that
  release claimed; the archive it was published from cannot be edited anyway.

## [0.16.1] — 2026-09-07

A patch release that moves no number and adds no probe. It is the corrections
to what the gallery figures *say* — the panels themselves were right — plus two
pieces of metadata that had drifted from the thing they describe.

Every board 0.16.0 published, 0.16.1 publishes identically: sixteen probes
against twelve backbones, 252 records resolving to 192 board cells, schema v8.
No feature, no metric and no protocol changes, so nothing here is a reason to
re-run a probe.

### Changed

- **`depth` is drawn as a ramp rather than in grey, and the objection to doing
  that is answered with a measurement.** `colour.py`'s docstring had argued
  greyscale on two grounds: no lookup table means no dependency, and a colour
  ramp's transitions read as edges on a noisy magnitude map. The first is kept —
  `_DEPTH_ANCHORS` is five anchors interpolated inline, the way `voc_palette`
  and `_orientation` already stay dependency-free. The second is a fact about a
  *magnitude*, and depth is not one: a magnitude answers "how much is here",
  where mid-grey is a reading like any other, while a depth map answers "how
  far" and the eye reads no ordinal meaning into mid-grey, so a grey depth panel
  comes out as texture. Dark blue is near, pale yellow is far.

  **What makes it safe is strictly monotonic luminance**, which is asserted
  rather than claimed: the grey panel is recoverable as the ramp's luminance
  channel, so the ramp cannot introduce a boundary grey does not already have.
  The anchors are the viridis family with its purple end dropped — that end sits
  four degrees of hue from magenta, and a marker meaning "no ground truth" must
  not share a neighbourhood with real data. A test pins the luminance and the
  distance from magenta; an exact-inequality test against `INVALID_RGB` would
  not have caught the purple.

  Every scaling decision is unchanged: the same `DisplayRange`, so a prediction
  is still drawn against the *target's* range, and `NaN` still goes to the top
  of the ramp. `magnitude` stays grey, and a test pins that too.

- **A display range is captioned `"1.632 to 7.014 m"`, not `"1.632-7.014 m"`.**
  A magnitude probe's `_activate` is the identity, so a head is free to predict
  below zero and the 2nd percentile of one often does — `keypoints2d` renders
  `-0.3318 to 1.956`, which as `-0.3318--1.956` reads as a subtraction or a
  typo. Spelled `to` rather than an en dash because PIL's built-in bitmap font
  has no glyph for one and draws an empty box, which is the ASCII rule this
  package already keeps.

  Five figures carry a range and are re-rendered for it: `depth`, `edge`,
  `corner`, `keypoints2d` and `occlusion_edge`.

### Fixed

- **`CITATION.cff`'s abstract said "Fifteen probes" and omitted the sixteenth**,
  which it had done since `fine_grained_classification` shipped in v0.13.0.
  `.zenodo.json` was correct throughout, which is why nothing caught it:
  `tests/test_citation.py` pins the two files' *titles* against each other,
  because a divergence there publishes the archive under a name nobody chose,
  and it never compared the abstracts. The count is now the same in both.

  **What it reached is GitHub's "Cite this repository" button, and nothing
  permanent** — checked against Zenodo's API rather than assumed, after a first
  draft of this entry claimed three archives carried it. Zenodo reads
  `.zenodo.json` **in preference to** `CITATION.cff`, which this project already
  knew and wrote down, so every archive from v0.13.0 to v0.16.1 says "Sixteen
  probes". The rule that saved it is the one that makes the pair confusing: the
  two files are read by different consumers, so a divergence between them is
  half wrong and half fine, and which half depends on which file the consumer
  prefers. Verify before claiming an archive is wrong; an archive is the one
  thing that cannot be corrected afterwards.

- **`CLAUDE.md` quoted a fast-suite count of 1933 where the suite collects
  1950.** The two gallery fixes below added tests and neither commit updated the
  count — the same "only prose drifts" failure the file warns about, two steps
  after it last corrected itself. `CONTRIBUTING.md` and the docs site quote no
  count at all, deliberately, so there was one place to fix.

- **The four prediction-only gallery figures stated no range, on pages whose
  whole content is a greyscale ramp.** `depth`, `surface_normal`, `keypoints2d`
  and `occlusion_edge` have no redistributable ground truth, so they render
  `image | prediction` through a path in `scripts/render_gallery.py` that
  reimplements `visbench.viz.panels._row` rather than reusing it — it has no
  target panel to draw, so it cannot. The copy dropped the row caption: it
  computed a `DisplayRange` to colour its panel with and then labelled the row
  `str(index)`. So `depth.png` said `0` where `edge.png` says
  `point_0_view_0` / `2.356-65.54`, and a reader had no way to tell whether
  bright meant near or far, over what range. `_GUTTER` is a fixed 200px
  whatever the label is, so this also spent 30% of each figure's width saying
  nothing. The caption is now drawn — `depth.png` reads `1.632-7.014 m` — and
  `frame_stem`/`frame_label` are shared by both pages so they cannot drift
  again.

- **Nothing said the prediction was a 16x16 patch grid.** A dense head reads one
  feature vector per patch and upsamples, so the coarseness of these four
  panels is the probe's resolution rather than a rendering artefact — and with
  no clause saying so, `keypoints2d` and `occlusion_edge` read as a broken
  head. The footer now states the grid and the size it is stretched to, read
  from `features["grid_hw"]` rather than assumed. This is the argument
  `ceiling_*` already makes about a score, applied to a picture of one.

  Both were invisible to the suite because drawing this page needs the network,
  the `[hub]` extra and a published head, so its only check for three weeks was
  looking at it. The row and the footer are now pure functions
  (`prediction_row`, `prediction_footer`) with fast tests.

## [0.16.0] — 2026-09-05

**The release that changes no number and rewrites where the numbers live.**
Every board 0.15.0 published, 0.16.0 publishes identically: the corpus is still
16 probes × 12 backbones, the schema is still v8, and no ordering moves. What
changes is everything around them — the documentation site is restructured from
four long pages into 42, the API reference that `conf.py` had been configured
for since 0.7.0 finally exists, and the README is an arrival path again at 263
lines instead of 586. v0.7.0 is the precedent for shipping a release that moves
no measurement.

Two probes were also measured and **rejected** in this window, which is the
other half of what a benchmark ships: relative depth ordering reproduced the
`depth` board at Spearman +1.000 and was kept as a control rather than a board,
and the gauntlet gained the floor check whose absence let it get that far.

**If you are upgrading for the documentation, note that three probes —
`depth`, `surface_normal` and `generic_segmentation` — have a reference page
and a generated board for the first time.** Their numbers were always in
`LEADERBOARD.md`; they had simply never had a section.

### Added

- **Relative depth ordering: built, measured, and rejected as a probe — kept as
  a control.** The third rejection in this project and **the first for failing
  to *rank* rather than for failing to be recoverable.**

  `RelativeDepthTask` reads NYUv2's depth maps and asks only which of two
  sampled points is nearer: a unitless score per pixel, Chen et al.'s pairwise
  ranking loss (NeurIPS 2016, arXiv:1604.03901), ordinal accuracy over 2000
  pairs an image. Neither scale nor shift is supervised or scored.

  **It cleared the oracle gate comfortably** — a patch-mean oracle orders 94.0%
  of pairs correctly at 16x16 and 89.5% at a ResNet's 7x7, against the 0.25 that
  rejected photometric superpixels. **And it reproduced the `depth` board
  exactly**: Spearman **+1.000** over five backbones, 0.0943 of spread against
  0.2456, and `dinov2_vits14` against `mae_vitb16` at **0.0007** where `depth`
  separates them by 0.0707. A readout that cannot separate two backbones the
  shipped one separates by a hundredfold has not earned a board — 6d-2's
  occlusion-edge test, applied to a readout instead of a target.

  **What is kept, and why it is worth keeping.** The rejection is a finding
  about a board that *does* ship: discarding every metric quantity leaves
  `depth`'s ranking unchanged, so that board ranks **ordering plus feature
  resolution** and reports it in metres. That sharpens the resolution control
  (tokens correlate +0.818 with `depth`) rather than contradicting it. Not a
  defect either — `depth` reproduces probe3d's protocol, which is the only
  reason its numbers compare to anything. Five records in
  `results/controls/relative_depth.jsonl`; the write-up is in
  `results/controls/README.md` and the claim in `CORPUS_FINDINGS.md`.

  **The class stays unregistered, and that is load-bearing.** A registered
  probe is pinned by test to carry a corpus board, a CLI row, a `TARGET_STYLES`
  entry and a committed gallery figure; this earned none of the four, so
  registering it would either break those tests or be "fixed" by granting a
  board it did not earn. `tests/tasks/test_relative_depth.py` asserts its
  absence from the registry, the CLI and both corpus scripts.

- **The gauntlet's missing check: measure the floor, not only the ceiling.**
  `scripts/premeasure_ordering.py`, and a sixth caution in
  `visbench/tasks/low_level/README.md`.

  `evaluate_oracle` asks what a probe could score if the features contained the
  answer. **Nothing asked what a trivial answer already scores**, and a
  candidate needs room between the two. Relative depth is what that cost: "the
  lower point in the image is nearer" scores **65.2%** with no features at all,
  because indoor depth increases with height in the frame. The usable band was
  therefore 0.7056 to 0.8627 — **0.157 wide** — the five backbones' own ceilings
  differed by 0.055 of it, and the three strongest then sat at 86-90% of what
  was left. `corner` ranks backbones fine at a comparable 0.83 ceiling *because
  its trivial floor is near zero*. **A ceiling of 0.9 above a floor of 0.7 is a
  worse probe than a ceiling of 0.6 above a floor of 0.**

  Two further things the pre-measurement established, both counter-intuitive:

  - **A minimum depth-ratio threshold makes the task easier, not harder.** The
    intuition is that restricting to pairs far apart in depth avoids
    saturation; measured, it raises the shortcut faster than the ceiling and
    *narrows* the band (at ratio >= 2.0, 83.7% against 99.9%). The widest band
    is at no threshold, so pairs are sampled unrestricted.
  - **It costs one pass over a split's targets** — no backbone, no features, no
    fitted head — which is what makes it a gate rather than an experiment.

- **`visbench/metrics/dense.py` gains `ordinal_metrics`**, which reports the
  score **and** the shortcut baseline beside it. `ordinal_vertical` is in
  `DIAGNOSTIC_METRICS`, so `metric_direction` **refuses** it: it is what an
  image-coordinate prior scores on the same pairs and says nothing about a
  backbone. Ranking on it would order runs by how floor-dominated their frames
  were.

- **`scripts/render_gallery.py --only PROBE`**, with a test. Adding one figure
  otherwise re-encodes all sixteen, so the committed bytes change where the
  picture did not and the diff hides which figure the change was for. An
  unknown name returns 1 rather than silently writing nothing — the failure
  would otherwise surface later as a *missing figure* rather than as the typo
  that caused it.


- **The DPT-head control, widened from two backbones to the whole corpus.**
  `results/controls/dpt_head.jsonl` now holds the five low-level probes against
  the **nine** twelve-block ViTs, and `results/controls/dpt_head_cnn.jsonl`
  holds them against the **three CNNs** — two comparability groups, because
  `layers` is in `comparability_key` and because they answer two different
  questions. 0.15.0 shipped this control at n=2 and three of its published
  claims did not survive the widening.

  **The gate bounds eight of the nine ViTs.** A DPT head reaches **54-104%** of
  the linear oracle (median 83%, against a published 70-104%) and exceeds it in
  **2 of 45 cells** — both `mae_vitb16`, on `edge` and `corner`. Not one of the
  other eight exceeds it anywhere. So the correction 0.15.0 made stands — the
  gate is a bar for the head VisBench reports, not a bound on what is
  achievable — but **the exception is backbone-specific, not a property of
  decoders**, which is how the two-backbone version read. MAE is the one row
  trained by masked *pixel* reconstruction, and it is 8 points clear of the next
  backbone on this measure.

  **"A head is not a neutral magnifying glass" is now a counted effect.** Two
  of five ViT boards change leader, not one: `occlusion_edge` as published, and
  **`keypoints2d`** (`dino_vitb16` → `mae_vitb16`), which two backbones could
  not see because `dino_vitb16` was absent. So 0.15.0's "the other four boards
  keep their order" was wrong. Across all five boards **24 of 174 separable
  pairs reorder (14%)**.

  **A DPT head is an order of magnitude less reproducible than a linear one**,
  measured by this control on itself. Re-running the original ten cells three
  days later moved them **2e-4 to 3.3e-3** relative, where 0.15.0's linear
  re-run reproduced at ~1e-7 on four of five boards. Every `ceiling_*`
  reproduced bit-identically, which is by construction. Two consequences:
  **quote a DPT number to three decimals**, the concession `detection` already
  carries for a different reason; and count a reordering only over pairs *both*
  boards separate by more than their own drift, since every ViT board here has
  adjacent pairs closer than that (6 of 180 pairs are not decidable).

  **A CNN's DPT run changes the bottleneck as well as the head**, which is why
  it is a separate file rather than three more rows. `_grid_of` takes the
  *finest* requested map — correct, since a DPT head is bounded by its finest
  input — so a ResNet reading stages 1-4 gets a **56x56** oracle where its
  linear run reading `layer4` got 7x7 (`edge`: 0.8727 against 0.4977). The two
  fractions are therefore not two readings of one scale and only the DPT/linear
  *gain* is comparable. A ViT's blocks share one grid, so its two ceilings are
  bit-identical — which is what makes the ViT group the clean control.

  **The CNN gains are much larger, and that is a caveat on the corpus's dense
  boards**: 1.17-2.80x against 1.08-1.31x for the ViTs, with `keypoints2d` on
  `resnet18` going 0.1659 to 0.4648. A linear probe on a CNN reads only the
  final 7x7 stage while the 56x56 stage-1 map was computed and discarded; a ViT
  has nothing equivalent to discard. **Three of five CNN boards change leader
  and two invert outright** (rho -1.000 on `corner` and `orientation`, with
  `convnext_base` going first to last), so a DPT board would be a different
  ranking rather than a better-resolved one. n=3, so those rho values are one
  swap each. Written up in `CORPUS_FINDINGS.md`.

  **It still does not reopen BSDS500.** Scaling that line's 0.4193 linear
  ceiling by the best ratio observed anywhere (1.038, up from 1.037) gives
  ~0.435 ODS, still below the weakest classical baseline.

- **`scripts/build_dpt_control.sh`, `slurm/dpt_control.sbatch`,
  `scripts/merge_controls.sh` and `scripts/analyse_dpt_control.py` — the
  control is reproducible now.** The first ten records were produced by typed
  commands that were never committed, which is 8a's failure exactly (six
  published corner figures whose records did not survive) recurring on the
  newest control two releases after the step meant to have ended it. The flags
  live in one file, the array carries the corpus array's count-and-endpoint
  guard, the merge merges rather than rebuilds, and
  `tests/scripts/test_dpt_control_scripts.py` pins the two probe lists equal to
  each other, the layer specs to what the real models expose, and the control's
  dataset flags equal to `build_corpus.sh`'s — only the head may differ.

  **The layer spec is per backbone, which a pre-check caught before an array
  burned on it.** `num_layers` counts what timm's `feature_info` exposes and
  that is not uniform: a ResNet has **5** entries (stem at index 0) and
  ConvNeXt has **4**, so `1 2 3 4` is a ResNet's last four stages and is *out
  of range* on ConvNeXt. Each CNN reads its own last four stages instead.
  Levelling them to one spec was the alternative and is worse: `0 1 2 3` on a
  ResNet drops `layer4`, so a DPT head that never saw the final stage would be
  compared against a linear head that read only that stage.

### Changed

- **The documentation site is restructured, and the README is an arrival path
  again.** The published site was four sections that each wrapped one long page
  under a caption a newcomer could not decode — *The probes* (1,125 lines),
  *Looking*, *Sharing*, *Project*. It is now **Getting started → Guides →
  Probes → API reference → Project**, 44 pages, with the docs canonical and the
  README trimmed from 586 lines to 263.

  **The API reference is the half that did not exist at all.** `conf.py` had
  enabled autodoc, autosummary, napoleon and viewcode since 0.7.0, and its own
  comments referred to a `docs/api/` directory and "~25 prose pages" — neither
  of which was ever written. So ~5,198 lines of numpydoc, 371 cross-references
  and 462 `#:` attribute comments had been maintained for six steps and
  rendered nowhere. There are now 15 pages covering **84 of 87 modules**
  (`visbench.cli*` is deferred: `SPECS` has a 5,496-character repr).

  **The probe reference is sixteen pages instead of one**, each carrying that
  probe's gallery figure beside its generated board — and three probes
  (`depth`, `surface_normal`, `generic_segmentation`) have a page and a board
  on the site for the first time. They had never had a section in `tasks.md`,
  so splitting it could not produce one; their boards had been in
  `LEADERBOARD.md` the whole time. `render_tables.py` derives its file list
  from `list_probes()` rather than a literal, so a new probe cannot ship with a
  page the regeneration does not know about.

  **Six guides and three getting-started pages**, of which two are new writing
  rather than moved prose, both because the rule they carry existed only in a
  docstring or in `CLAUDE.md`: `guides/datasets.md` tabulates the four optional
  `BaseDataset` methods against what silently happens when each is omitted, and
  `guides/reading-a-board.md` distils `CORPUS_FINDINGS.md` — leading with
  "which backbone is best" not being a well-formed question against this
  corpus.

  Nine source files had **real docstring defects** that had never been rendered:
  two malformed simple tables, a `#:` block whose `History/-----` reached
  docutils as a section title (a SEVERE, fatal under `-W`), three numpydoc
  `Returns`/`Raises` sections whose free prose had no type line — so napoleon
  read the prose *as* the type and mangled it into bullets — an `__init__`
  missing from `BaseHead` so `nn.Module`'s docstring leaked into the page, and
  three dead cross-references. None of these ever produced a warning.

- **`DenseTrainingTask.evaluate_oracle`'s docstring** carried the n=2 claim as
  though it were general. It now states the nine-ViT numbers, says the
  exception is one backbone, and records that a multi-stage CNN's DPT run moves
  the bottleneck too.
- **`.gitignore`** ignores `results/controls/parts/`, the array's per-task
  output, for the same reason it ignores `results/corpus/parts/`.

### Fixed

- **The pooling-mismatch number was published three different ways.** It is the
  one measured number in this project that has no generated table — a single
  6e-4 measurement, quoted by hand in the CLI help, an example, two docs pages
  and both archives. The README said `0.9540/0.9830`, `docs/hub.md` said
  `0.9620/0.9895` and `docs/show.md` said `0.9620/0.9820`. The record in
  `ENGINEERING_LOG.md` is **0.9620 against 0.9820**, and a Hub-card test had
  been pinning `0.9820` all along; two of the three published values were
  wrong and nothing failed. `tests/test_docs_numbers.py` now reads the pair out
  of the engineering log — deliberately not out of its own source, which would
  be a fourth place for it to drift — and fails any file that disagrees.

- **The issue-template "The probes and their measured numbers" link 404'd**
  once `docs/tasks.md` was split. It points at the documentation site now.

- **`CLAUDE.md`'s own counts had gone stale the way it warns about.** It said
  the fast suite was 1920 tests (it collects 1933), that the slow suite was 90
  (115), that the corpus was "192 records" (the file is 252, resolving to 192
  board cells — the difference is that the corpus is append-only), that no
  dependency had moved since 2026-08-06 (13a moved two), and that the checks
  run on `dgx1` — which contradicts the same file's standing `--exclude=dgx1`
  rule three sections earlier. `tests/test_docs_numbers.py` now pins the two
  corpus counts, which move only when a probe, backbone or board lands. The
  **test** counts are deliberately left unpinned: a guard there would turn
  every pull request that adds a test into a `CLAUDE.md` edit, on a file with a
  size budget. The paragraph states the collected count instead, since the skip
  count is a fact about the environment — the same commit reports 1927+3 on CI,
  1922+8 on `.venv` and 1930+0 with every extra installed.

- **The docstring guard needed Sphinx and CI does not install it** — the
  optional-extra trap for the third time, and the first to reach a pull
  request: seven red tests on both Pythons after all six local checks were
  green, because `sphinx`/`docutils` are in the `docs` extra and the test job
  installs `.[dev]` only. **Running the `-W` docs build does not cover this**;
  that build installs `.[all,docs]` and the test job does not, which is exactly
  why it felt covered. `sphinx` is a declared `dev` dependency now rather than
  a `pytest.importorskip` — a guard that vanishes in the environment gating
  every pull request is the "only tested under `slow`" failure with a new
  label. `CONTRIBUTING.md`'s blocker recipe names the wider list.

- **`ceiling_ordinal_vertical` was emitted and was meaningless.** The base
  `context_metrics` prefixes `ceiling_` onto every key the oracle's metrics
  returned, which is right when they are all scores. One of these is not: the
  shortcut baseline does not depend on the prediction, so the "ceiling" came out
  bit-identical to the value it claimed to bound. Found by reading a run's
  output rather than by a test, which is the argument for proving a probe end to
  end on real data before believing it.

## [0.15.0] — 2026-09-03

**The release that measures its own gate.** 0.14.0 shipped the oracle gate and
two things about it were left unproven: the committed corpus predated the
ceilings, so no published record carried one, and the gate was described as a
bound on what a dense probe can reach when it had only ever been checked
against a linear head. Both are now measured. No probe is added, the corpus
stays at 16 probes × 12 backbones, and **every published ordering is
unchanged** — but one board turns out to have two rows that are not separable,
and the word "ceiling" turns out to have been too strong.

### Added

- **The corpus carries its ceilings.** The five low-level boards — `edge`,
  `keypoints2d`, `occlusion_edge`, `corner`, `orientation` — were **re-run**, 60
  records, one job per backbone, so every value is produced by a run rather than
  backfilled. That distinction is the whole point: a ceiling is computable from
  the target and the grid alone, so backfilling would have been easy and would
  have put numbers in records no run produced. The corpus is append-only and
  `latest_per_backbone` picks the newest, so the file is **252 lines for the
  same 16 boards × 12 backbones**. Those records also gained the schema-v8
  `training` block, because they predated that too. The generated tables gain
  ceiling columns on those five boards and needed no renderer change —
  `render_board` already keeps context columns through a `metrics=` narrowing
  and never bolds them, built that way for `correspondence`. Read them knowing
  the ceiling is a property of the **grid**, so the two DINOv2s share a value
  and so do the ViT/16s.

  **The re-run doubles as a reproducibility measurement, and it found
  something.** Four boards came back at ~1e-7 relative — `corner` 3.1e-07,
  `edge` 9.4e-07, `keypoints2d` 1.5e-06, `occlusion_edge` 1.0e-05.
  `orientation` came back at **1.8e-03**, a thousand times worse: max drift
  0.0210°, median 0.0051°. The smallest adjacent gap on that board is 0.0048° —
  `clip_vitb32` 29.9626 against `resnet50` 29.9675 — which is *below* the median
  drift, so **those two rows are not separable and a claim that either beats the
  other is noise.** Every other adjacent gap is at least 0.0676, more than three
  times the worst drift, so the rest of the board is solid and all five
  published orderings hold.

  **The cause is the metric, not the probe.** Features come from cache and are
  byte-identical, and the head is seeded; what differs is float-level
  non-determinism in training, which the other four probes show at 1e-7 too.
  `orientation_error` is a coherence-weighted `acos` of a cosine similarity, and
  `acos` has infinite derivative at its endpoints — the same ill-conditioning
  `OrientationTask._loss_eps` exists to keep out of the loss. The metric needs no
  gradient and carries no such guard, so it amplifies a 1e-7 weight difference
  into 1e-4 degrees. That is `detection`'s lesson by a different mechanism:
  there a *discrete* metric made non-determinism visible, here an
  *ill-conditioned* one amplifies it.

- **`results/controls/dpt_head.jsonl`: the oracle gate is not a bound on a DPT
  head.** Ten records — the five low-level probes on `dinov2_vitb14` and
  `mae_vitb16` with `--head dpt --layers 2 5 8 11` — answering the question
  0.14.0 recorded as untested.

  The gate has refused two probes, and it models a **linear** head exactly:
  `LinearHead` is a 1x1 convolution per patch plus a bilinear upsample, which is
  literally what `evaluate_oracle` computes. A DPT head decodes progressively
  and can place structure *within* a patch. It was worth knowing whether a gate
  that decides whether work happens rested on an assumption.

  It did. A DPT head reaches **70-104%** of the linear oracle and **exceeds it
  outright in two of ten cases** (`corner` and `edge` on `mae_vitb16`). The gate
  is therefore a bar for the head VisBench reports, **not a ceiling a better
  head cannot pass**, and it is now described that way in
  `DenseTrainingTask.evaluate_oracle`, `CLAUDE.md` and the low-level README.

  **It does not reopen BSDS500.** That line closed on a linear ceiling of 0.4193
  ODS against Canny's published 0.60; scaling by the best ratio observed (1.037)
  gives ~0.435, still below the weakest classical baseline. The closure survives
  the correction to its premise.

  **And a head is not a neutral magnifying glass**, which is the finding nobody
  went looking for: on `occlusion_edge` the DPT run *reverses* the linear
  board's top two (`dinov2_vitb14` 0.4138 against `mae_vitb16` 0.3634, where the
  linear board has MAE ahead 0.3273 to 0.3167). The other four boards keep their
  order. That is the demonstration behind the standing rule to report the linear
  number when comparing representations.

  The ceilings in these records are bit-identical to the corpus's linear ones
  for the same backbone, which is by construction — `evaluate_oracle` never sees
  a head — and is asserted rather than assumed. Kept as a **control**, and
  excluded twice over: it answers "what changes when the head changes" rather
  than "what does this backbone score", and it changes `layers` and the head,
  both of which are in `comparability_key`, so these records form their own
  group and could not be listed beside the corpus anyway.

### Changed

- **`CLAUDE.md` is back under the 150k-character budget it is loaded under**, at
  134k from 151k, for the second time in this project's life. Nothing was
  deleted: the per-release upload records for 0.11.0-0.14.0 and the v0.1/v0.2
  scope sections moved to `ENGINEERING_LOG.md`, board write-ups that
  `CORPUS_FINDINGS.md` already carried in full were collapsed to what each probe
  *is*, and the pre-bridge library-surface bullets now point at
  `docs/roadmap.md`. **Both overruns were retrospective narrative rather than
  rules**, and the budget note now says so, so the next session that crosses the
  limit knows where to look first.
- **`docs/roadmap.md` says what shipped.** It claimed the `scene_classification`
  and `fine_grained_classification` corpus boards were "pending" and the latter's
  board was "the next step" — both landed 2026-08-28 — its version list stopped
  at v0.11, and its BSDS500 note still listed the DPT question as future work
  after this release answered it. The build-order checklist gains rows for both
  entries above. This is the "update the docs in the same commit as the code"
  rule failing on the doc that records the plan, which is where it failed for
  10c/11a as well.

### Fixed

- **`test_the_control_adds_a_row_rather_than_evicting_one` asserted something
  that was only true while no board had ever been re-run.** It compared
  `len(merged)` against the corpus's raw *lines* for a task plus one, and an
  append-only corpus carries two lines per backbone once one board has been
  re-run. The claim was never about lines, so it compares against
  `len(latest_per_backbone(rows)) + 1` now. The primary protection is unaffected
  and stronger either way: `latest_per_backbone` **raises** when one name
  arrives under two `backbone_key`s, which is what actually catches the eviction
  the test is named for.


## [0.14.0] — 2026-09-01

**The release that learned to say no.** It ships no new probe, moves no
published number, and leaves the corpus at 16 probes x 12 backbones — and that
is the result rather than a shortfall. Two candidate probes were built or
scoped and then **refused on measurement**, and the second was refused by a gate
this same release added for the purpose.

The gate is the substance. Every check in the derived-target gauntlet asked
whether a candidate target is *distinctive*; none asked whether it is
**recoverable from patch features at all** — and a dense probe sees one feature
vector per patch, so signal finer than a patch is absent from its input rather
than merely hard to predict. `DenseTrainingTask.evaluate_oracle` asks that
directly, with no backbone, no features and no fitted head, so it costs one pass
over a split instead of a twelve-backbone board. It is calibrated against a
known negative: the four shipped magnitude targets pass at 0.53-0.83 and the
rejected photometric-superpixel candidate fails at 0.25.

It then refused something real. **BSDS500's dataset and ODS/OIS/AP metric both
ship** — the metric written from the paper rather than the unlicensed benchmark
code, and validated by reproducing the published human agreement, **ODS 0.8030
against the published 0.80**. The *probe* does not ship: the gate puts a linear
probe's ceiling at 0.4193 ODS on the 16x16 grid every corpus backbone produces,
below Canny's published 0.60, so a board could not be compared with the
literature — which was the only reason to add BSDS rather than reuse `edge`.

Also here: every dense probe that declares an oracle now reports its **ceiling
beside its score**, as `correspondence` already did, because the ceiling varies
by backbone and ranking a ViT against a ResNet without it invites attributing a
grid difference to a representation.

Schema stays at **v8** and no record format changes: the ceilings are keys
inside `metrics`, not a new field. `scipy` becomes a declared core dependency,
which adds nothing to an install because scikit-learn already pulled it in.


### Refused — the BSDS500 probe

Not a change to the package: no probe shipped, and this is the second entry of
its kind after photometric superpixels. It is recorded because the *gate worked*
— the oracle added earlier in this same release refused the probe before a
backbone was loaded, which is what it was built to do.

BSDS500's dataset and metric both ship (above). What does not is a VisBench
probe and a leaderboard board. The oracle gate, run on the BSDS target over the
100 val images with the published 99-level sweep:

| feature grid | input on a /14 ViT | ODS | AP | R@ODS |
|---|---|---|---|---|
| **16x16** | **224px — every corpus backbone** | **0.4193** | 0.2430 | 0.2919 |
| 24x24 | 336px | 0.5810 | 0.4092 | 0.4395 |
| 32x32 | 448px | 0.6966 | 0.5447 | 0.5599 |
| 48x48 | 672px | 0.8105 | 0.6944 | 0.6979 |
| 64x64 | 896px | 0.8725 | 0.7842 | 0.7860 |
| *no grid* | — | *0.9999* | *0.9897* | *0.9999* |

The last row is the sanity anchor: with no bottleneck the consensus map scores
0.9999, so the ladder is a property of the grid rather than of the metric
failing to reach high ODS. Human agreement on this split is **0.787**, and the
detectors BSDS exists to rank sit near 0.60 (Canny), 0.73 (gPb) and 0.79 (HED). **A linear probe's
ceiling at 224px is therefore below the weakest classical baseline in the
literature.** The number would be real and it could not be compared with any
published BSDS number — and comparability with those numbers is the entire
reason to add this dataset rather than reuse the Taskonomy `edge` probe.

**This is not the superpixel case.** That target scored 0.02-0.04 against probes
scoring 0.18-0.65 *in the same metric*. This is a ceiling in ODS while the
shipped probes' oracle range is in Pearson correlation; the two do not compare,
and an earlier draft of this note wrongly set 0.42 against the 0.25 that
rejected superpixels. Nor does it say the representations lack boundary
information — `edge` and `corner` rank backbones fine on the same 16x16 grid. It
says a 1px human-drawn target scored at native resolution is a finer thing to
ask of one vector per 14px patch.

Two routes could reopen it, both in `visbench/tasks/low_level/README.md`:
testing whether a **DPT head beats the pooling oracle** (the cheapest, and
untested), or running at **32x32 or finer**, which only DINOv2 can do and which
would buy a single-backbone board that confounds resolution with representation.

### Changed

- **The oracle gate is documented as modelling a *linear* head.** `LinearHead`
  is a 1x1 convolution per patch plus a bilinear upsample, which is exactly what
  `evaluate_oracle` computes — but a DPT head decodes progressively and could
  place structure within a patch, so its true ceiling may be higher. Every
  oracle number recorded in this project is quoted against a linear probe, which
  is the number VisBench reports; the caveat is now stated rather than implied.

### Added

- **BSDS500's boundary protocol: ODS, OIS and AP** (12a-2). `visbench.metrics.boundary`
  implements the measurement the `edge` probe deliberately does not make — how
  many predicted boundary pixels a *person* also marked, which is a
  correspondence question with no per-pixel form. Still no probe: this is the
  metric, and it is validated before anything is scored with it.

  **It reproduces the published human agreement.** BSDS500 quotes human ODS at
  **0.80** on the test split, the ceiling every detector is measured against.
  Scoring each annotator against the others, leave-one-out, this implementation
  gives **0.8030** on test and **0.7870** on val. That is the protocol
  reproduced rather than merely implemented, and it is the only check available
  that self-consistent unit tests could not have passed while misunderstanding
  what BSDS measures.

  **Written from the paper, not from `bench/`.** The BSR evaluation suite,
  `correspondPixels` and the CSA solver under it carry no licence and may not be
  adapted here — the position `NOTICE` already takes on probe3d's CC BY-NC
  correspondence helpers. What is reproduced is the protocol, which is public
  (Martin, Fowlkes & Malik 2004; Arbelaez, Maire, Fowlkes & Malik 2011).

  **The matching is exact, and the cheap substitute was measured before being
  refused.** Only cardinality reaches the score, so an arbitrary
  maximum-cardinality matching looks equivalent — precision, however, counts
  predictions matched by *any* annotator, and different maximum-cardinality
  matchings put different predictions in that union. Hopcroft-Karp instead of
  minimum-cost moved precision by up to **0.013** on real images, in both
  directions. A benchmark quoted to three decimals cannot absorb that. Greedy
  matching is worse still: it is not even maximum-cardinality.

  Getting the exact version fast enough took two decisions, both measured. The
  admissible pairs are solved as one padded sparse assignment rather than by
  decomposing into components and running a dense solver per component — the
  components do not stay small, one real image had a single component of 16,348
  nodes. And the padding goes on the **smaller** side: the matching is
  symmetric, but one dummy column is added per row, and putting predictions in
  the rows measured **6.5x slower** for an identical answer.

  **Precision unions over annotators while recall sums over them**, which is the
  protocol rather than an oversight, and is silent when reversed. Thinning is on
  by default because an unthinned map is punished for its own width.
  `boundary_metrics` reports the threshold ODS chose, since a score without its
  operating point cannot be reproduced.

  Zhang-Suen thinning is implemented here too, for the same licence reason and
  because `scikit-image` is not a dependency.


- **BSDS500, the dataset half of the real boundary benchmark** (12a-1).
  `scripts/fetch_bsds500.py` and `visbench.data.BSDS500Dataset` read the 500
  natural images with **every** annotator's boundary map. This is not the
  existing `edge` probe with different files: that is dense magnitude regression
  on Taskonomy scored by Pearson correlation, and BSDS scores ODS/OIS/AP by
  matching predicted boundary pixels to human ones. The metric and the probe are
  the two steps that follow.

  Three measured properties of the data decided the design, checked over all 500
  images rather than assumed:

  - **Two orientations and nothing else** — 348 images are 481x321 and 152 are
    321x481 — so native-resolution batching is a grouping problem, not an
    arbitrary-size one. `group_by_orientation()` is the helper.
  - **The annotator count varies**, 4 to 9 with 5 the mode, so the annotation
    stack is ragged *across* images and no fixed `A` is promised anywhere.
  - **The annotators disagree a lot.** Per image the densest marks a median of
    **1.92x** as many boundary pixels as the sparsest, and 4.70x at the 95th
    percentile. That spread is why the protocol credits a prediction matching
    *any* annotator, and why the dataset will not hand back one "true" boundary
    map: `target()` returns the annotator mean as a training convenience and
    says in its own docstring that the scoring ground truth is
    `annotations()`.

  **Nothing resizes or crops, and that is the one place this dataset breaks the
  house rule.** Every other dense dataset here centre-crops to 224 square,
  because a VisBench number only has to be comparable with other VisBench
  numbers. A BSDS number exists to be comparable with the *published* ones,
  which are scored at native resolution, so a resize would forfeit the only
  reason to add the dataset. There is no `image_size` argument.

  **`bench/` and `grouping/` are deliberately not fetched.** Neither the BSR
  package nor the mirror licenses them, so the ODS/OIS/AP implementation must
  come from the paper rather than from `correspondPixels` — the position
  `NOTICE` already takes on probe3d's CC BY-NC code, now recorded there for this
  too. The fetch script enforces it by extension rather than leaving it to
  intent, and the mirror is pinned to a commit whose extracted bytes were
  verified identical to the branch tip.

  `scipy` becomes a declared core dependency: BSDS ships its annotations as
  MATLAB v7 `.mat`, and although scikit-learn already pulled scipy in, a package
  that imports a module directly should say so. It adds nothing to an install.

- **The oracle gate: the gauntlet finally asks whether a target is
  *recoverable*.** `DenseTrainingTask.evaluate_oracle` scores the target as a
  perfect backbone would make it available — pooled to the feature grid,
  upsampled back, measured with the probe's own metric. No backbone, no
  features, no fitted head, so it costs one pass over a split rather than a
  board, and it runs before the task is written rather than after.

  This is the debt the photometric superpixel rejection left behind. Every
  other check in the derived-target gauntlet is about the *target* — how heavy
  its tail is, how much it overlaps something that already ships. None asked
  whether a dense probe could recover it at all, and a probe sees one feature
  vector per patch, so signal finer than a patch is absent from its input
  rather than merely hard to predict.

  **Calibrated against the rejection it was written for**, over the pinned 600
  val frames at a 16x16 grid: the four shipped magnitude targets score
  0.53–0.83 and photometric superpixels scores **0.25**, less than half the
  weakest of them. At a ResNet's 7x7 grid the gap widens to 0.43–0.67 against
  0.11. `orientation` is on the same table in its own unit, 11.02° against a
  45° chance floor. The rejected target is reconstructed inside
  `scripts/oracle_ceiling.py` — not in the package — so the gate keeps a known
  negative beside its passing examples; it reproduces that candidate's
  published pre-measurements to 0.059 tail (against 0.055) and 0.271 overlap
  with `edge_texture` (against 0.267).

  Three decisions worth knowing before extending it. **A probe opts in**:
  `DenseMagnitudeTask` and `OrientationTask` declare `oracle_prediction` and
  every other dense probe raises, naming the way in — mean-pooling a class-index
  map is meaningless and a bin-expectation depth target is not the quantity its
  head emits, so a silently defaulting oracle would return a confident number
  about nothing. **The upsample is bilinear because `LinearHead`'s is**, which
  keeps the gate from being more permissive than the heads it protects. And
  **it is an achievable score, not a proven bound** — unlike
  `CorrespondenceTask.evaluate_ceiling`, which takes a minimum over candidate
  patch centres — so it is a bar and never a denominator: `corner` reaches 80%
  of its oracle and `keypoints2d` 41%, and both rank backbones fine.

  `evaluate` and `evaluate_oracle` now share their per-image averaging rather
  than carrying a copy each, which is what makes the two numbers averages over
  the same population — the mistake `evaluate_ceiling` records having made once,
  where a run reported 127% of its own ceiling.

  New: `visbench.tasks.dense_base.pool_to_grid`, `evaluate_oracle`,
  `oracle_prediction`, `scripts/oracle_ceiling.py`, and the write-up in
  `visbench/tasks/low_level/README.md`.

- **The ceiling now travels with the score for dense probes, not only for
  correspondence.** `edge`, `keypoints2d`, `occlusion_edge`, `corner` and
  `orientation` emit `ceiling_*` beside their metrics through
  `context_metrics`, so a dense number arrives with the statement of what was
  available to it.

  It matters because the ceiling varies **by backbone**, which is exactly when a
  missing qualification misleads. Over the pinned 600 frames, on the three grids
  the corpus backbones actually produce at 224px:

  | target | 16 (ViT/14) | 14 (ViT/16) | 7 (ResNet) |
  |---|---|---|---|
  | `corner` | 0.8316 | 0.8053 | 0.6685 |
  | `keypoints2d` | 0.6976 | 0.6674 | 0.4728 |
  | `edge` | 0.6336 | 0.6106 | 0.4977 |
  | `occlusion_edge` | 0.5301 | 0.5150 | 0.4336 |
  | `orientation` (deg, lower better) | 11.02 | 12.18 | 18.57 |

  Ranking a ViT/14 against a ResNet on `corner` without those numbers invites a
  reader to attribute a grid difference to a representation.

  **The grid comes from the features, not from a declared patch size** — read
  off the first item the way the channel width already is, and the *finest* map
  when several layers are requested, since a DPT head's detail is bounded by its
  finest input. **Targets are read without touching the feature files**: a
  streamed run keeps its targets as a callable by index, so the ceiling costs a
  pass over the supervision rather than over the 19 GB beside it.

  **Never rank, average or divide by a ceiling.** It says what was available,
  not what the backbone recovered, and because it falls with the grid, a board
  ordered by ceiling is a board ordered by feature resolution.

  **No published number moves and the schema is untouched** — these are keys
  inside `metrics`, not a new field. The committed corpus predated them, so no
  record shipped in *this* release carries one; the five boards were re-run in
  **0.15.0** — produced by a run rather than backfilled, which is the
  distinction that matters. Probes whose target does not average
  — depth, both segmentations, surface normals — return `{}` and are unchanged
  key for key.

### Fixed

- **A derived target was recomputed once per *epoch*, not once per frame.**
  `CachedFeatures.__getitem__` calls `dataset.target(index)` on every access, so
  a ten-epoch streaming run recomputed every target ten times over. `corner` and
  `orientation` had both been paying that quietly.

  `DerivedTargetDataset.target` now memoises, bounded by `MEMO_LIMIT` so an
  unbounded run cannot compete with the *features* for memory. Safe by
  construction rather than convention: a derived target is a pure function of an
  immutable image and a frozen-dataclass generator, so a memoised value cannot
  go stale. The test asserts the generator's **call count**, not a clock,
  because this codebase already has a standing rule that a wall clock is not a
  metric.

### Rejected — photometric superpixels

Not a change to the package: no probe shipped. It is recorded because the work
was done and the *reason* it failed is worth more than the code was.

A `superpixel` probe was built in full — SLIC partition, boundary-map target,
`DenseMagnitudeTask` subclass, CLI row, tests, docs, figure — and reverted the
same day after measuring it on real weights:

| probe | dinov2_vits14 | clip_vitb16 | resnet50 |
|---|---|---|---|
| `corner` | 0.6512 | 0.6227 | 0.4923 |
| `edge` | 0.4558 | 0.4565 | 0.3549 |
| `keypoints2d` | 0.2356 | 0.2175 | 0.1792 |
| **`superpixel`** | **0.0434** | **0.0209** | **0.0238** |

Five times below the weakest probe that ships, with a spread of 0.023 in which
ResNet-50 "beats" CLIP by 0.003 — and `train_loss` *lowest* for the worst
scorers, which says the heads learned the mean boundary density and nothing
about location.

**Every gate passed first**, which is the point. Tail 0.055 against
`edge_occlusion`'s ruinous 0.46; overlap with `edge_texture` 0.267 per image,
well under the 0.52 `corner` shipped with; cross-image `|r|` 0.044, *below* the
edge target's own 0.060, so the boundaries followed the image and not SLIC's
lattice. Two rival formulations were rejected on the overlap rule along the way.

**The gap it exposed**: every check in the gauntlet is about the *target* — its
distribution, and its relation to other targets. None asks whether the target is
**recoverable from patch features at all**. A SLIC boundary is one pixel wide
and, in a flat region, its position is set by the seeding lattice and
sub-threshold colour noise, which is not in a 14px patch token in principle.

A pooled-resolution overlap check was tried and is *not* the missing test — and
it produced a misleading near-veto: the boundary map reads 0.684 against `edge`
at a 16x16 grid, but the shipped `corner` target reads **0.781** there and ranks
differently anyway. The cheap missing check is an **oracle** — what this probe
could score if the features contained the answer — which costs one run rather
than a board. The full write-up is in `visbench/tasks/low_level/README.md`.

## [0.13.0] — 2026-08-28

A sixteenth probe, and the record finally says how the fit went. CUB-200-2011
brings the corpus to **16 probes × 12 backbones, 192 records**, and it
*replicates* v0.12.0's most surprising result rather than merely adding to it.
Schema moves to **v8** — additive, so every existing record reads unchanged and
no published number moves — because a trained run had been throwing away the one
diagnostic that says whether a low score means an underfitting probe or a weak
representation.

### Added

- **Schema v8: `training`, how the fit itself went.** Every trained probe
  computed `train_loss` — and the classification family `train_top1` — printed
  it to a log line, and dropped it before the record. So the corpus could not
  answer the one question this library says matters most about a low score:
  whether the probe **underfitted**, which *understates* a backbone, or whether
  the representation genuinely does not carry the answer. Those are opposite
  conclusions from the same number, and binary segmentation on 80 training
  images is the proof — 0.16 IoU at the defaults, 0.87 at `epochs=40`, on
  identical features.

  Found by friction rather than audit: the CUB write-up could claim "does not
  underfit" for the six backbones run by hand and could not check it for the six
  run on the cluster, because their `train_top1` existed only in a Slurm log.
  156 trained records, none able to answer it.

  ```
  metrics:  {top1: 0.8683, top5: 0.9757}          # the evaluation split
  training: {train_loss: 0.0001, train_top1: 1.0}  # the fit
  ```

  **A separate field rather than entries in `metrics`.** `metrics` is what
  `evaluate()` returned about the evaluation split and every leaderboard path
  reads it; a training number there is one the ranking code could only refuse.
  `DIAGNOSTIC_METRICS` already exists and would have worked, so this was a real
  choice — rejected because it blurs what `metrics` means and widens the
  key-collision surface the `ceiling_` guard exists for. An **open dict**, for
  `task_params`' stated reason: a future probe's own diagnostic must not force
  another bump. **`None`, not `{}`,** for the three zero-shot probes — no fit
  happened, which is a different statement from "trained and reported nothing",
  and it is what every pre-v8 record carries by absence, exactly as `finetune`
  does.

  Additive as always: all 192 existing records read unchanged under the v8
  reader and come back with `training = None`. Three implementations of
  `BaseTask.training_summary()` — on `DenseTrainingTask`, `ClassificationTask`
  and `DetectionTask` — cover all thirteen trained probes, and a test
  parametrised over `list_probes()` fails when a new probe trains a head and
  does not report it.

  **Never rank on it.** A probe that fits its training data perfectly has said
  nothing yet about a backbone: on CUB every backbone reaches `train_top1`
  1.0000, including the one that comes last on the board.


- **`fine_grained_classification` — a sixteenth probe, and the third distinct
  question on the linear-probe path.** Object `classification` asks whether a
  representation separates *basic-level* categories — a bird from a car — which
  is the level ImageNet-1k supervision optimises directly, and the level at
  which the Imagenette board is saturated. This one asks whether it separates
  *subordinate* categories inside one basic-level class: 200 species of bird
  that share a body plan, a pose distribution and a background, and differ in
  the shape of a beak or the colour of a wing bar.

  The canonical dataset is **CUB-200-2011**, whose official 5994/5794 split
  ships in exactly the `train/<class>/` + `val/<class>/` layout
  `ImageFolderDataset` reads with no loader code. Stanford Cars and Stanford
  Dogs are the same shape and run the same probe under a different dataset
  fingerprint, which puts them in a different comparability group.

  **It is a new probe *name*, not a dataset flag on `classification`**, for the
  reason `scene_classification` is: `board_for` renders exactly one table per
  task and refuses a task with more than one comparability group, so a CUB
  record under `task="classification"` would not join the Imagenette board — it
  would make that board *unrenderable*. `FineGrainedClassificationTask` is
  therefore a subclass that changes one field, `self.name`, plus a `protocol`
  string for provenance. Everything mechanical is the parent's.

  **The rank check, on six backbones over the whole official split** — a probe
  earns its place by ranking, not by producing a high number:

  | backbone | top-1 | top-5 | train top-1 |
  |---|---|---|---|
  | `dinov2_vitb14` | **0.8674** | 0.9734 | 1.0000 |
  | `dinov2_vits14` | 0.8642 | 0.9717 | 1.0000 |
  | `clip_vitb16` | 0.8050 | 0.9586 | 1.0000 |
  | `resnet50` | 0.6938 | 0.9135 | 1.0000 |
  | `supervised_vitb16` | 0.6617 | 0.8880 | 1.0000 |
  | `mae_vitb16` | 0.4698 | 0.7686 | 1.0000 |

  A spread of **0.3976**, where the object board's leaders sit within a point
  of each other. Same head, same features, a subordinate question instead of a
  basic-level one.

  **Two expectations were written down before the run and one of them was
  wrong.** The probe was expected to underfit — 200 classes over ~6k training
  images — and does not: `train_top1` is 1.0000 on all six, because a linear
  map from 384–2048 dimensions to 200 classes can separate 5994 points. The
  whole spread is therefore generalisation, which is the stronger result.

  And the ImageNet-bird confound was expected to flatter the ImageNet-1k
  supervised backbones the way Imagenette's wnids flatter them on the object
  board. It does not: `resnet50` and `supervised_vitb16` place **4th and 5th of
  six**, below both DINOv2s and CLIP. Basic-level supervision appears to
  discard the within-class variation this board asks about. `CAVEATS` now
  records the measurement rather than the prediction.

- **The twelve-backbone board, and the replication it produced.** The corpus is
  now **192 records across sixteen boards**, twelve backbones each, all sixteen
  groups rankable. The board spans **0.8683** (`dinov2_vitb14`) to **0.4696**
  (`mae_vitb16`) — a 0.40 spread, against an object board where eleven of
  twelve sit above 0.988.

  **It does not rank like the object board it subclasses.**
  `fine_grained_classification`'s strongest partner anywhere in the corpus is
  `detection` at **+0.860** — the highest high-level pair there is, above
  detection/semantic_segmentation's +0.804 — while it reaches only +0.343 with
  `classification` and +0.112 with `retrieval`.

  That is the *replication* of what `scene_classification` showed in v0.12.0,
  and the reason it matters more than the first sighting: two probes that are
  mechanically object classification with a different folder both rank with the
  **localised / spatial-context** cluster rather than with the object board.
  Two independent probes move "the high-level tier is two clusters" from a
  curiosity about Places365 to a property of the cluster. It is also not a
  shared-image artefact — CUB is read by no other board, and it still lands
  nearest `detection` on VOC.

  **The ImageNet-1k confound prediction is now refuted at twelve backbones, not
  six.** All four ImageNet-1k-*supervised* backbones take places **8, 9, 10 and
  11 of twelve** — `convnext_base`, `resnet50`, `supervised_vitb16`,
  `resnet18` — above only `mae_vitb16`. The controlled comparison says the
  same: among the four ViT-B/16 models, the supervised one is second-to-last,
  behind both `sam_vitb16` and `dino_vitb16`.

  `mae_vitb16` is now first on six of sixteen boards and **last on four** — the
  CUB board took its last-place count from three, which is the third time one
  of MAE's counts has moved without its features changing.

### Changed

- **The tier-coherence test now pins the ordering of the tier means, not a band
  around one of them.** It asserted `abs(high_level - across) < 0.1` and passed
  at **0.097** — one board away from failing for a reason that is not a
  regression. The sixteenth board lifted the within-high mean from +0.297 to
  +0.373 (cross-tier +0.276), the largest single-board move yet, and it did so
  by joining the larger of high-level's two clusters rather than by making the
  tier coherent. What is pinned instead is
  `high_level < mid_level < low_level`, which is the structural consequence of
  high-level being bimodal, plus every within-cluster and cross-cluster pair.

- **The gallery size guard is per figure, and its total scales with the probe
  count.** It was a flat 4 MB for the whole directory, which the sixteenth
  figure failed by existing rather than by being large — the gallery was already
  at 4.03 MB with a perfectly ordinary 220 KB page. A flat total also cannot
  express the failure it documents: one page rendered at four times its intended
  size passes while there is slack, and fires later on someone else's reasonable
  figure. `MAX_FIGURE_BYTES` is now asserted per file, and the total is that
  times `len(list_probes())`.

### Fixed

- **`scripts/merge_corpus.sh` merged the corpus away instead of into it.** It
  did `cat parts/*.jsonl > corpus`, which was right exactly once — at 6e-2,
  when a single array produced the whole matrix. The corpus has been widened one
  board at a time ever since, so `results/corpus/parts/` holds only the most
  recent board, and a rebuild deletes every board before it.

  Caught before running the CUB board by checking what it would do: 12
  `orientation` parts against a 180-record, 15-board corpus, so merging would
  have dropped **168 records and 14 boards** and reported success. Nothing
  downstream would have raised — the generated tables would simply have rendered
  fewer boards, and every board still present would still have held every
  backbone. That is the same shape of invisible gap the sbatch array guard
  exists for, arriving through the other half of the same mechanism.

  The default is now a union: existing records first, then any part line not
  already present, keyed on the exact JSON line. A second merge is a no-op,
  while a genuine re-run carries a new timestamp, forms a new line, and is kept
  beside the old one — the corpus's append-only design, with
  `latest_per_backbone` resolving duplicates. `REBUILD=1` restores the old
  behaviour for the workflow it was written for. The script had no tests, which
  is why the assumption could rot across four releases; the three added run the
  real script, because the defect was in what it did and a string-scraping test
  would have passed against the destructive version.

- **Stale probe and board counts in `README.md`, `docs/index.md`,
  `docs/show.md` and `scripts/render_gallery.py`.** The v0.12.0 release-prep
  pass corrected the "Thirteen probes" strings and missed the rest: the status
  block still said "v0.11.0" and "thirteen probes", three passages said the
  gallery drew "all thirteen" or "all fourteen", and the corpus paragraph still
  described thirteen boards with MAE first on five — it has been fifteen boards
  and six since `orientation` landed. The generated tables were right
  throughout; only the prose around them was stale, which is the half no test
  reads.


## [0.12.0] — 2026-08-28

Two new probes and the last library-surface gap. `scene_classification` and
`orientation` bring the corpus to **15 probes × 12 backbones, 180 records**;
the dataset bridges close the "bring your own dataset" backlog. No schema change
— every v0.11.0 number is reported identically — and no breaking API change.

### Added

- **Dataset bridges — `TorchvisionDataset` and `HuggingFaceDataset`, and a
  `--dataset` scheme flag on the image-level probes.** A folder layout already
  needs no code and anything else is a `BaseDataset` subclass with two methods;
  what was missing is the short path when the data already lives in a
  `torch.utils.data` dataset or a Hugging Face `datasets.Dataset`, which is how
  most published benchmarks are handed out.

  Both classes (in `visbench.data`) are thin adapters — the wrapped dataset
  still yields the pixels, the backbone's `preprocess` still does the tensor
  conversion. `torchvision` is already a core dependency; `datasets` is a new
  `[datasets]` extra, imported lazily so `import visbench` never needs it.

  **The one method a bridge must not skip is `cache_identity`.** Three of the
  four optional `BaseDataset` methods fail loudly when omitted; that one fails
  *silently* — return `None` and every run re-decodes every image, forever,
  while appearing to work (the `view_identity` bug, live for a year). Both
  bridges derive a real per-item token by leaning on one property: **the wrapped
  dataset is immutable in index order.** A `datasets.Dataset` carries a
  `_fingerprint` that changes on any transform, so `(fingerprint, row index)`
  names a row exactly. A `torchvision` dataset has no such hash — the
  `ImageFolder` family uses the file path, everything else a digest of the
  `__repr__` plus index, which is weaker and documented on the class.

  On the CLI, `classification`, `retrieval` and `scene_classification` take
  `--dataset torchvision:CIFAR10` / `--dataset hf:cifar100:name=cifar100` in
  place of `--data <path>` (mutually exclusive). Everything after the second
  colon is `key=value` forwarded to the constructor / `load_dataset`.
  `--hf-image-col` / `--hf-label-col` override the auto-detected columns;
  `--dataset-root` / `--no-download` control a `torchvision:` download. Dense,
  pair and triplet probes stay folder-only. Ships with
  [`examples/custom_dataset.py`](examples/custom_dataset.py).

  `balanced_subset` moved from `ImageFolderDataset` to `BaseDataset` (it only
  needs `labels()` and `subset()`), so the bridges get per-class `--limit` for
  free. `datasets` pulls `pyarrow` / `dill` / `xxhash` and pins `fsspec` a few
  releases back; `uv.lock` reflects the new tree, only relevant with `[datasets]`
  or `[all]` installed.

  **This closes the library-surface backlog** — every gap a new user would reach
  for and not find (`visbench show`, `examples/custom_backbone.py`, the dataset
  bridges) is now filled.

- **`orientation` — a fifteenth probe: local gradient orientation, the fourth
  low-level task.** Like `corner` its target is computed from the RGB frame
  (`OrientationResponse` in `visbench/data/derived.py`), so it runs on any image
  folder with no download. Unlike `corner`, `edge` and `keypoints2d` the target
  is a *direction*, not a magnitude — so it is the first derived probe that
  could not reuse `DenseMagnitudeTask`.

  The dominant gradient orientation is `2θ = atan2(2·Ixy, Ixx − Iyy)` from the
  Gaussian-windowed structure tensor. The angle is defined modulo π (an edge and
  its reverse run the same way), so the target is the unit vector
  `(cos 2θ, sin 2θ)` — single-valued under that wrap — with its length set to
  the coherence `(λ_max − λ_min) / (λ_max + λ_min)`. The loss is a
  coherence-weighted angular error and the metric, `orientation_error`, is the
  coherence-weighted mean angular error in degrees, halved into `[0, 90]` (45 is
  chance). Only 1.4% of Taskonomy tiny val pixels fall below coherence 0.1, so
  the weighting is not a mask.

  **It measures phase, which no other probe does.** Per-image `|r|` with the
  `edge_texture` target is 0.07 and with `corner` 0.08, where `corner` and
  `edge` themselves sit at 0.53 — so an orientation score is close to
  independent evidence about a backbone. **DoG-blob detection was the first
  candidate for this slot and was rejected** on the same overlap check: its
  target correlated 0.51 with `corner`, as redundant with an existing probe as
  `corner` is with `edge`.

  An angle has no heavy tail, so unlike `corner` there is no `log1p` and no
  scale to sweep — the pre-measurement confirmed this before the task was
  written. The one operator setting, `--orientation-sigma`, travels in
  `dataset_params`. Ships with
  [`examples/orientation.py`](examples/orientation.py), a `visbench run
  orientation` / `visbench show orientation` CLI row (drawn in colour: hue is
  the orientation, brightness the coherence), and a gallery figure.

  **The 12-backbone corpus board is committed** — it reuses the same pinned
  `data/corner_frames/` set as `corner`, so the corpus is now **180 records
  across fifteen boards**. `orientation_error` spans 18.8° (`mae_vitb16`) to
  31.2° (`siglip_vitb16`) against a 45° chance floor; the image-text ViTs are
  *last*, the opposite of a semantic board, and DINOv2-S beats DINOv2-B. **The
  board is not independent even though the target is**: despite per-image `|r|`
  under 0.09 with the `edge` and `corner` targets, it ranks backbones like
  `keypoints2d` (Spearman +0.95), `corner` (+0.82) and `edge` (+0.79), and it
  tightened the low-level tier mean (+0.825 → +0.839). `orientation` /
  `scene_classification` at −0.51 is the corpus's most negative pair. MAE is now
  first on six of fifteen boards, was five. See the `orientation` and tier
  findings in `CORPUS_FINDINGS.md`.

- **`scene_classification` — a fourteenth probe, scene category rather than
  object category.** Mechanically it is the object-classification linear probe
  (`SceneClassificationTask` subclasses `ClassificationTask`); what differs is
  the question — the category of the *place*, its layout and context, which a
  backbone can be good at while being weak at object identity. It is a distinct
  probe with its own leaderboard board rather than a dataset flag on
  `classification`, because `board_for` renders one comparability group per
  task and records on a second dataset under one task name would make the
  object board unrenderable.

  The canonical dataset is Places365-standard, which
  `ImageFolderDataset` reads with no loader code (`train/<class>/` +
  `val/<class>/`, 365 classes). Ships with
  [`examples/scene_classify.py`](examples/scene_classify.py), a `visbench run
  scene_classification` / `visbench show scene_classification` CLI row, and a
  gallery figure.

  **The 12-backbone corpus board is committed** (`build_corpus.sh` runs it at
  `--limit 100`: the full 100/class official val scored, 100 training images
  per class). The corpus is now **168 records across fourteen boards**. Top-1,
  against the Imagenette object-`classification` board:

  | | object 1st → | scene 1st → |
  | --- | --- | --- |
  | | `convnext_base` 0.9997 (supervised CNN) | `siglip_vitb16` 0.4035 (image-text ViT) |
  | `convnext_base` | 1st | 9th |
  | `supervised_vitb16` | 5th | 11th |
  | `mae_vitb16` | 12th | 10th |
  | spread | 0.041 (saturated) | **0.132** |

  Spearman between the two orderings is **+0.16** — the two "classification"
  boards rank backbones almost independently. The object board is saturated
  (eleven of twelve above 0.988) and, for the ImageNet-1k-supervised backbones,
  measures in-distribution recall rather than transfer (Imagenette's classes
  are ImageNet-1k wnids). `scene_classification` correlates +0.72 with
  `detection` and +0.52 with `semantic_segmentation` but +0.16 with object
  `classification` — it joins the localised / spatial-context cluster of the
  high-level tier, not the image-level-categorisation one. See the
  `scene_classification` and updated tier findings in `CORPUS_FINDINGS.md`.

- **A resolution control, and the finding that feature resolution is not what
  DINOv2's dense lead is made of.** Feature resolution is the strongest
  structural correlate of every dense board (rho +0.50 to +0.96, where width
  correlates with nothing), and the only backbones carrying 256 tokens are the
  two DINOv2s — so grid size, the DINOv2 objective and LVD-142M pretraining
  were one variable, and no dense board could say which of the three it ranked.

  `dinov2_vitb14_196` separates them: the same weights and hub ref at 196px, a
  14x14 grid matching every ViT-B/16 in the corpus. **Matching the grid costs
  under 3% on all five dense boards**, and DINOv2-B keeps its lead over the
  entire ViT-B/16 pack on both boards it led — 0.7407 against `dino_vitb16`'s
  0.6838 on `generic_segmentation`, 0.7791 against `mae_vitb16`'s 0.6945 on
  `depth`. Resolution accounts for 21% and 7% of those two gaps respectively.

  On `surface_normal`, `edge` and `corner` DINOv2-B never led at all, so there
  was no lead to explain — the confound was narrower than the correlation table
  suggested, which is half the finding.

  The five records are in
  [`results/controls/resolution.jsonl`](results/controls/resolution.jsonl),
  **deliberately outside the corpus** although they pass `comparability_key`
  against every board they ran on. The corpus says what a backbone scores; a
  control says what changes when one thing about one backbone moves. Nothing in
  `results/controls/` feeds a generated table.

- **The board clustering survives a shared-dataset audit**
  (`--section sources`). The obvious objection to the tier result below is that
  `detection` and `semantic_segmentation` correlate at +0.804 and both read
  VOC. Two things in the corpus refute it. `semantic_segmentation` and
  `generic_segmentation` read the **same 1449 images** through the same head
  and agree *least* of the three VOC pairs (+0.538, against +0.804 and +0.720
  for pairs reading different frames), and `generic_segmentation`'s nearest
  neighbours are NYUv2 and Taskonomy boards. Independently, the three probes
  sharing Imagenette average **+0.128** — sharing a dataset is not sufficient
  for agreement.

  Pooled, within-source agreement is +0.634 against +0.345 across, comparable
  to the tier split — but that is carried by groups of dense geometric boards
  that would agree whatever they read. Neither dataset nor tier is the real
  structure; what the target asks for is.

- **Boards correlated against each other, and the high-level tier does not
  survive it.** `analyse_board_correlates.py --section agreement` ranks every
  board against every other and averages within and across tiers, which is the
  taxonomy's own claim stated as a number. Two tiers hold and one does not:
  low-level +0.825, mid-level +0.666, **high-level +0.296 against a cross-tier
  +0.304**.

  **The mean hides the shape.** High-level is not uniformly loose, it is two
  tight pairs that ignore each other — `detection`/`semantic_segmentation` at
  +0.804 and `classification`/`retrieval` at +0.769, with all four pairs
  between them from −0.042 to +0.140. Image-level categorisation on one side,
  localised VOC prediction on the other. A failing tier therefore prints pair
  by pair rather than only its mean, because a uniformly loose tier would
  question the probes while two clusters question the tier.

  It also explains the semantic segmentation result below: that board's
  nearest neighbour anywhere in the corpus is `detection`, not the semantic
  boards it shares a tier with.

  **What broke it was a controlled axis, not more rows.** At nine backbones
  every tier cohered (high-level +0.497). The three added since are all
  ViT-B/16 on ImageNet-1k differing only in objective and recipe, and the tier
  stopped cohering exactly when the corpus stopped varying only capacity. The
  n=9 column reproduces a previous ad-hoc analysis to three decimals, which is
  the check that this measures what that measured.

  **This is not the taxonomy being wrong** — it is the narrower claim that
  those four boards measure one thing. Do not average a backbone's high-level
  results into a figure of merit. n=12, so the coefficients are wide.

- **`scripts/analyse_board_correlates.py`, and the answer to what the semantic
  segmentation board actually ranks by.** Step 10e showed that board cannot
  separate training objectives — a supervised backbone lands within 0.0011 mIoU
  of a pixel-reconstruction one — and left "then what does it separate?" open.
  The script correlates each board's ordering against the structural properties
  of the backbones it ranked, using only records already in the corpus, so the
  answer cost no GPU time.

  **It is the only dense board that does not rank by feature resolution.** Every
  other one scores between +0.73 and +0.96 Spearman against feature-grid area;
  semantic segmentation is +0.545, which falls to +0.212 without DINOv2 and to
  exactly 0.000 with the pretraining data held fixed.

  **The control was already in the corpus.** `generic_segmentation` runs on the
  same 1449 VOC images at the same resolution with the same linear head and
  schedule, differing only in whether the target has 2 classes or 21 — and it
  ranks by grid at +0.958. Same pixels, same probe, opposite behaviour, so this
  is a property of what the target asks for rather than of the data or the
  protocol.

  What it rewards instead is weak: pretraining corpus size is the best single
  correlate at +0.615, the highest of the thirteen boards, but within six
  *identical* ViT-B/16s the spread is 0.3207 mIoU at only +0.314. **Nothing
  published needs retracting** — every run used identical settings, so the
  rankings are comparable. What changes is the reading. At twelve backbones the
  coefficients have wide error bars, which is what `--drop` is for.

### Fixed

- **A reconfigured backbone could silently delete the corpus row it was built
  to be compared against.** `latest_per_backbone` keys on `record.backbone` and
  keeps the newest — right for a re-run, catastrophic for a reconfiguration.
  `DINOv2.__init__` set `self.name = variant`, so the same weights at a
  different `image_size` reported `dinov2_vitb14`, and the newer record would
  have evicted the 224px number from every board it appeared on with nothing
  rendered saying the configuration had moved.

  Latent since v0.1 and unreachable until something was actually run at a
  second resolution, so no published number ever moved. `backbone_key` carried
  the resolution the whole time, so the **cache** was never at risk — two
  mechanisms that look like one.

  Three changes: `DINOv2` takes a `name=` so a configuration can declare what it
  calls itself; **`latest_per_backbone` now raises** when one name arrives under
  two `backbone_key`s, the posture `METRIC_DIRECTIONS` and `style_for` already
  take; and `register_backbone`/`register_task` take `name` positional-only, so
  a decorator parameter cannot shadow a constructor argument of the same name.

- `CLAUDE.md`'s registered-backbone list was missing `sam_vitb16`, which shipped
  in v0.11.0. The generated tables and `LEADERBOARD.md` had it throughout.

## [0.11.0] — 2026-08-20

**Two more backbones, and with them the corpus stops being a set of comparisons
and becomes a set of controls.** v0.10.0 made one comparison honest by holding
architecture and pretraining set fixed across a supervised ViT-B/16 and an MAE
one. v0.11.0 finishes the job at both ends: `dino_vitb16` adds a *third* value
of that same variable, and `sam_vitb16` varies something else entirely — the
training recipe — so that an objective gap finally has a denominator. Thirteen
probes against **twelve** backbones, **156 records**, every one of the thirteen
comparability groups holding all twelve. Both merges were purely additive, so
every number v0.10.0 published is unchanged here.

**The control refuted half of the family's own published claim, before either
shipped.** `sam_vitb16` differs from `supervised_vitb16` only in how it was
trained to the same objective — sharpness-aware minimisation with light
augmentation against AugReg's AdamW with heavy augmentation. On semantic
segmentation that recipe change costs 0.2452 mIoU, which is *larger than the
entire spread across training objectives* on the same board: a supervised
backbone trained with labels lands at 0.3339, within 0.0011 of the
pixel-reconstruction one, and last of twelve. Whatever that board measures, it
is not the objective. Retrieval survives the same test enormously — the
objective effect there is 234x the recipe effect — so the family's high-level
result stands on retrieval and no longer cites semantic segmentation.

**The rule this leaves behind: quote an objective gap against the recipe gap on
the same board, not against zero.** Seven of the thirteen boards have objective
spreads under 3x their recipe gap. Nothing in a record says which, and no
comparability rule can — the two runs are perfectly comparable, which is the
point.

**`dino_vitb16` answers what the supervised/MAE pair could not.** DINO is
label-free and semantic, so it separates "trained with labels" from "trained
toward semantics", which the earlier pair moved together. It scores 0.9192 mAP
on retrieval against supervised's 0.9947 and MAE's 0.1883: a label-free
objective that learns categories recovers nearly everything labels buy, while
one that learns pixels recovers almost none of it. It also declines to pay
MAE's price at the other end — its worst placing anywhere is ninth of twelve,
and it takes mid-level similarity (0.9019, beating the 0.8701 that had stood
since v0.2) and 2D keypoints (0.2850) outright. **The high-versus-low
trade-off the MAE row looks like it demonstrates is therefore not a law.**

Also here: `examples/custom_backbone.py`, closing a gap between a capability
this project documented and one it had ever demonstrated.

### Added

- **`examples/custom_backbone.py` — the capability that was documented and
  never demonstrated.** `CustomBackbone` appeared in the README and in tests and
  nowhere in `examples/`, while all thirteen probes had one. It wraps
  torchvision's ResNet-18, probes it through ordinary `visbench.run()` calls,
  shows the cache key moving when the weights change, and registers a named
  subclass — on generated data, so it needs no dataset and no download beyond a
  45 MB core-dependency checkpoint.

  **Measuring it turned up something not previously written down.** A wrapped
  model is constructed *before* `run()` seeds; a registry name is constructed
  *after*. So a trained probe's head is initialised from a different RNG state
  on the two paths, from features that are otherwise bit-identical (max absolute
  difference 0.0): classification top-1 0.9125 wrapped against 0.9062 named.
  Each path's own spread across five seeds is 0.0062, **the same size**, so this
  is RNG jitter and not a cost of wrapping — and the wrapped path is *perfectly*
  reproducible, including under RNG consumed before `run()` is called, which is
  the opposite of what the hazard sounds like. Zero-shot probes are identical
  bit for bit, since no head is fitted.

  Writing it also found three bugs in itself that only running it could show: a
  `FeatureCache(str)` that mypy rejects, a `backbone.cache_key()` call that is a
  string on the registered path, and a module returning pooled `(B, C)` where
  the probe wants a conv map. **The rule that a capability wants a real run
  behind it earned itself again.**

- **`sam_vitb16`, a recipe control — and it refuted half of the entry below
  before either shipped.** `vit_base_patch16_224.sam_in1k` is the same
  architecture, pretraining set, labels and input normalisation as
  `supervised_vitb16`, differing only in how it was trained to that objective:
  sharpness-aware minimisation with light augmentation, against AugReg's AdamW
  with heavy augmentation. Twelve backbones now, **156 records**.

  It supplies a denominator nothing else in this corpus had. **A gap between
  two objectives means nothing until you know how large a gap two runs of the
  same objective can produce** — and every other pair here differs in
  architecture, data or objective, while this one differs in none of the three.

  **On semantic segmentation the recipe gap is larger than the whole objective
  spread.** `sam_vitb16` scores **0.3339** mIoU against `supervised_vitb16`'s
  0.5791 — and `mae_vitb16`'s 0.3350. A supervised backbone with labels lands
  within 0.0011 of the pixel-reconstruction one and comes **last of twelve**,
  under settings identical across all twelve runs. Whatever that board
  measures, it is not the training objective, and the entry below no longer
  cites it.

  **Retrieval survives the same test enormously**: the objective spread there
  is 0.8064 against a recipe gap of 0.0034, a factor of **234**.

  **The rule this establishes is to quote an objective gap against the recipe
  gap on the same board, never against zero.** Seven of the thirteen boards
  have objective spreads under 3x their recipe gap. No comparability rule can
  flag this — the two runs are perfectly comparable, which is exactly the
  point.

  It also softens v0.10.0's mid-level story: `sam_vitb16` beats
  `supervised_vitb16` on ten of the thirteen boards, so "supervised training is
  weak at mid- and low-level" was partly a statement about the AugReg recipe
  rather than about supervision.

- **`dino_vitb16`, which turns the objective comparison from a pair into a
  family.** `vit_base_patch16_224.dino` is the same architecture and the same
  pretraining set as `mae_vitb16` and `supervised_vitb16` — 12 blocks, 768 wide,
  patch 16, one prefix token, ImageNet-1k — so one variable now takes three
  values rather than two: supervised labels, masked pixel reconstruction, and
  self-distillation.

  What the pair could not separate is **"trained with labels" from "trained
  toward semantics"**. DINO is label-free and semantic, so whichever side of the
  high-level boards it lands on answers that.

  **It is also the tighter of the two comparisons.** `augreg_in1k` normalises
  with mean/std 0.5 where `mae` and `dino` both use ImageNet statistics, and
  each checkpoint is preprocessed with the statistics it was trained under —
  the only correct handling — so supervised-against-MAE varies the input
  normalisation alongside the objective, while DINO-against-MAE does not. A
  test asserts that on the resolved transform rather than leaving it to a
  comment.

  `deit3_base_patch16_224.fb_in1k` is the near-miss and is refused: it matches
  every property the family is pinned on and carries `LayerScale` where these
  three carry `Identity`, so it would move the architecture as well as the
  recipe.

  **Measured: thirteen records, so the corpus is eleven backbones and 143.**
  Purely additive — 13 lines added, none removed — so every number v0.10.0
  published is byte-identical.

  **The answer is that high-level structure comes from a semantic training
  signal, not from labels.** On retrieval, DINO scores **0.9192** against
  supervised 0.9947 and MAE 0.1883 — MAE last of eleven, DINO fourth. A
  label-free objective that learns *categories* recovers nearly all of what
  labels buy, and one that learns *pixels* recovers almost none of it, which
  the earlier pair could not separate because it varied both at once.

  **Retrieval is the board that carries this, and semantic segmentation is
  not** — see `sam_vitb16` below, which was added afterwards and refuted that
  half before it shipped.

  **And DINO does not pay MAE's price at the other end.** MAE leads five boards
  and comes last on four; DINO's worst placing anywhere is eighth of eleven, on
  a classification board where nine of the eleven score above 0.98. It also
  takes **two overall firsts** — mid-level similarity at 0.9019, ahead of the
  0.8701 that had stood since v0.2, and 2D keypoints at 0.2850 — plus second on
  edges, corners and correspondence. The high/low trade-off the MAE row appears
  to demonstrate is therefore not a law: one objective is strong at both ends.

  **The high-level sweep is three boards and a tie, not four.** Supervised beats
  DINO on detection by 0.0009 (0.1669 against 0.1660), which is below the ~1e-3
  spread this project has measured on detection, so those two rows are a tie at
  the three decimals detection is quoted to. Classification is saturated and
  separates nothing either.

### Changed

- **The published counts the two new backbones moved.** The generated tables
  and `LEADERBOARD.md` were regenerated with each merge; the prose counting
  them was not, so the README and `docs/tasks.md` still described a nine- or
  ten-backbone board. MAE is first on **five** boards and last on **three**,
  not six and four: it lost 2D keypoints to `dino_vitb16` (0.2850) and
  `sam_vitb16` (0.2696), and it is no longer last on semantic segmentation
  because `sam_vitb16` scores 0.3339 beneath it. Both corrections have the same
  shape — **a count over a corpus is a fact about that corpus, not about the
  backbone**, and neither number moved because MAE changed.
- **`docs/roadmap.md` no longer claims the winner changes at the tier
  boundary.** Mid-level similarity crosses it, so the tiers have to be counted
  from `record.level` rather than from which boards feel semantic, and 10e
  weakened the claim further by showing the semantic-segmentation board cannot
  separate objectives at all.
- **`CLAUDE.md` is split, and `ENGINEERING_LOG.md` is new.** The contributor
  file had passed the 150k-character limit it is loaded under, at 203k, so the
  closed v0.3 step write-ups and the superseded release histories moved to an
  archive at the repo root while the rules they established stayed behind.
  203k -> 132k. No user-facing behaviour changes; the file is internal.


## [0.10.0] — 2026-08-19

**Four more backbones, and with the last of them the corpus stops being a table
and becomes an experiment.** `TimmBackbone` learned to read a ViT's own
structure rather than assuming a CNN's, which added ConvNeXt-B, MAE ViT-B/16 and
SigLIP-GAP ViT-B/16 in one change; a supervised ViT-B/16 followed. The record
corpus is **thirteen probes against ten backbones, 130 records**, every one of
the thirteen comparability groups holding all ten.

**The three tiers of the task taxonomy visibly separate for the first time.**
Through v0.9.0 the boards mostly reproduced a single capacity ordering — DINOv2
above CLIP above ResNet on nearly everything — which made the high/mid/low split
look like a taxonomy the numbers merely tolerated. `mae_vitb16` is first on six
of the thirteen boards and last on four, which no backbone here had done before:
it leads all three low-level probes plus correspondence, occlusion edges and
surface normals, and comes last on classification, retrieval, semantic
segmentation and mid-level similarity. **"Which backbone is best" is not a
well-formed question against this corpus**, and a summary that picks a winner is
discarding the result.

**`supervised_vitb16` is what turns that observation into a controlled
experiment.** It is `vit_base_patch16_224.augreg_in1k` — the same architecture
and the same pretraining set as `mae_vitb16`, so the only variable between those
two rows of any board is the training objective. Every other pair of backbones
in this corpus varies at least two things at once, which is why no earlier board
could say what a gap belonged to. Supervised wins all four high-level boards;
MAE wins all three low-level ones and five of the six mid-level ones. Five
boards to eight, one variable.

**The documentation gallery is drawn on real photographs**, Open Images frames
under a per-image licence check rather than generated scenes — the same
redistribution rule as before, satisfied by better sourcing rather than waived.

**Purely additive on the measurement side.** Every number v0.9.0 published is
byte-identical here; the corpus gained 52 records and lost none, and no ranking
already quoted moved.

### Added

- **A supervised ViT-B/16, and with it the corpus's first controlled
  experiment.** `supervised_vitb16` is `vit_base_patch16_224.augreg_in1k`: the
  *same architecture* and the *same pretraining set* as `mae_vitb16`, differing
  only in training objective. Ten backbones now, 130 records, thirteen
  comparability groups all holding all ten.

  `augreg_in1k` rather than the stronger 21k recipes precisely because of that.
  Every other pair of backbones in this corpus varies at least two things at
  once — architecture and data, or data and objective — so no board could say
  which of them a gap belonged to. This pair varies one.

  **The result tracks the taxonomy's tiers, with one crossing.** Supervised
  wins **all four high-level** boards — classification 0.9972 against 0.9582,
  retrieval **0.9947 against 0.1883**, semantic segmentation 0.5791 against
  0.3350, detection 0.1669 against 0.1296. MAE wins **all three low-level**
  ones — edge, keypoints2d, corner — and **five of the six mid-level** ones:
  depth, surface normals (27.52° against 36.72° mean), correspondence,
  occlusion edges, generic segmentation. Five boards to eight.

  **The exception is mid-level similarity**, where supervised wins 0.8202
  against 0.6897, and it is worth naming rather than rounding away. One
  plausible reading, offered as a hypothesis rather than a result: NIGHTS'
  images are Stable Diffusion generations prompted with categories drawn from
  ImageNet, CIFAR-10/100, Flowers-102, Food-101 and SUN397, so a 2AFC over them
  may reward category familiarity more than the "perceptual and geometric
  resemblance" the probe is meant to isolate. That would make it the
  in-distribution caveat again rather than a genuine mid-level win, and it is
  untested either way.

  **The classification and retrieval rows carry the in-distribution caveat**
  that `resnet50` and `convnext_base` already do, and more strongly: Imagenette's
  classes are ImageNet-1k wnids and this backbone was trained on ImageNet-1k
  with labels, so 0.9972 and 0.9947 are closer to recall than to transfer. The
  gap against MAE on those two boards is not a measurement of transfer quality.

- **The documentation gallery is drawn on real photographs.** All thirteen
  figures in `docs/_static/gallery/` are now Open Images frames rather than
  generated scenes, fetched by a new `scripts/fetch_gallery_frames.py`.

  **The licence is checked, not assumed.** Every frame is CC BY 2.0, verified
  per image against an allowlist at fetch time, and refused if its metadata
  carries no author or no landing page — an unattributable CC BY image is one
  this repository may not redistribute. `assets/gallery_frames/CREDITS.md` is
  generated beside the frames, and `tests/test_gallery_licences.py` fails if a
  committed photograph has no credit or a credit names no photograph. `NOTICE`
  records the whole arrangement.

  **What each figure can show is decided by that constraint, and each says
  which it is.** `corner` and `correspondence` have exact ground truth computed
  from the frame itself; `detection`, `generic_segmentation` and
  `semantic_segmentation` draw Open Images' own boxes and instance masks;
  `classification` and `retrieval` need only which folder a photograph is in.

  **`depth`, `surface_normal`, `keypoints2d` and `occlusion_edge` drop the
  target column entirely** and show what a published VisBench head predicts,
  named in the footer. Those four need sensor or reconstruction geometry that no
  redistributable photograph carries, and a three-column figure with an invented
  middle column would teach the wrong convention to exactly the reader who came
  to learn it. They are drawn on interior frames, because their heads were
  fitted on NYUv2 rooms and Taskonomy buildings and a photograph filled by an
  animal's face shows domain shift rather than the probe. They render at 224
  rather than the gallery's 160: a trained head's `output_size` is fitted state,
  so these heads emit 224x224 whatever they are fed, and beside a 160 crop the
  two panels are different sizes *and* different framings.

  The datasets the probes are actually scored on — VOC, ImageNet, NYUv2,
  Taskonomy, NIGHTS — still appear nowhere in this repository, which is the
  constraint that produced the generated gallery in the first place.

- **Three more backbones: ConvNeXt-B, MAE ViT-B/16 and SigLIP-GAP ViT-B/16.**
  Nine registered now, across four families. `TimmBackbone` had refused
  transformers outright, and rightly for what it then was: `has_cls_token` and
  `patch_size` were *class* attributes declaring "CNN" for every model, and a
  false `has_cls_token` discards the CLS token while the record claims there was
  none to keep. It reads both per instance now, so any timm ViT is usable — the
  three registered here are examples rather than special cases.

  **`pooling="default"` is read from timm's `global_pool`** rather than inferred
  from whether a CLS token exists. The base class's "CLS if there is one, mean
  otherwise" is a good default and only a proxy: a ViT can carry a CLS token and
  still be trained to average. MAE reports `token` and SigLIP-GAP reports `avg`,
  so two models of identical shape resolve `default` differently — each to what
  it hands its own classifier, the rule the ResNets already followed.

  **SigLIP is the `_gap_` variant deliberately.** Canonical SigLIP pools with an
  `AttentionPoolLatent` (`global_pool='map'`) — a trained module, not a
  reduction over tokens, so it cannot be a pooling *mode* over the features the
  cache stores. That is refused by name, with a message saying which sibling to
  use. The dense features are the same SigLIP features either way.

  **ConvNeXt is a documented exception to a rule this module has stated since
  v0.2.** Its head is `avg -> LayerNorm2d`, so what the model hands its
  classifier is `norm(mean(x))` while VisBench returns `mean(x)` — they differ
  by 27.5 at most on one frame. Both invariants cannot hold, since LayerNorm
  across channels does not commute with a spatial mean. The one kept is that
  **`pooled` is always a reduction of `dense`**, because that is what the cache
  stores and what every pooling task reduces. A test pins which backbones match
  their own head and that ConvNeXt does not.

- **The corpus at 13 probes x 9 backbones — 117 records, and the first time the
  three tiers visibly separate.** The three backbones above are measured now,
  not merely registered: 39 new records, every one of the thirteen groups
  holding all nine. **Purely additive** — 39 lines added, none removed, so every
  number published before this is byte-identical and no ranking already quoted
  moved.

  **`mae_vitb16` is first on six of the thirteen boards and ninth on four**,
  which no backbone in the corpus has done before. It leads all three low-level
  probes (edge, 2D keypoints, corner) plus correspondence, occlusion edges and
  surface normals, and comes **last** on classification, retrieval, semantic
  segmentation and mid-level similarity. Six of the thirteen boards are now
  headed by a model that is last on the other four, so "which backbone is best"
  is not a well-formed question against this corpus — which is what the task
  taxonomy claims and what the previous six-backbone corpus could only hint at,
  because its rows mostly reproduced one capacity ordering.

  **Retrieval's 0.1883 for MAE is barely above the 0.1 chance floor and is not
  a broken run.** The check is internal to the corpus: the same features score
  0.9582 top-1 under a *trained* linear probe. A learned projection recovers
  category structure that cosine similarity on the raw CLS token cannot, which
  is MAE's documented behaviour without fine-tuning — and an extraction bug
  would have taken the linear probe down with it.

  MAE's correspondence win is **not** its grid, which is the first question that
  board invites: it scores 0.3577 against a `ceiling_recall@5px` of 0.3932,
  where `dinov2_vits14` scores 0.3049 against a *higher* ceiling of 0.4123. Read
  against the ceiling the gap widens rather than closing.

  `convnext_base` tops classification (0.9997) and retrieval (0.9890) and then
  places seventh or lower on every dense geometric board. It carries the same
  caveat `resnet50` already did and `docs/tasks.md` now names both: it is
  ImageNet-1k **supervised**, and Imagenette's ten classes are ImageNet-1k
  wnids, so those two scores are close to in-distribution recall rather than a
  transfer result.

### Fixed

- **`slurm/corpus.sbatch` could never schedule the `corner` probe.** Its
  `PROBES` array had twelve entries where `build_corpus.sh`'s `ALL_PROBES` has
  thirteen; `corner` shipped in 8a/8b and was added to one file and not the
  other, so it sat unschedulable through v0.9.0. The sbatch's own guard could
  not catch it — that guard multiplies its *own* probe list by the backbone
  list, so a twelve-probe matrix is self-consistently the wrong size, and the
  corpus it produces looks complete because every group present still holds
  every backbone. `tests/scripts/test_corpus_scripts.py` now pins the two lists
  equal to each other and to `list_probes()`.

- **The same guard accepted any array range ending at the right index.** It
  checked only `SLURM_ARRAY_TASK_MAX`, so `--array=3-38` on a 39-task matrix
  passed while silently omitting the first probe, and a strided or
  comma-separated range passed however much it skipped. It checks
  `SLURM_ARRAY_TASK_COUNT` as well now, which is the number of tasks actually
  submitted and the only one of the two that can see a hole in the middle.

## [0.9.0] — 2026-08-14

**Every probe can now be looked at, not only scored.** `visbench show` writes a
grid of image / target / prediction panels for all thirteen probes, across four
renderers, and a test asserts `show_probes() == list_probes()` so a new probe
cannot ship undrawable. It measures nothing and records nothing: it exists
because a dense target that has drifted from the image it belongs to fails
*silently* — the probe trains, and the number merely comes out mediocre, which
reads as a hard task or a weak representation. Those are the two explanations
this library exists to tell apart.

Three of this project's own bugs are the argument, and each renderer states the
diagnostic its history calls for as a **figure** rather than leaving it to the
eye: **coherence** separates a broken geometry from a weak backbone, **class
balance** catches a split collapsed to one class scoring 1.0, and **vote
balance** reveals a vote read from the wrong CSV column. None is a score and
none is recorded.

Alongside it: `visbench run --save-probe` writes a trained head locally with no
Hub account, `--push-to` publishes one, and a rendered figure per probe now
ships in the README and on the docs site — generated from synthetic scenes with
exact ground truth, so the gallery rebuilds from one command with no downloads
and no dataset's redistribution terms to honour.

**Every measurement v0.8.0 reported, v0.9.0 reports identically**, with one
correction and one precision change, both below: a seeding bug in `--push-to`
that moved trained numbers, and detection quoted to three decimals rather than
four.

### Added

- **`visbench show` — the first visualisation anywhere in the package.** It
  writes a grid of image / target / prediction panels to a file, measures
  nothing and records nothing. Nine probes have a spatial target to draw: the
  eight dense ones plus `detection`, whose boxes are drawn straight onto the
  crop in the post-transform pixel coordinates the dataset returns.

  It exists because a dense target that has drifted from the image it belongs
  to fails **silently** — nothing raises, the probe trains, and the number
  merely comes out mediocre, which reads as a hard task or a weak
  representation. Those are the two explanations this library exists to
  separate. Both the correspondence misalignment that scored `recall@1px =
  0.003` and VOC's palette PNGs read through `convert("L")` (classes
  `[0, 1, 15, 255]` becoming `[0, 38, 147, 220]`) were found by reading code,
  and both are obvious in one frame.

  Three rules, each with its own guard in `tests/viz/`. **The viewer applies no
  geometry of its own** — no resize, no re-read, no second crop; a viewer that
  did could make a misaligned pipeline look fine and a correct one look broken,
  which is worse than no viewer at all. **An invalid pixel is drawn magenta per
  that probe's own convention** — there are four conventions across the nine
  probes (`0`, the zero vector, negative, `NaN`) and none is visible in a
  tensor's shape, so `TARGET_STYLES` is a listed table that raises on an
  unlisted probe, the posture `METRIC_DIRECTIONS` already takes. **A prediction
  is scaled by the target's range**, since scaling each panel to its own
  extremes makes a prediction at half the target's magnitude render identically
  to a correct one.

  Pillow and numpy only — no matplotlib, and no dependency change. New
  `visbench/viz/` (`styles`, `colour`, `panels`) and `docs/show.md`.

- **`visbench show` now covers every probe.** `classification`, `retrieval` and
  `similarity` were the three left out, because none has a spatial target —
  nothing to lay beside the image at the same resolution. What they have is a
  *decision*, and the new `visbench/viz/gallery.py` draws that: a contact sheet
  of frames and their labels, a query with its nearest neighbours, and a triplet
  with the human vote marked. `show_probes() == list_probes()` is now asserted,
  so a new probe cannot ship undrawable by accident.

  Each carries the diagnostic its own history calls for, stated as a figure
  following `error_coherence`'s precedent:

  - **class balance** — `subset(n)` on a labelled folder takes a prefix and the
    file list is grouped by class, so an Imagenette prefix is entirely class 0
    and the run **scores 1.0 while measuring nothing**. The footer reads
    `1 class, 8 items ... any score here is an artefact` whichever frames were
    drawn. Frames are picked *spread across* the split for the same reason:
    drawing a prefix would reproduce the artefact the sheet exists to reveal.
  - **vote balance** — the NIGHTS candidates are presented in arbitrary order,
    so the human vote should sit near 50%. Far from it means the vote was read
    from the wrong CSV column, which otherwise surfaces only as a mediocre
    accuracy. Drawn, it is unmistakable: the "preferred" candidate is visibly
    the more distorted one.

  **Retrieval loads the whole split** regardless of `--frames`, because
  leave-one-out retrieval over four images ranks each against three
  alternatives — shortening the split would not shorten the drawing, it would
  destroy what is drawn. `--limit` is now an explicit flag for capping it, and
  is distinct from `--frames`, how many rows to draw.

  `--backbone` now defaults to `None` and is required only where something must
  be computed: `correspondence` and `retrieval`, whose content *is* the
  features, and anywhere `--predict-from` is used. `similarity` draws the human
  vote without one.

- **`visbench show correspondence` — the pair renderer.** Two views side by
  side with the matches drawn between them, green where a match landed within
  `--threshold` pixels of where the geometry says it should have and red
  otherwise, plus an amber segment from the expected position to the actual one.
  Tenth drawable probe, and the one the panel grid could not express: it has two
  images and a geometric relation, not an image and a target of the same shape.

  **This is the panel that would have caught `recall@1px = 0.003`**, and the
  reason is that the bug does not look like noise. A homography in original
  pixels against features from a 224 centre crop makes every match wrong *in the
  same direction*; a coherent field of long errors is a broken pipeline where
  scattered short ones are a weak backbone, and no recall figure separates them.

  So the row states it as a number: **`error_coherence`**, the mean resultant
  length of the error directions. Measured on 224px homography pairs with
  ResNet-18 features — **0.40 and 0.29** for correctly-scored pairs against
  **0.98 and 1.00** for the same pairs with the homography in the wrong pixel
  frame, while the median error moved 10-23px → 227-294px. The median alone
  cannot tell "broken" from "hopeless"; the coherence can. It is a diagnostic,
  never a score, and is not recorded.

  Matches are sampled **evenly** across the kept set, not taken from the front:
  they arrive sorted by similarity, so a prefix would draw a systematically
  better picture than the score describes. The probe always needs a backbone —
  the matches do not exist until features do — and `--predict-from` is refused
  by name, since correspondence is zero-shot and has no saved head.

- **`CorrespondenceTask.match_details`** returns every kept match as points and
  errors in the working frame. `_pair_errors` now calls it, so a drawn panel and
  a reported number come from one code path by construction — a second copy of
  the geometry would put a drawing that *vouches for* a wrong number one edit
  away.

- **`visbench run --save-probe PATH`** writes the trained head, with the
  backbone identity beside it, to a local file. It wraps the existing
  `save_probe` and needs no Hub account — before it, the only way to get an
  artifact from a shell was `--push-to`, so `show`'s prediction column had no
  CLI-producible input. A zero-shot probe is refused before the run, as
  `--push-to` already was.

- **A rendered figure for every probe, in the README and on the docs site.**
  Thirteen `visbench show` pages under `docs/_static/gallery/`, generated by
  `scripts/render_gallery.py`.

  **Every frame is synthetic, and that is a licensing decision before it is a
  convenience one.** VisBench ships to PyPI under MIT, and the datasets these
  probes normally run on — VOC, ImageNet, NYUv2, Taskonomy, NIGHTS — each
  restrict redistribution to some degree while none clearly grants it, so
  committing panels containing their photographs would put third-party imagery
  in an MIT package. That is the line this project already took when it declined
  to vendor probe3d's CC BY-NC code.

  Generating buys three things beyond the licence. The gallery **rebuilds from
  one command with no downloads**, so a figure cannot drift from what the code
  draws. The **ground truth is exact** — sphere normals analytic, depth from the
  z-order, masks and boxes by construction — so each panel shows its probe's
  convention rather than an approximation. And **invalid pixels are placed
  deliberately**: every scene carries a sensor dropout, so the magenta marker
  appears where it should, which a lucky real frame might never show.

  Only the pixels are synthetic. Every figure is produced by the real command
  over a real dataset class, through the real renderers.

  The figures live under `docs/_static/` rather than `assets/` because Sphinx
  cannot follow a path that escapes its source tree, and MyST does not warn
  about one — so `-W` would not catch it. They are excluded from the sdist,
  which they would otherwise nearly triple.

- **The Hub integration has an example and a documentation page.** `push_probe`
  and `load_probe_from_hub` shipped in v0.6.0 with tests but no runnable
  demonstration, so the half of the feature that touches the network was
  reachable only by reading source. New `examples/push_probe.py` covers the
  round trip on real DINOv2 weights and **does not upload unless `--push` is
  passed** — the default prints the identity block and the generated model card
  so you can see what would go out, and `--pull` does the other direction with
  `--revision` for pinning a commit.

  New `docs/hub.md` is the reference: what the four identity fields prevent,
  why a download is read with `weights_only=True`, why a push is private by
  default, and what is refused (zero-shot probes, unfitted probes, artifacts
  from a newer `ARTIFACT_VERSION`) before anything is created.

- **`visbench run --push-to REPO_ID` publishes the head it just trained**, with
  `--public` to override the private default. One command produces the record
  and the artifact, which is the point: a head is only meaningful against the
  features it was fitted on, and those are decided by the run's own flags. A
  separate publishing step is free to drift from them, and a head trained under
  drifted flags uploads, loads and scores without complaint.

  A zero-shot probe is refused **before** the run rather than by `save_probe`
  afterwards — the same error either way, but one of them costs the whole run.

- **`scripts/build_corpus.sh` takes `PUSH_TO`**, so a whole board can be
  published from the file that already holds every probe's flags rather than a
  second copy of them, and `scripts/publish_collection.py` groups the results
  into one Hugging Face collection. Neither uploads without an explicit flag.

### Changed

- **The CLI's flag helpers were re-cut so `show` and `run` share one source.**
  Every probe's flags are now `<view flags> + _schedule_flags`, and `show`
  composes its surface from the first half rather than a parallel copy — a
  second copy could build a *different dataset* than `run` would from the same
  command line. `--image-size` moved from the head group to the data group,
  where it belongs: it decides the dataset's resize and centre crop.
  `run`'s surface is unchanged, flag for flag and default for default, pinned
  by `test_run_flags_are_unchanged_by_the_split`.

- **Detection's reported precision is three decimals, not four.** The probe has
  never reproduced to four on DINOv2, and the reason turned out not to be a
  defect. Every probe's training is non-deterministic on GPU — `conv2d` backward
  accumulates atomically, giving head weights that differ by ~7.5e-09 between
  two runs from the same seed — but detection is the only probe whose metric can
  see it. Twelve probes report continuous averages over ~10^5 pixels, where
  independent noise averages down and never reaches the fourth decimal. Average
  precision is a discrete ranking over ~50,000 detections with hard thresholds
  at 0.05 and 0.5, and a ranking has no averaging to do.

  Measured on one V100 with the corpus flags: two back-to-back runs on
  DINOv2-S/14 scored `map_50` 0.228834 and 0.229836, with `detections_per_image`
  moving 83.0033 to 83.0200 — roughly ten of 49,800 detections crossing the
  score threshold. Under `torch.use_deterministic_algorithms(True)` two runs are
  identical to six decimals on every metric, which is what pins the cause to the
  kernels.

  **Whether the drift appears depends on the backbone, and it tracks the feature
  grid.** Measured on all six: only the two 16x16 rows (DINOv2-S and B) drift.
  `clip_vitb16` (14x14), `clip_vitb32` (7x7), `resnet18` (7x7) and `resnet50`
  (7x7) are *bit*-identical between runs and equal to their committed corpus
  records to every digit — the ResNets across three repeats each.

  Channel width is excluded twice over: DINOv2-B shares CLIP's 768 and drifts,
  while ResNet-50's 2048 and ResNet-18's 512 are both stable. So is architecture
  family — the CNNs behave like the 7x7 ViT. What fits is cuDNN selecting an
  atomics-based backward kernel at one spatial size and a deterministic one at
  another.

  It also settles the one board question this raised. The smallest adjacent gap
  on the detection board is CLIP-B/16 over B/32 at 0.0008, below the DINOv2
  spread; both of those rows reproduce exactly, so the ordering stands and
  neither is marked as tied.

  **No number changed and the corpus is untouched.** DINOv2-S's 0.229080 is one
  draw from a distribution about 1e-3 wide, and both reruns bracket it. The
  determinism flags are deliberately *not* set: they would make one machine
  agree with itself without making two machines agree, at the cost of a
  one-time change to every published detection number.

- `docs/index.md` said twelve probes in two places. There are thirteen.

### Fixed

- **`--push-to` silently changed the number it published.** The CLI built the
  backbone itself when that flag was given, so it could hand the same object to
  `push_probe` — which put construction *before* `run()`'s `set_seed()` instead
  of after. A backbone's random init draws from the global RNG (DINOv2 and timm
  both initialise randomly before loading the state dict), so the head was
  seeded from a different state and every trained probe scored differently,
  while every recorded field — seed included — stayed identical.

  Caught by publishing a full board and diffing it against the corpus: 20 of 26
  records differed, and **the 6 that reproduced were exactly the zero-shot
  probes**, which train no head. Taskonomy edge on DINOv2-S read 0.4407 against
  the corpus's 0.4558, and two published rankings flipped.

  `run()` now returns the backbone it used on `RunResult.backbone`, and the CLI
  passes the name in every case. The regression test pins the backbone's
  *weights* rather than the metrics: the CLI fixtures are colour-separable and
  score 1.0 whichever way the RNG is threaded, so a metric comparison there
  passes with the bug in place — it was written that way first, and mutation
  testing is what showed it proved nothing.

- **A saved `detection` probe was unusable when loaded back.** `grid_hw` is
  fitted state living outside `self.head`, and `probe_state()` did not carry
  it, so `load_probe` returned a probe whose `predict` raised "this probe has
  not been fitted". This is the case `probe_state` was added for — the same one
  `ClassificationTask`'s standardiser was — and detection was missed when it
  arrived. Latent since v0.6.0, and reachable only through the Hub artifact
  path, which is why no measurement moves.

## [0.8.0] — 2026-08-07

**The thirteenth probe, and the first whose target VisBench computes rather than
downloads.** `corner` is Shi-Tomasi cornerness derived from the RGB frame at
read time, so it runs on any folder of photographs with no dataset and no
extras — and it ships with its six numbers in the committed record corpus,
behind a frame set a script pins and reconstructs.

Every measurement v0.7.0 reported, v0.8.0 reports identically. The corpus grows
from 72 records to 78 and gains no revisions.

### Added

- **The corner probe is in the record corpus, on a pinned frame set.** Six new
  records take `results/corpus/visbench.jsonl` to 78 — thirteen probes against
  six backbones, thirteen comparability groups each holding all six — and the
  hand-written table in `docs/tasks.md` is replaced by a generated board that
  the fast suite fails on if it drifts.

  A probe whose target is computed runs on any folder, which is its selling
  point and, for a leaderboard, its problem: two corner numbers are comparable
  only if they ran the same images. New `scripts/stage_corner_frames.py` pins
  which — the first 600 rows of each Taskonomy `tiny` split list, symlinked into
  the flat `<split>/images/` layout, **verified set-equal to the frames the edge
  probe reads**. That equality is what makes the published cross-probe claim
  exact: the two targets correlate at 0.52, and the reason the corner probe
  earns its place is that they nonetheless rank backbones differently.

  Symlinks rather than copies, because `cache_identity` keys on path, size and
  mtime and a symlink reports its target's — so staged and original frames share
  one feature-cache entry. `scripts/build_corpus.sh` gained `probe_corner`,
  which skips with an actionable message when the staged folder is absent,
  following `generic_segmentation`'s precedent.

  All six regenerated numbers reproduce the previously published ones to four
  decimals, through a staging path that shares no code with the ad-hoc one that
  produced them.

- **Corner detection (`corner`), the thirteenth probe and the first whose target
  needs no dataset.** Shi-Tomasi cornerness — the smaller eigenvalue of the
  Gaussian-windowed structure tensor — computed from the RGB frame at read time
  by the new `visbench/data/derived.py`. Any folder of photographs runs it:

  ```bash
  visbench run corner --data /path/to/any/images --limit 600
  ```

  It reuses `DenseMagnitudeTask` unchanged, so the identity activation, the L1
  loss and the per-image Pearson correlation are the ones `edge` and
  `keypoints2d` already use. What is new is `DerivedTargetDataset`, which pairs
  an image folder with a target generator.

  **Computing the target after the crop removes the alignment hazard
  structurally.** Every other dense dataset here pays separately to keep image
  and target under one geometry — nearest-neighbour resampling for depth, an
  achieved-ratio rescale for boxes — and the correspondence probe paid for
  getting it wrong once, at `recall@1px` = 0.003. A derived target is generated
  from the exact cropped array the backbone sees, so there is no second geometry
  and no resampling of the response at all.

  **The operator is Shi-Tomasi rather than Harris, and the tail decided it.**
  Share of target mass in the strongest 1% of pixels, against ~0.10 for the two
  probes that work and the 0.46 that stopped `edge_occlusion` ranking: Harris
  `R` clipped at 0 gives 0.52, `|R|` gives 0.33, λ_min gives 0.27. All three are
  too concentrated raw; `log1p(1e4·λ_min)` lands the tail at 0.089 and the frame
  mean at 0.593, meeting 6d-2's tail criterion and 6d-1's "an L1 target must be
  of order 1" at one setting. λ_min is also non-negative by construction and
  carries no `k`, one fewer free parameter making "Harris corners" a family
  rather than a definition.

  **The target overlaps with the edge target and the docs say so.** Per-image
  correlation is 0.52 against `edge_texture` and 0.27 against `keypoints2d`,
  where the two Taskonomy probes correlate at 0.147 with each other. The overlap
  is intrinsic rather than an artifact of the compression — it holds at
  0.46–0.54 across eight transforms including near-linear ones. A corner score
  and an edge score are therefore not independent evidence about a backbone.

  **They rank differently, which is what earns it a place.** Over six backbones
  on the same frames the spread is 0.1603 against the edge probe's 0.1136, and
  the ordering is not the same: CLIP-B/16 is first on edges and third on
  corners, and the two ResNets swap.

  Every setting of the generator lands in `dataset_params`, so two sigmas split
  into two comparability groups without anyone noticing. No schema bump —
  that field is what it was added for.

- **A DOI.** v0.7.0 is archived on Zenodo, and the concept DOI
  [10.5281/zenodo.21822684](https://doi.org/10.5281/zenodo.21822684) now
  appears in `CITATION.cff`, the README badge row and BibTeX block, and the
  documentation landing page.

  It is the *concept* DOI deliberately: Zenodo mints one of those per project
  and a version DOI per release, and the concept one always resolves to the
  newest archive, which is what someone citing "VisBench" wants. A paper
  reporting measured numbers should pin the version DOI instead, for the same
  reason every result record carries its schema, pooling and protocol.

  `tests/test_citation.py` pins the literal across all three files and fails on
  any other `10.5281/zenodo.*`, since a version DOI substituted for the concept
  one resolves fine and looks correct.

## [0.7.0] — 2026-08-06

**The contributor-facing release.** No new probe, backbone or metric — every
number v0.6.1 reported, v0.7.0 reports identically. What changed is everything
around them: the shortest path from `pip install` to a number is now
`visbench demo`, thirty seconds and no dataset; the reference material lives on
a documentation site instead of 500 lines down a README; the project's
conventions are written down for contributors rather than kept for an
assistant; and the work can be cited and archived.

If you are upgrading to get a measurement, there is nothing here for you. If
you are arriving for the first time, this is the release that makes that
possible.

### Added

- **Citation metadata, so VisBench can be cited and archived.** `CITATION.cff`
  drives GitHub's "Cite this repository" button and is read by Zenodo when it
  archives a release; `.zenodo.json` supplies the deposit metadata Zenodo
  prefers, including an ORCID. The README and the documentation landing page
  both gained a **Citing VisBench** section with BibTeX.

  Enabling the Zenodo GitHub integration mints a DOI for every subsequent
  release, plus a concept DOI that always resolves to the newest one. The
  concept DOI is the one to cite for the software; a version DOI is what a
  paper reporting measured numbers should pin, since a VisBench number is
  reproducible only against the release that produced it.

  Three rules are tested rather than trusted (`tests/test_citation.py`): the
  cited version must equal `visbench.__version__`, the two metadata files must
  agree on title and licence, and the author must carry an ORCID in both — in
  CFF's resolvable-URL form and Zenodo's bare-identifier form, which are not
  interchangeable.

  `pyproject.toml` gained the `authors` field it never had, so the PyPI page
  attributes the package rather than leaving it anonymous.

- **A documentation site**, at <https://turhancan97.github.io/VisBench/>, built
  with Sphinx and deployed from `main`. This first piece is the infrastructure:
  `docs/conf.py`, a landing page, the theme, and
  `.github/workflows/docs.yml` (build on every pull request, deploy on merge).
  The API reference, user guide and design pages follow.

  Sphinx rather than MkDocs because the docstrings were already written for it —
  33% of the package is docstrings, in numpydoc style, with 371 `:meth:`/
  `:func:`/`:class:` cross-references and 462 `#:` attribute comments that
  render as-is.

  The theme uses the project palette (`#3A7EAB`, `#CF4832`, `#D1D3D4`) taken
  from the logo SVGs, which already carry a dark variant. Body links use a
  darkened `#2F6A91`: the brand blue is 4.42:1 against white, just under the
  WCAG AA threshold for body text.

  A new `docs` extra carries Sphinx, Furo, MyST and copybutton. It is
  deliberately not part of `all`, which is the runtime-capability set.

- **`CONTRIBUTING.md`**, plus GitHub issue and pull-request templates. The
  project's conventions were real but lived in `CLAUDE.md`, which is written for
  an assistant rather than for a contributor: setup, the five commands CI runs,
  the two jobs they do not cover, how to add a probe, and the rules that exist
  because this library reports numbers — protocols are not claimed unless
  implemented, metric directions are listed rather than inferred, a probe has to
  *rank* rather than merely score.

  Three tests keep the guide honest rather than merely written: the lint
  commands it documents must be the ones `ci.yml` runs, every gating CI job must
  be mentioned, and the extras it tells you to install must exist. A setup
  document that has drifted is worse than none — it sends someone to run the
  wrong commands, watch them pass, then fail review for a reason it told them
  not to expect.

  `pyyaml` joins the `dev` extra, because the issue-template test parses those
  files. It was available locally via timm and **not** in CI's `.[dev]` install,
  which is the same trap the `[hub]` tests hit in v0.6.0.

- **`visbench demo`** — a real probe run that needs no dataset, no
  configuration and no large download. Thirty seconds from `pip install` to an
  interpretable number:

  ```
  $ visbench demo
  drawing 20 images per class for 4 shapes...
  loading resnet18 (torchvision, ~45 MB on first run)...
  running the classification probe...

    top1         0.8125

    chance is 0.25 — the shapes differ in outline only.
  ```

  All thirteen `examples/` require `--data`, so the shortest path to a first
  number went through finding a dataset, laying it out correctly and fetching a
  1.7 GB backbone. This removes that.

  Nothing is special-cased: the same `visbench.run`, the same cache, the same
  result record as any other run, so what it demonstrates is the actual
  library. The backbone is torchvision's ResNet-18 — a **core** dependency,
  ~45 MB — wrapped in `CustomBackbone`, which is also the path a user takes for
  their own model.

  **The score is deliberately not 1.0.** Colour, size, position and rotation are
  randomised so only geometry identifies a class, and a first pass without that
  scored a flat 1.0 — the saturation this project rejects elsewhere. At the
  defaults it reads 0.812 against a chance of 0.25, and `--noise` walks it into
  chance: 0.975 / 0.812 / 0.550 / 0.438 / 0.312 across five settings. A probe
  whose score does not move when the signal is destroyed is not measuring the
  signal, and that slide is the demo's real lesson.

  New public helpers in `visbench.demo`: `synthesise` and `demo_backbone`.

### Changed

- **The README is reorganised around a reader, not around the project's
  history.** It was 1,020 lines with `Install` at line 390 — a newcomer scrolled
  past build order, roadmap and future directions before learning how to
  install anything. It is now **397 lines**, ordered: run something, install it,
  understand it, then the interfaces.

  Two large sections moved out rather than being deleted:

  - **`docs/tasks.md`** — the per-probe reference: every probe's data layout,
    the example that runs it, and its measured numbers. All nine generated
    tables live here now.
  - **`docs/roadmap.md`** — build order, roadmap and the candidate task
    backlog. These answer "what is the plan", not "how do I use this".

  A new **Where to go next** table at the foot of the README points at both,
  plus the leaderboard, the changelog and NOTICE.

- **`scripts/render_tables.py` takes a list of marked files**, since the
  generated boards no longer live in the README. A file in that list with no
  markers is an **error**, not a silent skip — moving a table without updating
  the list fails loudly instead of quietly leaving a stale copy behind.

  Two new tests: the README must actually link to the pages it split into, and
  relative links inside `docs/` must resolve. The second is deliberately the
  *opposite* rule to the README's — `docs/` is not package metadata, so relative
  links are correct there.

## [0.6.1] — 2026-08-02

**A correction.** v0.6.0's correspondence board was ranked upside down, because
its error threshold was measured in a unit that means a different physical
distance on every backbone. Nothing else in v0.6.0 is affected; if you do not
read the correspondence board, this release changes nothing for you.

### Fixed

- **Correspondence thresholds are measured in pixels, not patch widths.**
  `CorrespondenceTask(threshold_units=...)` and the CLI's `--units` both default
  to `"pixel"`, the headline metric is `recall@5px`, and the six correspondence
  records in the corpus were re-run.

  A patch width is a property of the *backbone*, not of the protocol: at 224px
  it is 14px on DINOv2/14, 16px on CLIP ViT-B/16 and 32px on ViT-B/32 or a
  ResNet's last stage. Scoring in patch widths therefore asked a coarse-grid
  backbone to land within 32px and a fine-grid one within 14px, and printed both
  under one metric name.

  On the same 200 Imagenette pairs, with only the unit changed:

  | backbone | `recall@1p` (v0.6.0) | `recall@5px` (now) |
  | --- | --- | --- |
  | resnet18 | **0.8927** | 0.0973 |
  | dinov2_vits14 | 0.7834 | **0.3049** |

  First and last place swap, and the pixel ordering is the one every other dense
  probe produces — DINOv2 > CLIP > ResNet.

  The quantisation floor that motivated patch widths is real and is now stated
  rather than divided out: `ceiling_recall@5px` is ~0.10 on a 7x7 grid against
  ~0.41 on a 16x16 one, and it already travelled beside every score.
  `threshold_units="patch"` is kept for single-backbone studies, where it
  answers a real question — the README's `max_warp` sweep is one.

  **No v0.6.0 number can be silently compared against a v0.6.1 one.**
  `threshold_units` lives in `task_params`, which `comparability_key` includes
  wholesale, so the two units already formed different groups. Nothing needed a
  special case.

### The finding worth carrying forward

**When a board looks wrong, check what the threshold *means* on each row before
reaching for the denominator.** v0.6.0 shipped this board with a caveat blaming
`num_matches`, the per-backbone match count. That difference is real — 4,911 for
ResNet-18 against 27,590 for DINOv2-B — and it is a *consequence* of grid
resolution, not the cause of the inversion. Normalising by the ceiling was tried
and did not fix it either, which should have been the clue that the score was
not the problem.

The old docstring argued the opposite case and argued it well, citing the true
fact that `recall@1px` has a ceiling of 0.015 on DINOv2-S. That fact is an
argument for choosing a sensible *pixel* threshold, not for a backbone-dependent
unit.

## [0.6.0] — 2026-08-02

**The leaderboard release.** Every VisBench number published before this was
produced ad hoc and hand-copied into a markdown table; most of the records
behind them no longer existed. This release replaces all of that with a
committed corpus of result records, comparability rules that decide which of
them may be ranked together, and generated tables that a test refuses to let
drift. It also makes a trained probe something you can hand to someone else.

Twelve probes against six backbones — DINOv2-S/B, CLIP-B/16 and B/32, ResNet-18
and ResNet-50 — in twelve comparability groups, each holding all six. The eight
dense probes rank them DINOv2 > CLIP > ResNet, with B/16 > B/32 and RN50 > RN18.

Result schema moves to **v7**, additively as always: `pooling_requested` joins
the resolved `pooling`, because keying comparability on the resolution alone
could never rank a CNN against a ViT.

### Added

- **`visbench/results/leaderboard.py`** (step 6e-1), the comparability rules as
  code. The schema has carried the fields a leaderboard needs since v0.1; what
  it never carried is the *rules* for which records answer the same question.
  Those lived as prose, which is why every published table was assembled by
  hand — and why one of them had drifted by the time it was noticed.
  - `comparability_key` — everything that must agree before two records may be
    ranked. The backbone is deliberately excluded, since it is the thing being
    compared; `finetune`, `protocol`, `dataset_fingerprint`, `task_params` and
    `dataset_params` are all included.
  - `rank`, which refuses rather than ranks: incomparable records, a metric
    missing from any record, a context metric, a diagnostic, or a metric with
    no recorded direction.
  - `ranking_disagreements`, which reports metric pairs that order the same
    backbones differently — because a task can disagree with itself.
  - `latest_per_backbone`, `shared_metrics`, `group_comparable`.

Validated against the 16 real records on disk. It reproduces every published
number exactly — VOC frozen 0.7328/0.7533, fine-tuned 0.7758/0.7992, Taskonomy
edge 0.4558/0.4481 — and separates them into four groups no two of which are
rankable against each other.

### The finding worth carrying forward

**`METRIC_DIRECTIONS` lists names instead of inferring them, and surface
normals are why.** `mean` and `median` are angular error in degrees, where
lower is better. Nothing about either word says so. Any heuristic that read
"mean" as a score would rank that leaderboard precisely upside down and the
result would read as a surprising finding rather than a bug — so an unknown
metric raises instead of defaulting to higher-is-better.

The same reasoning made three other things refusals rather than conveniences:
a metric absent from one record (ranking the rest presents a partial comparison
as a complete one), a `classes_scored` mismatch (two mAPs over different
denominators are averages of different quantities), and a `ceiling_` context
metric (correspondence's ceiling describes the split, so ranking on it ranks
the data).

- **`results/corpus/visbench.jsonl`** (step 6e-2), the record corpus — 26
  records, schema v6, twelve probes against both DINOv2 backbones, every one of
  them frozen. Twelve comparability groups, and all twelve hold both backbones,
  which is the check that matters: identical commands with only `--backbone`
  varying, so nothing split into two groups of one. Every published VisBench
  number to date was produced ad hoc and hand-copied; this is the first set that
  exists as records anyone can re-rank.

  The corpus is **tracked**. `results/*.jsonl` stays ignored for ad-hoc runs,
  but `results/corpus/` is negated in `.gitignore`, because a benchmark whose
  records nobody else can see is not a benchmark.

- **`scripts/build_corpus.sh`**, one function per probe with every flag in one
  place. `comparability_key` requires `task_params` and `dataset_params` to
  match exactly, so a stray `--limit` does not produce a wrong number — it
  produces two groups of one, and the run is wasted rather than misleading.
  Keeping the flags in a single file makes that structural instead of a matter
  of care.
- **`slurm/corpus.sbatch`**, a 24-task array (one per probe/backbone), and
  **`scripts/merge_corpus.sh`**, an idempotent rebuild from the per-task parts
  with validation. One JSONL per task rather than one shared file: this
  repository lives on NFSv4, and **NFS has no atomic `O_APPEND`**, so two tasks
  finishing together can interleave lines. A corrupted corpus is worse than no
  corpus, because which runs were lost is not recoverable from what remains.
- **`scripts/binarise_voc_masks.py`**, turning VOC's 21-class label maps into
  0/1/255 binary masks so `generic_segmentation` has a real dataset.
- **`PARAMETRISED_METRIC_DIRECTIONS`** in `leaderboard.py`, and
  `detections_per_image` / `num_matches` added to `DIAGNOSTIC_METRICS`.

### What running it actually found

**Two of the twelve probes ranked nothing, silently.** `retrieval` and
`correspondence` emit only *parametrised* metrics — `recall@1`, `recall@10`,
`auc@0.5p` — and not one of those names was in `METRIC_DIRECTIONS`.
`shared_metrics` skips a name it cannot direct, so both probes produced an empty
leaderboard section **rather than an error**. Every test fixture had used
unparametrised names, so only a real corpus could surface this.

The fix keys on the stem before `@`, and is still a listed table rather than the
name heuristic this module refuses everywhere else: those names are *generated*,
by `f"recall@{k}"` and `f"auc@{format_threshold(...)}"`, so the stem **is** the
metric's identity and the suffix is only which setting of it. An unlisted stem
still raises.

**The corpus reproduces every published number to four decimals** — VOC
segmentation 0.7328/0.7533, classification 0.9939, similarity 0.8701/0.8580,
edge 0.4558/0.4481, keypoints2d 0.2356/0.2248, occlusion edge 0.2924/0.3167,
correspondence `recall@1p` 0.7834 against a ceiling of 0.9509 — from a compute
node, against numbers measured months ago on a different machine.

**Detection is the one exception, and is recorded as unverifiable rather than
contradicted.** 0.2302/0.2882 `map_50` against step 6c-3's 0.2127/0.2616. Every
recorded field matches what was documented for that run, so the difference is
not in any field a record carries, and the original command was never committed
so it cannot be diffed. The ordering is unchanged and the corpus number is the
reproducible one.

**`edge` disagrees with itself three ways.** `edge_correlation` ranks DINOv2-S
first, `mae` ranks DINOv2-B first, and `rmse` ranks DINOv2-S first again. One
probe, three metrics, three orderings — which is why a renderer must never pick
a headline metric silently.

**Semantic segmentation ran twice by accident, and the duplicates are kept.**
The smoke test and the full array appended to the same part file. The metrics
are identical to six decimals; the durations are 137.6 s against 123.5 s, and
104.9 s against 115.9 s. That is "a wall clock is not a metric" demonstrated
rather than asserted.

### Changed

- **Result schema is at v7**, adding `pooling_requested` — what the task asked
  the backbone for, beside the `pooling` it resolved to. Additive as always:
  `None` on every earlier record, and v6 files still read.

  `pooling` has always been recorded **resolved**, because the literal word
  `"default"` does not say what produced a number. That is right for reading a
  record and wrong for comparing two: `default` resolves to `cls` on a ViT and
  `mean` on a CNN, so a leaderboard keyed on the resolution **split every
  pooled-feature probe along an architectural line**. Widening the corpus to six
  backbones is what exposed it — classification, retrieval, correspondence and
  similarity each became two groups, and `resnet50`, which tops two of those
  boards, could not be ranked against DINOv2 at all.

  The request is the protocol; the resolution is a property of the backbone.
  `comparability_key` now uses the request, falling back to the resolution for
  v6 and earlier. Two runs that both asked for `default` are comparable; two
  that named `cls` and `mean` explicitly are still not, which is the behaviour
  worth keeping.

- **The record corpus covers six backbones**, not two: DINOv2-S/B, CLIP-B/16 and
  B/32, ResNet-18 and ResNet-50, across all twelve probes. Twelve comparability
  groups, each holding all six. `slurm/corpus.sbatch` takes `VISBENCH_BACKBONES`
  so the matrix can be widened without editing it, and refuses an `--array`
  range that does not match the matrix unless `VISBENCH_PARTIAL=1` says the gap
  is deliberate — an incomplete corpus is invisible afterwards, because every
  group it *does* contain still holds every backbone it ran.

- **`visbench/results/render.py`** (step 6e-3), markdown tables built from
  records, plus `scripts/render_tables.py` and a generated
  [`LEADERBOARD.md`](LEADERBOARD.md) holding all twelve boards.

  Nine tables in `README.md` are now delimited by HTML comment markers and
  regenerated from `results/corpus/visbench.jsonl`. `tests/test_readme.py` runs
  the generator's `--check` in the **fast** suite, so a table that drifts from
  the records fails a build rather than shipping — which matters because a
  version number on PyPI can never be reused.

  The module formats; it never decides. `leaderboard.py` remains the only place
  comparability and ordering are determined, and `render.py` may not relax a
  rule from it. In practice that means two listed dicts and nothing else:
  `HEADLINE_METRICS`, so a board's ordering is declared rather than picked, and
  `CAVEATS`, so what a reader must know travels with the board it qualifies.

  What a table is not allowed to hide: the winner is bolded **per column**, so a
  task that ranks its backbones three different ways shows that instead of
  implying an outright winner; diagnostics and ceilings are rendered as columns
  even though ranking on them is refused, because a board that drops
  `num_matches` presents a comparison whose terms differ as though they did not;
  and narrowing a board for width cannot drop a denominator, drop the ceiling of
  a metric it keeps, or suppress a disagreement note.

- **`visbench.hub`** (step 6e-4), serialising a trained probe head together with
  the backbone identity that makes it meaningful: `save_probe`, `load_probe`,
  `probe_metadata`, `IncompatibleProbe`. Plus `head_spec()`, `probe_state()` and
  `load_probe_state()` on `BaseTask`, and `examples/save_probe.py`. **No network
  dependency** — the Hub transport is 6e-5, behind a `[hub]` extra, and saving
  and loading a probe works in a core install.

  Nothing about probe heads was serialisable before this: no `save`, `load` or
  `state_dict` anywhere in `visbench/tasks/` or `visbench/heads/`.

  **A head is only meaningful against the exact features it was fitted on, and
  almost every way of getting that wrong is shape-compatible.** Measured on real
  DINOv2-S weights over Imagenette: a linear head fitted on CLS tokens and then
  fed *mean-pooled* tokens from the same backbone scores **0.9620 against
  0.9820**. It does not crash and it does not produce garbage — it produces a
  number nobody would question.

  So `load_probe` checks four things and refuses by default: `backbone_key`
  (a fine-tuned checkpoint differs from its parent in nothing else), resolved
  `pooling` (the case above), `feature_mode`, and `layers`. `strict=False` warns
  and loads, because deliberately probing how far a head transfers is a real
  experiment — but a number produced that way is comparable with nothing.

  The artifact is read back with `torch.load(weights_only=True)`, and a test
  asserts it still can be. That is not a detail: 6e-5 fetches these from a hub,
  where an unrestricted load is arbitrary code execution.

- **`visbench.hub.remote`** (step 6e-5), pushing and pulling probes through the
  Hugging Face Hub: `push_probe`, `load_probe_from_hub`, `probe_card`. Behind a
  new **`[hub]` extra** — `pip install 'visbench[hub]'`. Saving a probe to a
  local file and loading it back still needs nothing but a core install, because
  `huggingface_hub` is imported inside the functions that use it.

  `load_probe_from_hub` is `load_probe` with a download in front of it, and
  `push_probe` calls `save_probe`. Neither adds a rule: a downloaded probe gets
  the same backbone identity checks and the same `weights_only=True` load as a
  local one, and a test asserts the uploaded bytes match what the local saver
  writes, so the two cannot drift into different formats.

  Pushing creates a **private** repository unless asked otherwise — a push is
  not reversible the way a local write is — and writes a generated model card
  beside the weights, from the same metadata the artifact carries. The refusal
  for an unfitted or zero-shot probe happens *before* the repository is created,
  so a rejected push leaves nothing behind.

- **Depth and surface normals are measured on NYUv2, not Taskonomy.** Their
  Taskonomy numbers came from uncommitted code and were unreachable from any
  entry point. probe3d's own NYUv2 copy has exactly the
  `<root>/<split>/{images,targets}` layout the CLI already expects — 795/654,
  the canonical split — so both probes joined the corpus with **no code
  change**: depth d1 0.7652/0.7851, normals mean 29.48°/30.11°.

  Two hazards, recorded inline in `build_corpus.sh`. `--target-scale 1.0` is
  load-bearing, because these targets are already in metres while NYUv2's PNG
  distribution is millimetres — passing 1000 would make RMSE look superb and
  mean nothing. And these normals are **dense**: not one zero-length vector
  across 40 sampled frames, including across the ~28% of pixels where the depth
  map has no ground truth, so the probe is scored on filled geometry and is not
  comparable with a masked normals probe.

### Known, and unresolved

**The correspondence board ranks on an average whose denominator each backbone
picks for itself.** `recall@t` is `(errors <= t).mean()` over the matches that
backbone's own features proposed, and `num_matches` is that denominator —
4,911 for ResNet-18 against 27,590 for DINOv2-B. ResNet-18 tops the board while
proposing 5.6x fewer, easier candidates from a coarse 7x7 grid, and normalising
by the per-backbone ceiling does not change the ordering.

This is the `classes_scored` situation the leaderboard already refuses, except
that every backbone differs, so guarding on it would make correspondence
unrankable rather than comparable. It is a protocol question, recorded here
rather than papered over, and it is the first thing the renderer has to settle.

## [0.5.0] — 2026-08-01

**Two probes, and a mask that was missing.** v0.4.0 refused six of Taskonomy's
domains because they are derived from its 3D reconstruction and carry holes that
no in-band value marks. This release reads `mask_valid/` and unblocks four of
them — and in doing so found that one, `keypoints3d`, had never been refused at
all: it was listed as a known domain and omitted from the refusal set, so v0.4.0
would read it as though every pixel were a real measurement. Nothing raised.
That fix is the reason to upgrade even if neither new probe interests you.

The two new probes are `keypoints2d` (low-level) and `occlusion_edge`
(mid-level). They share every line of their implementation with the existing
edge probe and sit one tier apart, which is the sharpest statement of what the
tiers mean this codebase has: recovering a depth discontinuity needs scene
geometry, recovering an intensity one does not.

### Added

- **`mask_valid/` support in `TaskonomyDataset`** (step 6d-2), which unblocks
  the domains derived from Taskonomy's 3D reconstruction. Four of the six
  refused domains are now supported: `depth_zbuffer`, `normal`,
  `edge_occlusion` and `keypoints3d`. Each declares how it marks an invalid
  pixel, and the dataset writes *that* marker rather than exposing a mask, so
  nothing downstream needs to know a mask was involved.
- **2D keypoint detection** (`keypoints2d`), the second low-level probe, on
  Taskonomy's `keypoints2d` response maps. Dense magnitude regression scored by
  per-image Pearson correlation, recorded as
  `protocol: "visbench_keypoint2d_regression"`.
- **Occlusion-edge detection** (`occlusion_edge`), a mid-level probe on
  `edge_occlusion`. It shares every line of implementation with the low-level
  edge probe and differs only in what it reads, which makes running both on the
  same frames a direct comparison of the two tiers: recovering a depth
  discontinuity needs scene geometry, recovering an intensity one does not.
- `visbench/tasks/magnitude_base.py` (`DenseMagnitudeTask`), lifted out of a
  working `EdgeTask` now that there are three magnitude probes — the same move
  that produced `DenseTrainingTask` from `DepthTask` and `tasks/schedule.py`
  from `DetectionTask`.
- `magnitude_metrics`, `load_valid_mask`, `TASKONOMY_SUPPORTED_DOMAINS`, and a
  `_load_raw_target` hook on `DenseFolderDataset` so a subclass can consult a
  second file for the same item without reimplementing the geometry.
- Twelve probes now: `visbench run keypoints2d` and `visbench run
  occlusion_edge`, plus `examples/keypoints.py` and
  `examples/occlusion_edges.py`.

Measured on Taskonomy, 600 train / 600 val frames at 224px, linear head, ten
epochs, one V100:

| probe | level | DINOv2-S/14 | DINOv2-B/14 |
| --- | --- | --- | --- |
| `keypoints2d` | low | **0.2356** | 0.2248 |
| `occlusion_edge` | mid | 0.2924 | **0.3167** |

The low-level probe favours the smaller backbone and the mid-level one the
larger, which is the direction the taxonomy would predict — but the standing
rule that bigger is not better on every task is not suspended because an
ordering came out convenient, and the keypoint gap is 0.011. These are floors to
re-measure against, not results.

### Fixed

- **`keypoints3d` was silently unmasked in v0.4.0.** It was listed as a known
  Taskonomy domain and was absent from the refusal set, so it constructed and
  read like an image-derived target while actually coming from the 3D
  reconstruction, holes and all. Nothing raised — it would simply have trained
  against fabricated readings. It is now masked like the other three.
- **A Taskonomy probe could be pointed at another probe's domain.**
  `visbench run edge --domain keypoints2d` loaded, trained and recorded a
  keypoint number as `visbench_edge_regression`, which is the exact
  mislabelling the `protocol` field exists to prevent. `--domain` is now
  restricted per probe to what its recorded protocol describes.

### Changed

- `edge_metrics` is now a thin wrapper over `magnitude_metrics`, which takes the
  correlation's key and masks non-finite target pixels. On an all-finite target
  it reduces exactly to the previous computation, which a test pins — no
  published `edge_correlation` moves.
- `TaskonomyDataset.target_scale` defaults **per domain** rather than to one
  number. `depth_zbuffer` is fixed at 512 and refuses to be changed: that
  divisor is what puts the target in metres, and depth metrics report RMSE in
  whatever unit they are given, so rescaling it would quietly change what the
  number means rather than rescaling a free parameter.
- `keypoints2d`'s default scale is 30 rather than 100, measured (0.176 → 0.210
  on a 400-frame split).

### The finding worth carrying forward

**The magnitude protocol does not transfer on tail weight alone, and the
occlusion-edge probe is where that showed up.** L1 was chosen for these probes
precisely so a handful of strong pixels cannot dominate the loss; Pearson
correlation is *dominated* by those same pixels. On a moderately heavy tail the
two coexist. On `edge_occlusion`, where 46% of the total target mass sits in the
strongest 1% of pixels (against ~0.10 for `edge_texture` and `keypoints2d`),
they pull in opposite directions and the probe measures nothing: it scored 0.088
and was flat under four target scales spanning 30x, four times the training
budget, and a ten times higher learning rate. Its DINOv2-S-versus-B gap was
0.0035 — noise — so it could not have ranked two backbones, which is the one
thing a probe has to do.

A `log1p` on the target brings the tail to 0.09, the correlation to 0.29/0.32,
and the gap to 0.024 in DINOv2-B's favour. So `edge_occlusion` is loaded in log
space and **no other domain is**: their tails are already mild, `edge_texture`'s
published v0.4.0 number is a linear-target number, and a log-space correlation
is not the same measurement as a linear-space one. `dataset_params` records
`target_transform` so the two can never be pooled.

The general form, for whoever adds the fourth magnitude probe: **check the tail
before assuming the protocol transfers.** A probe that is flat under every
hyperparameter is not underfitting.

## [0.4.0] — 2026-07-31

**The third level.** VisBench's task taxonomy has had three tiers since v0.1 —
high-level, mid-level, low-level — and `visbench/tasks/low_level/` has been a
folder containing a README explaining why it was empty. This release fills it.

Edge detection is dense edge-magnitude regression on Taskonomy's `edge_texture`
maps: the tenth probe, and the first whose target has **no invalid value at
all**. Depth's holes and normals' zero-length vectors mean "no ground truth";
an edge map's zeros mean *no edge*, which is a real reading covering most of a
frame. That is the third validity convention in the codebase, and inheriting
the nearest one would have scored the probe only where an edge already is.

Two of the decisions behind it were reached by measurement overturning the
obvious answer, which is the more useful thing to carry forward than the score.
Rectifying the output looks plainly correct — an edge magnitude cannot be
negative — and destroys the probe: ReLU dies outright and softplus collapses to
a constant, against 0.9997 for the identity. And the probe's first real run
scored 0.047, which `train_loss` identified as non-convergence rather than a
representation without edges; the cause was L1's sign-valued gradient not
shrinking to match a target whose mean is 0.011 of its container's range.

Also here: dataset construction got **up to 475x faster** — indexing VOC's
17,125-file `Annotations` fell from 76 s to 0.16 s — by asking `os.scandir` for
what `readdir` already returned instead of paying `Path.is_file()` a stat round
trip per entry. No result record ever showed that cost, because it is paid
before `run()` starts its timer.

### Added

- **Edge detection — the first low-level task** (step 6d-1), filling a folder
  that had been a documented placeholder since v0.1. `EdgeTask` is a dense
  edge-magnitude regression over frozen features: one channel, identity
  activation, L1 loss, scored by per-image Pearson correlation. Registered as
  `edge`, reachable as `visbench run edge`, with `examples/edges.py`.

  Also new: `visbench.data.taskonomy` (`TaskonomyDataset`, `load_taskonomy_split`,
  `TASKONOMY_DOMAINS`), `visbench.data.dense.load_edge_map`, and
  `visbench.metrics.dense.edge_metrics`.

  Measured on Taskonomy `edge_texture`, 600 train / 600 val frames at 224px,
  linear head, ten epochs, one V100:

  | backbone | `edge_correlation` | `rmse` | `mae` | `train_loss` |
  | --- | --- | --- | --- | --- |
  | DINOv2-S/14 | **0.4558** | 0.9226 | 0.5028 | 0.5721 |
  | DINOv2-B/14 | 0.4481 | 0.9265 | 0.4972 | 0.5631 |

  DINOv2-S edges out DINOv2-B by 0.008 — the same ordering as mid-level
  similarity, the opposite of segmentation and detection. Small enough to report
  as consistent with the level taxonomy, not as evidence for it.

  Four decisions worth keeping:

  - **`protocol: "visbench_edge_regression"` — not BSDS500's.** BSDS is the
    canonical edge benchmark, but ODS/OIS/AP matches edge pixels by bipartite
    correspondence after non-maximum suppression, swept over thresholds, against
    several annotators. These numbers must not share a table with published BSDS
    ones. BSDS500 is also not on the build machine, whereas Taskonomy is.
  - **Nothing is masked.** Depth's holes and normals' zero-length vectors mean
    "no ground truth"; an edge map's 0 means *no edge*, a real reading covering
    most of most frames. Reusing the earlier convention would have scored the
    probe only where an edge already is.
  - **The activation is the identity, and rectifying destroys the probe.** On
    features that encode the answer, ReLU scores 0.0000 (dead, zero prediction
    variance) and softplus -0.9851 (collapsed to a constant) against 0.9997 for
    the identity. Non-negativity is learned from the targets rather than imposed.
  - **`target_scale` defaults to 1000, not the container's 65535.** L1's
    gradient is sign-valued, so its step size does not shrink with the target;
    at 65535 a frame's mean is 0.011 and the optimiser oscillates rather than
    converging. Correlation goes 0.047 → 0.285 → 0.456 → 0.467 as the scale
    goes 65535 → 6553.5 → 1000 → 100, so 1000 sits at the knee. Scaling the
    target rather than raising the learning rate keeps this number under the
    same training budget as every other dense probe.

### Fixed

- **`TaskonomyDataset(target_scale=...)` had no effect** in its first form:
  `DenseFolderDataset.target()` applies `target_scale` only on its default depth
  path, so a custom `target_loader` silently dropped it — while `describe()`
  still reported the value and the fingerprint still folded it in. Caught by a
  scale sweep that returned four identical numbers, and now bound into the
  loader with a test asserting the target actually changes.

### Changed

- **Folder datasets list directories with `os.scandir` instead of `iterdir()` +
  `Path.is_file()`**, which on a network filesystem is the difference between
  **0.05 s and 5.69 s** over a cold 2,913-file directory. `Path.is_file()`
  cannot reuse what `readdir` already returned, so it costs one stat round trip
  per entry; `scandir` reads the file type the listing carried anyway.

  On VOC over NFSv4.2, first call in a fresh process: indexing the 17,125-file
  `Annotations` went from **76 s to 0.16 s**, and building a 600-stem
  `DetectionFolderDataset` from **5.86 s to 0.32 s**.

  The pattern was in all three folder datasets — `DetectionFolderDataset`,
  `DenseFolderDataset` and `ImageFolderDataset` — so VOC segmentation and
  Imagenette paid it too. All three now share `visbench.data.base.list_files`.

  **Timing only.** The same paths come back in the same sorted order, with
  directories and broken symlinks excluded and real symlinks followed;
  `tests/data/test_list_files.py` pins that, including an equality test against
  the expression it replaced.

  Worth recording *why this was not found sooner*: the cost is paid before
  `run()` starts its timer, so a result record reported `duration_seconds: 124`
  inside a wall clock of roughly twenty minutes. Step 6c-3 noted the symptom,
  named the right mechanism and predicted the wrong fix — resolving only the
  named stems, which would have changed a merged constructor and bought less.
  Profiling before optimising is what kept the cheaper fix in view, the same way
  it did in 6b.

## [0.3.0] — 2026-07-31

Two things v0.2 could not do: **adapt a backbone**, and **detect an object**.

v0.3 opens with opt-in fine-tuning of the last N backbone blocks, which is the
first change to challenge an assumption the feature cache has rested on since
v0.1: that features depend on the image and the weights alone. Step 6a bypassed
the cache to preserve it; step 6b restores caching for the half of the network
the assumption still holds for. It closes with detection — the ninth probe and
the first task whose target *transforms* rather than resamples, built dataset
first, then metric, then head, so the head was judged by a scorer already
cross-checked against `VOCevaldet.m`.

A fine-tuned number and a frozen one are **different measurements**, and the
new `finetune` field on the result record is what keeps them apart. It is
`None` for every number VisBench has published to date. Do not rank or average
across it.

### Added

- **The frozen prefix is cached** (step 6b), so fine-tuning recomputes only the
  blocks it is training. On by default when fine-tuning;
  `--no-prefix-cache` / `use_prefix_cache=False` opts out.

  The blocks *below* the cut never train, so their output is as fixed as a
  frozen backbone's — the property 6a's bypass was protecting, restricted to
  the half of the network that still has it. `PrefixCache` stores the token
  sequence after those blocks; the run resumes from it.

  Measured on VOC 2012 val, DINOv2-B/14, two unfrozen blocks, ten epochs, all
  in one session:

  | run | wall clock | mIoU |
  | --- | --- | --- |
  | recompute (6a's path) | 320.6 s, 368.9 s | 0.7992 |
  | prefix cache, cold | 379.5 s | 0.7992 |
  | prefix cache, warm | **268.2 s, 276.4 s** | 0.7992 |

  **The metric is identical in every run**, and identical to 6a's — this
  changes the clock and nothing else. The resumed forward pass is bit-identical
  to a whole one (max abs diff 0.0 against DINOv2's own
  `get_intermediate_layers`), and a fast test asserts the same equality through
  `run()` so CI keeps it. Disk cost: 2,913 entries, 2.30 GB.

  **~21%, and the profile explains the rest.** Per ten epochs over 1,464
  images, a prefix hit still pays 128.3 s of image decoding and 8.5 s of
  content hashing, and saves only the 24.3 s preprocess plus the frozen blocks'
  compute. The ~126 s floor that sized this step was measured on the *frozen*
  path, which streams precomputed features and never opens an image; a
  fine-tuning loop is image-driven by construction and cannot reach it. The
  frozen blocks were not the largest remaining term.

- **`PrefixCache`**, deliberately not a mode on `FeatureCache`. The two entry
  kinds are not interchangeable and confusing them is silent — a prefix resumed
  as features, or features handed to a resumption, both produce plausible
  numbers rather than errors. Three independent things keep them apart:
  separate classes, separate directories (`_prefix` beneath the shared root),
  and a key namespace where `prefix@10` cannot collide with any layer index.

  Consequently `FeatureCache.clear()` no longer removes its own root wholesale:
  that would delete prefix entries while reporting a count that excluded them.
  `stats()` excludes them too.

- **`BaseBackbone.forward_prefix` / `extract_features_from_prefix` /
  `can_use_prefix_cache`**, with `supports_prefix_cache` declaring the family.
  DINOv2 only. A backbone that cannot resume refuses by name rather than
  approximating.

  Layers below the cut are **refused, not approximated**: one block-k
  activation cannot serve a shallower depth, so a DPT run over `[2, 5, 8, 11]`
  with two blocks unfrozen declines the prefix cache and recomputes.
  `can_use_prefix_cache()` is the question to ask before choosing a path.

- **A chunked DINOv2 is refused by name.** `block_chunks > 0` makes
  `model.blocks` a sequence of chunks, so `unfreeze_last` and the cut would
  both slice at the wrong depth and still run. Unreachable through the hub
  entrypoints, which is why it is a guard and not a comment.

- `finetune.prefix_cache` in the result record says whether the cache was
  actually **used**, not whether one was offered — a declined run claiming the
  saving would misattribute its own cost.

- **Fine-tuning: unfreeze the last N backbone blocks** (step 6a), opt-in and
  off by default. `finetune_blocks=2` on any dense probe, `--finetune-blocks 2`
  on its CLI subcommand. **DINOv2 only** for now; every other family raises a
  refusal naming itself rather than silently doing nothing.

  Measured on Pascal VOC 2012 val, linear head, the same ten-epoch schedule and
  the same command as the frozen run, on one V100:

  | backbone | run | mIoU | mIoU/image | pixel acc | mean class acc | wall clock |
  | --- | --- | --- | --- | --- | --- | --- |
  | DINOv2-S/14 | frozen (v0.2 baseline) | 0.7328 | 0.6841 | 0.9267 | 0.8271 | 156 s / 126 s |
  | DINOv2-S/14 | fine-tuned, 2 blocks | **0.7758** | 0.7527 | 0.9405 | 0.8542 | 200 s |
  | DINOv2-B/14 | frozen (v0.2 baseline) | 0.7533 | 0.7161 | 0.9316 | 0.8403 | 126 s |
  | DINOv2-B/14 | fine-tuned, 2 blocks | **0.7992** | 0.7813 | 0.9465 | 0.8708 | 279 s |

  Both frozen runs reproduce v0.2's recorded numbers exactly — 0.732 and 0.753
  — which is what makes the +4.3 and +4.6 mIoU comparisons worth anything. The
  gain holds at both scales.

  **The two numbers are not comparable and the record says so.** A frozen probe
  measures what a representation already carries; a fine-tuned one measures what
  it can be adapted into. Schema v6's `finetune` field is what keeps them apart
  — see below.

- **What fine-tuning costs, and a timing that had to be retracted.** The first
  version of this entry reported fine-tuning as *free* — 238 s against a fully
  cached frozen run's 252 s on DINOv2-S — and concluded the frozen path was
  I/O-bound on streaming 1.3 GB of features per epoch. That was one measurement
  on a shared machine and it did not hold. Re-running the identical commands
  reproduced every metric to four decimals and none of the timings: 156 s
  frozen, 126 s on an immediate repeat, 200 s fine-tuned. **Fine-tuning is
  slower** — 1.3-1.6x on ViT-S, 2.2x on ViT-B.

  What replaced that conclusion is more useful. **The frozen path costs ~126 s
  regardless of backbone width**: ViT-S and ViT-B land within 0.2 s of each
  other even though ViT-B streams 2.3 GB against ViT-S's 1.3 GB. The cost is
  per-file overhead across 2,913 files, not bytes moved. Fine-tuning meanwhile
  tracks compute, 200 s to 279 s for the same two unfrozen blocks.

  For the planned step 6b this is the sizing, not a veto: caching the frozen
  prefix trades the frozen blocks' forward compute for a per-file read the
  frozen path already pays, so the margin **grows with backbone size and shrinks
  as more blocks are unfrozen**. It now has a floor and a baseline to be
  measured against rather than a FLOP count to be argued from.

- **`BaseBackbone.unfreeze_last(n)`** and `extract_features_trainable`. The
  trainable forward pass is a **separate entry point**, not a flag on
  `extract_features`: every existing caller — the cache above all — depends on
  getting detached tensors, and a keyword whose default preserved that would put
  the expensive mistake one typo away. `extract_features` keeps its
  `@torch.no_grad()`, and a test asserts it still returns detached tensors after
  an unfreeze, since that is what makes it safe to cache.

  Three things it refuses rather than doing quietly:

  - **a backbone family that cannot support it**, by name, rather than
    unfreezing a plausible-looking wrong set of parameters;
  - **an unfreeze that makes zero parameters trainable** — that run would train
    exactly like a frozen probe and report itself as fine-tuned, which is the
    CLIP QuickGELU failure in a new place;
  - **a trainable forward pass on a still-frozen backbone**, which would build a
    graph carrying no gradients.

  The backbone **stays in `eval()` when unfrozen**; only `requires_grad` flips.
  Train mode would start BatchNorm updating its running statistics and activate
  dropout, so a fine-tuned number would differ from its frozen baseline for two
  reasons at once with only one of them in the record.

- **Two learning rates.** The head keeps probe3d's 5e-4; the backbone defaults
  to `lr / 100`. Pretrained weights at the head's rate are destroyed inside the
  first epoch, and the symptom is a fine-tuned score *below* the frozen
  baseline rather than an error. Passing `backbone_lr` without
  `finetune_blocks` raises instead of being ignored.

- **Result schema v6 adds `finetune`** — `None` for a frozen probe, which is
  every v0.1 and v0.2 run and what a pre-v6 record carries by absence, so no
  reader needs a version check to ask the question. Otherwise `blocks`,
  `backbone_lr` and `trainable_params` (3,550,464 for two ViT-S blocks).
  `protocol` is unchanged at `visbench_semantic_seg`: the loss and metric are
  the same, only the trainable set differs.

- **The cache is bypassed on the fine-tuning path, not keyed differently.**
  Cache keys name the weights through `cache_key()`, and fine-tuned weights
  differ at every optimiser step: an entry written from them would be stale on
  arrival *and* indistinguishable from a frozen one, so every later frozen run
  of that backbone would silently read it. Keying on a per-step weights digest
  would grow the cache without bound and still never hit. A test asserts a
  fine-tuning run through `run()` writes **zero** cache entries, and the real
  VOC run left a 1.3 GB cache byte-for-byte the same size.

- `--finetune-blocks` / `--backbone-lr` on every dense CLI subcommand, and on
  `examples/segment_semantic.py`.

- **Detection metrics** (step 6c-2) — `box_iou`, `average_precision`,
  `detection_metrics` and `COCO_IOU_THRESHOLDS` in `visbench.metrics`, following
  the Pascal VOC protocol as `VOCevaldet.m` defines it.

  **Cross-checked against a literal transcription of that MATLAB**, over 3,060
  randomly generated APs at three IoU thresholds: zero mismatches, maximum
  absolute difference 0.0. The transcription is kept as a fast test rather than
  run once, because the obvious future change is vectorising the per-detection
  loop and the subtlety most likely to be lost is the one no analytic test
  covers — see the matching note below.

  Validated end to end on the real VOC val split, ground truth fed back as
  predictions over 500 images (1,249 boxes, 115 difficult):

  | predictions | mAP@50 | mAP@50:95 |
  | --- | --- | --- |
  | oracle (ground truth) | **1.0000** | **1.0000** |
  | boxes jittered 3 px | 0.9224 | 0.6731 |
  | half the objects dropped | 0.5270 | 0.5270 |
  | nothing detected | 0.0000 | — |

  An exact 1.0000 is the check that matters: an off-by-one in the matching, the
  recall denominator or the interpolation would land near 1 without reaching it.

  **`difficult` objects are ignored, not dropped — measured, not argued.** VOC
  removes a detection matching a difficult object from the tally entirely,
  neither true positive nor false positive. Dropping those objects from the
  ground truth instead makes a *correct* detection of one a false **positive**.
  Same oracle predictions, same 500 images, scored both ways:

  | protocol | mAP@50 |
  | --- | --- |
  | VOC's rule (ignore) | **1.0000** |
  | dropped from ground truth | 0.9567 |

  **4.3 mAP points, and the wrong one is lower** — so it reads as a weaker
  detector rather than a scoring bug. Only the first can claim VOC's protocol,
  which is why `average_precision` takes a `difficult` mask and why a run headed
  for scoring must build its dataset with `include_difficult=True`. 6c-1's
  `include_difficult=False` default is correct for training targets and is not
  sufficient here.

  **AP is dataset-level, and this is the one place the codebase's "per image,
  then averaged" rule does not apply.** Every other metric scores each image and
  averages so uneven coverage cannot reweight the split; AP cannot, being the
  area under one curve built by ranking every detection in the split. A test
  constructs a case where the global answer is 2/3 and the per-image mean is
  0.75, so the two cannot be quietly confused.

  Other conventions, each stated because each moves the number:

  - **Matching follows `VOCevaldet.m` including its order of checks** — a
    detection matches the box it overlaps *most*, and only then is that box's
    state consulted, difficult before already-claimed. There is deliberately no
    fallback to the second-best box: a greedy variant that reassigned duplicates
    scores higher than the reference and stops being comparable, while passing
    every hand-computed test.
  - **All-points interpolation** (VOC2010+ and COCO), not VOC2007's 11-point
    sampling, which is systematically higher and must not share a table with it.
  - **`map_50_95` is COCO-*style*, not a COCO number**: COCO's ten thresholds,
    but all-points integration at each where COCO quantises recall to 101 points.
    `map_50` is directly VOC-comparable.
  - **A class with no non-difficult objects is `None`, not 0** — recall has no
    denominator, and a 0 would drag mAP down in proportion to how many categories
    a split omits. `classes_scored` reports the real denominator, which is not
    always `num_classes`. A class that is present but entirely missed scores 0.0,
    and the two stay distinct.

- **The detection probe** (step 6c-3) — `DetectionTask`, registered as
  `detection`, plus a `DetectionHead` registered as `detection` and a
  `visbench run detection` subcommand. This completes step 6c: dataset (6c-1),
  metric (6c-2), head (6c-3), in that order and for the reason that order was
  chosen — the head is judged by a scorer that was cross-checked against
  `VOCevaldet.m` to zero difference *before* it existed, so a low mAP here says
  something about the head or the features and nothing about the metric.

  **Anchor-free and single-scale**, deliberately. One 1x1 convolution for class
  logits and one for box distances, over the backbone's patch grid at its native
  stride. FCOS's centre-inside-box assignment reduced to one level (smallest area
  wins an ambiguous cell, which is FCOS's own within-level tie-break — with no
  pyramid there is nothing else left of the rule), sigmoid focal loss on
  classification, GIoU loss on the positives.

  Focal because a dense anchor-free grid is overwhelmingly background and plain
  BCE there converges to predicting nothing while its loss falls. GIoU because
  the plain IoU loss has **zero gradient when the boxes do not overlap**, which
  is the state every prediction starts in. The classification bias is
  initialised to the focal prior, without which the schedule is mostly spent
  discovering that background is common.

  **The absolute mAP is low and that is the design, not a defect.** A
  single-scale linear head has no feature pyramid, so small objects fall between
  cells and are unrecoverable. Records say
  `protocol: "visbench_anchor_free_det"` — not `probe3d` (that paper has no
  detection task) and not VOC's (the *metric* is VOC's, the head is not). Read
  the number against another backbone, never against published detectors.

  **Not a `DenseTrainingTask` subclass, and not a close call.** That base assumes
  a stackable `(B, C, H, W)` target and recovers a split metric by weighting
  per-image metrics by batch size. Detection has neither: its target is a
  variable-length box list, and average precision is a dataset-level ranking
  that no weighted mean of per-batch numbers reproduces. What the two *do* share
  — probe3d's warmup/cosine schedule — was lifted into a new
  `visbench/tasks/schedule.py` and is now used by both, so a detection number and
  a segmentation number differ in the head and the loss rather than in the
  optimisation. `DenseTrainingTask` behaviour is unchanged.

  **The scored split keeps `difficult` objects; the training split drops them.**
  6c-2 measured that asymmetry at 4.3 mAP: VOC *ignores* a detection matching a
  difficult object, and dropping those boxes from the ground truth instead reads
  as a weaker detector rather than a changed protocol. The CLI builds the two
  splits accordingly and `DetectionTask` drops them from assignment as well, so
  one dataset with `include_difficult=True` can serve both halves.

  **`--image-size` reaches the dataset and the probe from one flag**, in the CLI
  and in `examples/detect.py`. Box targets are absolute post-transform pixels, so
  two different values put every grid cell at the wrong coordinate — and the run
  trains, scores badly, and reads as a weak backbone. The probe range-checks its
  targets, but that only catches one direction of the mismatch; sharing the flag
  is what catches both.

  Two tests carry the correctness claim. `_decode` applied to a hand-built
  "perfect" head output must reproduce the exact box — the detection counterpart
  of 6c-2's oracle check, since any off-by-one in the cell centres, the stride or
  the corner arithmetic lands *near* the box without reaching it. And a probe
  trained on features that literally encode the answer must reach **1.0 mAP**,
  which it does: assignment, both losses, the exp/stride decoding and VOC's AP
  all have to describe the same box for that to be reachable at all.

  Proved on real weights against VOC 2012 Detection (`ImageSets/Main`), 600
  train / 600 val at 224px, linear head, ten epochs:

  | backbone | map_50 | map_50_95 | classes_scored | dets/image | train_loss |
  | --- | --- | --- | --- | --- | --- |
  | DINOv2-S/14 | 0.2127 | 0.0722 | 20 of 20 | 84.6 | 1.2076 |
  | DINOv2-B/14 | **0.2616** | **0.0930** | 20 of 20 | 88.5 | 1.1124 |

  DINOv2-B leads by 4.9 mAP@50 — recorded as an observation, not as a check the
  probe passed; mid-level similarity still ranks the two the other way. The
  split is 600/600 rather than the full 5,717/5,823, so these establish that the
  probe runs end to end on real features, not a headline number.

- **A bounding-box dataset** (step 6c-1) — `DetectionFolderDataset`,
  `load_voc_boxes` and `VOC_CLASSES` in `visbench.data`. The first target in this
  codebase that **transforms rather than resamples**.

  Every dense target so far has been resized and cropped by the same loader that
  resizes and crops its image, so the two cannot drift. A box is four numbers
  that must be rescaled and shifted *by hand* to follow the image, and when that
  is skipped **nothing raises** — the boxes describe the original 500x375 frame
  while the tensor is 224x224, and the probe trains against supervision that is
  wrong everywhere. That is the correspondence misalignment bug (recall@1px =
  0.003) with a new coordinate convention.

  So the convention is fixed and asserted: **`xyxy`, absolute pixels,
  0-indexed, in post-transform space.** VOC is 1-indexed (its minimum
  `xmin`/`ymin` over all 17,125 files is 1), so one is subtracted at the loader
  boundary and nowhere else. The load-bearing test runs a non-square image
  through a known geometry, where a missed rescale, a missed shift and a swapped
  axis each produce a visibly different answer — fake backbones cannot show any
  of that.

  Boxes are rescaled by the **achieved** ratio rather than the nominal one: the
  resize rounds and applies a floor, so `image_size / min(w, h)` is not quite
  the factor actually used, and the difference is a sub-pixel error that grows
  with box size and hides in any single image. The image half is byte-identical
  to `DenseFolderDataset`'s crop, asserted by a test, because the box transform
  is derived from that geometry.

  A box outside the centre crop is **dropped**, not kept at zero area — scoring a
  detector against an object absent from its input measures nothing — while a
  straddling box is clipped, since its visible part is the correct target.
  `boxes`, `labels` and `difficult` are indexed by one mask so they cannot
  drift, and `num_original` keeps "this image has no objects" distinguishable
  from "this image's objects were all dropped". An image with nothing left is
  legitimate and does not raise.

  **`difficult` is returned by the loader and filtered by the dataset**, not
  filtered on read. VOC's protocol excludes those 4,462 objects from evaluation,
  but hiding them inside the loader would make the exclusion invisible to the
  result record, which is exactly what the `protocol` field exists to prevent.
  `include_difficult=False` is the default, matching VOC, and appears in
  `describe()`.

  Verified on the real split, not only on fixtures: 5,823 val images, and **all
  17,125 annotation files parse with zero failures**, giving 40,138 objects of
  which 4,462 are difficult — a count that independently matches what `grep`
  reports, which is the cross-check that the parser reads what the files say. No
  box in the first 300 images falls outside its tensor or comes back degenerate.

### Changed

- **CLAUDE.md said the result schema was at v5 in one place and v6 in another.**
  `SCHEMA_VERSION` has been 6 since 6a added `finetune`; the summary line in
  "Current state" still named v5 and credited 5j's `dataset_params` as the most
  recent addition. The two statements sat about 250 lines apart, so nothing
  forced them to be read together. Corrected to v6, keeping the 5j attribution
  as the previous bump. The failure mode is a session bumping to 7 for a field
  6a already shipped, which is not additive — it repurposes a version number.
- Recorded test counts refreshed to **1024 fast / 76 slow** (were 999 / 73,
  which predate 6a and 6b). Re-verified on 2026-07-29: all five commands green,
  no open issues on the tracker.

### Tidy-up after the v0.2.0 release

From a full audit of the repository on 2026-07-29 — all five verification
commands green, no open issues.

#### Added

- **`tests/test_readme.py` — every link and image in the README must be
  absolute**, checked in the fast suite. The README is package metadata:
  `pyproject.toml` names it as the long description, so PyPI renders it from
  `pypi.org`, where a relative path resolves against nothing and 404s. GitHub
  resolves the same path against the repository and looks perfect, so the
  mistake is invisible everywhere it is normally read.

  CI already runs `twine check dist/*` in its `build` job, which is
  `readme_renderer` — the renderer PyPI itself uses — and it **cannot catch
  this**: a relative link is valid markdown and renders without complaint. It
  simply points nowhere. The two checks are for different failures and neither
  substitutes for the other.

  Every link in `README.md` was made absolute by hand while preparing v0.2.0,
  and nothing stopped it drifting back; a PyPI version can never be reused, so
  a broken link would ship until the next release. The test carries a second
  assertion that the extraction pattern actually finds both link syntaxes and
  roughly the expected number of them — a regex that matched nothing would pass
  the guard forever, which is the failure the QuickGELU warning filter shipped
  with for its whole life.

#### Changed

- CLAUDE.md's release note said to check the README with `readme_renderer`
  before an upload — a manual step, with the tool in no extra and no
  automation behind it. It now points at the two checks that actually run:
  CI's `twine check` for rendering, and the new test for relative paths.
- The recorded fast-test count in CLAUDE.md was 932, six behind the 938 the
  v0.2.0 work left, and is now 969.
- Removed the stale `visbench-0.2.0` wheel and sdist from `dist/`. Gitignored,
  so nothing tracked changed, but `twine upload dist/*` at the next release
  would have tried to re-push a version PyPI will refuse.

## [0.2.0] — 2026-07-29

**v0.2 — dense mid-level tasks, broader backbone support, and a command line.**

Eight probes across three levels, three backbone families, four trained dense
probes, and a `visbench` command that reaches all of them. Everything below is
measured on real data, not fixtures.

```bash
uv sync --all-extras
visbench run correspondence --data /path/to/images --split val --limit 200
```

```python
import visbench
from visbench.data import DenseFolderDataset, load_label_map

result = visbench.run(
    "dinov2_vits14", "semantic_segmentation",
    DenseFolderDataset("voc/val", target_loader=load_label_map),
    train_dataset=DenseFolderDataset("voc/train", target_loader=load_label_map),
    num_classes=21,
)
result.metrics["miou"]     # 0.732
```

### What v0.2 measured

Every number below came from an `examples/` script or the CLI on a real
checkpoint, and each is the reason to have built the probe rather than a
by-product of it.

| task | dataset | metric | DINOv2-S/14 | DINOv2-B/14 |
| --- | --- | --- | --- | --- |
| semantic segmentation | VOC 2012 val | mIoU | 0.732 | **0.753** |
| mid-level similarity | NIGHTS test | 2AFC accuracy | **0.870** | 0.858 |
| correspondence | Imagenette val | recall@1p (ceiling 0.951) | 0.783 | — |

**The small model wins one and loses the other**, which is the case for probing
more than one level rather than assuming a single ranking — and the reason not
to sanity-check a new task by asking whether the larger backbone came out
ahead. Splitting NIGHTS by whether the reference image came from ImageNet gives
0.882 against 0.854 for DINOv2-S, so some of that 0.870 is contamination rather
than perceptual alignment.

### Added

- **The `visbench` command line**, the last piece of v0.2 and deliberately the
  last: a CLI freezes an API into strings that end up in shell scripts, and
  every one of the eight probes changed shape at least once while the Python
  side was being built. Three commands — `visbench list`, `visbench run <probe>`
  and `visbench cache stats | clear`.

  ```bash
  visbench run semantic_segmentation --data VOCdevkit/VOC2012 \
      --image-dir JPEGImages --target-dir SegmentationClass \
      --stems ImageSets/Segmentation/val.txt \
      --train-stems ImageSets/Segmentation/train.txt \
      --num-classes 21 --backbone dinov2_vits14
  ```

  Each probe is its own subcommand, because they do not take the same data:
  `visbench run depth --help` shows the folder layout depth expects and only
  depth's flags. All eight are reachable, and a test asserts that
  `visbench.list_probes()` and the CLI's table are the same set — a probe that
  ships without a way to run it from a shell should be a deliberate omission,
  not a drift.

  `run` is a thin wrapper over `visbench.run()`, which was written to be exactly
  that. What the CLI adds is dataset *construction* — which layout a probe
  expects, which loader reads its targets — held as a table of `ProbeSpec` rows
  in `visbench.cli.datasets` rather than a hierarchy. Adding a probe is a row.

  Verified against the numbers the Python API already produced, on the same
  data: NIGHTS similarity **0.8701** (identical to the figure recorded in step
  5i) and VOC val semantic segmentation **0.733 mIoU** against the recorded
  0.732.
- **`visbench.run()` now covers correspondence**, which it had refused since
  v0.1 because the task takes image pairs plus geometry rather than images plus
  labels. A task declares `uses_pairs` — the same kind of declaration
  `uses_dense` already was, and for the same reason: the shape is not
  inferable from anything else the task exposes, and guessing wrong is silent.

  The resolution is the one `TwoAFCDataset` reached for triplets: **do not
  widen the cache, flatten the structure and put it back by index.**
  `PairViewDataset` presents a pair dataset's two views as one dataset of `2N`
  images, so extraction, batching, streaming and the identity memo all work
  unchanged, and `regroup` restores the pairing. It is lazy in both directions:
  scoring a pair loads two feature maps, which go out of scope immediately,
  rather than materialising a whole split of dense features that had just been
  streamed to disk.
- **`PairDataset.view_identity` finally has a caller.** It has existed, with
  tests, since v0.1 and nothing in the library used it — `examples/correspond.py`
  handed the cache a bare list of PIL images, which has no identity at all, so a
  *fully cached* correspondence run still decoded, cropped and warped every
  image to discover it had the features already. Through `run()` a second run
  now re-extracts nothing. Measured on 200 Imagenette pairs with DINOv2-S/14:
  16.4 s cold, 8.2 s warm, identical scores.
- **A correspondence run records its ceiling.** `recall@1px` on DINOv2 ViT-S/14
  at 224px has a *ceiling* of 0.015 — matches can only land on patch centres —
  so a score logged without it invites the conclusion that the backbone failed
  when the grid is merely coarse. CLAUDE.md has required reporting the two
  together since v0.1 and only `examples/correspond.py` obeyed;
  `BaseTask.context_metrics` is the hook that makes `run()` and the CLI do it,
  under `ceiling_*` keys. Empty for every other task. Measured on 200 Imagenette
  pairs: `recall@1p` 0.783 against a ceiling of 0.951.
- **Result schema v5 adds `dataset_params`** — the dataset's counterpart to
  `task_params`, filled from whatever `BaseDataset.describe()` returns beyond
  the fields the record already has. A correspondence run's `max_warp` and a
  dense split's `image_size` decide what the number means and were recorded
  nowhere: they changed the fingerprint, so two such runs were distinguishable,
  but only as "not the same data", with nothing saying how they differed. Open
  rather than a column per setting, so a new dataset type never forces another
  bump.
- **`ImageFolderDataset.balanced_subset(n)`** — at most `n` images from *each*
  class. `subset(n)` takes a prefix, and the file list is grouped by class, so a
  prefix of an Imagenette split is entirely class 0 and a single-class retrieval
  run scores 1.0 while measuring nothing. Both examples that needed this carried
  their own copy with the same warning attached, which is the signal it belonged
  on the dataset; the CLI's `--limit` would have been a third.
- **`--stems` / `--train-stems`** on every dense subcommand, for splits named by
  a file rather than by a directory — how every real benchmark expresses an
  official split. Passing one switches the layout: `--data` becomes the dataset
  root, because the file *is* the split, and mixing the two would be asking the
  same question twice and letting the answers disagree. Without it the CLI could
  not run VOC, which is the one dataset semantic segmentation is proved on.
- `HomographyPairDataset` and `PairViewDataset` are exported from
  `visbench.data`, and `DEFAULT_CACHE_DIR` from `visbench.cache`. The first was
  an oversight: tests had to reach into `visbench.data.pair_dataset` for a class
  the README uses.

- **Mid-level image similarity** (`similarity`) — zero-shot two-alternative
  forced choice, following Chen, Marks & Cheng (arXiv:2411.17474). A reference
  and two candidates; the probe compares `cos(ref, left)` against
  `cos(ref, right)` in frozen pooled feature space and is scored against the
  human vote as binary classification (accuracy, F1, precision, recall).
  Deliberately kept separate from high-level retrieval: the ground truth is
  perceptual, not categorical, and merging them would conflate two different
  questions.
  Nothing is trained. That paper's README describes "training a similarity
  estimator" while its code builds a test loader and freezes the backbone — the
  code is what VisBench follows, so `fit()` is a no-op like retrieval's.
  Measured on the NIGHTS test split (1,824 triplets, `min_votes=6`), pooled
  features at 224px, against a ~51% chance baseline: DINOv2-S/14 **0.870**,
  DINOv2-B/14 0.858, CLIP-B/16 0.828, ResNet50 0.827. The small DINOv2 beats the
  base one here and loses to it on semantic segmentation, which is the case for
  probing more than one level rather than assuming one ranking. Splitting the
  test set by whether the reference came from ImageNet gives 0.882 against 0.854
  for DINOv2-S — a contamination signal worth reading before the headline
  number.
- **`TwoAFCDataset`** for NIGHTS-style triplets. A triplet is three images while
  the cache works one image at a time, so rather than widen the cache the
  dataset presents itself as a flat collection of *unique* images and puts the
  triplet structure in `labels()` as indices into itself. The cache, the
  fingerprint and `run()` all work unchanged, a shared reference is extracted
  once, and the pairing travels by index. `subset()` is refused there — slicing
  images would silently repoint every triplet — and `max_triplets=` on the
  constructor shortens both together instead.
  Columns are read **by name**; the reference implementation indexes them
  positionally (`iloc[idx, 2]` for the vote), which would score against the
  wrong column if the CSV were ever reordered, and would look like a mediocre
  result rather than an error.
- `two_afc_metrics`, verified to agree with scikit-learn to 1e-12 — the
  reference scores with sklearn, so matching it exactly removes any doubt about
  averaging conventions. Accuracy is computed as an exact integer ratio rather
  than a float32 mean, which differed in the third decimal.
- `tie_rate` is reported alongside. A forced choice has to break an exact tie
  somehow, and how often that happened is the difference between a real score
  and one propped up by a coin flip.
- `examples/similarity.py`, including the `test_imagenet` / `test_no_imagenet`
  splits — a backbone pretrained on ImageNet has seen those references, so a gap
  between the two is a contamination signal rather than a similarity result.
- **`BaseDataset.subset(n_or_indices)`** — the public way to shorten a split.
  Every example had been doing it by hand: two reached into the private
  `_labels`, and the four dense ones sliced three parallel lists in step, each
  carrying the same comment warning that dropping one would pair a target with
  the wrong image. A hazard that needs the same warning copy-pasted four times
  is a missing method. Subclasses declare `_parallel_attrs` and one tested
  implementation reindexes them together; `PairDataset` overrides it, since it
  delegates to a source rather than holding sequences. The original is left
  untouched, and `fingerprint()` follows automatically, so a `--limit` run can
  never be mistaken for a full one in the cache or the record. An `int` clamps
  ("use at most N"); an explicit index list is validated strictly, because a
  silently shorter split is the failure the method exists to prevent.
- **Semantic (multi-class) segmentation** (`semantic_segmentation`) — the
  high-level counterpart to the mid-level binary task, on the same base class
  and schedule so a difference between the two numbers is a difference in what
  is asked of the representation, not in how it was trained. Cross-entropy over
  class indices, masked at `IGNORE_INDEX = -1`; `_activate` is deliberately the
  identity, because cross-entropy needs logits and `argmax` is indifferent to
  any monotone transform, so loss, metrics and `predict` cannot disagree.
  `predict` returns `(B, C, H, W)` scores and `predict_labels` their argmax.
  `num_classes` is **required**: it sizes the head, and a wrong value does not
  raise, it trains a head that cannot express some categories.
  Measured on Pascal VOC 2012 val (1449 images), linear head at 224px, default
  ten-epoch schedule: DINOv2-S/14 **mIoU 0.732** (pixel accuracy 0.926, mean
  class accuracy 0.831, `train_loss` 0.193); DINOv2-B/14 **0.753** (0.931,
  0.838, 0.166).
- **mIoU is reported both ways, because the two reductions disagree.**
  `miou` accumulates one confusion matrix over the split and divides once —
  what VOC, ADE20K and Cityscapes define, and the only version comparable to
  published numbers. `miou_per_image` is this codebase's per-image rule. On VOC
  they differ by five points (0.732 against 0.683), so both are reported under
  distinct names rather than one being chosen silently. `SemanticSegmentationTask`
  overrides `evaluate` to accumulate both in one pass, since no weighted mean of
  per-batch ratios equals the ratio of the sums. New in `visbench.metrics.dense`:
  `confusion_matrix`, `metrics_from_confusion`, `semantic_metrics`.
- **`load_label_map`** reads a label map **without mode conversion**. VOC's
  `SegmentationClass` PNGs are palette images whose raw bytes are the class
  indices; `convert("L")` resolves the palette and turns classes
  `[0, 1, 15, 255]` into `[0, 38, 147, 220]` — which loads, trains and scores
  against labels that mean nothing. 255 becomes -1 by default, since leaving it
  is not neutral: it would become a class the probe is trained and scored on.
- **`DenseFolderDataset(stems=...)`** takes an official split list. VOC ships
  17k images beside 2.9k segmentation labels and names split membership in
  `ImageSets/Segmentation/*.txt`; without this the folders look like a
  catastrophic mismatch and pairing rightly refuses. Order is preserved, since
  targets travel by index, and a stem missing from either folder raises.
- **`DenseTrainingTask.target_dtype`** — targets were coerced to float in three
  places, which is right for a measurement and wrong for a class index. The
  coercion is now one attribute, so training, evaluation and `predict` cannot
  disagree about what a target is.
- `examples/segment_semantic.py`, which reads the Pascal VOC devkit directly
  with `--voc` as well as the folder-pair layout the other examples use.

- **timm CNN backbones** (`resnet18`, `resnet50`, or any timm CNN via
  `TimmBackbone(model_name=...)`) — the first non-ViT family. Dense features
  are the last conv map before global pooling, flattened to a token sequence so
  `extract_features` needs no branch on architecture. Mean-pooling those tokens
  reproduces a ResNet's own `global_pool` output exactly, so the pooled vector
  means the same thing for a CNN as a CLS token does for a ViT. Behind a `timm`
  extra.
- Cache keys carry the timm pretrained tag: `resnet50.a1_in1k` and
  `resnet50.a3_in1k` are different weights under one architecture name.
- **`CustomBackbone`** — wrap any `nn.Module` plus a preprocessing callable.
  The grid is read from the module's output shape, `embed_dim` from the first
  forward pass, and the cache key from a hash of the weights, so a fine-tuned
  checkpoint cannot reuse its parent's cached features. Ambiguous output shapes
  raise rather than guess: a square token *count* from a non-square layout
  would otherwise misplace every patch silently.
- `visbench.register_backbone` / `register_task` are public, so a
  `BaseBackbone` subclass outside this package can claim a registry name.
- `extract_features` takes **`feature_mode`**, so `dense_cls_broadcast` and
  `dense_plus_cls` are reachable through the public API. They were declared,
  implemented and tested in v0.1 but `apply_feature_mode` had zero callers and
  no parameter exposed them — a DPT head is exactly the consumer that wants
  `dense_plus_cls`, so this had to exist before heads were designed against it.
  `dense_plus_cls` returns the global vector under a new `cls` key, and the
  cache both keys on the mode and stores `cls`.
- **Pluggable task heads**, selectable by name per run (`visbench.heads`):
  `LinearHead` (1x1 convolution over the dense grid, upsampled) and `DPTHead`
  (RefineNet-style multiscale fusion, following probe3d and Ranftl et al.).
  `register_head` makes this a real extension point. A head declares which
  feature modes it consumes and `check_feature_mode` rejects a mismatch at
  construction rather than as a shape error partway through training.
  `DPTHead` refuses a single feature map: fed one layer it is not multiscale,
  and duplicating the input would report a single-layer result as a DPT number.
- `DPTHead(cls_dim=...)`, for when a backbone's CLS width differs from the
  channel count of the layer the vector is injected alongside.
- **Multi-layer feature extraction.** `extract_features(layers=[2, 5, 8, 11])`
  returns `dense_layers` — one map per requested depth, from a **single**
  forward pass — plus the resolved `layer_indices`. Declared in the interface
  since v0.1 and wired up now that the single-layer path is proven; this is
  what `DPTHead` has been waiting for.

  `dense`, `pooled` and `cls` still describe the last requested layer, so a
  multi-layer call is a strict superset of a single-layer one and a task
  reading only `dense` is unaffected. `dense_layers` is a separate key rather
  than `dense` sometimes being a list: a type that depends on how many layers
  were requested would break every existing consumer the moment a layer list
  was widened.

  Layer indices are resolved once, in `BaseBackbone.resolve_layers`, instead of
  in each backbone: negatives count from the end, and the list must be strictly
  increasing, since a multiscale head reads the first layer it is given as the
  coarsest. A descending or repeated list is rejected rather than reordered.
- Each layer gets **its own cache entry**, keyed on the resolved index.
  Widening `[3, 7]` to `[3, 7, 11]` re-extracts one layer rather than three,
  and a later single-layer run at layer 7 reads what the multi-layer run
  stored. `layers=[-1]` and `layers=[11]` name the same entry on a 12-block
  model rather than storing identical features twice.
- `TimmBackbone.layer_channels([1, 2, 3, 4])`, because a CNN's stages differ in
  width — which is exactly why `DPTHead` accepts per-layer `in_channels`.
- `CustomBackbone(layer_feature_fn=..., num_layers=...)`. An arbitrary
  `nn.Module` has no `get_intermediate_layers` to call, so this is where a user
  says how their model exposes depth. Without it `num_layers` stays 1 and a
  multi-layer request is refused — returning the final map several times would
  let a multiscale head report a single-layer result.
- Result schema v4 adds `layers`. A record for a run over four depths is not
  the same run as one over the last, and widening `layer`'s type would have
  changed how every v1–v3 record on disk parses.
- **Depth estimation** (`get_probe("depth")`) — the first dense task, and the
  first thing to use heads, multi-layer extraction and the cache together.
  Reproduces probe3d's configured protocol rather than re-deriving it: 256
  uniform depth bins with the prediction as their expectation (AdaBins'
  parameterisation), a loss of 10x scale-invariant log plus 0.5x gradient, and
  AdamW at 5e-4 for 10 epochs with 1.5 warmup and cosine decay. Its
  `metrics.py` and `losses.py` are separately MIT-headered, so these follow the
  reference closely enough for the numbers to be comparable — see NOTICE.
- `visbench.metrics.dense.depth_metrics` — `d1`/`d2`/`d3`/`rmse` per probe3d,
  plus `abs_rel` (flagged as an addition, since probe3d does not report it).
  Valid pixels only, averaged per image and then across images: pooling every
  pixel of a split instead would weight images by how much valid depth they
  happen to contain. `scale_invariant=` and `nyu_crop=` are available and off
  by default, because a number computed with either is not comparable to one
  computed without.
- **`DenseFolderDataset`** — images and per-pixel targets paired by filename
  stem, with the resize and centre-crop applied to **both together**. This is
  the module's whole reason to exist: a target cropped differently from its
  image trains a probe against misaligned supervision, and the only symptom is
  that the numbers come out bad. Targets resample nearest-neighbour, never
  bilinear, so holes cannot bleed into valid depth and reappear as plausible
  wrong values the valid mask no longer excludes.
- `BaseTask.layers`, carried into extraction by `visbench.run()`, so a task
  with a multiscale head gets the depths it needs from one forward pass. The
  record stores them resolved against the backbone.
- `examples/depth.py`.
- **Streaming features from disk**, lifting the memory ceiling that made dense
  tasks unable to run their own benchmark datasets.
  `FeatureCache.materialise(...)` runs the same extraction as
  `extract_dataset(...)` but keeps nothing in memory, returning a
  `CachedFeatures` — an ordinary `torch.utils.data.Dataset` over the per-image
  files the cache already writes. Hand it to a `DataLoader` and batching,
  per-epoch shuffling and worker processes come for free.

  Random access rather than a generator, deliberately: training reshuffles
  every epoch, and a generator yielding batches in dataset order can only
  shuffle *within* a batch, which would quietly make a probe worse than the
  representation it is meant to measure.

  Measured on 1,200 images whose features are 0.63 GB: **10.8 GB peak RSS in
  memory against 1.7 GB streaming**, and the 1.7 is mostly torch itself.
- Targets stream through the same index, so `dataset.labels()` no longer stacks
  every depth map (~4.8 GB for NYUv2). Reading features and supervision by one
  index also makes it structurally impossible for them to drift apart — a test
  shuffles the loader and checks every feature still arrives with its own
  target.
- `DepthTask` trains and evaluates from either source through one loop, and
  `evaluate` scores batch by batch rather than collecting every prediction
  first. `visbench.run()` streams automatically for any task declaring
  `uses_dense`.
- **Surface normal estimation** (`get_probe("surface_normal")`), the second
  dense mid-level task, following probe3d's `snorm_dpt.yaml` and its ten-epoch
  schedule: three direction channels plus an optional kappa, Bae et al.'s
  uncertainty-aware angular loss, and `evaluate_surface_norm`'s metrics —
  within-11.25/22.5/30-degree fractions and angular RMSE, plus the mean and
  median the wider literature reports. Predictions come back L2-normalised, so
  `predict()` hands over an actual unit normal rather than an unscaled
  direction.

  `normal_source` is recorded in every result: NYU normals are *derived*, from
  GeoNet's extraction or Ladicky's rather than from a sensor, and the sources
  disagree enough that a run which does not say which is not comparable to one
  that does.
- `SurfaceNormalTask.fit` **detects kappa collapse and warns**. probe3d's
  uncertainty-aware loss lets kappa settle wherever the head's accuracy puts it
  (3.5 at 30 degrees of error, 1.2 at 60, 0.05 at chance), which is the
  intended behaviour until the head is near chance — there kappa scales the
  direction's gradient by 1/20, weak supervision keeps accuracy at chance, and
  the two hold each other down. A real DINOv2 linear probe on a small split
  does exactly this and reports a chance-level score with no error at all.
  Whether a run falls in depends on head initialisation, so it is measured per
  run rather than predicted. The loss is left as probe3d wrote it: switching
  silently to the plain angular loss would make VisBench's numbers
  incomparable with the published ones, which is the only reason to have
  borrowed the protocol.
- **`DenseTrainingTask`**, the shared body of every trained dense probe —
  feature sources, batching, head construction, the optimiser and its schedule,
  the training loop, batch-wise prediction and metric averaging. A subclass
  supplies four things: `out_channels`, `_activate`, `_loss`, `_batch_metrics`.
  Lifted out of the working `DepthTask` rather than designed up front, because
  the second dense task is the first point at which the shared part is
  knowable. Depth's behaviour is unchanged and its tests pass untouched.
- `DenseFolderDataset` handles **vector targets**: a `target_loader` returning
  `(C, H, W)` is resized, cropped and stacked exactly like a scalar map, so
  surface normals travel the same geometry path depth does. `max_target` now
  raises on a multi-channel map rather than capping each component
  independently, which would zero the x component of every steep normal.
- `load_normal_map` reads `.npy` in either `(3, H, W)` or `(H, W, 3)` layout,
  and 8-bit RGB under the usual `2 * v / 255 - 1` encoding. Output is
  L2-normalised, and a pixel with no direction becomes exactly `(0, 0, 0)` —
  which is what marks it invalid, the role a 0 plays in a depth map.
- `examples/normals.py`.
- **Generic (binary) object segmentation** (`get_probe("generic_segmentation")`),
  the third dense task and the first whose protocol is *not* probe3d's — that
  paper has no binary segmentation task, so there was nothing to borrow. What is
  kept is its optimiser schedule, so a backbone's segmentation number sits
  alongside its depth and normal numbers under one training budget; the loss is
  masked binary cross-entropy and the metrics are foreground IoU, Dice and pixel
  accuracy. Records say `protocol: "visbench_binary_seg"` rather than
  `"probe3d"`, so no reader mistakes the two.

  Foreground IoU is the number to quote. Objects are a minority of most frames,
  so pixel accuracy alone looks excellent for a probe that predicts background
  everywhere — on the example dataset that is 87% accuracy at 0 IoU. All three
  are reported precisely because they disagree there.
- `binary_iou`, previously a `NotImplementedError` stub, with the signature it
  always had. Per-image then averaged, like every other metric in
  `visbench.metrics.dense`, so object size cannot reweight the split. An image
  with neither predicted nor ground-truth foreground scores 1.0 rather than 0/0;
  one with no labelled pixels at all contributes zero, matching how depth treats
  an image with no valid ones.
- A **validity convention for label maps**: a pixel is unlabelled where the
  target is *negative*. Depth and normals read 0 as "no ground truth", and
  reusing that here would have discarded every background pixel and trained the
  probe to answer foreground everywhere. The loss and the metric mask
  identically, so the pixels trained on and the pixels scored are one set.
- `load_mask` — reads `.npy` or an image, **non-zero is foreground**, covering
  both the 0/1 and 0/255 conventions without guessing a scale, and never
  rescaling (dividing by 255 would turn every foreground pixel into 1/255).
  `ignore_index=` maps a dataset's explicit ignore value — 255 in VOC-style
  palette masks — to -1. Off by default: every pixel of a plain
  foreground/background mask is labelled, and inventing an ignore region would
  quietly shrink what the probe is scored on. Do not pass `max_target` for a
  mask; it exists to invalidate out-of-range *sensor* readings and against a
  label map would erase the foreground class.
- `examples/segment.py`.

### Fixed

- **"A backbone whose extra is missing is skipped in the registry" was never
  true.** CLAUDE.md had said so since v0.1 and the CLI's listing repeated it.
  Both CLIP and timm import their dependency lazily *inside* `__init__`, so the
  registration module imports cleanly and the skip logic in
  `_REGISTRATION_MODULES` never fires for either — all six backbones are listed
  on a core-only install. The behaviour is right and the documentation was
  wrong: `get_backbone("clip_vitb16")` raises `ImportError: ... pip install
  visbench[clip]`, which is far more useful than the registry's "Unknown
  backbone 'clip_vitb16'" would be. So the docs are corrected rather than the
  imports moved, and `registry.missing_extra(name)` now answers the question
  without importing anything — `visbench list backbones` marks the ones that
  need an extra instead of a footer claiming they are absent. **Found by
  installing the v0.2.0 wheel into an empty venv**, which is a check this
  project had never run.
- **`run()` could not configure any dense probe's `batch_size`**, and nothing
  said so. `run()` owns `batch_size` (extraction) and `device` (the backbone's),
  and forwards everything else to the probe constructor — where all four dense
  probes take a `batch_size` meaning their *training* batch. Passing it was a
  bare `TypeError: got multiple values for keyword argument`. Found by writing
  the CLI, which is exactly the sort of thing a second caller finds; the fix is
  the one the examples had already reached for independently, building the probe
  as an object and passing that. The CLI keeps the two separate as `--batch-size`
  and `--train-batch-size`.
- **`CorrespondenceTask.evaluate_ceiling` silently scored a prefix** when given
  more feature pairs than geometries — nine geometries against ten pairs
  produced a number computed from nine and reported as covering the split.
  `evaluate` had always checked lengths explicitly; the ceiling path never did,
  which meant the two entry points disagreed about what a valid call was. Found
  by working through `zip(strict=)` site by site ([#4]).
- **`load_mask` was documented as handling VOC-style palette masks and does
  not.** Its `convert("L")` resolves the palette, so VOC's void value 255
  arrives as a light grey — non-zero, therefore *foreground* — and
  `ignore_index=255` never matches, because it compares against the resolved
  value rather than the index. Nothing raises; the masks are simply wrong at
  every object boundary. The docstring now says so and points at
  `load_label_map`. Found while building the semantic task on the same files.
- **`zip(strict=)` is now explicit at every call site**, and `B905` is enforced
  rather than ignored ([#4]). 12 sites take `strict=True` — features to targets,
  keys to cache entries, requested layers to backbone outputs; `zip(resolved,
  resolved[1:])` in `backbones/base.py` takes `strict=False`, since pairing a
  list with its own tail is meant to be ragged. Most are backstops for checks
  that already existed a few lines above, which is the point: a silently
  truncating zip is the failure mode CLAUDE.md warns about for index-paired
  targets, and it still trains.
- `examples/` is type-checked in CI as well as linted, which caught four real
  signature bugs there (`limit: int = None`) and one in the new `subset()`:
  it returned `BaseDataset`, so a `DenseFolderDataset` stopped being one after
  a `--limit`. Now generic over the caller's type.
- Workflow actions moved off the deprecated Node 20 runtime
  (`checkout@v5`, `setup-python@v6`, `setup-uv@v6`).
- `examples/` is linted in CI. It was outside both ruff steps, so two
  `zip(strict=)` sites there survived the sweep that fixed the rest ([#4]).
- **CI now runs the slow suite** ([#2]), in `.github/workflows/slow.yml`:
  on every push to `main`, nightly at 03:00 UTC, and on demand. `addopts`
  deselects `slow` and the gating workflow runs a plain `pytest`, so until now
  nothing on `main` had ever executed a real backbone forward pass — which is
  how both [#1] and [#3] shipped under a green tick, one of them for three days
  while the very job meant to prove the 3.9 floor reported success. Weights
  (~1.7 GB across `~/.cache/torch`, `~/.cache/clip` and `~/.cache/huggingface`)
  are cached against `HUB_REF`, since changing that ref makes an old download
  the wrong code rather than merely stale. Kept out of the gating workflow and
  off pull requests so the download never blocks ordinary work.
- **The CLIP QuickGELU guard never fired** ([#3]). It promoted open_clip's
  warning to an error by filtering on `message=".*QuickGELU mismatch.*"`, a
  phrase open_clip has never emitted — so the filter never matched and the guard
  was dead code from the day it was written. No shipped number was wrong, since
  both registered variants pair `-quickgelu` configs with OpenAI weights
  correctly, but the one check standing between a user and a silently
  wrong-activation model could not fire. Detection now matches the single token
  common to both directions open_clip warns in, lives in
  `_promote_quickgelu_warning` so it is testable without downloading a
  checkpoint, and re-emits unrelated warnings instead of swallowing them. Its
  only test was `slow`, and CI does not run `-m slow` ([#2]), which is why this
  survived; the replacement tests are in the fast suite.
- `FeatureCache.extract_dataset` refused nothing when handed a `PairDataset`:
  it read `item[0]` and silently discarded the second view and the geometry,
  returning features for half the data. It now raises.
- `cls` was produced by extraction with `dense_plus_cls` but never stored, so it
  existed on a cache miss and vanished on the next hit.
- `DPTHead(use_cls=True)` sized its CLS projection from the *last* layer's width
  while injecting the vector at the *first*, so any head built with per-layer
  `in_channels` raised a matmul shape error. It now follows the stage the vector
  actually reaches, and checks the vector's width with a message that names the
  expected one.
- `DPTHead` read `head((stage0, stage1))` — a tuple of two layers rather than a
  list — as one dense map plus a CLS vector, and reported it as "got a single
  tensor" when the caller had passed two. A `(stages, cls)` pair is now
  identified by its first element being a sequence.
- CI's mypy step had been failing since it was made gating, and failing in the
  worst way: it never checked a line of visbench. mypy parses the
  *dependencies'* stubs under `python_version` too, and they use newer syntax
  than this package does — torch has `match` statements (3.10+), numpy 2.x's
  `__init__.pyi` has PEP 695 `type` statements (3.12+). At `"3.9"` mypy hit a
  syntax error inside torch and stopped with "errors prevented further
  checking". Now `"3.12"`, matching the lint job's interpreter; the setting
  tracks the newest syntax any dependency uses, not this package's floor, and
  will need raising again as they move.

  3.9 support is still enforced, by two more direct checks: ruff's
  `target-version = "py39"` and the CI test matrix, which runs the whole suite
  on 3.9.
- `load_image` rebound the `with Image.open(...) as img` target, assigning a
  plain `Image` to a name typed `ImageFile`. Real, and invisible until mypy
  started running: Pillow 12 types `exif_transpose` precisely enough to catch
  it, Pillow 11.3 did not.
- `run()` now passes the task's `feature_mode` into extraction. It never had,
  which no task noticed only because none had yet overridden the default.

### Changed

- **The minimum supported Python is now 3.10** (was 3.9). This is a fix, not
  housekeeping: the pinned DINOv2 `HUB_REF` uses `float | None` at class-body
  scope, which 3.9 evaluates at import and rejects, so the flagship backbone,
  six of seven `examples/` scripts and the entire slow suite were broken on the
  floor the package advertised ([#1]). The alternative — repinning `HUB_REF` to
  a 3.9-compatible commit — would have invalidated every cached DINOv2 feature
  on every machine, since `HUB_REF` feeds `cache_key()`. Raising the floor keeps
  the ref and the caches; keys verified identical before and after. `pytest
  -m slow` goes from 8 failed / 19 errors to **73 passed**.
  - `requires-python`, the 3.9 classifier, ruff's `target-version`, the CI test
    matrix, the README badge and `uv.lock` all move together.
  - mypy's `python_version` stays **3.12** — it tracks the newest syntax any
    dependency stub uses, not this package's floor.
  - Annotations modernised to PEP 604 (`X | None`) across 153 sites, which is
    what ruff's `UP` rules require once the target is 3.10. Mechanical; no
    behaviour change.
  - `B905` (`zip()` without `strict=`) is newly reachable and is **ignored with
    a comment rather than fixed** ([#4]). Each of the 13 sites needs its own
    answer — `zip(resolved, resolved[1:])` is intentionally ragged, while
    `zip(self.image_paths, self.target_paths)` wants `strict=True` and would
    convert a silent misalignment into an error. Behaviour changes do not belong
    in a floor raise.
- mypy is **gating** in CI. It had `continue-on-error` from when everything was
  stubs, which made it a check that could never fail; 19 errors had accumulated,
  including the `PairDataset` variance violation above. Now clean.
- Removed the unused `visbench.utils.device.batched` helper.
- `BaseBackbone._forward_features` now returns a **list** of
  `(patch_tokens, cls, grid_hw)`, one per requested layer, and receives layer
  indices already resolved. Only affects code subclassing `BaseBackbone`
  directly; `extract_features` is unchanged for single-layer callers.
- A timm ViT is rejected when the backbone is constructed rather than at the
  first extraction. `forward_intermediates` reshapes a ViT's tokens into a grid
  when asked for NCHW, so from that point the output is indistinguishable from
  a conv map and nothing would notice the CLS token had been dropped while
  `has_cls_token` stayed False.
- The README's development section now lists the three lint commands verbatim.
  Running mypy with different flags reads the same `[tool.mypy]` config but
  checks something else, which is how the above went unnoticed.

### Install

**The first VisBench release on PyPI.**

```bash
pip install visbench                 # core: DINOv2, every task, the CLI
pip install 'visbench[clip,timm]'    # + CLIP and timm CNN backbones
```

From source, for development or to reproduce the numbers above exactly:

```bash
git clone https://github.com/turhancan97/VisBench && cd VisBench
uv sync --all-extras              # exact locked versions — what the numbers above used
# or
pip install -e ".[dev,clip,timm]" # ranges, for day-to-day work

visbench list                     # the CLI comes with either
pytest                            # 938 fast tests, no weights downloaded
pytest -m slow                    # 73 more, against the real DINOv2 and CLIP checkpoints
```

The core install works on its own; `clip` and `timm` are optional extras. A
backbone whose extra is missing stays listed — `visbench list backbones` marks
it — and constructing one tells you which extra to install rather than
pretending the name does not exist.

### Known limits, carried into v0.3

- No fine-tuning. Every probe reads frozen features; unfreezing the last N
  blocks is v0.3's first item, and it is the first change to challenge the
  cache's founding assumption that features depend on the image and the weights
  alone.
- No detection, and nothing under `tasks/low_level/` but a README.
- Retrieval ranks with an N×N score matrix — ~10 GB at 50k images, still no
  chunked path.
- Correspondence ground truth is synthetic homographies, so it measures
  viewpoint robustness on a **plane**. probe3d's ScanNet/NAVI protocol was
  scoped for v0.2 and did not land; it needs those datasets downloaded, which is
  the actual blocker.
- The CLI covers all eight probes but assumes a folder layout per probe. Anything
  stranger than `--stems` can express needs the Python API, which takes any
  `BaseDataset`.
- **`pip install visbench` takes the newest torch in `>=2.0,<3.0`, whose CUDA
  build may not have kernels for an older GPU.** Verifying this release on a
  clean venv pulled `torch 2.13.0+cu130`, which fails on a V100 (compute
  capability 7.0) with `GET was unable to find an engine to execute this
  computation`. That is torch's packaging, not VisBench's, and `--device cpu`
  works — but if you are on pre-Turing hardware, install torch yourself first,
  or use `uv sync` against the lockfile, which pins the exact versions every
  number here was measured with.

## [0.1.0] — 2026-07-24

**v0.1 — prove the abstraction.**

The first release: two backbones, three tasks, and the infrastructure they
share, all running end-to-end on a local image folder.

```python
import visbench
from visbench.data import ImageFolderDataset

result = visbench.run(
    "dinov2_vitb14",
    "retrieval",
    ImageFolderDataset("data/tiny", split="val"),
    results="results/visbench.jsonl",
)
result.metrics    # {"recall@1": 0.99, "recall@5": 1.00, "mAP": 0.91}
result.record     # the ResultRecord saying exactly how they were produced
```

### Backbones

| Name | Weights | Patch | Grid @224 |
| --- | --- | --- | --- |
| `dinov2_vits14`, `dinov2_vitb14` | torch.hub, pinned to a fixed upstream commit | 14 | 16×16 |
| `clip_vitb16`, `clip_vitb32` | open_clip, OpenAI weights (QuickGELU-correct) | 16 / 32 | 14×14 / 7×7 |

One method covers both: `extract_features(image, pooling=..., layers=...)`
returns `{"dense": (B,C,H,W), "pooled": (B,C), "grid_hw": (H,W)}` from a single
forward pass, with the same shape for every architecture family. Tasks choose
pooling; backbones just execute it.

CLIP returns the **pre-projection** CLS token by default. The 512-d image-text
projection is trained to discard whatever does not help match a caption —
exactly the visual detail a mid-level probe measures — and DINOv2 has no
equivalent head to compare against. `use_projection=True` gets the projected
vector, under its own cache key.

### Tasks

| Level | Task | Training |
| --- | --- | --- |
| high | `classification` | linear probe, AdamW on cached features |
| high | `retrieval` | none — leave-one-out cosine |
| mid | `correspondence` | none — dense feature matching + Lowe ratio test |

Correspondence reports error in **patch widths**, not pixels. A match can only
land on a patch centre, so patch spacing is a hard floor on achievable error —
in pixels that floor moves with resolution and patch size, and `recall@1px` on
DINOv2 ViT-S/14 at 224px has a *ceiling* of 0.015. It also reports that ceiling
beside every score, so a low number reads as "coarse grid" rather than "bad
backbone".

### Infrastructure

- **Feature cache**, mandatory rather than an optimisation. Content-addressed,
  so one forward pass per image per backbone; a cached image is never decoded
  again.
- **`ResultRecord` / JSONL** under one additive schema, carrying the weights
  ref, dataset fingerprint, resolved pooling, seed, duration and task
  hyperparameters — enough to reproduce the number, not just read it.
- **`visbench.run()`** — resolve pooling, extract, fit if the task trains,
  evaluate, append the record.
- **`uv.lock`** pinning 116 packages with hashes, extras included; CI fails if
  it drifts from `pyproject.toml`.
- MIT licence, plus a `NOTICE` recording the CC BY-NC parts of probe3d that are
  deliberately **not** reused.

### Measured on Imagenette

3,925-image val split, one V100. Correspondence on 50 pairs at `max_warp=0.2`.

| Task | Metric | DINOv2 ViT-S/14 | CLIP ViT-B/16 |
| --- | --- | --- | --- |
| classification | top1 | 0.9939 | **0.9954** |
| retrieval | recall@1 | **0.9921** | 0.9893 |
| retrieval | mAP | 0.8893 | **0.9102** |
| correspondence | recall@1p | **0.7650** | 0.6993 |
| correspondence | ceiling | 0.9408 | 0.9505 |

CLIP leads on both semantic tasks and trails on the geometric one despite a
*higher* ceiling — the high-level / mid-level split the task taxonomy exists to
expose.

Caching, 13,394 images: cold run 208 s, fully cached 26 s, 107 MB on disk.

### Install

Not on PyPI yet.

```bash
git clone https://github.com/turhancan97/VisBench && cd VisBench
uv sync --all-extras            # exact locked versions
# or
pip install -e ".[dev,clip]"    # ranges, for day-to-day work

pytest                          # 286 fast tests, no weights downloaded
pytest -m slow                  # 37 more, against the real checkpoints
```

### Known limits

- `run()` does not cover correspondence — it takes pairs plus geometry rather
  than images plus labels. See `examples/correspond.py`.
- Retrieval ranks with an N×N score matrix; ~10 GB at 50k images, and there is
  no chunked path yet.
- Correspondence ground truth comes from synthetic homographies, so it measures
  viewpoint robustness on a **plane**, not 3D correspondence across parallax.
  probe3d's ScanNet/NAVI protocol is the real test and lands in v0.2.

### Deferred to v0.2

CLI · ResNet/timm and user-supplied custom backbones · depth, surface normals,
generic segmentation, mid-level similarity · pluggable task heads (linear +
DPT) · multi-layer extraction

### Prior art

Protocols are reused and cited at the point of use, not re-derived —
[probe3d](https://arxiv.org/abs/2404.08636) (El Banani et al., CVPR 2024),
[Probing the Mid-level Vision Capabilities of Self-Supervised Learning](https://arxiv.org/abs/2411.17474)
(Chen, Marks & Cheng), and [vismatch](https://github.com/gmberton/vismatch) for
API philosophy.

[#1]: https://github.com/turhancan97/VisBench/issues/1
[#2]: https://github.com/turhancan97/VisBench/issues/2
[#4]: https://github.com/turhancan97/VisBench/issues/4
[#3]: https://github.com/turhancan97/VisBench/issues/3
[Unreleased]: https://github.com/turhancan97/VisBench/compare/v0.26.0...HEAD
[0.26.0]: https://github.com/turhancan97/VisBench/compare/v0.25.0...v0.26.0
[0.25.0]: https://github.com/turhancan97/VisBench/compare/v0.24.0...v0.25.0
[0.24.0]: https://github.com/turhancan97/VisBench/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/turhancan97/VisBench/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/turhancan97/VisBench/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/turhancan97/VisBench/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/turhancan97/VisBench/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/turhancan97/VisBench/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/turhancan97/VisBench/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/turhancan97/VisBench/compare/v0.16.1...v0.17.0
[0.16.1]: https://github.com/turhancan97/VisBench/compare/v0.16.0...v0.16.1
[0.16.0]: https://github.com/turhancan97/VisBench/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/turhancan97/VisBench/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/turhancan97/VisBench/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/turhancan97/VisBench/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/turhancan97/VisBench/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/turhancan97/VisBench/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/turhancan97/VisBench/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/turhancan97/VisBench/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/turhancan97/VisBench/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/turhancan97/VisBench/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/turhancan97/VisBench/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/turhancan97/VisBench/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/turhancan97/VisBench/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/turhancan97/VisBench/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/turhancan97/VisBench/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/turhancan97/VisBench/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/turhancan97/VisBench/releases/tag/v0.1.0
