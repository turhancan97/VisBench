# What the corpus says, and how to read a board

**Read this before quoting any number from
[`results/corpus/visbench.jsonl`](results/corpus/visbench.jsonl) or from
`LEADERBOARD.md`.** These are the findings that decide what a board means --
lifted out of `CLAUDE.md` on 2026-08-20 because that file is loaded into every
session's context whole and had grown past the limit it is read under. The
*claims* are still summarised there; the evidence is here.

Every one of these was measured on the committed corpus. Several correct an
earlier published reading, and each says which -- that is the point of keeping
them rather than only the conclusions.

**The single most important one, if you read nothing else:** "which backbone is
best" is not a well-formed question against this corpus. `mae_vitb16` is first
on two of the twenty boards and last on five. It was first on three until 25b-2
standardised the dense features and handed `occlusion_edge` to `dinov2_vitb14`,
and on five until 23a
removed the timm double crop, which handed `edge` and `orientation` to
`dino_vitb8` — and `orientation` was a lead 22a had called *solid*, which is what
a re-fit cannot see: it measures noise, not a bias every seed shares. A summary
that picks a winner is discarding the result. (It was *six of seventeen* when
that sentence was written, at twelve backbones, and stayed on the page through
two releases that moved it — which is what the first caution below is about.
`tests/test_docs_counts.py` pins this count **in this file** only from 22a: it
had been checked in three other files while the one that says to read it here
went unguarded, and this paragraph claimed otherwise.)

Three standing cautions apply to everything below:

- **A count over a corpus is a fact about that corpus, not about a backbone.**
  Counts here moved twice without any backbone's features changing, purely
  because a column was added. Re-read them off `LEADERBOARD.md` rather than
  quoting these paragraphs.
- **A placement is not automatically a result, and a count of placements
  weighs a coin flip the same as a twenty-sigma lead** (22a;
  `scripts/analyse_placements.py` reprints it; re-fitted on the corrected
  boards by 23b; unchanged by 24b's fourteenth column; re-fitted again on 25b-2's
  standardised boards). Of the twenty boards, **19 first places and 15 last
  places survive a paired re-fit**. One lead does not —
  `fine_grained_classification` at +1.64 — and no placement is reversed.
  `generic_segmentation`'s `dino_vitb8` lead was the other tie (t = +0.66) until
  25b-2 standardised its features; it is now ordered at t = +31.25. On the
  cropped boards it was 17 and 13, with `edge` a coin flip at t = +0.11 and
  `relative_pose`'s last place reversed; both were the crop. So quote a lead
  with its verdict, and treat "first on
  N boards" as an upper bound on how much of it is real.
- **A correlation is one draw too, and every correlational claim below has now
  been re-read on the seed sweeps** (22b;
  [`scripts/analyse_correlation_seeds.py`](scripts/analyse_correlation_seeds.py)
  reprints it, no GPU; re-run on the corrected boards by 23b, and at fourteen
  columns by 24b, and on 25b-2's standardised boards). The corpus holds
  one seed per cell, so every coefficient here was a single draw. Re-fitting
  each board at its five committed seeds, a board-pair rho moves by a median
  **0.053** (0.088 before 25b-2), and **10 of 187** movable pairs change sign
  (20 before) — but **none of the 87 published at |rho| ≥ 0.5**. Standardising
  the dense boards made their correlations steadier as well as their
  placements. The published draws are **not biased high**: they sit at a mean
  percentile of **0.55** in their own ranges, where any one seed read as the
  published draw gives 0.46-0.56. (22b read 0.50 against a band of 0.45-0.55
  that nobody had measured the statistic's scatter against; the null is the
  comparison.) **12 of the 16 claims tested hold on every
  draw**, the two-cluster split, the instance and pose readings and the
  two surviving halves of the shared-dataset rebuttal among them. **Four do
  not.** One is the superlative 22b already corrected,
  `vehicle_classification`'s closest partner. One is `tier_high`, whose margin
  was published as "within noise" and holds on 91% of draws, which is what
  that wording says. **Two were overturned by 25b-2**: `scene_parsing` no
  longer agrees more with VOC semantic segmentation than with the boards that
  read its own frames (seed-mean margin −0.018, never positive), and the
  weakest of the six VOC pairs is no longer a same-image pair (−0.101). Both
  are corrected where they are made. Two structural
  details moved, both noted where they are made. The general lesson matches
  22a's: **a margin survives a re-fit, and a superlative between two near-equal
  numbers does not** — so quote "A ranks with B more than with C", not "B is
  A's closest partner", unless the gap is wider than the pair's range.
- **Every timm row on every board was measured on a second, unrecorded centre
  crop** (22c; `results/controls/crop_control.jsonl`, reprinted by
  `scripts/analyse_crop_control.py`). The datasets already resize and crop to
  224; a timm backbone then applies its checkpoint's eval transform, which
  resizes to `224 / crop_pct` and crops 224 *again*, so its features cover the
  central **87.5-95%** of a frame whose target spans all of it. DINOv2 and
  open_clip do not (their resize-and-crop to the same size is a no-op), so the
  corpus compares nine columns on a misregistered frame against four on a
  correct one. Re-running the nine without it, under the published flags and
  with a gate that reproduces the published cells exactly, on four boards:
  **the timm ViTs were understated by up to 32%** — +10-32% on `edge`, +10-20%
  on `correspondence`, +4-8% on `generic_segmentation`, and within -0.2/+2.4%
  on `depth`, which barely notices — **while the CNNs move by -3/+4%**; two of the
  four boards **change leader** (`generic_segmentation`, `edge`, both to
  `dino_vitb8`); and **the finest grid is penalised most**, because the crop's
  ~11px shift exceeds an 8px patch. That last point **retracts most of the
  `dino_vitb8` "a linear board cannot see resolution" finding** below. The
  corpus was corrected by 23a (next entry).
- **23a corrected the corpus, and the boards are now the full-frame ones**
  (`TimmBackbone` defaults to `crop_pct=1.0`; all 180 timm cells re-run on a
  V100 and appended under `.../crop1` keys, which `SUPERSEDED_KEYS` lets
  replace the old ones; every cell gated, the 36 that overlap 22c's control
  reproducing it within 1e-4; `scripts/analyse_crop_control.py --rerun`).
  What moved, read off `LEADERBOARD.md`:

  | | before 23a | after |
  | --- | --- | --- |
  | `dino_vitb8` first places | 2 | **6** — gains `edge`, `generic_segmentation`, `keypoints2d`, `orientation` |
  | `mae_vitb16` first places | 5 | **3** — loses `edge`, `orientation` |
  | `dinov2_vitb14` first places | 7 | 6 — loses `generic_segmentation` |
  | `dino_vitb16` first places | 2 | 1 — loses `keypoints2d` |
  | last places changed | | `detection` (→ `convnext_base`), `keypoints2d`, `occlusion_edge`, `relative_pose` (→ `resnet18`), `orientation` (→ `resnet50`) |
  | `resnet18` last places | 7 | **9** |

  Ordering otherwise mostly survives: Spearman between each board before and
  after is +0.93 to +1.00, `retrieval` and `surface_normal` do not move at
  all, and the largest shuffles are `edge` (10 rows), `keypoints2d` (8),
  `corner`, `detection` and `orientation` (7 each). On average the timm ViTs
  gain **+13 to +15%** on `corner`, `correspondence`, `edge`, `keypoints2d`
  and `orientation`, +4 to +7% on the segmentation and occlusion boards, and
  nothing on the image-level classification boards; the CNNs move by a few
  percent either way.

  Three readings change. **The grid finding gets stronger**: the B/8 − B/16
  gap on the linear boards is now +0.0864 on `corner`, +0.0985 on `edge`,
  +0.0541 on `generic_segmentation` and 3.86° on `orientation`, and
  `rho(tokens, train_loss)` is negative on 12 of 12 boards at a mean of
  **−0.717** (−0.662 before). **The low-level tier coheres more**: within-tier
  agreement +0.933 against +0.840, and the strongest board pairs are now
  `corner`/`edge` (+0.967), `corner`/`correspondence` and
  `corner`/`keypoints2d` rather than the instance/occlusion pair. And
  **`detection` gets *worse* without the crop** — timm ViTs −6%, CNNs −12.5%,
  under identical `task_params` and dataset fingerprint, each with a slightly
  *worse* `train_loss` — the opposite of every dense board. The instance
  board's `box_map_50` falls too while its `mask_map_50` rises. One
  hypothesis fits both: the crop magnified every object by 1/`crop_pct`,
  which a single-scale head with no pyramid may prefer. It is untested;
  **quote the drop, not the reason.**

  **23b re-fitted every seed sweep on the corrected boards** — the nine timm
  columns at five seeds on all seventeen swept boards, every seed-0 row
  reproducing its 23a cell within the board's tolerance — so 22a's placement
  verdicts, 22b's correlation audit and the ordered/tied/reversed totals now
  describe the boards the corpus shows. The cropped sweeps are archived
  unchanged under `results/controls/pre23a/`. **The corrected boards are more
  orderable, and every reversal is gone**: 143 of 192 adjacent pairs ordered
  against 126, and none reversed against three. Of 23a's four new leaders,
  `edge` (t = +24.9) and `orientation` (+10.3) are solid, `keypoints2d` only
  just (+2.85 against 2.776), and **`generic_segmentation` is a tie** (+0.66) —
  that leader change is within re-fit noise and must be quoted that way. **And
  note what a re-fit cannot do**: 22a called MAE's `orientation` lead solid,
  and the crop fix took it — a seed sweep measures noise, never a bias every
  seed shares.
- **n=14, so every correlation here has wide error bars**, and the backbone
  properties are correlated with each other. Coefficients quoted below as n=12
  were measured before `dino_vitb8`, and as n=13 before `clip_convnext_base`
  (24b); where one has been re-measured the entry says so.
  [`scripts/analyse_board_correlates.py`](scripts/analyse_board_correlates.py)
  reproduces the correlational findings, and its `--drop` re-runs without any
  row so you can see which conclusions survive.

---


- **25b-2 re-measured eleven boards, and the standardised dense boards are
  the more readable ones** (2026-12-12; #172, #173). Nine dense boards were
  re-run with features standardised per channel before a linear head, at a
  learning rate chosen per board on a held-out training slice (25b-1), and
  `surface_normal` and `instance_segmentation` with targets resampled onto
  their images (#173) but otherwise as published. `SUPERSEDED_PROTOCOLS`
  lets each corrected cell replace its old one; the old cells stay in the
  corpus, and `before_protocol_corrections()` reads the boards as they were.
  What changed:

  - **Scores rise on all nine standardised boards** (mean over the fourteen
    columns from +0.024 on `generic_segmentation` to +0.073 mIoU on
    `semantic_segmentation`; `orientation` 1.24 deg better), most for the
    columns whose raw feature scale held their fit back. `surface_normal` and
    `instance_segmentation` move by under 0.05 deg and 0.003 mAP.
  - **The boards order better.** Re-swept at five seeds, adjacent pairs go
    from 152 to **174 ordered of 208** with none reversed, and a board-pair
    rho moves by a median 0.053 between seeds instead of 0.088. A fit that no
    longer depends on each column's feature scale is a less noisy one between
    columns.
  - **Leaders barely move; the bottom does.** Nineteen of twenty first places
    are unchanged; `occlusion_edge` passes from `mae_vitb16` to
    `dinov2_vitb14`, so MAE leads **two** boards now. Five last places change:
    three pass from `clip_convnext_base` or `sam_vitb16` to a ResNet — the
    columns 24b showed the raw fit was penalising — and two between the two
    ResNets.
  - **Two published readings did not survive**: `scene_parsing` no longer
    agrees more with VOC semantic segmentation than with the boards on its own
    frames, and the weakest VOC pair no longer reads shared images. Both are
    marked re-read in their entries. `mae_vitb16` rises from 13th to 8th on
    `scene_parsing` — a low place its `train_loss` had been read as confirming.
  - **Six standardised boards reproduce to a measured floor, not to ~1e-7.**
    Two identical runs on one V100 differ by up to 4.5e-4 on `depth`, 1.3e-4
    on `corner` and 1.2e-2 deg on `orientation`
    (`results/controls/repro_25b2.jsonl`): the higher learning rates amplify
    GPU non-determinism. **Quote `depth`, `corner`, `edge`, `keypoints2d` and
    `occlusion_edge` to three decimals and `orientation` to 0.1 deg.**
    `generic_segmentation`, `semantic_segmentation` and `scene_parsing` are
    standardised too and still reproduce to ~1e-7.
  - `surface_normal` stays unstandardised: no learning rate brought it level
    with its raw fit (#201).

- **`clip_convnext_base` is the fourteenth column, and on three dense boards
  its placement is set by its feature *scale*, not only by what its features
  carry** (24b, 2026-11-25; the board is in `LEADERBOARD.md`, the controls in
  `results/controls/scale_control.jsonl` and `feature_scale.json`, reprinted by
  `scripts/analyse_scale_control.py` and `scripts/measure_feature_scale.py
  --report`).

  **What the column was added to answer.** Every CNN on the board was
  ImageNet-1k supervised, so "CNN" and "IN1k supervised" were one variable.
  This row keeps `convnext_base`'s architecture and moves objective and data to
  CLIP on LAION-2B. Read paired on the seed sweeps (five seeds, |t| ≥ 2.776),
  the objective moves the pair a long way, in both directions:

  | CLIP ahead of IN1k (same ConvNeXt) | IN1k ahead of CLIP | tied |
  | --- | --- | --- |
  | `scene_classification` (**1st**, t +128), `vehicle_classification` (**1st**, +94), `fine_grained_classification` (3rd, +32), `detection` (+33), `instance_segmentation` (+13), `occlusion_edge` (+24), `relative_pose` (+3.7) | `classification` (−67) and `retrieval` (exact) — in-distribution recall, see the Imagenette caution; `scene_parsing` (−141), `semantic_segmentation` (−110), `generic_segmentation` (−103), `orientation` (−61), `keypoints2d` (−18), `depth` (−12), `corner` (−6.8), `surface_normal` (−6.6) | `edge` |

  The first column is the localised high-level cluster plus two geometry
  boards; the second is the in-distribution pair and the dense linear boards.
  **The second column cannot be read as an objective effect on three of its
  boards**, which is the rest of this entry.

  **The scale control.** The linear dense heads fit raw features at a fixed
  learning rate, which is not scale-invariant, and this column's stage-4
  features are ~9x smaller than `convnext_base`'s. So seven linear boards were
  re-fitted with each column moved onto the other's scale (`clip_convnext_base`
  ×8.66, `convnext_base` ×0.1155) — a constant that removes nothing a linear
  head could use. A ×1 gate through the identical alias path reproduces every
  published cell (to ~1e-7; `orientation` within its own 5e-2). Shift is
  scaled minus gate, in units of that column's seed standard deviation:

  | board | `clip_convnext_base` ×8.66 | `convnext_base` ×0.1155 | reading |
  | --- | --- | --- | --- |
  | `generic_segmentation` | +60 sd, 14th → 11th | −192 sd, 11th → 13th | **the pair reverses** |
  | `semantic_segmentation` | +126 sd, 12th → 9th | −51 sd, 9th → 11th | **the pair reverses** |
  | `depth` | +58 sd, 12th → **6th** | −71 sd, 11th → 12th | **the pair reverses** |
  | `edge` | −2.1 sd | **+7.0 sd**, 12th → 10th | the *other* direction |
  | `corner` | +2.5 sd | +2.5 sd | both improve; marginal |
  | `surface_normal`, `orientation` | under 2.5 sd | under 2.5 sd | insensitive |

  **So on `generic_segmentation`, `semantic_segmentation` and `depth` the
  published ordering of this pair is the fit's, not the representations'** —
  at matched scale it reverses by tens of seed deviations. Two things follow.
  The column's last place on `generic_segmentation` (t = +44 as a *placement*)
  is a repeatable fact about the board as configured and **not** evidence that
  CLIP features carry less figure/ground; a seed sweep cannot see this, because
  every seed shares the scale. And **there is no single direction to correct**:
  `edge` prefers the *smaller* scale, and two boards do not care, so this is
  the fixed-step optimiser meeting each target's loss surface, not "bigger is
  better". `scene_parsing` shares the semantic boards' profile and was not in
  the control; treat its −141 as unmeasured in the same way.

  **The corpus's columns already span 9.7x in scale.** Measured on the first 64
  VOC val frames, last-layer `dense`, exactly what `LinearHead` reads:
  `resnet50` (std 0.34), `clip_convnext_base` (0.36) and `sam_vitb16` (0.38) at
  the bottom, `convnext_base` (3.30) at the top. Log scale correlates
  positively with all ten linear dense boards, but it also correlates +0.39
  with the feature grid, the corpus's strongest dense correlate. **Holding the
  grid fixed, scale still tracks the two semantic boards** — `scene_parsing`
  partial rho +0.558, `semantic_segmentation` +0.446 — and nothing else
  (−0.41 to +0.09). Read both halves together: the control shows the
  segmentation and depth boards *can* be moved by scale; across the corpus as
  it stands, scale tracks only the semantic boards beyond what the grid
  explains. n=14, confounded, and **a reason to run the control on more
  columns, never a substitute for it.**

  **What the column did to the readings.**
  - **Two leaders and two last places change, all to this row**: first on
    `scene_classification` and `vehicle_classification` (from `siglip_vitb16`;
    both solid, t +7.3 and +4.6), last on `generic_segmentation` (from
    `resnet18`) and `orientation` (from `resnet50`), both solid as placements
    and the first of them a scale artefact above. `mae_vitb16` is unchanged at
    three firsts and five lasts.
  - **The localised cluster loosens, and half of it is the scale artefact.**
    `semantic_segmentation`/`scene_classification` falls from +0.582 to
    **+0.349** — this row is 1st on one and 12th on the other. The two-cluster
    *structure* still holds on every re-fit (weakest within-cluster pair
    +0.349 against strongest between +0.163). With this row's semseg cell at
    its scaled value the pair would read +0.477: a counterfactual, not a
    number to quote, but it says about half the drop is the fit.
  - **`semantic_segmentation` now ranks by the grid on every seed** (+0.509),
    leaving `detection` (4 of 5 seeds) as the one board that ranks by neither
    objective nor grid. A low-scoring 7x7 column joined the dense boards, and
    the scale control shows part of that lowness is the fit — so a grid
    coefficient that rose here rose partly on a fitting artefact.
  - **Every other correlational claim survives a re-fit** (15 of 16, the 16th
    the already-corrected vehicle superlative), and no adjacent pair reverses:
    152 of 208 ordered, 56 tied.

  **The `orientation` cell was re-made before the board was read.** Its first
  run (30.989°, `train_loss` 1.0404) sat 6.7e-2 from its own sweep's seed 0
  (30.922°, 1.0382) — past the board's 5e-2 seed-0 tolerance, with a different
  *fit* beside it. Two later runs of the same configuration agreed with the
  sweep (30.924°, and 30.925° on the rebuilt environment). It was replaced by
  appending the reproducing run, not by widening the tolerance; the cell was
  unpublished. Why that first run differed is unidentified and, on this
  amplifying board (20d), would change no number.


- **`vehicle_classification` is the twentieth board, and it separates
  *granularity* from what the classification family actually shares** (21a,
  2026-09-20). Thirteen cells on a VisBench-pinned Stanford Cars split, spanning
  **0.8795** (`siglip_vitb16`) to **0.4358** (`mae_vitb16`). Coefficients in
  this entry are re-read on the corrected corpus (23c); the cropped ones it was
  written with are in `ENGINEERING_LOG.md` under 21a.

  **It was measured before it was built, against the standard relative depth was
  rejected on.** A candidate that merely reproduces an existing board's ordering
  is a copy, so the pre-measurement asked exactly that: over thirteen backbones
  the ordering correlates **+0.835** with `fine_grained_classification` — high,
  but 23 of the corpus's 190 board pairs are *more* correlated (`corner`/`edge`
  reads +0.967), and the leader changes. Calibrating a new rejection criterion against something that already
  passed is what made that judgement possible.

  **Its closest partner is the *place* board, not the other subordinate one.**
  `scene_classification` reads **+0.923** against CUB's +0.835. Both Cars and CUB
  ask for subordinate categories inside one basic-level class, so granularity was
  the property this probe was built to isolate — and it is not what organises
  these boards.

  > **Corrected by 22b: the two are tied, not ordered.** That margin (+0.038
  > when 22b read it, +0.088 on the corrected corpus) is one draw. On the seed-mean boards both partners read **+0.874** apiece (23b;
  > +0.879 on the cropped boards); over re-fits the margin spans −0.038 to
  > +0.082 and the place board comes out ahead in only **62%** of draws (84%
  > before 23b). So **"closest partner" is not
  > supported**. What survives is the weaker statement that the subordinate
  > board is **no closer** than the place board: granularity does not make two
  > boards agree more than a different question does. Both remain this board's
  > two strongest partners, and the tier ordering below holds on every draw.
  >
  > **Re-read at fourteen columns (24b).** `clip_convnext_base` leads both this
  > board and the place board, and the seed-mean reads +0.899 for the place
  > board against +0.868 for CUB: the place board now comes out ahead in **93%**
  > of draws, margin +0.031. Still short of every draw, so the verdict stands —
  > "no closer", not "closest".

  Mean rho is **+0.503** against high-level, +0.205 against mid-level and
  **−0.147** against low-level, so it sits in the semantic cluster the other
  image-level probes occupy.

  **`siglip_vitb16` leads, where it is sixth on CUB**, ahead of both DINOv2 rows;
  `supervised_vitb16` is twelfth of thirteen. Web image-text pretraining ahead of
  everything else on manufactured categories is consistent with car model names
  saturating web alt-text, and with ImageNet-1k holding car classes but none at
  *model* granularity — though one board cannot separate that from the backbone
  simply being weak here, and nothing claims it does.

  **The split is VisBench's own and the board says so.** The Stanford Cars copy
  on this machine is not the official 8,144/8,041 split: eleven train images are
  the same photograph filed under two class directories, seven more pairs are in
  test, and one image is blank. `scripts/stage_cars_split.py` pins a cleaned
  **8,125/8,026** split under one rule — no image appears twice, under any label
  — with every exclusion named in a committed manifest. **Numbers on this board
  are not comparable with published Stanford Cars results.** Cleaning moved the
  ordering barely at all (+0.984 against the raw copy), so the defects are not
  what produced any of the readings above; they are what would have made the
  board unciteable.

- **`scene_parsing` ranks with the *semantic* boards, and it does so against
  the boards it shares images with** (19a, 2026-09-18). Thirteen cells on
  NYUv2-40, forty classes on the canonical 795/654 split, all on V100s. The
  board spans **0.4959** (`dinov2_vitb14`) to **0.1381** (`resnet18`) on
  dataset-level mIoU. (Coefficients re-read on the corrected corpus, 23c.)

  **Its four strongest partners are semantic and its weakest are geometric or
  image-level**: `semantic_segmentation` **+0.852**,
  `fine_grained_classification` **+0.835**, `detection` +0.824 and
  `vehicle_classification` +0.819, against `correspondence` +0.093,
  `classification` +0.082, `orientation` **+0.022** and `retrieval` −0.060.
  Mean rho is **+0.572** against the other eight high-level boards, +0.418
  against mid-level and **+0.129** against the four low-level ones.

  **The interesting part is which images those are.** This probe reads the
  *same 795/654 frames* as `depth` and `surface_normal` — identical pixels,
  three probes — and correlates with them at **+0.571** and **+0.407**, while
  correlating **+0.852** with a VOC board that shares no image with it at all.
  So on this pair of boards the *question* dominates the *data*, which is the
  complement of the split control rather than a contradiction of it: that
  control showed a board's cluster can move when its split moves, and this
  shows the split alone does not decide it.

  > **Re-read (25b-2): overturned.** On the standardised, target-aligned
  > boards `scene_parsing` agrees with `depth` at **+0.793** and with
  > `semantic_segmentation` at **+0.771**, and the re-fit audit finds the
  > margin never positive on any seed draw (seed-mean −0.018). Part of the old
  > gap was feature scale, read differently by the two boards. The question no
  > longer visibly dominates the data here; quote this pair as tied.

  **It also replicates the two-cluster split of `high_level`** on a new board.
  `scene_parsing` sits with the *localised* cluster — semantic segmentation,
  detection, fine-grained — at +0.82 to +0.85, and near zero with the
  image-level one: `classification` +0.082 and `retrieval` −0.060. That is the
  third probe to land that way and the first one that is dense.

  **`mae_vitb16` is twelfth of thirteen here** (0.1518) and first on three other
  boards. Its `train_loss` is 1.5951 against `dinov2_vitb14`'s 0.7238, so this
  is the representation rather than an unconverged fit — the check that
  separates the two readings, and the reason the fit diagnostic is in the
  record.

  **Not comparable with the VOC board as a number**: forty classes on 795
  training images against twenty-one on 1,464, so the absolute mIoU is lower by
  construction. Comparable as an ordering, which is what a board is for.

- **`relative_pose` is the first board that is close to *orthogonal* to the
  whole high-level tier** (16a-3, 2026-09-17). Thirteen cells on NAVI, probe3d's
  pairwise protocol at eight partners per training anchor, all on V100s, with
  `floor_rotation_error_deg` reading **66.8464** in every record — the floor is
  a property of the draw, so its being identical across thirteen backbones is
  what says they were scored on the same pairs.

  **Nothing on this board is at chance.** The rows span 20.27 degrees
  (`mae_vitb16`) to 43.56 (`resnet18`), and every one of them clears the
  no-feature floor by between 23.3 and 46.6 degrees. (Values and coefficients
  in this entry are the corrected corpus's, re-read in 23c.) That is the first thing to
  check on a pose board and the reason the floor travels with the score: a
  20-degree spread would mean nothing if the weakest rows sat at 66.

  | rank | backbone | rotation error | vs floor |
  | --- | --- | --- | --- |
  | 1 | `mae_vitb16` | 20.27 | +46.58 |
  | 2 | `dinov2_vits14` | 25.37 | +41.48 |
  | 3 | `dino_vitb8` | 26.78 | +40.07 |
  | 4 | `dinov2_vitb14` | 29.08 | +37.77 |
  | 5 | `dino_vitb16` | 29.33 | +37.52 |
  | 6 | `sam_vitb16` | 34.74 | +32.10 |
  | 7 | `resnet50` | 37.01 | +29.84 |
  | 8 | `siglip_vitb16` | 38.53 | +28.32 |
  | 9 | `convnext_base` | 38.56 | +28.29 |
  | 10 | `clip_vitb16` | 40.56 | +26.29 |
  | 11 | `supervised_vitb16` | 41.08 | +25.77 |
  | 12 | `clip_vitb32` | 43.14 | +23.71 |
  | 13 | `resnet18` | 43.56 | +23.29 |

  **Where it sits among the other boards** (Spearman over the same thirteen
  backbones): mean **+0.678** against its own mid-level tier, **+0.630**
  against the four low-level boards, and **+0.165** against the nine
  high-level ones. Its strongest partners are `occlusion_edge` (+0.841),
  `surface_normal` (+0.830), `instance_segmentation` (+0.780) and `depth`
  (+0.764); its weakest are `classification` (**−0.126**), `retrieval`
  (−0.066), `semantic_segmentation` (+0.011), `vehicle_classification`
  (+0.049) and `scene_classification` (+0.060) — **six of the nine high-level
  boards within ±0.18 of zero**, and the three that are not are the localised
  ones (`instance_segmentation`, `fine_grained_classification` +0.308,
  `scene_parsing` +0.291).

  **What 23c changed in this reading.** On the cropped boards low-level led
  (+0.701 against mid-level's +0.642), and this entry called pose "a mid-level
  board ranking with low-level geometry". On the corrected corpus its own tier
  leads by a small margin, so say **geometry**, not low-level geometry. What
  survives — and what 22b tested, holding on every re-fit — is the margin over
  the semantic boards: a pose number carries almost no information about the
  image-level ones, which makes it close to independent evidence about a
  backbone, the property `orientation` was valued for at the level of targets
  arriving here at the level of boards.

  **Quote the objective gap against the recipe gap, as always.**
  `mae_vitb16` (20.27) and `supervised_vitb16` (41.08) share an architecture, a
  width and a pretraining set and differ in what they were trained to do:
  **20.81 degrees**. The recipe control on the same board — `sam_vitb16`
  (34.74) against `supervised_vitb16` — is **6.34**. So the objective gap here
  is about three times the recipe gap rather than "large".

  **Two rows that are worth naming.** `dinov2_vits14` beats `dinov2_vitb14`
  (25.37 against 29.08), another case of the smaller sibling winning. And the
  grid pair speaks even though this probe reads **pooled** features:
  `dino_vitb8` (26.78) against `dino_vitb16` (29.33), same objective, data,
  width and depth at four times the tokens, is **2.55 degrees** — smaller than
  the objective gap and only about twice this board's own reproducibility noise,
  which the next entry measures, so it is suggestive rather than load-bearing.
  The board-wide token correlation is +0.700, and on a pooled probe that is a
  statement about which backbones happen to have fine grids rather than about a
  head reading one.

- **A linear head is at or near chance on the pose task, for every backbone**
  (`results/controls/pose_linear.jsonl`, 16a-3). The same thirteen backbones,
  the same pairs and the same features with one affine map instead of probe3d's
  MLP: **62.94 to 65.99 degrees**, clearing the floor by **0.85 to 3.91** where
  the MLP clears it by 23.7 to 44.2, with a whole spread of **3.06 against
  20.44** (both heads on the 16a-3 features, nine columns still cropped; the
  corrected MLP board clears the floor by 23.3 to 46.6). `train_loss` is flat at 0.0680-0.0729, twenty-five times the MLP's on
  identical features, which is the function class rather than the sample size.

  Spearman between the two orderings is **+0.681**, which reads as agreement
  until the top is: the linear board puts `dino_vitb8` first and `mae_vitb16`
  **third**, and lifts `convnext_base` from eighth to fifth. Against this
  board's ~1 degree of noise a linear board would separate its rows by about
  three times the noise, where the MLP board separates them by twenty.

  **This is what the departure from `hidden_dim=0` costs and buys, measured
  rather than argued.** A gap between two rows on the published board is less
  purely a gap between two representations than elsewhere in this corpus — the
  DPT control's lesson, arriving on a board that ships rather than on a control.

- **A pose number reproduces exactly within one feature cache and moves by
  about a degree across two, with every recorded field identical** (16a-3). The
  `mae_vitb16` cell was run twice: **22.6984** on the cluster and **21.7695**
  from a second extraction of the same frames — same seed, same fingerprint,
  same `task_params`, same `train_pairs`, both on a V100, and a
  `floor_rotation_error_deg` identical to four decimals, which proves the pairs
  and targets were the same. Run twice against the *same* cache it reproduces
  bit for bit.

  **Measured again at n=2, and about a degree holds** (19b, every number in
  `results/controls/README.md`, reprinted by `scripts/measure_pose_noise.py
  --summarise`). Scoring `mae_vitb16` and `clip_vitb16` from each of the two
  cache roots moves them **−1.1033** and **−0.6796** — bracketing the 0.93 this
  entry first reported from a single comparison, and differing from each other
  by a factor of 1.6, which is why the figure is stated as "about a degree" and
  no tighter.

  **The mechanism is extraction batch size, now measured rather than inferred.**
  This entry used to argue it from a *later* probe whose two caches happened to
  agree — consistent with the hypothesis and not a test of it. Extracting the
  same 455 frames at batch 32 and batch 64 on one GPU gives a max difference of
  **2.38e-05**, the size the two caches carry, with 7 of 455 frames bit-identical.

  **But the amplification is not a dose-response, and this entry used to say it
  was.** The old wording — 1.1e-05 in the features, "thirty epochs of a
  1,536-dimensional MLP turn that into 0.93 degrees" — is a causal chain from a
  perturbation size to a movement size. Injecting noise of known size into the
  features and refitting shows no such relation: across ±1e-06 to ±1e-03, a
  thousand-fold range, `mae_vitb16` moves 0.82 / 0.21 / 0.56 / 0.79 degrees and
  `clip_vitb16` moves 0.27 / 0.76 / 1.25 / 1.04, with no trend and no agreement
  between the two on the shape. **Changing only the seed moves them 0.72 and
  2.23 with no perturbation at all, and 18 of 24 perturbed scores land inside
  that seed range.**

  So the degree is **the width of this fit's run-to-run scatter**, reached by any
  disturbance whatever rather than produced in proportion to one. It remains the
  same family as `detection`'s three-decimal reproducibility — a chaotic
  optimiser rather than a discrete metric, and much larger — but "float noise
  amplified by the head" names a trigger, not a dose.

  **So read this board to whole degrees** — and for ordering two adjacent rows,
  **read `results/controls/pose_seeds.jsonl` rather than the gap** (20a, the
  table is in `results/controls/README.md`, reprinted by
  `scripts/analyse_pose_seeds.py`). All thirteen backbones were re-fitted at
  five seeds in the published configuration; every seed-0 row reproduces its
  published cell at delta 0.0, so the sweep measures this board and not an
  adjacent configuration. Seed-to-seed sd runs **0.32 to 1.09** (median 0.52)
  and range **0.83 to 2.49** (median 1.33), so `clip_vitb16`'s 2.23 in 19b was
  unremarkable — though that backbone reads **1.33** here, a third measurement
  of one quantity disagreeing with the second as the second disagreed with the
  first.

  **The published tie list named the right five pairs, and understates two of
  them.** Three are genuine ties — `resnet50`/`convnext_base` (paired t 2.14),
  `convnext_base`/`siglip_vitb16` (2.29) and `clip_vitb16`/`supervised_vitb16`
  (2.69). The other two are **not coin flips; the board's order is the minority
  outcome**: across five seeds `dinov2_vitb14` beats `dino_vitb16` by **0.80**
  (t −3.15) where the board shows it losing by 0.04, and `clip_vitb32` beats
  `resnet18` by **2.083** (t −3.06) where the board shows it losing by 0.12 —
  seventeen times the published gap, in the other direction. **Both were the
  crop** (23b): on the corrected board `dinov2_vitb14` and `dino_vitb16` are
  tied (t = +2.71), and `resnet18` falls below `clip_vitb32` and that pair is
  ordered (+3.26).

  **A gap threshold cannot express that, which is the part worth carrying.**
  Widening the one-degree rule to the measured median range of 1.33 — the
  obvious fix after 19b — would be *worse*: it would newly call
  `dino_vitb8`/`dino_vitb16` (gap 1.94, t 4.57) and
  `supervised_vitb16`/`resnet18` (1.58, t 5.94) tied when both are solidly
  ordered, and still not notice the pair 0.12 apart that is reversed by 2.08.
  Only **11%** of the seed variance is common-mode, so the two rows of a pair
  move largely independently and the gap is one draw of a quantity whose spread
  is unrelated to it. **No published number moves**; the board reports what seed
  0 produced. The tier-level findings above rest on rank correlations over
  thirteen rows rather than on any one adjacent pair.

  **`hardware` does not explain it and was never going to.** Both runs record
  the same GPU; what differs is an extraction that left no trace in any field.
  That is the limit of what a record can carry, and the reason the rule is
  stated as a number of digits rather than as a condition to check.

- **A quarter of all adjacent rows are not separable, and on the corrected
  boards none reverses** (20b/20c, 2026-09-19; extended to the twentieth board
  by 21b, 2026-09-21; re-fitted on the corrected boards by 23b; the tables are in `results/controls/README.md`, reprinted by
  `scripts/analyse_seeds.py <probe>`).
  Every trained board has now been re-fitted at five seeds across all fourteen
  backbones: **174 of 208 adjacent pairs ordered, 34 tied, 0 reversed** (25b-2,
  after eleven dense boards were re-swept on aligned targets and, for nine,
  standardised features; 152, 56 and 0 at 24b; 143, 49 and 0 of 192 at thirteen
  columns on the corrected boards, 23b; 126, 63 and 3 on the cropped ones).
  **Standardising made the dense boards markedly more orderable** — 22 more
  pairs separate — because a fit that no longer depends on each column's feature
  scale is also a less noisy one between columns.

  **The three reversals below were all on the cropped boards, and 23b's
  re-fit orders or ties every one** — so the honest statement is now that no
  pair in the corpus reverses, not that reversals are rare. The history is kept
  because the *method* point survives it: a gap threshold could not have said
  which way any of them went.

  **This corrects what 20b published a day earlier.** That step swept three
  boards, found no reversal, and concluded the pose reversals "do not
  generalise -- they were a property of the pose head". **`surface_normal`
  reverses**, and it is a linear board fitted for ten epochs with nothing like
  `PoseHead` in it: the board shows `siglip_vitb16` ahead of `convnext_base` by
  0.0376 degrees, and across five seeds `convnext_base` is ahead by **0.157**
  (t −2.90) — on the cropped board; on the corrected one `siglip_vitb16` leads
  by 0.36 and the pair is ordered (t = +3.64). Three boards in sixteen carried one, and the sixteenth added none.
  **The honest statement is rare
  and marginal**, since all three sit at |t| 2.90-3.15 against a 2.776 critical
  value at n=5 — each a 95% call rather than an emphatic one.

  **How much of a board is unorderable is a property of that board.**
  `occlusion_edge` and `keypoints2d` order **5** and **6** of their thirteen
  pairs, against **13 of 13** for `scene_parsing` and `semantic_segmentation`.
  So "a quarter" is a corpus average and not a per-board rate.

  **On 8 of 16 boards the largest *unordered* gap exceeds the smallest
  *ordered* one** (12 of 16 before 25b-2), so on half the boards no threshold on
  the gap could sort the pairs even in principle. **Nor does a board's spread predict how many
  pairs it orders** — `classification`, `fine_grained_classification` and
  `vehicle_classification` each order 9 of 13, the first on a spread of 0.0398
  and the other two on spreads ten times wider, because the per-row scatter
  grows with the spread rather than staying put. Common-mode — the share of
  seed variance that moves every row together and so cancels in a difference
  — runs **2% to 13%** (3% to 16% at thirteen columns) and is the majority on
  no board.

- **Last place is a much weaker claim than first place, and the prose treats
  them as equals** (22a, 2026-09-21; `scripts/analyse_placements.py`). Applying
  the sweeps to the two placements this file actually quotes, on the corrected
  boards (23b, and again after 25b-2): **19 of 20 first places survive a paired
  re-fit, against 15 of 20 last places.** One lead is only tied —
  `fine_grained_classification` (+1.64); `generic_segmentation`'s was too
  (t = +0.66) until 25b-2 ordered it (+31.25) — and at the bottom five are tied,
  four of them a ResNet against the row above. 22a, on the cropped
  boards, read 17 and 13 with `edge` a coin flip (t = +0.11) and
  `relative_pose`'s last place reversed (−3.06); the crop fix ordered both.

  **The asymmetry is structural rather than luck.** Scores compress at the
  bottom of most of these boards — a weak backbone sits near the floor and so
  do the next two — while a leader more often has room above the field. So the
  two halves of "first on N, last on M" are not equally solid, and the second
  half is the one to hedge.

  **What it does to the headline.** On the corrected boards `mae_vitb16` is
  first on three boards and **all three** survive; last on five and four
  survive. `resnet18` is last on nine and **six** survive. `dino_vitb8` and
  `dinov2_vitb14` are first on six each, and five of each survive. The
  *pattern* both MAE entries describe — strong low-level and weak semantic — is
  untouched, because the boards it leads solidly (`occlusion_edge`,
  `relative_pose`, `surface_normal`) are exactly the ones the pattern is
  about. **What weakens is the arithmetic, not the
  reading**, which is the opposite of how these corrections have usually gone.

  This changes **no published number** and no board's rendered order. It says
  which of those orders you may quote as a result.

  **The gate says "reproduces", and what that means is per board.** All fourteen
  swept boards pass, but exactly only `classification`,
  `fine_grained_classification` and `relative_pose`; the nine dense boards land
  at 1.7e-07 to 2.9e-05 (float32 reduction order) and `detection`,
  `instance_segmentation` and `orientation` at 9.2e-04 to **2.5e-02** — the
  three whose metric is not a smooth function of the prediction, which are the
  boards this file already says to quote to three decimals. **Every one of those
  runs reported a `train_loss` identical to its published cell's**, which is
  what separates "the metric moved" from "a different configuration was fitted".

  **`scene_classification` is the board where that distinction earned its
  keep, and 20d explains it.** Eleven of its thirteen seed-0 rows do not
  reproduce their published cells — worst **−0.0102** — *and* carry a different
  `train_loss`. Different data, nondeterministic training and changed features
  are each ruled out by measurement, and so is the silicon: **five boards were
  published in the same 2026-09-10 batch and all five reproduce today**, so the
  machine underneath cannot be what moved.

  **What moved is nothing identifiable, and that is the finding**
  (`results/controls/scene_noise.json`). Perturbing this board's cached features
  across a **thousand-fold** range moves `resnet50` by 0.0044 to 0.0069 — the
  same amount at every size, a *trigger rather than a dose*, which is 19b's
  result reproduced on a different head, metric and dataset. `mae_vitb16` moves
  0.00000 to 0.00016, **150x less**, and it is one of the only two rows that
  reproduce. The amplified movement is the size of that row's own seed sd
  (0.0042) and the published gap is one seed spread (0.0098), so the published
  cell is one draw from the distribution today's runs draw from.

  **The board still gets a verdict, and it survives the disagreement**: 8 of 12
  adjacent pairs ordered, 4 tied, none reversed — and the two configurations
  differ on **2 of 78 pairs, both of them pairs the sweep calls tied**. Every
  pair either configuration can order, both order the same way. The sweep stays
  out of `results/controls/seeds/` because it still does not reproduce its
  board. **No published number is in question**, here or anywhere else in this
  entry: every board reports what seed 0 produced.

- **The published boards reproduce — and the one node that disagreed was
  broken, which the fit diagnostics are what caught** (the schema-v8 re-run,
  2026-09-10). Ninety-six cells were re-run to give eight boards the `training`
  block they predated. **Ninety-three reproduced the value they were
  re-running**; the exercise was therefore a reproducibility audit of the
  corpus as much as a diagnostic upgrade, and the corpus passed.

  | board | worst relative drift | headline metric moves at 4dp |
  | --- | --- | --- |
  | `classification` | **0.0e+00** (bit-identical) | 0 of 12 |
  | `scene_classification` | 0.0e+00 | 0 of 12 |
  | `generic_segmentation` | 4.3e-07 | 1 (a rounding boundary) |
  | `surface_normal` | 9.7e-07 | 0 |
  | `semantic_segmentation` | 1.9e-04 | 0 |
  | `depth` | 9.9e-05 | 1 (+0.0001) |
  | `detection` | 2.0e-02 (on `map_50_95`) | 6, but only 1 at **3dp** |
  | `fine_grained_classification` | 6.5e-02 | 3 on an A100, **0 on a V100** |

  **The first pass looked much worse than that, and the difference is a faulty
  node.** Twenty cells ran on `dgx2` before it entered `DRAIN` ("Kill task
  failed"); seven of its eight `scene_classification` cells came back moved, by
  up to −0.0102. Re-run on healthy hardware, **all twelve reproduce exactly**.
  So `dgx2` was returning plausible, wrong numbers while reporting success.

  **What made that visible is the field this re-run existed to add.** Every bad
  cell carried a *worse fit* beside its worse score — `scene_classification`
  on `resnet50` read `train_loss` 0.0033 / `train_top1` 0.99942 on the failing
  node against 0.0016 / 0.99981 on a healthy one, for the same seed and the
  same data. Nothing else in the record differed: same fingerprint, same
  `task_params`, same version. **A score alone cannot tell a bad node from a
  weak backbone; a score beside its fit can.**

  Two things not to re-derive. **`classification` reproduced bit-identically on
  the failing node too** — a saturated board (every `train_top1` 1.0000, top-1
  ~0.99) cannot reveal a numerical fault, which is exactly why the boards that
  did reveal it are the two hardest ones. And **a metric's discreteness decides
  its sensitivity**: the four continuous dense boards drift at 1e-7 to 1e-4,
  while top-1 and AP are argmax and ranking decisions that flip whole images.

  **All ninety-six cells now reproduce, and the last three took a V100**
  (2026-09-11). Ninety-three reproduced on the hardware available during the
  re-run; the three `fine_grained_classification` cells that did not were held
  out of the corpus, and once `dgx2` left `DRAIN` they were re-run on a V100
  and came back at **0.731101, 0.751985, 0.868312 — their published values, to
  six decimals.** So the corpus reproduces in full, and the disagreement was
  the silicon, measured rather than inferred.

  **What the fit says about that disagreement is the transferable part.**
  `convnext_base` is the only cell on that board that fails to interpolate on
  an A100 — `train_top1` 0.989156, twice — and it is the only one whose score
  moves by more than a point (−0.0475 against +0.0067 and −0.0043). On a V100
  it reaches 1.000000 like every other backbone. **A cross-silicon gap that
  matters shows up as a fit that did not converge, not as a metric that
  wobbles**, which is the same instrument that caught the failing node, pointed
  at a different question.

  **The one cross-silicon claim it licenses**, since the second pass ran on an
  A100 where every published number came from a V100: `classification`,
  `scene_classification`, `semantic_segmentation`, `generic_segmentation`,
  `surface_normal` and `depth` reproduce across the two, and `detection`
  reproduces at three decimals. Deliberately **not** claimed: that A100 and
  V100 agree in general — three `fine_grained_classification` cells do not, and
  their A100 records stay in `results/controls/hardware_a100.jsonl` as the
  evidence while the corpus carries the V100 ones. TF32 was measured directly and is not the culprit: turning it
  off moves `depth` by up to 7.8e-06, the same size as the run-to-run noise.

- **The corpus can now say whether a probe underfitted, on fourteen of
  seventeen boards** (2026-09-10). The other three are zero-shot and correctly
  report no fit. `scripts/analyse_training_diagnostics.py` reads it. What the
  first full pass says:

  - **Two boards are saturated** — `classification` and
    `fine_grained_classification` reach `train_top1` 1.0000 on *every*
    backbone, so their whole spread is generalisation and nothing on them can
    be underfitting. That includes the backbone that comes last.
  - **The fit tracks the score nearly everywhere**: Spearman between "fitted
    better" and "scored better" is +0.85 to +0.97 on nine boards.
    `scene_classification` is the outlier at **+0.27** — how well a head fits
    Places365 barely predicts how it generalises there.
  - **Three boards carry a flagged cell**, and on the dense ones the flag is
    the coarse-grid confound rather than a failure: a head reading a 7x7 grid
    settles at a higher training loss than one reading 14x14 with nothing
    having gone wrong. Read a flag as "check the grid, then the schedule".

  **Never rank on any of it**, for the reason the saturated boards make
  concrete, and never compare `train_loss` between boards — each is a
  different loss on a different target.

- **A correlation function that breaks ties by dictionary order inflates, and
  this one did for three published coefficients** (2026-09-13).
  `analyse_board_correlates.spearman` ranked ties by first position, on the
  stated grounds that "every board this is used on has distinct values". That
  was true of one argument and never of the other: a board is distinct floats,
  but `tokens` takes **three values across twelve backbones** (256/196/49), so
  most of every comparison against it was tied and resolved by dictionary
  order. Sixteen board vectors carry a genuine tie as well.

  It is not noise, it is *inflation* — an arbitrary order inside a tied block
  still counts as agreement. Corrected to midranks, with the Pearson-on-ranks
  form because the `1 - 6d²/n(n²-1)` shortcut is only Spearman when nothing is
  tied:

  | quoted | was | midranked, 2026-09-13 |
  | --- | --- | --- |
  | tokens / `generic_segmentation` | +0.958 | **+0.878** |
  | tokens / `surface_normal` | +0.867 | **+0.817** |
  | tokens / `depth` | +0.818 | **+0.687** |

  (Those are the twelve-backbone, cropped-board values the fix corrected; the
  current ones — +0.935, +0.808 and +0.767 — are in the resolution entry
  below, and `analyse_board_correlates.py` prints them.)

  **What did not move: every published board-*pair* number**, all seventeen
  re-checked, maximum change 0.004 and that is rounding. So the two-cluster
  structure, the CUB and scene readings and the instance-segmentation
  neighbours are untouched — the ties happen not to fall in the pairs anyone
  quotes. The resolution *control* is untouched for a stronger reason: it is
  measured scores at two grid sizes, not a correlation, so the load-bearing
  half of that finding never depended on this.

  **The tests it had passed all along**, because not one of them contained a
  tie. Four now do.

- **A dense board's *fit* tracks its feature grid, which is what makes the
  flag's advice sound** (2026-09-13, `--section fit`).
  `analyse_training_diagnostics.py` tells a reader to check the grid before
  reading a flagged `train_loss` as underfitting. That was asserted from one
  example. Measured over the eleven boards whose head reads one vector per
  patch: **rho(tokens, train_loss) is negative on 11 of 11**, mean **−0.681**,
  and the worst-fitting backbone holds the coarsest grid on **10 of 11**. On
  the corrected twelve-board corpus (23c) it is negative on **12 of 12**, mean
  **−0.717**, worst fit on the coarsest grid on **11 of 12**.

  A coarser grid leaves less to fit with, so it fits worse — which is why a
  high `train_loss` on a 7x7 backbone is the expected reading rather than
  evidence of a failed run.

  The exception is `orientation`, where `siglip_vitb16` fits worst at 196
  tokens. That board is already on record as the ill-conditioned one whose
  bottom rows are not separable, so it is the board least able to support a
  claim about its own ordering — consistent rather than surprising.

  **This ranks nothing.** It is a statement about fits, and a head that fits
  its training data better has still said nothing about a representation.

  **Re-read on the seed sweeps (22b), the two halves behave differently.** The
  sign holds on **60 of 60** board-seeds over the twelve boards (rho −0.917 to
  −0.373 on the corrected boards, 23b). The worst-fit count does not: it is
  **11 of 12** on the corpus (seed 0) and **9 to 12 of 12** on the other seeds
  (8 to 9 on the cropped ones, where 11 was the top of its range). The worst
  single row is one row and moves with the seed; the direction is a property
  of the board. Quote the sign.

- **Quote `orientation` to two decimals, and treat its bottom two rows as
  tied** (2026-09-01). Re-running the five low-level boards to add their
  ceilings gave a reproducibility measurement for free: four came back at
  **~1e-7 relative**, and `orientation` at **1e-3** — a thousand times worse.

  | probe | max relative drift over 12 backbones |
  | --- | --- |
  | `corner` | 3.1e-07 |
  | `edge` | 9.4e-07 |
  | `keypoints2d` | 1.5e-06 |
  | `occlusion_edge` | 1.0e-05 |
  | **`orientation`** | **1.8e-03** |

  In degrees: max drift **0.0210**, median **0.0051**. The smallest adjacent gap
  on that board is **0.0048** — `clip_vitb32` 29.9626 against `resnet50`
  29.9675 — which is *below the median drift*. **Those two rows are not
  separable**, and a claim that either beats the other is noise. Every other
  adjacent gap is at least 0.0676, more than three times the worst drift, so the
  rest of the board is solid and the published ordering did not change.

  **On the corrected board (23a) the headline holds on different evidence.**
  The bottom two rows are now `resnet50` (30.22) and `clip_vitb32` (29.94), and
  no adjacent gap is below the drift — the smallest is 0.098 degrees,
  `clip_vitb32` against `siglip_vitb16`, nearly five times the worst drift. But
  the seed sweep calls that bottom pair **tied** (t = +1.69 at five seeds; 11
  of the board's 12 pairs are ordered), so treat the bottom two rows as tied
  because a re-fit cannot order them, not because a re-run moves them.

  **The cause is the metric, not the probe.** Features come from cache and are
  byte-identical and the head is seeded; what differs is float-level
  non-determinism in training, which the other four probes also show — at 1e-7.
  `orientation_error` is a coherence-weighted `acos` of a cosine similarity, and
  `acos` has infinite derivative at its endpoints, the same ill-conditioning
  `OrientationTask._loss_eps` exists to keep out of the *loss*. The metric needs
  no gradient and so carries no such guard, and amplifies the same 1e-7 weight
  difference into 1e-4 degrees.

  This is `detection`'s lesson by a different mechanism: there a *discrete*
  metric made non-determinism visible, here an *ill-conditioned* one amplifies
  it. **Check a gap against the drift before reading a rank off a board.**

- **Feature resolution is the strongest correlate of every dense board, and on
  the two boards where that mattered it explains under a quarter of the gap**
  (the resolution control, 2026-08-21).
  [`results/controls/resolution.jsonl`](results/controls/resolution.jsonl) is
  the measurement; that directory's README is the write-up.

  The confound was real and this file was built without noticing it. Tokens
  correlate **+0.935** with `generic_segmentation`, **+0.808** with
  `surface_normal`, **+0.767** with `depth` — the strongest structural
  correlate on nine of the twelve boards whose head reads one vector per patch,
  where width reaches only −0.07 to −0.40 and in the *opposite* direction.
  (Corrected corpus, 23c. At twelve backbones and before 2026-09-13's tie fix
  they read +0.958, +0.867 and +0.818; after it, +0.878, +0.817 and +0.687.)

  **Three boards are exceptions**, each ranking by pretraining scale instead:
  `semantic_segmentation` (pretraining +0.673 against tokens' +0.494),
  `detection` (+0.761 against +0.550) and `scene_parsing` (+0.692 against
  +0.647). The first two were exceptions from the start; `scene_parsing`
  shipped later and 22b called it marginal at four of five seeds, but on the
  re-fitted sweeps (23b) all three are exceptions on every seed and the other
  nine boards rank by tokens on every seed. And **the only backbones
  carrying 256 tokens are the two DINOv2s**, so grid size, the DINOv2 objective
  and LVD-142M pretraining were one variable. No dense board could say which of
  the three it had ranked.

  `dinov2_vitb14_196` separates them: the same weights and the same hub ref at
  196px, whose 14x14 grid matches every ViT-B/16 in the corpus.

  | board | 256 tok | 196 tok | change | rel |
  | --- | --- | --- | --- | --- |
  | `generic_segmentation` | 0.7556 | 0.7407 | -0.0149 | 2.0% |
  | `depth` | 0.7851 | 0.7791 | -0.0060 | 0.8% |
  | `surface_normal` (deg, lower better) | 30.1143 | 30.6556 | +0.5413 | 1.8% |
  | `edge` | 0.4481 | 0.4363 | -0.0119 | 2.6% |
  | `corner` | 0.6526 | 0.6349 | -0.0178 | 2.7% |

  **Matching the grid costs under 3% on every board**, and DINOv2-B keeps its
  lead over the entire ViT-B/16 pack on both boards it led — 0.7407 against
  `dino_vitb16`'s 0.6838, and 0.7791 against `mae_vitb16`'s 0.6945. Resolution
  accounts for **21%** of the `generic_segmentation` lead and **7%** of the
  `depth` one; between 79% and 93% survives.

  **The 21% became 30% on 2026-09-16 without anything being re-measured**, and
  the reason is the rule about counts one bullet up: it is a fraction *of a
  lead over the best rival*, so it moves when the corpus gains a better rival.
  `dino_vitb8` is a fine-grid non-DINOv2 and takes second place on
  `generic_segmentation` at 0.7064, against `dino_vitb16`'s 0.6838 — a nearer
  rival, a smaller denominator, the same numerator. `depth` is unchanged at 7%
  because `mae_vitb16` still leads the rivals there. Quote the *property* — a
  real but minority share — rather than either number.

  > **22c: DINOv2-B does not lead `generic_segmentation` once its rivals are
  > measured on the same frame.** Every ViT-B/16 rival and `dino_vitb8` are
  > timm rows, double-cropped on the published board; without that crop
  > `dino_vitb8` reads **0.7623** against DINOv2-B's unaffected 0.7556, and
  > `dino_vitb16` 0.7081. So the "lead" this paragraph apportions is negative
  > against one rival and about a third its published size against the other.
  > The control at 196px is unaffected (DINOv2's own transform is a no-op), so
  > "matching the grid costs under 3%" stands; the share-of-a-lead figures do
  > not. **23a made that the published board**: `dino_vitb8` leads
  > `generic_segmentation`, and `depth` is the one remaining DINOv2-B lead,
  > 6.5% of it explained by the grid against `mae_vitb16`'s corrected 0.6930.

  **The confound was narrower than it first looked, and saying so is half the
  finding.** On `surface_normal`, `edge` and `corner` DINOv2-B never led at all
  — `mae_vitb16` is ahead on all three — so there was no lead for resolution to
  explain. A first reading of the correlation table treated all five as
  confounded. Check who actually leads a board before explaining their lead.

  **Two limits travel with the number.** The control spans 256 to 196 tokens,
  about 1.3x, while the corpus correlation spans 49 to 256, about 5x — so it
  bounds the slope where the DINOv2-versus-ViT-B/16 comparison lives and says
  nothing about the 49-token backbones, where `clip_vitb32` (0.6019) against
  `clip_vitb16` (0.6787) suggests the large jumps are. And 196px is slightly
  off DINOv2's training resolution, so read a drop as "resolution or
  distribution", not resolution alone.

  **It is one-sided because nothing else here can be raised.** DINOv2
  interpolates its position embeddings inside its own forward pass, so 196px is
  its intended use. open_clip does not interpolate at all
  (`RuntimeError: tensor a (257) must match tensor b (197)`) and timm needs
  `dynamic_img_size` (`Input height (256) doesn't match model (224)`), so no
  ViT-B/16 in this corpus can be given a 16x16 grid without changing the model.

  **The oracle gate corroborates the mechanism without using a backbone at
  all** (2026-09-01), which is worth having because every number above comes
  from one. `DenseTrainingTask.evaluate_oracle` pools a target to a feature grid
  and scores the reconstruction, so it measures how much of a *target* survives
  a grid with no weights involved. Over the pinned 600 frames, going from a
  16x16 grid to a ResNet's 7x7: `corner` 0.8316 → 0.6685, `keypoints2d` 0.6976 →
  0.4728, `edge` 0.6336 → 0.4977, `occlusion_edge` 0.5301 → 0.4336. The dense
  targets really do lose a fifth to a third of themselves to a coarse grid, and
  that is a fact about the targets rather than about DINOv2.

  It does **not** widen the control's claim. The control's point is that
  matching the grid costs under 3% between 256 and 196 tokens; this says the
  much larger 256-to-49 drop the corpus correlation spans has real headroom
  behind it, which is the same "says nothing about the 49-token backbones"
  caveat from the other side. Do not read an oracle drop as a predicted score
  drop: it bounds what is available, not what a backbone recovers — `corner`
  reaches 80% of its oracle and `keypoints2d` 41%.

- **The other side of that control now exists: the grid effect is real and
  large, and a LINEAR head cannot see it** (`dino_vitb8`, 2026-09-16, 17 corpus
  cells and 7 control cells;
  `scripts/analyse_board_correlates.py` reproduces the correlations and the
  corpus carries the pair). The entry above ends "it is one-sided because
  nothing else here can be raised". `dino_vitb8` is what raises the other side:
  `vit_base_patch8_224.dino`, the same objective, pretraining set, width and
  depth as `dino_vitb16` at a patch of 8, so **784 tokens against 196** — the
  finest grid in the corpus and the only fine one that is not a DINOv2.

  > **Largely retracted by 22c: the boards measured here were double-cropped,
  > and the finest grid paid most for it.** Both rows are timm ViTs, so both
  > saw the central 90% of each frame; at a patch of 8 the ~11px
  > misregistration spans more than a patch. Without the second crop, under the
  > published flags (`results/controls/crop_control.jsonl`):
  >
  > | board | B/8 − B/16, published | without the second crop |
  > | --- | --- | --- |
  > | `correspondence` | +0.2861 | **+0.3787** |
  > | `generic_segmentation` | +0.0227 | **+0.0541** |
  > | `edge` | +0.0007 | **+0.0985** |
  > | `depth` | +0.0002 | +0.0064 |
  >
  > So on `edge` the linear board **does** see the grid, by about 140x what was
  > published, and `dino_vitb8` leads it. The "mechanism" below falls with it:
  > the ceilings are untouched (computed from the target alone; 0.7409 and
  > 0.6106 reproduce), but the share a linear head recovers on `edge` is
  > **86.0% at B/8 and 88.2% at B/16**, not 65.1% against 78.9%. The DPT
  > control's timm rows were double-cropped too, so its linear-versus-DPT
  > contrast is not clean either. What survives: a finer grid raises the
  > ceiling, and `depth` stays insensitive to it. The other boards in this
  > table were not re-run and should not be quoted.
  >
  > **23a re-ran every board, and 23c re-read this entry against it.** On the
  > corrected corpus `dino_vitb8` is above `dino_vitb16` on **16 of 20 boards**
  > (below only on `instance_segmentation`, `similarity`, `detection` and
  > `fine_grained_classification`), and on every low-level board: `edge`
  > +0.0985, `corner` +0.0864, `orientation` 3.86 degrees, and marginally
  > `occlusion_edge` +0.0066 and `keypoints2d` +0.0029. Over the ten ViTs the
  > linear token correlation on the five low-level boards averages **+0.440**,
  > not +0.388. Tokens are the strongest structural correlate on **9 of the 12**
  > grid-reading boards, the exceptions being the three pretraining boards
  > named in the entry above — `keypoints2d` is no longer one (tokens +0.658,
  > pretraining −0.402). **Everything below this note is the cropped-board
  > reading, kept as history**: its tables, its "8 of the 11", and its
  > conclusion that the linear board is blind to the grid. The DPT control has
  > not been re-run full-frame, so how much more a decoder sees is open.

  **A 4x finer grid, with everything else held fixed, buys almost nothing on
  most dense boards, and costs on six.**

  | board | B/8 (784) | B/16 (196) | change |
  | --- | --- | --- | --- |
  | `correspondence` | 0.6427 | 0.3566 | **+0.2861** |
  | `generic_segmentation` | 0.7064 | 0.6838 | +0.0227 |
  | `corner` | 0.6707 | 0.6657 | +0.0050 |
  | `edge` | 0.4825 | 0.4817 | +0.0007 |
  | `occlusion_edge` | 0.2868 | 0.2928 | **-0.0060** |
  | `semantic_segmentation` | 0.4975 | 0.5063 | **-0.0088** |
  | `detection` | 0.1471 | 0.1657 | **-0.0186** |
  | `keypoints2d` | 0.2567 | 0.2850 | **-0.0283** |

  Above its sibling on 11 boards of 17, below on 6.

  **`correspondence` is the exception that shows what a real grid effect looks
  like**: +0.2861 and straight to first place. That board's floor *is* the grid
  — a match can only land on a patch centre — so it is the one place resolution
  is the mechanism rather than a correlate. Everything else moves by a
  rounding error or the wrong way.

  **The ceilings say why, and they are the mechanism.** A ceiling is computed
  from the target and the grid with no weights involved, so it must rise with
  resolution, and it does — every time. What falls, every time, is the share a
  linear head recovers:

  | probe | ceiling B/8 | ceiling B/16 | recovered B/8 | recovered B/16 |
  | --- | --- | --- | --- | --- |
  | `edge` | 0.7409 | 0.6106 | 65.1% | **78.9%** |
  | `corner` | 0.9253 | 0.8053 | 72.5% | **82.7%** |
  | `keypoints2d` | 0.8273 | 0.6674 | 31.0% | **42.7%** |
  | `occlusion_edge` | 0.5943 | 0.5150 | 48.3% | **56.9%** |
  | `orientation` (deg, lower better) | 6.6019 | 12.1822 | 31.9% | **56.8%** |

  **Five of five.** More signal is made available and a linear head extracts a
  smaller fraction of it, netting out to roughly zero. **That is a fact about
  what one affine map per patch can use, not about what the representation
  contains** — and the DPT control below proves the distinction rather than
  merely asserting it.

  **The DPT control settles what the linear boards could not, and it reverses
  the obvious reading** (`results/controls/dpt_head.jsonl`, 5 cells added). The
  first draft of this entry concluded "the resolution correlation is largely
  not causal". That was wrong, and the same five probes with a DPT head say so:

  | probe | linear, B/8 − B/16 | DPT, B/8 − B/16 |
  | --- | --- | --- |
  | `edge` | +0.0007 | **+0.1365** |
  | `corner` | +0.0050 | **+0.0933** |
  | `keypoints2d` | −0.0283 | **+0.1520** |
  | `occlusion_edge` | −0.0060 | **+0.0237** |
  | `orientation` (deg) | +0.7117 | **+2.9567** |

  **A finer grid helps 3 of 5 with a linear head and 5 of 5 with a DPT one**,
  by one to two orders of magnitude more. And the DPT head sits at **88-97% of
  the ceiling on `edge`, `corner` and `keypoints2d` at both grids** — so as the
  ceiling rises, its score rises with it, which is exactly what the linear head
  fails to do.

  **And the head decides who leads.** Under a DPT head `dino_vitb8` takes
  first place on `edge` (from `mae_vitb16`) and on `keypoints2d` (from
  `dino_vitb16`) — two boards where its *linear* row is second and fifth of
  thirteen. Its DPT-to-oracle ratios are 97.3% and 88.3%, against 65.1% and
  31.0% for the linear row on the same features. Nothing about the
  representation changed between those two readings.

  **The sibling pair is n=2, and the same claim holds over all ten ViTs**
  (2026-09-16, `scripts/analyse_dpt_control.py --group vit --grid`; no new
  record, the DPT control's ViT group and the corpus both already carried it).
  Correlate token count against each board twice -- once with the linear score
  the corpus publishes and once with the DPT score on the same features -- and
  the grid correlation is **stronger under the DPT head on 4 of 5 probes**:

  | probe | linear rho | DPT rho | change |
  | --- | --- | --- | --- |
  | `edge` | +0.322 | **+0.555** | +0.233 |
  | `keypoints2d` | +0.096 | **+0.775** | +0.679 |
  | `occlusion_edge` | +0.480 | **+0.843** | +0.363 |
  | `corner` | +0.665 | +0.665 | +0.000 |
  | `orientation` | +0.377 | **+0.665** | +0.288 |
  | **mean** | **+0.388** | **+0.701** | **+0.313** |

  Ten ViT-B/16-class backbones spanning 49, 196, 256 and 784 tokens, four
  training objectives and two patch sizes -- so this is not the sibling pair
  restated, and the direction is the pair's. `keypoints2d` is the case the
  linear boards make look settled: **+0.096 published, +0.775 with a decoder**,
  which is the difference between "this board does not rank by resolution" and
  "this board ranks by resolution and its head cannot read it".

  **And the effect sits exactly where the linear head recovers least**, which
  is the mechanism rather than a second observation. Average each probe's
  linear score as a share of its own oracle over the ten, and that share runs
  **opposite** to how much the correlation moves: Spearman **-0.900** over the
  five probes.

  | probe | linear recovers | rho change |
  | --- | --- | --- |
  | `corner` | 77.6% | +0.000 |
  | `edge` | 73.0% | +0.233 |
  | `occlusion_edge` | 51.8% | +0.363 |
  | `orientation` | 49.8% | +0.288 |
  | `keypoints2d` | 35.5% | +0.679 |

  `corner` is the control inside the control: its linear head already recovers
  77.6% of what the grid makes available, so there is little for a decoder to
  uncover and the correlation does not move **at all** (+0.000). `keypoints2d`
  recovers 35.5% and moves most. **n=5 probes**, so this is a mechanism that
  fits rather than one that is established -- but it is the mechanism the
  sibling pair's ceilings predicted, arrived at from ten backbones instead of
  two.

  So the resolution correlation **is** causal about what the representation
  makes available. It is **not actionable through the readout VisBench
  reports**: one affine map per patch extracts a falling share of a growing
  target, and the two cancel. The corpus note warned that grid size, the DINOv2
  objective and LVD-142M moved together; separating them shows the grid half is
  real and that the linear board is blind to it.

  **What to say, then.** Tokens remains the strongest structural correlate on
  **8 of the 11** grid-reading boards, against 9 of 11 at n=12. A finer grid
  genuinely buys recoverable signal — and **quoting a linear board as evidence
  that it does not is the mistake this entry was first written to make**. It is
  the sharpest case yet of the DPT control's standing lesson that a head is not
  a neutral magnifying glass: here the head decides not just the ordering but
  whether an effect is visible at all.

  **The new exception is marginal and must not be over-read.** `keypoints2d`
  joins `detection` and `semantic_segmentation` as a board whose strongest
  correlate is not tokens, at |−0.509| for pretraining against |+0.470| for
  tokens — a gap of 0.039 at n=13, and the pretraining correlation is
  *negative*. Treat it as a tie, not a third documented exception.

  **n=13, and one pair.** Every coefficient here still has wide error bars, and
  the controlled half rests on a single sibling pair. It is one pair more than
  the corpus had yesterday, and the direction it points is not the one the
  correlation predicted.

  **The control is deliberately not in the corpus**, though it passes
  `comparability_key` against every board it ran on — the five records land in
  the *identical* group. The corpus answers "what does this backbone score",
  and every row in it is a model somebody might choose; a control answers "what
  happens when one thing changes". Mixing them makes a board answer two
  questions, which is the same reason the schema never ranks across `finetune`.

- **The `depth` board is not ranking backbones by metric accuracy — discarding
  scale entirely leaves the ranking unchanged** (the relative-depth control,
  2026-09-04).
  [`results/controls/relative_depth.jsonl`](results/controls/relative_depth.jsonl)
  is the measurement; `results/controls/README.md` is the write-up.

  A readout that predicts a *unitless score* per pixel and is scored only by
  how often a sampled point pair is **ordered** correctly — no scale, no shift,
  neither supervised nor scored — was run on the same NYUv2 frames, crop and
  validity rule `probe_depth` reads.

  | backbone | ordinal | `depth` d1 |
  | --- | --- | --- |
  | `dinov2_vitb14` | 0.8466 | 0.7851 |
  | `dinov2_vits14` | 0.8407 | 0.7652 |
  | `mae_vitb16` | 0.8400 | 0.6945 |
  | `clip_vitb16` | 0.7757 | 0.6321 |
  | `resnet50` | 0.7523 | 0.5395 |

  (`mae_vitb16` and `resnet50` are timm columns, so both readouts saw the
  cropped frame for those two rows; the corrected `depth` cells, 0.6930 and
  0.5380, keep the same order.)

  **Spearman between the two readouts is +1.000.** So whatever separates these
  five on the depth board survives the removal of every metric quantity: the
  board is ranking them by **ordering plus feature resolution**, and its delta
  accuracies report that in metres rather than being about metres.

  That sharpens the resolution control rather than contradicting it (tokens
  correlate +0.818 with `depth`): the part of the depth ordering that is *not*
  resolution is ordinal, not metric.

  **This is not "the depth board is wrong."** It reproduces probe3d's published
  protocol, which is the only reason its numbers compare to anything, and
  metric depth is the question that protocol asks. The claim is about what the
  *ranking* is sensitive to, which is a different thing.

  **The control exists because the probe was rejected.** Identical ordering at
  38% of the spread (0.0943 against 0.2456), with `dinov2_vits14` and
  `mae_vitb16` landing **0.0007** apart where `depth` separates them by 0.0707.
  A readout that cannot separate two backbones the shipped one separates by a
  hundredfold has not earned a board. **n=5**, and the four shared `depth`
  numbers re-ran to ~1e-6 of the corpus, so the comparison is against published
  values.

- **The dense boards understate a CNN by more than they understate a ViT, and
  the reason is which stage a linear head reads rather than anything about the
  representation** (the DPT control, widened 2026-09-04).
  [`results/controls/dpt_head_cnn.jsonl`](results/controls/dpt_head_cnn.jsonl)
  is the measurement; `results/controls/README.md` is the write-up.

  Every dense board in the corpus is a linear head on a backbone's **last**
  feature map. For a ViT that is the whole story — all twelve blocks share one
  grid, so nothing finer was computed and discarded. For a CNN it is not: a
  ResNet's stage-1 map is **56x56** and exists in the same forward pass as the
  7x7 stage-4 map the board reads.

  Handing a DPT head all four stages instead is worth far more to a CNN than
  four blocks are worth to a ViT:

  | | DPT gain over the linear score |
  | --- | --- |
  | nine ViTs, `2 5 8 11` | 1.08x - 1.31x |
  | three CNNs, own last four stages | **1.17x - 2.80x** |

  `keypoints2d` on `resnet18` goes 0.1659 to 0.4648. (All three CNNs are timm
  columns, so both halves of this control saw the cropped frame; it compares
  heads on identical inputs and has not been re-run full-frame.) That is not a claim that
  CNN features are better than the board says in some absolute sense — the
  board's protocol is the published one and every backbone is read the same way.
  It is a claim about **what a cross-architecture dense comparison is
  measuring**: for a ViT the linear number is close to all the spatial detail
  the backbone has, and for a CNN it is a deliberate discard.

  **Do not "fix" this by giving the boards a DPT head.** Three of the five CNN
  boards change leader under one, and two *invert* (`convnext_base` first to
  last on `corner` and `orientation`, rho -1.000), so a DPT board would be a
  different ranking rather than a better-resolved one — and it would be a
  different comparability group from every published VisBench number. The point
  is the caveat, not a replacement protocol.

  **n=3 CNNs**, so two of those rho values are one swap each, and the gains are
  the more solid half of this finding.

- **`mae_vitb16` is first on two of the twenty boards and last on five, and
  this is the corpus finally demonstrating what the taxonomy claims** (10b,
  2026-08-14; **counts re-read off the board at twelve backbones, 10e**; scene
  board added 2026-08-28, `orientation` and `fine_grained_classification`
  boards 2026-08-28; counts brought current and this file placed under the
  guard, 22a; **five firsts became three at 23a**, see below).

  **23a took two of its firsts, and one of them was solid.** Without the
  double crop `dino_vitb8` leads `edge` (0.6373 against MAE's 0.5631) and
  `orientation` (14.80° against 15.42°). MAE keeps `occlusion_edge`,
  `relative_pose` and `surface_normal`, and its five lasts are unchanged.
  **Re-fitted by 23b, all three remaining firsts are solid** (`occlusion_edge`
  t = +4.07, `relative_pose` +27.7, `surface_normal` +153) and four of the five
  lasts hold (`vehicle_classification` tied at +2.76). The paragraph that
  follows is 22a's audit of the *cropped* board, kept as history.

  **Only three of those five firsts survive a re-fit** (22a,
  `scripts/analyse_placements.py`). `orientation`, `relative_pose` and
  `surface_normal` are solidly led; **`edge` is a coin flip** — MAE is ahead of
  `dino_vitb8` by **t = +0.11** over five shared seeds — and `occlusion_edge`
  is tied at +2.15 against a 2.776 critical value. Four of the five lasts hold,
  `vehicle_classification` being tied at +1.72. So the *shape* of this entry is
  intact and its arithmetic is weaker than it reads: **a count of first places
  weighs a coin flip the same as a twenty-sigma lead.** Quote the pattern, and
  quote a specific lead only with its verdict.

  **The counts in the sentences below are the twelve-backbone ones and are kept
  as history**: six firsts and four lasts over seventeen boards, at twelve
  backbones. `dino_vitb8` then took `corner` and `correspondence` off it,
  leaving four, `relative_pose` gave one back, and `vehicle_classification`
  (21a) added a fifth last. The pattern the entry is
  about survives every one of those moves, which is the point of it; the
  numbers are what `tests/test_docs_counts.py` now recomputes rather than
  trusts. Read
  this before quoting any board. MAE led edge (0.4982), corner (0.6669),
  correspondence (0.3577), occlusion edges (0.3273), surface normals
  (27.52° mean) and **orientation** (18.82° error) — and comes **last** on
  classification (0.9582), retrieval
  (0.1883), mid-level similarity (0.6897) and **fine-grained recognition**
  (0.4696), with semantic segmentation
  (0.3350) now *eleventh* rather than last, because `sam_vitb16` scores 0.3339
  beneath it. The sixteenth board is what took its last-place count from three
  to four, and it is a semantic one, so the tier pattern is unchanged — but the
  *count* moved again without MAE's features moving, which is the standing
  warning two paragraphs down. `scene_classification`, the fourteenth board, is another semantic
  one and MAE places tenth of twelve there — same tier pattern, not a new last. It led keypoints2d too until `dino_vitb16` (0.2850) and
  `sam_vitb16` (0.2696) both passed it. **A count over a corpus is a fact about
  that corpus, not about the backbone**: both of those counts moved without
  MAE's features changing, which is why they are re-read off `LEADERBOARD.md`
  rather than carried forward as prose. No other backbone here is simultaneously best and worst — though see
  the `dino_vitb16` bullet for why that shape is not the price of low-level
  strength.

  Before 10b the boards mostly reproduced one capacity ordering (DINOv2 > CLIP >
  ResNet on nearly everything), which made the three tiers look like a
  taxonomy the numbers merely tolerated. One pixel-reconstruction backbone
  separates them outright. **"Which backbone is best" is not a well-formed
  question against this corpus**, and a summary that picks a winner is
  discarding the result.

  **MAE's retrieval 0.1869 is barely above the 0.1 chance floor and is not a
  broken run** — the obvious reading, and wrong. The check is internal to the
  corpus: the *same* features score 0.9600 top-1 under a **trained** linear
  probe. A learned projection recovers category structure that cosine
  similarity on the raw CLS token cannot, which is MAE's documented behaviour
  without fine-tuning, and a genuine extraction bug would have taken the linear
  probe down with it. **Two probes over one feature set is the cheapest
  available test of whether a shocking number is a bug**, and it needed no new
  run — both records were already in the corpus.

  **Its correspondence score is not the grid**, which is the first objection
  that board invites: 0.3998 against a `ceiling_recall@5px` of 0.4287, where
  `dinov2_vits14` scores 0.3049 against a *lower* 0.4123 (corrected corpus,
  23c; 0.3577 against 0.3932 when MAE led that board). It is second now, to
  `dino_vitb8` at 0.7697, and there the 784-token grid *is* the mechanism —
  that board's floor is the patch spacing. This is what `context_metrics` was
  for.

  **`convnext_base` is the mirror image and carries `resnet50`'s caveat.** It
  tops classification (0.9997), is third on retrieval (0.9899, behind
  `supervised_vitb16` and `sam_vitb16`) and places eighth or lower on every
  dense geometric board. It is ImageNet-1k *supervised* and
  Imagenette's classes are ImageNet-1k wnids, so those two scores are close to
  in-distribution recall rather than transfer. The probe pages name both
  backbones now, not just the ResNet.


- **`supervised_vitb16` is the corpus's first controlled experiment, and the
  split lands on the tier boundary** (10c, 2026-08-19). It is
  `vit_base_patch16_224.augreg_in1k`: the *same architecture* and the *same
  pretraining set* as `mae_vitb16`, so the only variable between those two rows
  of any board is the training objective. Every other pair of backbones here
  varies at least two things at once, which is why no earlier board could say
  what a gap belonged to.

  Supervised wins **all four high-level** boards — classification 0.9972 v
  0.9582, retrieval **0.9947 v 0.1883**, semantic segmentation 0.5791 v 0.3350,
  detection 0.1669 v 0.1296. MAE wins **all three low-level** ones and **five of
  six mid-level** ones — depth, normals (27.52° v 36.72° mean), correspondence,
  occlusion edges, generic segmentation, plus edge, keypoints2d and corner.
  Thirteen boards, one variable, five against eight.

  > **Re-read on the corrected twenty-board corpus (23c)**: all three rows of
  > this family are timm columns, so every number in this entry and the next
  > two moved at 23a, and the narrative is kept as each step measured it. The
  > split survives exactly by tier: supervised wins **7 of 9** high-level
  > boards (MAE takes `instance_segmentation` and `scene_classification`),
  > MAE wins **6 of 7** mid-level ones (supervised takes `similarity`, 0.8257
  > against 0.6787) and **all 4** low-level ones. Retrieval is still the widest
  > gap, 0.9948 against 0.1869.

  **The single crossing is mid-level similarity** (supervised 0.8202 v 0.6897),
  and it must not be rounded away — this bullet said "the winner changes exactly
  at the tier boundary" for one commit, which was wrong because it counted
  `similarity` as high-level. It is **mid-level**, and this file says two
  sections down that conflating it with high-level retrieval is the one thing
  not to do with that probe. **Count the tiers from `record.level`, not from
  which boards feel semantic.** A tidy claim about a taxonomy is exactly the
  kind that gets written before it is counted.

  A hypothesis for the crossing, untested: NIGHTS' images are Stable Diffusion
  generations prompted with ImageNet, CIFAR, Flowers-102, Food-101 and SUN397
  categories, so its 2AFC may reward category familiarity — the in-distribution
  caveat once more — rather than the resemblance the probe means to isolate.

  **`augreg_in1k`, never a 21k recipe**, and this is the whole entry: the 21k
  models are stronger and would be the more flattering number, and they move the
  pretraining data as well as the objective, which destroys the comparison. A
  fast test pins the tag against `mae_vitb16`'s so the tempting upgrade fails
  the suite rather than quietly ruining the experiment.

  **Its classification and retrieval rows carry `convnext_base`'s caveat and
  more strongly.** Imagenette's classes are ImageNet-1k wnids and this backbone
  was trained on ImageNet-1k *with labels*, so 0.9972 and 0.9947 are close to
  in-distribution recall. Do not read the retrieval gap against MAE as a
  measurement of transfer.


- **`dino_vitb16` completes an objective family, and the answer is that
  high-level structure comes from a semantic training signal rather than from
  labels** (10d, 2026-08-19). 10d took the corpus to **eleven backbones, 143
  records** — twelve and 156 once 10e's control landed — thirteen groups all
  holding every column; the merge was purely additive.
  `vit_base_patch16_224.dino` is the same architecture and the same pretraining
  set as `mae_vitb16` and `supervised_vitb16` — 12 blocks, 768 wide, patch 16,
  one prefix token, `global_pool='token'`, ImageNet-1k — so the corpus now has
  three values of one variable instead of two. What the pair could not do is
  separate **"trained with labels" from "trained toward semantics"**; DINO is
  label-free and semantic, so it sits on whichever side that distinction falls.

  **It sits with the supervised model, and the claim rests on retrieval
  alone.** `dino_vitb16` scores **0.9192** mAP against supervised 0.9947 and
  MAE **0.1883** — MAE last of twelve, DINO fifth. So a label-free objective
  that learns *categories* recovers nearly everything labels buy, while one
  that learns *pixels* recovers almost none of it, which the supervised/MAE
  pair could not tell apart because it moved both at once. Part of the residual
  supervised margin is the in-distribution caveat, since Imagenette's classes
  are ImageNet-1k wnids.

  **This bullet originally cited semantic segmentation as a second board, and
  10e's recipe control refuted that half** — see the `sam_vitb16` bullet. On
  semseg a *supervised* backbone trained under a different recipe lands within
  0.001 of MAE, so that board cannot separate objectives at all. The sentence
  was written before the control existed, read as well-supported, and was
  wrong. **Retrieval is the board that carries this result; do not re-add the
  second one.**

  **The high-level sweep is three boards and a tie.** Supervised beats DINO on
  detection by **0.0009** (0.1669 against 0.1660), which is under the ~1e-3
  spread measured on that probe, so at the three decimals detection is quoted
  to those rows are equal. Classification separates nothing either — eleven of
  twelve backbones are above 0.98. Do not report "supervised wins all four".

  > **On the corrected corpus (23c)** DINO's worst placing is eleventh of
  > thirteen (`orientation`), and of the two firsts below it keeps
  > `similarity`; `keypoints2d` went to `dino_vitb8`, its own sibling at
  > patch 8. The argument stands — one objective strong at both ends — on
  > fewer firsts.

  **DINO does not pay MAE's price at the other end, which is the second
  finding.** MAE leads five boards and is last on three; DINO's worst placing
  anywhere is **ninth of twelve**, and it takes two overall firsts —
  mid-level similarity **0.9019**, beating the 0.8701 that had stood since v0.2,
  and keypoints2d **0.2850**, taking that board off MAE — plus second on edge,
  corner and correspondence. **The high-versus-low trade-off the MAE row looks
  like it demonstrates is therefore not a law.** One objective is strong at both
  ends, and any summary drawn from the nine-backbone corpus that reads MAE's
  shape as "the price of low-level strength" is over-reading it.

  **The existing pair varies one and a half things, and this is worth stating
  rather than rounding away.** `augreg_in1k` normalises with mean/std 0.5 while
  `mae` and `dino` both use ImageNet statistics. Each checkpoint must be
  preprocessed with the statistics it was trained under — that is what
  `resolve_data_config({}, model=model)` does per model, and there is no correct
  alternative — so the supervised-against-MAE comparison carries an input
  normalisation difference alongside its objective difference. **DINO-against-
  MAE holds the normalisation fixed**, which makes it the tighter of the two.
  Pinned by a test on the resolved transform, not by a comment, since a timm
  release is free to move that metadata.

  **`deit3_base_patch16_224.fb_in1k` is the near-miss and is excluded by
  structure, not by name.** It is supervised ImageNet-1k on twelve 768-wide
  blocks with patch 16 and one prefix token — every property the family is
  pinned on — and it carries `LayerScale` where the three carry `Identity`, so
  it moves the architecture as well as the recipe. A fast test refuses any
  `deit3` entry outright.

  **What timm does *not* have, checked rather than assumed** (timm 1.0.28): no
  MoCo v3, iBOT, MSN or SimMIM at `vit_base_patch16_224`. Those need a
  checkpoint fetched outside the registry and loaded through `CustomBackbone`,
  which is a materially larger step and would have to answer how a
  non-registry backbone reaches the CLI and the corpus at all. Of the tags that
  *do* exist, only `.dino` qualifies; `.sam_in1k` is a legitimate second
  control but varies the **optimiser** rather than the objective, so it belongs
  in its own step if it is wanted.


- **A recipe control was added, and it refuted half of an already-published
  claim** (10e, 2026-08-19). `sam_vitb16` is
  `vit_base_patch16_224.sam_in1k`: the same architecture, the same pretraining
  set, the same labels and the same input normalisation as `supervised_vitb16`,
  differing only in **how it was trained to that objective** — sharpness-aware
  minimisation with light augmentation, against AugReg's AdamW with heavy
  augmentation. The corpus is **twelve backbones, 168 records** across fourteen
  boards.

  It exists to supply a denominator nothing else in this corpus had: **a gap
  between two objectives means nothing until you know how large a gap two runs
  of the *same* objective can produce.** Every other pair here differs in
  architecture, data or objective; this one differs in none of the three.

  **On semantic segmentation the recipe gap is larger than the entire objective
  spread**, which is the finding:

  | board | augreg | sam | recipe gap | objective spread | ratio |
  | --- | --- | --- | --- | --- | --- |
  | retrieval | 0.9947 | 0.9912 | 0.0034 | 0.8064 | **234x** |
  | correspondence | 0.3232 | 0.3298 | 0.0066 | 0.0345 | 5.2x |
  | depth (d1) | 0.6195 | 0.6356 | 0.0161 | 0.0750 | 4.7x |
  | similarity | 0.8202 | 0.8695 | 0.0493 | 0.2122 | 4.3x |
  | detection | 0.1669 | 0.1797 | 0.0128 | 0.0373 | 2.9x |
  | keypoints2d | 0.2573 | 0.2696 | 0.0123 | 0.0277 | 2.2x |
  | corner | 0.6204 | 0.6454 | 0.0250 | 0.0465 | 1.9x |
  | occlusion edge | 0.1996 | 0.2680 | 0.0684 | 0.1277 | 1.9x |
  | edge | 0.4420 | 0.4734 | 0.0314 | 0.0562 | 1.8x |
  | generic seg | 0.6195 | 0.6667 | 0.0472 | 0.0643 | 1.4x |
  | **semantic seg** | 0.5791 | **0.3339** | **0.2452** | 0.2441 | **1.0x** |

  **`sam_vitb16` scores 0.3339 mIoU and `mae_vitb16` scores 0.3350** — a
  *supervised* backbone with labels, landing within 0.0011 of the pixel-
  reconstruction one, and **last of twelve**. Whatever that board measures, it
  is not the training objective. Every setting was identical across all twelve
  runs (same schedule, same head, same split), so this is not a tuning
  artefact of one run.

  **What it costs and what survives.** The 10d write-up cited retrieval *and*
  semantic segmentation as the two boards showing that high-level structure
  comes from a semantic signal. Retrieval survives enormously — the objective
  effect there is 234x the recipe effect. The semseg half is dead, and it was
  already written into `CHANGELOG.md`, `CLAUDE.md` and an open pull request
  when the control landed.

  **The general rule this establishes: quote an objective gap against the
  recipe gap on the same board, not against zero.** Seven of the thirteen
  boards have objective spreads under 3x their recipe gap, so "objective X
  beats objective Y" is a weak claim on most of this corpus and a strong one on
  four boards. Nothing in a record says which, and no comparability rule can —
  the two runs are perfectly comparable, which is the point.

  **It also softens 10c's mid-level story.** `sam_vitb16` beats
  `supervised_vitb16` on ten of the thirteen boards, several substantially
  (occlusion edge 0.2680 against 0.1996, generic segmentation 0.6667 against
  0.6195, similarity 0.8695 against 0.8202, normals 34.56° against 36.72°). So
  "supervised training is weak at mid- and low-level" was partly a statement
  about the **AugReg recipe**, not about supervision.

  **The two classification rows are identical to four decimals** (0.9972 both),
  which is a saturated board rather than a duplicated checkpoint: the weights,
  cache keys and features are all distinct and a slow test pins that.

  > **Re-read on the corrected twenty-board corpus (23c).** The finding holds:
  > on `semantic_segmentation` the recipe gap is **0.2791** (0.6184 against
  > 0.3393) against an objective spread of **0.2638**, still 0.9x, and
  > `sam_vitb16` is still last of thirteen there. Retrieval is still the
  > widest ratio (208x), and the objective spread is under 3x the recipe gap
  > on **12 of the 20 boards** — the rule above is unchanged and the count is
  > the current one. `sam_vitb16` beats `supervised_vitb16` on **14 of 20**
  > (it loses on retrieval, classification, correspondence, detection,
  > `scene_parsing` and `semantic_segmentation`), so the "AugReg recipe, not
  > supervision" softening stands. The classification rows are no longer
  > identical (0.9980 against 0.9977) and the board is still saturated.


- **The semantic segmentation board is the one dense board that does not rank
  by feature resolution, and what it rewards instead is not any single
  structural variable** (2026-08-20, `scripts/analyse_board_correlates.py`).
  This closes the question 10e left open. That step showed the board cannot
  separate training objectives — a supervised backbone lands within 0.0011 of a
  pixel-reconstruction one — without saying what it *does* separate.

  Spearman of each board's ranking against feature-grid area, over the twelve
  backbones already in the corpus:

  | board | rho vs grid |
  | --- | --- |
  | generic_segmentation | **+0.958** |
  | surface_normal | +0.867 |
  | corner | +0.860 |
  | occlusion_edge | +0.853 |
  | depth | +0.818 |
  | edge | +0.734 |
  | **semantic_segmentation** | **+0.545** |

  And the +0.545 is carried by DINOv2, which has both the finest grid and the
  largest pretraining corpus: **drop those two rows and it falls to +0.212**;
  hold the pretraining data fixed (the eight IN1k backbones) and it is **exactly
  0.000**. Width explains nothing anywhere on this board (-0.035).

  **The control was already in the corpus, which is the part worth copying.**
  `generic_segmentation` runs on the *same 1449 VOC images* at the same
  resolution with the same linear head and the same schedule; the only thing
  that differs is whether the target has 2 classes or 21. Grid +0.958 against
  +0.545, pretraining size +0.238 against +0.615. Same pixels, same probe,
  opposite behaviour — so this is a property of **what the target asks for**,
  not of the dataset, the head or the protocol. No new run was needed to
  establish it.

  **What it tracks is weak and must be quoted as weak.** Pretraining corpus
  size is the best single correlate at **+0.615**, the highest of all thirteen
  boards, robust to the WebLI size assumption (+0.615 to +0.650) and to
  dropping DINOv2 (+0.539). But within the six *identical* ViT-B/16s — same
  shape, same width, same 196 tokens — it is only +0.314, and the spread there
  is **0.3207 mIoU** (clip_vitb16 0.6546 down to sam_vitb16 0.3339), larger
  than the spread across all four CNNs. Most of this board's variance is not
  architectural at all.

  **Nothing published needs retracting**: every run used identical settings, so
  the rankings are comparable and the corpus is unaffected. What changes is the
  *reading* — do not present this board as evidence about a training objective,
  and do not assume a dense board ranks by resolution because the other six do.
  **n=12, so these coefficients have wide error bars and the properties are
  correlated with each other.** It is a lead sized for the corpus, not a proof;
  `--drop` exists so the next person can check which conclusions survive.

  ---

  **Every coefficient above is superseded** (2026-09-14). They were computed
  against a thirteen-board corpus before the 2026-09-13 tie fix, and both moved
  them; the entry is kept as written because it is dated, and this is what the
  same commands return now. `docs/probes/high-level/semantic_segmentation.md`
  carries the current reading.

  | quoted above | was | now |
  | --- | --- | --- |
  | grid / `semantic_segmentation` | +0.545 | **+0.496** |
  | grid / `generic_segmentation` | +0.958 | **+0.878** |
  | grid, dropping both DINOv2 | +0.212 | **+0.071** |
  | grid, pretraining held fixed | 0.000 | **0.000** |
  | pretraining / `semantic_segmentation` | +0.615 | **+0.689** |
  | pretraining / `generic_segmentation` | +0.238 | **+0.247** |
  | pretraining, within the six ViT-B/16 | +0.314 | **+0.541** |

  The "held fixed" row is the one number above that never moved then. Its
  *group* is misdescribed, though: the IN1k backbones numbered **seven**, not
  eight, when the entry was written — a miscount in the prose, not in the
  measurement.

  **The finding survives; two of the sentences carrying it do not.** The claim
  is and was that this board does not rank by feature resolution, and the
  strongest evidence for it got *stronger* — dropping DINOv2 now leaves +0.071
  rather than +0.212, and holding the pretraining data fixed still leaves
  exactly 0.000. The board's 0.3207 mIoU spread across six architecturally
  identical ViT-B/16s is unchanged.

  **What does not survive is "the one dense board" and "the highest of all
  thirteen boards", and they fail in different ways.** `detection` is now a
  second exception among the eleven grid-reading boards (pretraining +0.752
  against grid +0.649), so the count was overtaken by a corpus that grew.
  The superlative was overtaken the same way — +0.689 is *third* of seventeen,
  behind `scene_classification` (+0.858) and `detection` (+0.752) (those three
  are the twelve-backbone values; at thirteen they are +0.707, +0.811 and
  +0.761, and the ordering is unchanged) — and it was
  also the wrong shape of claim to make: **a coefficient's rank among boards is
  a fact about which boards happen to be in the corpus.** The durable statement
  is which property wins *on this board*, which no later board can change.

  **And "low grid coefficient" was never the right test, which the wider corpus
  makes visible.** `keypoints2d` (+0.481) and `orientation` (+0.511) now sit
  either side of this board's +0.496 and are grid-ranked, because on them
  nothing else comes close. The discriminating question is whether some other
  property *beats* the grid, not whether the grid coefficient is small.

  > **Re-read on the corrected thirteen-backbone corpus (23c), and the
  > strongest piece of evidence is weaker than the paragraphs above say.** The
  > headline holds — pretraining scale **+0.673** beats grid **+0.494** on this
  > board, while `generic_segmentation` on the same images reads grid
  > **+0.935** against pretraining +0.088. But the two subset checks moved:
  > dropping both DINOv2 rows leaves grid at **+0.240** (not +0.071), and
  > holding the pretraining data fixed is **no longer 0.000** — `dino_vitb8`
  > (15a) made the IN1k group eight backbones, and among them grid reads
  > **+0.300**, so within one pretraining set the finer grids do score a
  > little higher. Pretraining within the six ViT-B/16s is unchanged at +0.541
  > and their spread is **0.3153** mIoU (`clip_vitb16` down to `sam_vitb16`).
  > The superlative moved again too — +0.673 is now fifth of twenty — which is
  > the rule above restated by the data. `keypoints2d` and `orientation` now
  > read grid +0.658 each.


- **The high-level tier is two clusters, not one — and the tier-mean test flips
  sign with the corpus, so read the clusters, not the mean** (2026-08-20,
  updated 2026-08-28, `analyse_board_correlates.py --section agreement`).

  > **Read the split control before quoting a cluster as a property of a
  > *task*** (2026-09-09, `results/controls/detection_split.jsonl`).
  > `detection` is a member of the localised cluster below, and moving it onto
  > another VOC split list — same probe, same head, same metric — takes it into
  > the *mid-level geometry* cluster: `occlusion_edge` +0.965, mean +0.784
  > against mid-level and +0.018 against high. So a cluster here is a property
  > of these boards **as configured**, not of the tasks in the abstract. The
  > two-cluster *structure* is unaffected and so is mid/low coherence; what is
  > contingent is which side a given board falls on.

  The taxonomy's claim, tested as "probes within a tier agree with each other
  more than probes across tiers":

  | | n=9, 13 boards | n=12, 13 boards | n=12, 14 boards | n=12, 15 boards | n=12, 16 boards | n=13, 20 boards, corrected (23c) | n=14, 20 boards (24b) |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | within low_level | +0.761 | +0.825 | +0.825 | +0.839 | +0.839 | +0.933 | **+0.922** |
  | within mid_level | +0.666 | +0.666 | +0.666 | +0.666 | +0.666 | +0.695 | **+0.684** |
  | within high_level | +0.497 | +0.296 | +0.297 | +0.297 | +0.373 | +0.380 | **+0.333** |
  | across tiers | +0.340 | +0.304 | +0.265 | +0.266 | +0.276 | +0.310 | **+0.294** |

  On the corrected corpus every within-tier mean clears the cross-tier one,
  and the low-level tier is tighter than it has ever read (+0.933): the double
  crop was blurring the boards that need registration most. The fourteenth
  column (24b) lowers every mean slightly and the high-level one most
  (+0.380 → +0.333), through the localised cluster loosening — see its entry,
  where about half of that is shown to be a fitting artefact.

  At nine backbones every within-tier mean cleared the cross-tier mean. At
  twelve it did not — high-level landed below. Adding `scene_classification` as
  the fourteenth board moved it marginally back above, and **the within-high
  mean barely changed** (+0.296 → +0.297): what moved was the *cross-tier*
  mean, dragged down because the image-level high-level boards disagree sharply
  with the low-level tier — the most negative pair in the corpus is now
  `orientation` / `scene_classification` at **−0.51**. The fifteenth board,
  `orientation`, then *tightened* the low-level tier (+0.825 → +0.839): despite
  a target that is near-independent of every other probe's per pixel (it is a
  phase, `|r|` under 0.09 with `edge` and `corner`), its board ranks backbones
  almost exactly like `keypoints2d` (+0.95), `corner` (+0.82) and `edge`
  (+0.79). Mid-level is identical to three decimals across all four columns.

  The sixteenth board, `fine_grained_classification`, lifted the within-high
  mean the most any single board has (+0.297 → +0.373) and left the other two
  tiers unmoved to three decimals. That is not the high-level tier becoming
  coherent: it is a sixth board joining the *larger* of its two clusters, which
  raises the mean of a set that is still bimodal.

  So the sign of "high-level mean minus cross-tier mean" is within noise and
  has been on both sides. **The stable finding is the shape**: high-level is not
  one loose tier, it is two tight clusters that ignore each other; low-level is
  one cluster and neither `orientation` nor the CUB board changed that.

  | pair | rho |
  | --- | --- |
  | detection / fine_grained_classification | **+0.832** |
  | detection / semantic_segmentation | **+0.797** |
  | classification / retrieval | **+0.769** |
  | detection / scene_classification | **+0.720** |
  | fine_grained_classification / scene_classification | +0.671 |
  | fine_grained_classification / semantic_segmentation | +0.643 |
  | scene_classification / semantic_segmentation | +0.524 |
  | classification / fine_grained_classification | +0.322 |
  | classification / scene_classification | +0.161 |
  | classification / detection | +0.140 |
  | classification / semantic_segmentation | +0.140 |
  | fine_grained_classification / retrieval | +0.112 |
  | detection / retrieval | -0.035 |
  | retrieval / semantic_segmentation | -0.042 |
  | retrieval / scene_classification | -0.217 |

  Image-level categorisation on one side, localised prediction on the
  other, and **nothing between them** — and the two probes that ought to sit
  with `classification`, because they *are* `classification` with a different
  folder, both sit with the localised cluster instead.
  `scene_classification` was the first (+0.71 with detection, −0.22 with
  retrieval). **`fine_grained_classification` is the replication, and a
  sharper one**: its strongest partner anywhere in the corpus is `detection`
  at **+0.832** — the highest high-level pair there is, above
  detection/semseg — while it reaches only +0.322 with the object board it
  shares every line of its implementation with, and +0.112 with `retrieval`.

  Two independent probes now show the same thing, which is what moves this from
  a curiosity about Places365 to a property of the cluster. A place category is
  read from layout and spatial context; a species is read from localised parts —
  a beak, a wing bar — against a shared body plan. Both are what the
  VOC-dense probes reward and what single-object Imagenette does not.
  The ImageNet-1k-supervised backbones that top the object board are near-bottom
  on scene classification, on dense VOC, **and on CUB**: all four of them
  (`convnext_base`, `resnet50`, `supervised_vitb16`, `resnet18`) take places
  8-11 of twelve there, above only `mae_vitb16`.

  **What the mechanism is not.** It is not that these boards are simply harder,
  and it is not shared images: `fine_grained_classification` reads CUB, which no
  other board touches, and still lands nearest `detection` on VOC. The
  cross-source check two bullets down covers this generally.

  It also explains the semseg result in the bullet below — that board's nearest
  neighbours are localised boards (`scene_parsing` +0.852, `detection` +0.830
  on the corrected corpus), not the image-level ones it shares a tier with.

  > **The 15-pair table re-read on the corrected corpus (23c)** — it was
  > computed at twelve backbones, and the *structure* is what survives: the
  > weakest pair inside a cluster is **+0.582** (`scene_classification` /
  > `semantic_segmentation`) and the strongest pair between them **+0.165**
  > (`classification` / `fine_grained_classification`), the margin 22b found
  > robust on every re-fit. The localised pairs now read `detection` /
  > `semantic_segmentation` +0.830, `detection` / `fine_grained_classification`
  > +0.736, `detection` / `scene_classification` +0.676; the image-level pair
  > `classification` / `retrieval` +0.802; and every cross pair lies between
  > −0.253 and +0.165. Two superlatives above do not survive, both because
  > later boards joined the localised cluster: CUB's strongest partner is now
  > `vehicle_classification` and `scene_parsing` (+0.835 each) rather than
  > `detection`, and the highest high-level pair is `scene_classification` /
  > `vehicle_classification` (+0.923). The four ImageNet-1k-supervised
  > backbones take places 9-12 of thirteen on CUB, above only `mae_vitb16`.
  > `orientation` ranks like `keypoints2d` (+0.945), `corner` (+0.929) and
  > `edge` (+0.896), and the most negative pair in the corpus is still
  > `orientation` / `scene_classification`, at −0.390.

  **What first pulled high-level below the line was a controlled axis, not
  rows.** The three backbones between n=9 and n=12 are `supervised_vitb16`,
  `dino_vitb16` and `sam_vitb16` — all ViT-B/16 on ImageNet-1k, differing only
  in objective and recipe. The within-high mean fell from +0.497 to +0.296 the
  moment the corpus varied *objective* with capacity held down, and adding a
  fourteenth board did not move it back.

  **Do not read this as the taxonomy being wrong.** It comes from Chen, Marks &
  Cheng and it is what this library is organised around; what fails is the
  narrower claim that these five boards measure one thing. Treat `high_level`
  as a folder, not as a quantity to average over. **n=12, so the coefficients
  are wide** — `--drop` re-runs without any row, and the n=9 column above is
  exactly `--drop supervised_vitb16 --drop dino_vitb16 --drop sam_vitb16`.

  **The n=9 column reproduces a previous session's ad-hoc analysis to three
  decimals** (0.50 / 0.76 / 0.67 / 0.34, recorded then and never committed),
  which is the check that the script is measuring what that analysis measured
  rather than something new that happens to look similar.


- **The board clustering is not an artefact of shared datasets, and the check
  is one the corpus already contained** (2026-08-20,
  `analyse_board_correlates.py --section sources`). The obvious objection to
  the tier result below: `detection` and `semantic_segmentation` correlate at
  +0.797 and *both read VOC*, so the pairing might be about the images rather
  than the task. Two things refute it.

  **REFORMULATED 2026-09-08 (14a-4), because the seventeenth board broke the
  original argument.** This finding used to rest on there being exactly *two*
  boards on the identical 1449 images, whose pair was the weakest of the three
  VOC pairs, plus `generic_segmentation`'s nearest neighbour reading a
  different dataset. `instance_segmentation` reads those same 1449 images and
  agrees with `generic_segmentation` at **+0.909 — its nearest neighbour of
  all, and a VOC sibling.** The test that pinned the old form failed exactly as
  its own message predicted, and "shared pixels drive agreement" was back on
  the table. The conclusion survives; that argument for it does not.

  **All six VOC pairs, with the three same-image ones marked:**

  | pair | rho | |
  | --- | --- | --- |
  | generic_segmentation / instance_segmentation | **+0.909** | *same 1449 images* |
  | detection / semantic_segmentation | +0.797 | different frames |
  | detection / generic_segmentation | +0.720 | different frames |
  | detection / instance_segmentation | +0.650 | different frames |
  | generic_segmentation / semantic_segmentation | +0.538 | *same 1449 images* |
  | instance_segmentation / semantic_segmentation | **+0.378** | *same 1449 images* |

  **Reading identical pixels is neither sufficient nor necessary.** The three
  same-image pairs span **+0.378 to +0.909**, a range of 0.531 — wider than any
  source group's mean spread — and the **weakest of all six VOC pairs is a
  same-image pair.** So not sufficient. `generic_segmentation` meanwhile reaches
  +0.881 (surface_normal), +0.867 (depth) and +0.853 (corner) on **NYUv2 and
  Taskonomy**, so that level of agreement is reachable with no shared pixels at
  all. So not necessary.

  > **Re-read (25b-2): the "not sufficient" half is overturned; "not
  > necessary" stands.** On the standardised boards the three same-image pairs
  > sit at +0.653, +0.679 and +0.912, and the weakest of the six VOC pairs is
  > `detection` / `generic_segmentation` (+0.512), which read different images.
  > `generic_segmentation` still reaches `occlusion_edge` (+0.978) and
  > `surface_normal` (+0.938) off VOC. "Not sufficient" now rests on the
  > Imagenette trio (+0.196), not on VOC.

  **What the three same-image boards differ in is what they are sensitive to.**
  Against feature grid they read `generic_segmentation` **+0.958**,
  `instance_segmentation` **+0.902** and `semantic_segmentation` **+0.545**
  (**+0.878**, **+0.840** and **+0.496** since the 2026-09-13 tie fix; the gap
  between the two resolution-driven boards and the third is what this argument
  uses, and it is unchanged). The
  two resolution-driven ones are the pair that agrees at +0.909; the one that is
  not agrees with neither. That is the standing resolution finding and the
  standing `semantic_segmentation` anomaly, not a fact about VOC.

  **Deliberately not claimed: that agreement is monotonic in the grid-correlation
  gap.** It is not — `generic`/`semantic` differ by 0.413 and agree at +0.538,
  while `instance`/`semantic` differ by 0.357 and agree at +0.378. Pinning a
  mechanism this corpus cannot support is how the previous formulation got
  itself retired, and the replacement test asserts only the two negative claims
  above.

  **Imagenette is the second, independent counterexample.** `classification`,
  `retrieval` and `correspondence` all read it and average **+0.128** — the
  lowest within-source figure in the corpus. Sharing a dataset is plainly not
  sufficient for agreement.

  **What the pooled numbers do say, and it is a real caveat.** Within-source
  agreement is +0.674 against +0.298 across sources, which is *comparable* to
  the tier split (within-tier means well above the +0.266 cross-tier). So
  dataset is about as good a
  predictor as tier — but that is carried by Taskonomy (10 pairs, +0.810) and
  NYUv2 (1 pair, +0.902), which are groups of dense geometric boards that
  would be expected to agree whatever they read. Neither grouping is the real
  structure; **what a board's target asks for** is, which is why
  `generic_segmentation` sits with the resolution-driven dense boards and
  `semantic_segmentation` does not.

  > **Re-read on the corrected corpus (23c); both negative claims hold.** The
  > six VOC pairs now read `generic_segmentation` / `instance_segmentation`
  > +0.863, `detection` / `semantic_segmentation` +0.830, `detection` /
  > `instance_segmentation` +0.593, `detection` / `generic_segmentation`
  > +0.571, `generic_segmentation` / `semantic_segmentation` +0.418 and
  > `instance_segmentation` / `semantic_segmentation` **+0.330** — the weakest
  > is still a same-image pair (not sufficient), and `generic_segmentation`
  > reaches `surface_normal` +0.857, `occlusion_edge` +0.852 and `depth` +0.846
  > with no shared pixels (not necessary). Against the grid the three
  > same-image boards read +0.935, +0.820 and +0.494. Imagenette is still the
  > lowest within-source mean at **+0.201**; within-source agreement overall
  > is +0.668 against +0.349 across, carried by Taskonomy (+0.858) and NYUv2
  > (now three pairs, +0.637).

  `SOURCE_IMAGES` is hand-written because the records cannot supply it —
  Imagenette, NYUv2 and the staged corner frames are **all called `val`** in
  the `dataset` field, so grouping on it would merge boards sharing nothing.


- **`instance_segmentation` is a high-level board whose four strongest partners
  are all mid-level, and the mask branch is not why** (2026-09-08, 14a-4, 12
  backbones, VOC official 1464/1449 segmentation splits).

  The board ranks cleanly — spread **0.2148** on `mask_map_50`, from
  `dinov2_vitb14` 0.2861 to `convnext_base` 0.0713, and it reproduces no other
  board's ordering (0 of 136 pairs rank identically). Only one adjacent pair is
  inseparable: `siglip_vitb16` 0.1491 against `supervised_vitb16` 0.1486, a
  0.0005 gap inside the ~1e-3 drift a discrete AP metric shows on this
  hardware. So quote it to **three decimals**, as `detection` is quoted.

  | partner | rho | tier |
  | --- | --- | --- |
  | `occlusion_edge` | **+0.958** | mid |
  | `surface_normal` | +0.930 | mid |
  | `generic_segmentation` | +0.909 | mid |
  | `depth` | +0.902 | mid |
  | `corner` | +0.888 | low |
  | … | | |
  | `detection` | +0.650 | **high** |
  | `semantic_segmentation` | +0.378 | **high** |
  | `classification` | −0.210 | **high** |
  | `retrieval` | −0.217 | **high** |

  Mean against mid-level is **+0.821**; against its own tier, **+0.238**. It is
  the sharpest case in the corpus of the standing finding that `high_level` is a
  folder rather than a quantity to average over.

  **The obvious explanation is wrong, and it was checked rather than asserted.**
  The natural reading is that mask AP measures *outlines* — a geometry
  quantity — where `detection` measures semantic localisation. The record
  carries `box_map_50` from the same runs, so the two halves can be ranked
  separately, and they agree at **+0.986**. Both put `occlusion_edge` first
  (mask +0.958, box +0.965) and both sit near +0.81 against mid-level and below
  +0.24 against high-level. **The box half alone already ranks with the geometry
  cluster**, despite inheriting every line of its implementation from
  `detection`, whose own board sits at +0.797 with `semantic_segmentation`.

  So what separates the two boards is not boxes-versus-masks. What is left is
  the **data**: `detection` reads `ImageSets/Main` limited to 600 frames, this
  reads `ImageSets/Segmentation` entire, 1464 train / 1449 val. Same head, same
  losses, same metric family, same dataset family — different split list and 2.4x
  the training images, and the two orderings agree at only +0.587 (box half
  against `detection`).

  > **Re-read on the corrected corpus (23c).** The board spans **0.2861**
  > (`dinov2_vitb14`) to **0.0768** (`convnext_base`) and still reproduces no
  > other board's ordering. Its strongest partners are all mid-level —
  > `surface_normal` +0.940, `occlusion_edge` +0.912, `depth` +0.901,
  > `generic_segmentation` +0.863 — and its weakest are high-level
  > (`classification` −0.253, `retrieval` −0.093); mean **+0.797** against
  > mid-level and **+0.251** against its own tier. The box and mask halves now
  > agree at **+0.912**, not +0.986, but the box half still ranks with the
  > geometry cluster (mean +0.723 against mid-level, +0.215 against
  > high-level) and agrees with `detection` at only +0.676 — so the argument
  > holds, with the halves less tightly coupled than first measured. The
  > smallest adjacent gaps are now `sam_vitb16` / `dino_vitb8` (0.0010) and
  > `resnet18` / `convnext_base` (0.0021), inside or near the ~1e-3 drift;
  > the three-decimal rule stands. The split control below ran on cropped timm
  > features and is kept as measured: it compares configurations on identical
  > inputs, which the fix does not touch.

  **The control ran on 2026-09-09 and the answer is the split** —
  `results/controls/detection_split.jsonl`, 24 records, full write-up in
  `results/controls/README.md`.

  **The control as named here was impossible, which is worth recording.** This
  paragraph used to call for "the instance probe's own head on `ImageSets/Main`
  at `--limit 600`". That cannot be run: `SegmentationObject` covers **2913
  images only**, so 141 of the first 600 `Main` train stems have an instance
  mask and 459 have no target. The direction had to invert — move the
  *published* probe onto the *new* probe's images, which `Annotations/`
  supports for every devkit image (17125 XMLs).

  **`detection` on the instance probe's 1464/1449 images joins the geometry
  cluster.** Top partner `occlusion_edge` **+0.965**, mean **+0.784** against
  mid-level and **+0.018** against high — where the published board reads +0.797
  with `semantic_segmentation` and +0.469 with `occlusion_edge`. Nothing about
  the probe changed.

  | pair | rho | what varies |
  | --- | --- | --- |
  | detection(seg, full) vs the instance board | **+0.958** | box provenance and the mask branch only |
  | detection(seg, full) vs detection(seg, 600) | +0.818 | training size |
  | detection(seg, 600) vs the published board | +0.818 | which images |
  | detection(seg, full) vs the published board | **+0.510** | both |

  So **once images and size match, the two probes rank the same board**: XML
  boxes against mask-derived boxes, plus the entire mask branch, are worth ~0.04
  of rho. Neither half of the data explains it alone and the two compound. The
  negative claim above is confirmed and now positive: **it is the split.**

  **`mae_vitb16` is the row that shows it plainly** — 0.1296 on the published
  detection board, tenth of twelve, and **0.3371** on the same probe over the
  segmentation split, where it is **first**.

  **The caveat this puts on the two-cluster finding below.** `detection` is a
  member of the "localised high-level" cluster and its membership is
  *split-contingent*, so that cluster is a property of these boards as
  configured rather than of the tasks in the abstract. No published number
  moves; the reading does. Mid- and low-level coherence is untouched.

  **What could not be checked**: whether the published board underfits relative
  to the full-split config. Those detection records predate schema v8 and carry
  `training: null`. Inside the control, the full config fits better than the
  600-frame one on **all twelve** backbones (mean `train_loss` 1.3071 against
  1.4012), so the size half coincides with a fitting difference — but that
  cannot be extended to the published board and is not claimed.

- **`scene_classification` ranks backbones almost independently of the object
  `classification` board — the two "classification" boards are not one
  measurement** (2026-08-28, 12 backbones, Places365 val, `--limit 100`).
  Spearman between the two orderings is **+0.15**.

  | | object (Imagenette) | scene (Places365) |
  | --- | --- | --- |
  | 1st | `convnext_base` 0.9997 | `siglip_vitb16` 0.4035 |
  | top of board | ImageNet-1k supervised CNNs | image-text ViTs (SigLIP, both CLIPs) |
  | `convnext_base` | 1st | 9th |
  | `supervised_vitb16` | 5th | 11th |
  | `mae_vitb16` | 12th | 10th |
  | spread | 0.041 (saturated, 11/12 above 0.988) | **0.132** |

  Three things are going on and they reinforce each other. **The object board is
  saturated** — a spread of 0.04 with eleven backbones clustered above 0.988
  cannot rank. **Imagenette's classes are ImageNet-1k wnids**, so the supervised
  CNNs' object numbers are in-distribution recall, not transfer, and Places365
  removes that advantage. And **scene category is a spatial-context task**:
  `scene_classification` correlates +0.71 with `detection` and +0.52 with
  `semantic_segmentation` but only +0.15 with object `classification` and −0.22
  with `retrieval` — it sits with the localised-prediction cluster of the
  high-level tier, not the image-level-categorisation one it nominally belongs
  to (see the tier finding above).

  Practical consequence: quote scene classification as a *separate* semantic
  result, and do not read a high object-classification number as saying
  anything about scene understanding — for the supervised CNNs it says close to
  the opposite. **n=12, one seed.**

  > **Re-read on the corrected thirteen-backbone corpus (23c); the finding is
  > sharper.** The two orderings correlate **+0.071**. `siglip_vitb16` leads
  > the scene board (0.4082) ahead of both CLIPs, spread **0.131**; the object
  > board spreads 0.040 with twelve of thirteen above 0.988. `convnext_base`
  > is first on objects and ninth on scenes, `supervised_vitb16` third and
  > twelfth, `mae_vitb16` last and eleventh. The scene board correlates +0.676
  > with `detection` and +0.582 with `semantic_segmentation`, against +0.071
  > with `classification` and −0.253 with `retrieval`. **Quote
  > `dinov2_vits14` and `dino_vitb8` as tied** (0.0007 apart): the first's
  > cell is one of four from 2026-09-10 that today's pipeline does not
  > reproduce (23d), and its re-run lands below the second on every seed.

- **`orientation` — a target that is independent per pixel and a board that is
  not** (2026-08-28, 12 backbones, the same pinned Taskonomy `tiny` frames as
  `corner` and `edge`). The orientation probe measures local gradient *phase*,
  and its target's per-image correlation with the `edge` and `corner` targets
  is **under 0.09** — where those two sit at 0.53. That was the pre-measurement
  criterion for building it at all: DoG-blob was rejected for the same check at
  0.51 with `corner`.

  But the *board* is not independent. Over the twelve backbones it ranks them
  almost exactly like `keypoints2d` (**rho +0.95**, one of the strongest pairs
  in the whole corpus), `corner` (+0.82), `edge` (+0.79) and `correspondence`
  (+0.85), and it *anti*-correlates with the image-level semantic boards
  (`scene_classification` **−0.51**, the corpus's most negative pair;
  `classification` −0.15). The spread is 18.8°–31.2° against a 45° chance
  floor, so every backbone is well clear of chance. `mae_vitb16` leads (as it
  does across the low-level tier), the image-text ViTs `siglip_vitb16` and
  `clip_vitb32` are *last* — the opposite of a semantic board — and DINOv2-S
  beats DINOv2-B (22.1° vs 24.6°), the "bigger is not better on low-level"
  pattern again.

  The lesson is that **target independence and board independence are separate
  properties**. Adding a probe whose target overlaps an existing one (like
  `corner` at 0.52 with `edge`) can still be worth it if the ranking differs;
  adding one whose target is *orthogonal* (like `orientation`) can still produce
  a board that says nothing new about the ordering. What `orientation` adds is
  not a new capability axis — it is one more backbone-ranking that agrees with
  the geometry cluster, which is itself the finding: a backbone good at
  localised structure is good at all of it, magnitude and phase alike. **n=12,
  one seed.**

  > **Re-read on the corrected corpus (23c); the finding is stronger and two
  > rows moved.** The board ranks like `keypoints2d` (**+0.945**), `corner`
  > (+0.929), `correspondence` (+0.907) and `edge` (+0.896), and still
  > anti-correlates with the image-level boards (`scene_classification`
  > **−0.390**, still the corpus's most negative pair; `classification`
  > −0.143). The spread is **14.8°–30.2°**. `mae_vitb16` no longer leads —
  > `dino_vitb8` does, at 14.80° against 15.42° — and the bottom is now
  > `resnet50` with `clip_vitb32` and `siglip_vitb16` just above it.
  > DINOv2-S still beats DINOv2-B (22.1° against 24.6°; neither is a timm
  > column).


- **`detection` does not reproduce to four decimals *on DINOv2*, it never did,
  and there is nothing to fix** (2026-08-13, narrowed 2026-08-14). It was
  recorded as an open mystery through two releases. The answer is that *every*
  probe's training is non-deterministic on GPU and detection is the only one
  whose metric can see it — **but whether it sees it depends on the backbone,
  and the first write-up of this bullet got that wrong.** See the "not a
  probe-wide property" paragraph below before quoting a spread.

  Measured on one V100, in this order, each step ruling out the obvious answer
  before reaching for the next:

  | measurement | result |
  | --- | --- |
  | head weights, same seed, twice | differ by **7.5e-09** — CUDA `conv2d` backward accumulates atomically |
  | the same under `use_deterministic_algorithms(True)` | **bit-identical** |
  | real detection probe, corpus flags, run twice | `map_50` **0.228834** then **0.229836** |
  | the same with deterministic kernels | **0.229867 both times**, every metric identical to six decimals |

  **`detections_per_image` is the tell**: 83.0033 against 83.0200 against the
  corpus's 83.0333. That is a *count* — about ten detections out of 49,800
  appear or vanish between runs as borderline cells cross the 0.05 score
  threshold. Nothing drifts smoothly; individual detections flip.

  **Why detection alone.** mIoU, Pearson correlation and angular error are
  continuous averages over ~10^5 pixels, so an independent 1e-8 perturbation
  averages *down* and never reaches the fourth decimal. Average precision is a
  **discrete ranking** over ~50,000 detections with hard thresholds at 0.05
  (score) and 0.5 (IoU). A ranking has no averaging to do. So the same noise
  every probe pays is attenuated by twelve metrics and amplified by one.

  **The corpus number is not wrong.** For `dinov2_vits14`, 0.229080 is one draw
  from a distribution roughly 1e-3 wide, and the two fresh runs bracket it. Do
  not "correct" the corpus toward any single rerun.

  **It is not a probe-wide property, and the first version of this bullet said
  it was** (2026-08-14). That claim was measured on `dinov2_vits14` alone and
  written as though it described `detection`. Both CLIP backbones were then run
  twice with the corpus flags on the same V100, and both are **bit-identical**
  — not to four decimals, to every digit, on `map_50`, `map_50_95` *and*
  `detections_per_image`, and identical to the committed corpus record as well,
  which was produced months earlier under v0.5.0. So detection reproduces
  exactly on some backbones and drifts on others:

  | backbone | dense width | grid at 224 | reproduces? |
  | --- | --- | --- | --- |
  | `dinov2_vits14` | 384 | 16x16 | **no** — 0.228834 / 0.229836 / corpus 0.229080 |
  | `dinov2_vitb14` | 768 | 16x16 | **no** — 0.2897 against the corpus's 0.2895 |
  | `clip_vitb16` | 768 | 14x14 | yes, 0.18940807014166364 twice + the corpus |
  | `clip_vitb32` | 768 | 7x7 | yes, 0.188608609616858 twice + the corpus |
  | `resnet18` | 512 | 7x7 | yes, 0.091190732340 **three times** + the corpus |
  | `resnet50` | 2048 | 7x7 | yes, 0.137981235614 **three times** + the corpus |

  (The ResNet rows were measured before 23a, on the cropped frames, and the
  corrected corpus cells for both now differ; the reproducibility they show is
  a property of the configuration run, and the grid argument does not depend
  on which frame it was.)

  **The correlate is the grid, and all six rows now agree** (the ResNets
  measured 2026-08-14, three repeats each, bit-identical on `map_50`,
  `map_50_95` *and* `detections_per_image`, and equal to their committed corpus
  records to every digit). Only the two 16x16 rows drift.

  Width is excluded twice over: DINOv2-B shares CLIP's 768 channels and drifts,
  while `resnet50`'s 2048 and `resnet18`'s 512 are both stable. Architecture
  family is excluded too — the CNNs behave like the 7x7 ViT, not like the other
  CNN-shaped thing. The mechanism that fits is cuDNN choosing an atomics-based
  backward algorithm at one spatial size and a deterministic one at another.

  This was recorded as "a lead on n=4, not a finding" until the two ResNet rows
  were measured. They were the cheap half of the experiment and they sat
  undone through two releases, which is the useful lesson: **the run that
  closes an open question is usually smaller than the write-up explaining why
  it is still open.**

  **What this buys concretely**: the corpus detection board's smallest adjacent
  gap is `clip_vitb16` against `clip_vitb32`, and it was **0.0008** — *below*
  the 1e-3 spread measured on DINOv2, which is why the pair was worth checking
  at all. Every other adjacent gap on that board is 0.04-0.06.

  **This paragraph used to end "the ordering is verified rather than lucky and
  no tie marking is needed", on the grounds that both CLIP rows reproduced
  exactly. The v8 re-run refuted that and the two rows swapped.** `clip_vitb16`
  came back at 0.1885 against its published 0.1894 and now sits *below*
  `clip_vitb32`'s 0.1886 — a gap of 0.0001, on a board whose own drift is
  larger than that. The re-run was also cross-silicon (see the reproducibility
  entry below), which is the likeliest source of the extra movement and is not
  available as an excuse: **the pair is a tie, both orderings are noise, and
  the board should be read as such.** The lesson is narrower than "the finding
  was wrong": exact reproduction across two runs on one machine was taken as
  evidence of stability, and it only ever evidenced stability *on that
  machine*.

  Four things it is **not**, each excluded by measurement rather than argument:
  *version* (the corpus record is v0.5.0 and both reruns are v0.8.0, the only
  differing field — but the two v0.8.0 runs disagree with each other by more
  than either disagrees with the corpus); *TF32 or GPU generation* (`.venv`
  resolves only on `dgx1`/`dgx2`, which are V100s with no TF32 hardware, so
  every run this venv has ever done used identical arithmetic); *the metric*
  (both sorts are already `stable=True` and the matching follows `VOCevaldet.m`
  with no tie-break left to chance); and *seeding* (that was the `--push-to`
  bug, already fixed, and it moves a number far more than 1e-3).

  **Do not set the determinism flags to "fix" this.** They would make one
  machine agree with itself while still not making two machines agree, and
  buying that costs a one-time change to every published detection number in a
  committed corpus. Quote detection to **three** decimals instead — that is the
  safe floor on every backbone, including the ones that happen to reproduce
  exactly.

  A methodological note worth keeping, because it nearly ended the
  investigation early: a synthetic proxy for this said average precision was
  *insensitive* to perturbations below 1e-4, which read as a refutation. The
  toy task was simply too well-behaved — real DINOv2 features give a far
  stiffer loss landscape and a much larger divergence over 750 steps. **When a
  synthetic experiment contradicts a real disagreement, suspect the proxy
  before the hypothesis.**
