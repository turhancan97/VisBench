# The probes

Twenty probes across three levels. Every one of them is reachable the same
three ways — {doc}`visbench.run() </getting-started/quickstart>`, the
`visbench run` CLI, and an `examples/` script — and every one writes a record
saying exactly what produced its number.

Each probe page states what it measures, the data layout it expects, its
`protocol` string, and its twelve-backbone board. **Read {doc}`how to read a board </guides/reading-a-board>` first if you
intend to quote one.**

## High level — semantic and category understanding

| probe | what it measures |
| --- | --- |
| {doc}`classification </probes/high-level/classification>` | basic-level object category, linear probe on pooled features |
| {doc}`scene_classification </probes/high-level/scene_classification>` | the category of the *place*, not of an object in it |
| {doc}`fine_grained_classification </probes/high-level/fine_grained_classification>` | subordinate category — which species, not whether it is a bird |
| {doc}`vehicle_classification </probes/high-level/vehicle_classification>` | subordinate category again, on a manufactured object — which car model |
| {doc}`retrieval </probes/high-level/retrieval>` | zero-shot nearest neighbours by cosine over pooled features |
| {doc}`semantic_segmentation </probes/high-level/semantic_segmentation>` | multi-class per-pixel labels |
| {doc}`scene_parsing </probes/high-level/scene_parsing>` | every pixel of an indoor scene, forty classes — stuff, not things |
| {doc}`detection </probes/high-level/detection>` | anchor-free single-scale boxes from one feature map |
| {doc}`instance_segmentation </probes/high-level/instance_segmentation>` | which *object* a pixel belongs to, not just which class |

Four of those eight share one implementation and ask four different questions:
`classification` is basic-level, `scene_classification` is place,
`fine_grained_classification` is subordinate on a natural kind, and
`vehicle_classification` is subordinate on a manufactured one. Each is a
distinct probe *name* rather than a dataset flag, because a board is keyed on
the task name — a second dataset under one name does not merge into that board,
it makes it unrenderable. And the four do not form a granularity ladder in the
corpus: `vehicle_classification` correlates **+0.938** with the *place* board
against +0.837 with the other subordinate one — a margin that does not survive
every re-fit, so the claim is that the subordinate board is no closer.

## Mid level — geometry and structure, before naming anything

| probe | what it measures |
| --- | --- |
| {doc}`depth </probes/mid-level/depth>` | monocular metric depth, probe3d's 256-bin expectation |
| {doc}`surface_normal </probes/mid-level/surface_normal>` | per-pixel surface orientation, scored by angular error |
| {doc}`generic_segmentation </probes/mid-level/generic_segmentation>` | binary figure-ground — is this pixel an object at all? |
| {doc}`correspondence </probes/mid-level/correspondence>` | zero-shot geometric matching between two views, in pixels |
| {doc}`similarity </probes/mid-level/similarity>` | perceptual resemblance as a two-alternative forced choice |
| {doc}`occlusion_edge </probes/mid-level/occlusion_edge>` | depth discontinuities — needs scene geometry |
| {doc}`relative_pose </probes/mid-level/relative_pose>` | how the camera moved between two views of one scene |

The tier the task taxonomy treats as its core contribution. Mid-level
**similarity** is deliberately not high-level retrieval: it judges resemblance
in layout and geometry rather than category membership.

## Low level — signal properties, recoverable without naming an object

| probe | what it measures |
| --- | --- |
| {doc}`edge </probes/low-level/edge>` | intensity edges — gradient magnitude |
| {doc}`keypoints2d </probes/low-level/keypoints2d>` | 2D keypoint response |
| {doc}`corner </probes/low-level/corner>` | Shi-Tomasi cornerness, computed from the frame |
| {doc}`orientation </probes/low-level/orientation>` | local gradient orientation — a direction, not a magnitude |

Two of the four compute their target **from the frame** rather than reading it
from disk. That makes them the cheapest kind of probe to add and the easiest to
fool yourself with — see the gauntlet in
[`visbench/tasks/low_level/README.md`](https://github.com/turhancan97/VisBench/blob/main/visbench/tasks/low_level/README.md),
which has now rejected three candidates.

`occlusion_edge` and `edge` **share every line of their implementation and sit
one tier apart.** That is the cleanest statement of what the tiers mean that
this project has: recovering a depth discontinuity needs scene geometry,
recovering an intensity one does not.

---

Two findings below cut across every board, and both change how a page further
down should be read.

## Feature resolution is the strongest correlate of every dense board

Across the fourteen backbones, the size of the feature grid correlates with every
dense board — +0.936 with `generic_segmentation`, +0.833 with `surface_normal`,
+0.690 with `depth` — while embedding width correlates with essentially nothing
(-0.48 to +0.63 across all boards, no consistent sign). Reproduce with
`scripts/analyse_board_correlates.py --section structure`. Grid size is the
*strongest* structural correlate on eleven of the twelve dense heads that read
one vector per patch, on every one of five re-fits; on `detection` pretraining
scale beats it on four of five (`scripts/analyse_correlation_seeds.py`). At
thirteen backbones `semantic_segmentation` and `scene_parsing` were pretraining
boards too; the fourteenth column turned both, and its low scores on them are
partly a fitting artefact — see below.

**A linear dense board also reads feature *scale*, which is not
representation.** The linear heads fit raw features at a fixed learning rate,
and the fourteen columns span 9.7x in feature scale. Moving
`clip_convnext_base` and `convnext_base` onto each other's scale — a constant,
which removes nothing a linear head could use — **reverses that pair** on
`generic_segmentation`, `semantic_segmentation` and `depth` by tens of seed
deviations, moves `edge` the other way, and leaves `surface_normal` and
`orientation` alone. A seed sweep cannot see this, because every seed shares
the scale. The control and the cross-corpus measurement are in
[`CORPUS_FINDINGS.md`](https://github.com/turhancan97/VisBench/blob/main/CORPUS_FINDINGS.md)
under 24b.

That was confounded, because the only backbones carrying 256 tokens are the two
DINOv2s: grid size, the DINOv2 training objective and LVD-142M pretraining were
one variable. The `dinov2_vitb14_196` control separates them by running the
same weights at 196px, giving DINOv2-B the same 14x14 grid as every ViT-B/16.

| board | 256 tokens | 196 tokens | change |
| --- | --- | --- | --- |
| `generic_segmentation` | 0.7556 | 0.7407 | -2.0% |
| `depth` | 0.7851 | 0.7791 | -0.8% |
| `surface_normal` (deg, lower better) | 30.1143 | 30.6556 | +1.8% |
| `edge` | 0.4481 | 0.4363 | -2.6% |
| `corner` | 0.6526 | 0.6349 | -2.7% |

**Matching the grid costs under 3% everywhere.** Of the five boards, DINOv2-B
now leads only `depth`, where the grid accounts for 6.5% of its lead over
`mae_vitb16` — most of the gap is not the grid. It does not lead the other four
(`dino_vitb8` leads `generic_segmentation`, `edge` and `corner`, `mae_vitb16`
leads `surface_normal`), so there is no lead there for resolution to explain.
An earlier version of this page apportioned a `generic_segmentation` lead too;
that lead existed only while nine columns were fed a twice-cropped frame,
which 23a fixed. The control's cells were measured on the boards as they stood
before 25b-2 (raw features, targets resampled the old way); the leaders named
here are the same on the corrected boards.

The control spans 256 to 196 tokens where the corpus correlation spans 49 to
256, so it bounds the comparison that was confounded and says nothing about the
49-token backbones. See
[`results/controls/`](https://github.com/turhancan97/VisBench/tree/main/results/controls)
for the records and the full write-up; they are deliberately kept out of the
corpus, so no table on this page contains them.

### How much of a target the grid puts out of reach, before any backbone

The five magnitude and orientation probes report a **ceiling** beside every
score, as `correspondence` does. It is the target itself pooled to that run's
feature grid and upsampled back — what a perfect backbone would make available,
since the head reads one feature vector per patch. Measured over the pinned 600
frames on the three grids the corpus backbones produce at 224px:

| target | 16 (ViT/14) | 14 (ViT/16) | 7 (ResNet) |
|---|---|---|---|
| `corner` | 0.8316 | 0.8053 | 0.6685 |
| `keypoints2d` | 0.6877 | 0.6585 | 0.4710 |
| `edge` | 0.6351 | 0.6119 | 0.4986 |
| `occlusion_edge` | 0.5313 | 0.5161 | 0.4346 |
| `orientation` (deg, lower better) | 11.02 | 12.18 | 18.57 |

So a ResNet is scored on `corner` against a ceiling a fifth lower than a
DINOv2's, and reading the board without that invites attributing a grid
difference to a representation. This is the resolution finding above arrived at
from the other side, with no weights involved at all — it is a property of the
targets.

**Do not rank on a ceiling, average one, or divide by one.** It says what was
available, not what the backbone recovered; because it falls with the grid, a
board ordered by ceiling is a board ordered by resolution. The ratio does not
behave either — `corner` reaches 80% of its ceiling and `keypoints2d` 41%, and
both rank backbones perfectly well. (Correspondence's ceiling *is* a proven
bound and is read as a fraction further down this page; this one is an
achievable reconstruction, not a proven maximum.) **The five low-level boards
below now carry their ceilings as columns**, the way the correspondence board
already did — never bolded, because "best ceiling" is not a thing to win. Note
the column is really a property of the *grid*: the two DINOv2s share a value and
so do the ViT/16s.

## The high-level tier is two clusters, not one

The probes are grouped into high-, mid- and low-level tiers following
[Chen, Marks & Cheng](https://arxiv.org/abs/2411.17474), and the natural
reading is that probes in one tier measure related things. Ranking each board
against every other and averaging within and across tiers:

| | mean rho |
| --- | --- |
| within low-level | **+0.933** |
| within mid-level | **+0.695** |
| within high-level | **+0.380** |
| across tiers | +0.310 |

Every within-tier mean exceeds the cross-tier mean, but do not read that as
the high-level tier cohering. It sat *below* the cross-tier line at thirteen
boards and crossed it only when `scene_classification` (the fourteenth) was
added — and it crossed by pulling the *cross-tier* number down, because the
image-level high-level boards disagree sharply with the low-level tier (the most
negative pair in the corpus is `orientation` / `scene_classification` at
−0.390). The within-high-level mean is a set that is still bimodal.

What is stable from six to fourteen backbones is that high-level is **two
clusters that ignore each other**:

| pair | rho |
| --- | --- |
| detection / semantic_segmentation | **+0.877** |
| classification / retrieval | **+0.796** |
| detection / scene_classification | **+0.578** |
| scene_classification / semantic_segmentation | +0.363 |
| classification / semantic_segmentation | −0.108 |
| classification / scene_classification | +0.077 |
| retrieval / semantic_segmentation | −0.121 |
| classification / detection | −0.191 |
| detection / retrieval | −0.209 |
| retrieval / scene_classification | −0.257 |

The localised side is looser at fourteen backbones than it was at thirteen
(`scene_classification` / `semantic_segmentation` fell from +0.582): the new
column is first on one and twelfth on the other, and about half of that is its
feature scale rather than its representation. The structure — every pair
inside a cluster above every pair across — holds on every re-fit.

Image-level categorisation on one side, localised prediction on VOC on the
other, and nothing linking them. **`scene_classification` is image-level
classification and still lands with the localised cluster** (+0.58 with
detection, −0.26 with retrieval) — a place category is recovered from layout
and context, which is what the VOC-dense probes reward and single-object
Imagenette does not. So **do not average a backbone's high-level results into
one figure of merit** — the five boards are not measuring one capability, and a
mean over them describes nothing. Read them individually.

This clustering is **not** an artefact of which images each probe reads, which
is the first thing to suspect since `detection` and `semantic_segmentation`
both run on VOC. Sharing images is not necessary for agreement: off VOC,
`generic_segmentation` reaches `occlusion_edge` (+0.978) and `surface_normal`
(+0.938) on Taskonomy and NYUv2, more than any VOC board but one. Nor is it
sufficient: the three probes that share Imagenette average +0.196, the lowest
figure of any shared corpus here. **One argument this page used to make no
longer holds.** Before 25b-2 the weakest of the six VOC pairs was one that reads
the *same 1449 images* (`instance_segmentation` / `semantic_segmentation`,
+0.358); with standardised features the three same-image pairs sit at +0.653,
+0.679 and +0.912, and the weakest VOC pair is now `detection` /
`generic_segmentation` (+0.512), which read different images.

The low-level tier, by contrast, is *one* cluster, and `orientation` (the
fifteenth board) tightened it. That is worth a note: the
orientation *target* is near-independent of every other probe's per pixel — it
is a phase, and `|r|` with the `edge` and `corner` targets is under 0.09 — yet
its *board* ranks backbones almost exactly like `edge` (rho +0.956),
`keypoints2d` (**+0.952**) and `corner` (+0.952). Target independence and board independence
are different things: a backbone that is good at localised geometric structure
is good at all of it, magnitude and phase alike, even though those are different
quantities.

Two caveats. This is n=13, so the coefficients are wide. And the tier means are
a statement about *this corpus*: at nine backbones the high-level tier mean was
above the cross-tier line (+0.497 against +0.340), at thirteen boards it was
below, and since fourteen it has been above again — moved each time by which
backbones and which boards are in the set, and once (23a) by a preprocessing
fix, not by any board's features changing. The two-cluster structure is what
survives all of it, and a re-fit at five seeds does not move it either.
Reproduce or re-test with
[`scripts/analyse_board_correlates.py`](https://github.com/turhancan97/VisBench/blob/main/scripts/analyse_board_correlates.py)
`--section agreement`.

## What every dense board shares

**Report the linear head.** It is the default, and the only one under which a
difference between two backbones is a difference between two *feature maps*. A
DPT head scores higher for everyone — and reorders 24 of 174 separable pairs,
changing the leader on two of five boards, so it is not a neutral magnifying
glass. Run both and say which:

```bash
python examples/normals.py --data ... --head dpt --layers 2 5 8 11
```

**Features are shared between dense probes** when the images and `--image-size`
match, so probing all of them on one dataset costs one extraction. Splits larger
than memory are fine: dense features stream from the cache a batch at a time
rather than being stacked.

**The ten-epoch schedule assumes a dataset the size of NYUv2.** On a small split
it underfits badly — 80 training images gave 0.16 IoU at the defaults and 0.87
at `--epochs 40 --lr 5e-3`, on identical features. `train_loss` is recorded for
exactly this: a poor score with a high training loss means the probe did not
converge, which is a different finding from a representation that does not carry
the signal.

```{toctree}
:hidden:
:caption: High level

high-level/classification
high-level/scene_classification
high-level/fine_grained_classification
high-level/vehicle_classification
high-level/retrieval
high-level/semantic_segmentation
high-level/scene_parsing
high-level/detection
high-level/instance_segmentation
```

```{toctree}
:hidden:
:caption: Mid level

mid-level/depth
mid-level/surface_normal
mid-level/generic_segmentation
mid-level/correspondence
mid-level/similarity
mid-level/occlusion_edge
mid-level/relative_pose
```

```{toctree}
:hidden:
:caption: Low level

low-level/edge
low-level/keypoints2d
low-level/corner
low-level/orientation
```

```{toctree}
:hidden:

leaderboard
```
