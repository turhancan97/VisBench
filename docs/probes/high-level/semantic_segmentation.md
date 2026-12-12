# `semantic_segmentation`

**Multi-class per-pixel labels — cross-entropy over class indices.**

A dense probe whose board does not rank by what nearly every other dense board
ranks by. Read the section below before quoting it.

```{figure} /_static/gallery/semantic_segmentation.png
:alt: semantic_segmentation — image, target and prediction

What `visbench show semantic_segmentation` draws. {doc}`How to read it </guides/visualising>`.
```

## Its board

<!-- visbench:board task=semantic_segmentation metrics=miou,miou_per_image,pixel_acc,mean_acc heading=3 -->
### semantic_segmentation

| backbone | `miou` | `miou_per_image` | `pixel_acc` | `mean_acc` |
| --- | --- | --- | --- | --- |
| `dinov2_vitb14` | **0.7646** | 0.6360 | **0.9341** | **0.8776** |
| `dinov2_vits14` | 0.7494 | **0.6707** | 0.9302 | 0.8660 |
| `clip_vitb16` | 0.7078 | 0.5538 | 0.9143 | 0.8288 |
| `supervised_vitb16` | 0.6437 | 0.5281 | 0.8912 | 0.7720 |
| `clip_vitb32` | 0.6318 | 0.5823 | 0.8864 | 0.7519 |
| `siglip_vitb16` | 0.6226 | 0.4242 | 0.8842 | 0.7505 |
| `mae_vitb16` | 0.6039 | 0.3705 | 0.8939 | 0.7384 |
| `dino_vitb8` | 0.6029 | 0.2138 | 0.8958 | 0.7455 |
| `dino_vitb16` | 0.5785 | 0.2903 | 0.8829 | 0.7200 |
| `sam_vitb16` | 0.5687 | 0.3485 | 0.8797 | 0.7117 |
| `clip_convnext_base` | 0.5495 | 0.4620 | 0.8583 | 0.6709 |
| `convnext_base` | 0.5428 | 0.4491 | 0.8503 | 0.6694 |
| `resnet50` | 0.4641 | 0.3311 | 0.8220 | 0.6035 |
| `resnet18` | 0.4575 | 0.3798 | 0.8254 | 0.5766 |

Ordered by `miou`, which **disagrees with `mean_acc`, `miou_per_image`, `pixel_acc`** — this task does not rank its backbones the same way twice, so the row order is one of several defensible ones.

<sub>semantic_segmentation on VOC2012/val, protocol=visbench_semantic_seg+std, frozen [4a32e6a6]</sub>
<!-- /visbench:board -->

**What this board ranks by was less settled than on any other dense board
until 25b-2 standardised its features.** Correlate each board's ordering against
the backbones' feature-grid area, over the fourteen backbones in the corpus:
across the twelve whose head reads one vector per patch, **eleven have the grid
as their strongest correlate**, and this one now does by a clear margin — grid
**+0.664**, against pretraining scale **+0.456**. Before 25b-2 it only just won
(+0.509 against +0.427), and at thirteen backbones it was the other way round
(+0.494 against +0.673) — the column that turned it was `clip_convnext_base`,
whose low score there was partly its feature scale. With that scale taken out of
the fit, the grid coefficient survives without DINOv2 (**+0.549** with those two
rows dropped, +0.276 before) and grows with the pretraining data held fixed
(**+0.782** over the eight IN1k backbones, +0.300 before): within one
pretraining set the finer grids now score clearly higher.

**Feature scale no longer places a column here** (25b-2). The linear head now
fits features standardised per channel on the training split, at a learning
rate chosen for standardised features. Before that it fit raw features at a
fixed rate, and the 24b scale control showed this board's placement of the two
ConvNeXts was the fit's, not the representations': moved onto each other's
scale, the pair **reversed** by tens of seed deviations. A constant rescaling
now cannot move a score here at all. The control and its standardised re-run are
in
[`CORPUS_FINDINGS.md`](https://github.com/turhancan97/VisBench/blob/main/CORPUS_FINDINGS.md)
under 24b and 25b-2.

The control is already on this page. `generic_segmentation` runs on the *same
1449 VOC images* at the same resolution with the same linear head and the same
schedule, and differs only in whether the target has 2 classes or 21 — it
ranks by grid at **+0.936** against pretraining's −0.129, an ordering this
board does not share. Same pixels, same probe, different behaviour, so this is
a property of the target rather than the data, the head or the protocol.

Pretraining breadth is still a real correlate here: corpus size reads
**+0.456**, sixth of the twenty boards, behind `scene_classification`
(+0.896), `vehicle_classification` (+0.876), `detection` (+0.661),
`scene_parsing` (+0.574) and `fine_grained_classification` (+0.571). And
within the six *identical* ViT-B/16 backbones — same shape, same width, same
196 tokens — the spread is **0.1391 mIoU** (`clip_vitb16` 0.7078 down to
`sam_vitb16` 0.5687) at a +0.541 correlation with pretraining, so part of this
board's variance is not structural. That spread was 0.3153 before 25b-2:
standardising compressed it by more than half, so much of what read as a gap
between same-shape representations was their feature scale. **Treat this board as evidence about
representations, not about training objectives** — step 10e's recipe control
showed it cannot separate those at all.

Reproduce any of it with `scripts/analyse_board_correlates.py`. At fourteen
backbones the coefficients have wide error bars, **and where one board's
coefficient sits relative to another's is a fact about this corpus, not about
the task**: these read +0.545 and +0.615 against thirteen boards, before the
2026-09-13 tie fix, further boards and the 23a crop fix moved both.

## Things that will bite otherwise

  binarising a VOC map, since `load_mask` would read its void border as
  foreground.
- **The ten-epoch schedule assumes a dataset the size of NYUv2.** On a small
  split it underfits badly — 80 training images gave 0.16 IoU at the defaults
  and 0.87 at `--epochs 40 --lr 5e-3`, on identical features. `train_loss` is
  printed for exactly this: a poor score with a high training loss means the
  probe did not converge, which is a different finding from a representation
  that does not carry the signal.

## Run it

[`examples/segment_semantic.py`](https://github.com/turhancan97/VisBench/blob/main/examples/segment_semantic.py) is the whole path, end to end, on a real backbone.

```bash
python examples/segment_semantic.py --data /path/to/dataset
```
