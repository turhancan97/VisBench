# `edge`

**Intensity edges — gradient magnitude, from Taskonomy's `edge_texture`.**

The first low-level probe, and the template every magnitude probe follows. Its
`protocol` is `visbench_edge_regression`, **not** BSDS500's, which is a
correspondence metric this does not implement.

```{figure} /_static/gallery/edge.png
:alt: edge — image, target and prediction

What `visbench show edge` draws. {doc}`How to read it </guides/visualising>`.
```

[`examples/edges.py`](https://github.com/turhancan97/VisBench/blob/main/examples/edges.py) is the first
**low-level** probe: dense edge-magnitude regression on
[Taskonomy](https://arxiv.org/abs/1804.08328)'s `edge_texture` maps.

```bash
python examples/edges.py --data /path/to/taskonomy --limit 600
visbench run edge --data /path/to/taskonomy --limit 600
```

Taskonomy's splits are **disjoint by building** — 25 rooms train, 4 validate,
5 test — so a val number is measured in rooms the probe has never seen.

600 train / 600 val frames at 224px, linear head, ten epochs:

## Its board

<!-- visbench:board task=edge metrics=edge_correlation,rmse,mae heading=3 -->
### edge

| backbone | `edge_correlation` | `rmse` | `mae` | `ceiling_edge_correlation` | `ceiling_mae` | `ceiling_rmse` |
| --- | --- | --- | --- | --- | --- | --- |
| `dino_vitb8` | **0.6760** | **0.7816** | **0.4164** | 0.7425 | 0.3704 | 0.6744 |
| `mae_vitb16` | 0.5704 | 0.8640 | 0.4442 | 0.6119 | 0.4562 | 0.7905 |
| `dino_vitb16` | 0.5554 | 0.8723 | 0.4524 | 0.6119 | 0.4562 | 0.7905 |
| `sam_vitb16` | 0.5543 | 0.8708 | 0.4499 | 0.6119 | 0.4562 | 0.7905 |
| `supervised_vitb16` | 0.5426 | 0.8866 | 0.4646 | 0.6119 | 0.4562 | 0.7905 |
| `dinov2_vits14` | 0.5030 | 0.9117 | 0.4719 | 0.6351 | 0.4418 | 0.7724 |
| `dinov2_vitb14` | 0.4981 | 0.9118 | 0.4730 | 0.6351 | 0.4418 | 0.7724 |
| `clip_vitb16` | 0.4732 | 0.9230 | 0.4823 | 0.6119 | 0.4562 | 0.7905 |
| `siglip_vitb16` | 0.4281 | 0.9508 | 0.4982 | 0.6119 | 0.4562 | 0.7905 |
| `convnext_base` | 0.4154 | 0.9449 | 0.4891 | 0.4986 | 0.5182 | 0.8635 |
| `clip_vitb32` | 0.4015 | 0.9588 | 0.4993 | 0.4986 | 0.5182 | 0.8635 |
| `clip_convnext_base` | 0.3956 | 0.9563 | 0.4977 | 0.4986 | 0.5182 | 0.8635 |
| `resnet18` | 0.3728 | 0.9686 | 0.5045 | 0.4986 | 0.5182 | 0.8635 |
| `resnet50` | 0.3330 | 0.9775 | 0.5180 | 0.4986 | 0.5182 | 0.8635 |

Ordered by `edge_correlation`, which **disagrees with `mae`, `rmse`** — this task does not rank its backbones the same way twice, so the row order is one of several defensible ones.

<sub>edge on taskonomy_edge_texture/val, protocol=visbench_edge_regression+std, frozen [3bf78b2c]</sub>
<!-- /visbench:board -->

DINOv2-S edges out DINOv2-B here, by 0.008 — the same ordering as mid-level
similarity and the opposite of segmentation and detection. The margin is small
enough to be worth stating as *consistent with* the level taxonomy rather than
as evidence for it.

Three things that are protocol rather than detail:

- **Quote `edge_correlation`, not `rmse`.** Edge magnitude is concentrated near
  zero, so a probe that ignores its input and predicts the split's mean
  everywhere gets a *small* RMSE while having learned nothing. Pearson
  correlation is invariant to scale and offset, so it asks only whether the
  representation knows **where** the edges are, and scores that probe 0. RMSE
  and MAE are reported alongside because correlation is blind to the opposite
  failure — right shape, wrong magnitude.
- **Nothing is masked.** Depth has holes and normals have zero-length vectors,
  both meaning "no ground truth". Here 0 means *no edge*, a real reading
  covering most of most frames. Masking it away would score the probe only
  where an edge already is.
- **This is not BSDS500's protocol and must not share a table with one.** BSDS's
  ODS/OIS/AP matches edge pixels by bipartite correspondence after non-maximum
  suppression, swept over thresholds, against several annotators. Records say
  `protocol: "visbench_edge_regression"`.

## Run it

[`examples/edges.py`](https://github.com/turhancan97/VisBench/blob/main/examples/edges.py) is the whole path, end to end, on a real backbone.

```bash
python examples/edges.py --data /path/to/dataset
```
