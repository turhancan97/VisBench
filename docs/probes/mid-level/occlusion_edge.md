# `occlusion_edge`

**Depth discontinuities — where one surface ends and another begins behind it.**

This probe and {doc}`edge </probes/low-level/edge>` **share every line of their
implementation and sit one tier apart**, which is the cleanest statement of
what the tiers mean that this project has: recovering a depth discontinuity
needs scene geometry, recovering an intensity one does not.

```{figure} /_static/gallery/occlusion_edge.png
:alt: occlusion_edge — a photograph and an occlusion-edge response predicted from it; no target column

What `visbench show occlusion_edge` draws, minus the target column: occlusion_edge needs sensor or reconstruction geometry, which no redistributable photograph carries, so the prediction comes from a published Hub head instead. {doc}`How to read it </guides/visualising>`.
```

## Its board

<!-- visbench:board task=occlusion_edge metrics=occlusion_edge_correlation,mae,rmse heading=3 -->
### occlusion_edge

| backbone | `occlusion_edge_correlation` | `mae` | `rmse` | `ceiling_mae` | `ceiling_occlusion_edge_correlation` | `ceiling_rmse` |
| --- | --- | --- | --- | --- | --- | --- |
| `dinov2_vitb14` | **0.3573** | **0.1818** | **0.4216** | 0.1497 | 0.5313 | 0.3753 |
| `dino_vitb8` | 0.3509 | 0.1896 | 0.4264 | 0.1329 | 0.5956 | 0.3561 |
| `dinov2_vits14` | 0.3487 | 0.1860 | 0.4243 | 0.1497 | 0.5313 | 0.3753 |
| `mae_vitb16` | 0.3464 | 0.1821 | 0.4216 | 0.1542 | 0.5161 | 0.3794 |
| `dino_vitb16` | 0.3171 | 0.1946 | 0.4303 | 0.1542 | 0.5161 | 0.3794 |
| `sam_vitb16` | 0.3038 | 0.2002 | 0.4321 | 0.1542 | 0.5161 | 0.3794 |
| `clip_vitb16` | 0.2830 | 0.2057 | 0.4357 | 0.1542 | 0.5161 | 0.3794 |
| `supervised_vitb16` | 0.2705 | 0.2095 | 0.4360 | 0.1542 | 0.5161 | 0.3794 |
| `clip_convnext_base` | 0.2652 | 0.2071 | 0.4357 | 0.1803 | 0.4346 | 0.3992 |
| `clip_vitb32` | 0.2567 | 0.2081 | 0.4371 | 0.1803 | 0.4346 | 0.3992 |
| `siglip_vitb16` | 0.2492 | 0.2122 | 0.4377 | 0.1542 | 0.5161 | 0.3794 |
| `convnext_base` | 0.2359 | 0.2171 | 0.4432 | 0.1803 | 0.4346 | 0.3992 |
| `resnet50` | 0.1849 | 0.2298 | 0.4509 | 0.1803 | 0.4346 | 0.3992 |
| `resnet18` | 0.1846 | 0.2248 | 0.4489 | 0.1803 | 0.4346 | 0.3992 |

Ordered by `occlusion_edge_correlation`, which **disagrees with `mae`, `rmse`** — this task does not rank its backbones the same way twice, so the row order is one of several defensible ones.

<sub>occlusion_edge on taskonomy_edge_occlusion/val, protocol=visbench_occlusion_edge_regression+std, frozen [dbde32c0]</sub>
<!-- /visbench:board -->

**The occlusion-edge probe is mid-level and the texture-edge probe is
low-level, and they are otherwise the same code.** An occlusion edge is a depth
discontinuity — a painted line on a wall is not one, and the silhouette of a
chair against a similarly-toned wall is one with almost no intensity gradient —
so recovering it needs scene geometry. Running both on the same frames is about
as direct a comparison of the two tiers as VisBench offers.

Two things worth knowing before adding a fourth probe of this shape:

- **`edge_occlusion` is loaded in log space, and nothing else is.** Its target
  holds 46% of its mass in the strongest 1% of pixels, against ~0.10 for the
  other two. At that tail the L1 loss (chosen so strong pixels cannot dominate)
  and the Pearson metric (dominated by exactly those pixels) pull apart: the
  linear-target probe scored 0.088 and stayed flat under four target scales, 4x
  the training budget and a 10x learning rate. `dataset_params` records
  `target_transform`, so a log-space correlation can never be pooled with a
  linear-space one.
- **Ask whether a probe ranks, not whether its number is high.** The linear
  occlusion probe's DINOv2-S-versus-B gap was 0.0035 — noise. A low score can be
  by design; failing to separate two backbones never is.

## Run it

[`examples/occlusion_edges.py`](https://github.com/turhancan97/VisBench/blob/main/examples/occlusion_edges.py) is the whole path, end to end, on a real backbone.

```bash
python examples/occlusion_edges.py --data /path/to/dataset
```
