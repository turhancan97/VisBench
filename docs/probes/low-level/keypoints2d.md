# `keypoints2d`

**2D keypoint response, from Taskonomy's `keypoints2d`.**

The weakest-scoring low-level probe, at 0.16-0.32 — and it ranks backbones
perfectly well anyway, which is why the criterion is the spread rather than the
level. It reaches only 41% of its own oracle where `corner` reaches 80%.

```{figure} /_static/gallery/keypoints2d.png
:alt: keypoints2d — a photograph and a 2D keypoint response predicted from it; no target column

What `visbench show keypoints2d` draws, minus the target column: keypoints2d needs sensor or reconstruction geometry, which no redistributable photograph carries, so the prediction comes from a published Hub head instead. {doc}`How to read it </guides/visualising>`.
```

Two more probes share the edge probe's implementation and differ only in what
they read — [`examples/keypoints.py`](https://github.com/turhancan97/VisBench/blob/main/examples/keypoints.py)
on Taskonomy's `keypoints2d` response maps, and
[`examples/occlusion_edges.py`](https://github.com/turhancan97/VisBench/blob/main/examples/occlusion_edges.py)
on its `edge_occlusion` maps.

```bash
visbench run keypoints2d     --data /path/to/taskonomy --limit 600
visbench run occlusion_edge  --data /path/to/taskonomy --limit 600
```

600 train / 600 val frames at 224px, linear head, ten epochs:

The two probes share every line of their implementation and sit one tier apart,
so they render as two boards rather than one row each:

## Its board

<!-- visbench:board task=keypoints2d metrics=keypoint_correlation,mae,rmse heading=3 -->
### keypoints2d

| backbone | `keypoint_correlation` | `mae` | `rmse` | `ceiling_keypoint_correlation` | `ceiling_mae` | `ceiling_rmse` |
| --- | --- | --- | --- | --- | --- | --- |
| `dino_vitb8` | **0.3910** | 1.0418 | **2.4196** | 0.8249 | 0.6841 | 1.4607 |
| `sam_vitb16` | 0.3718 | 1.0420 | 2.4392 | 0.6585 | 0.9265 | 1.9234 |
| `mae_vitb16` | 0.3645 | **1.0139** | 2.4384 | 0.6585 | 0.9265 | 1.9234 |
| `dino_vitb16` | 0.3526 | 1.0513 | 2.4500 | 0.6585 | 0.9265 | 1.9234 |
| `supervised_vitb16` | 0.3360 | 1.0708 | 2.4750 | 0.6585 | 0.9265 | 1.9234 |
| `dinov2_vits14` | 0.2769 | 1.0911 | 2.5140 | 0.6877 | 0.8917 | 1.8568 |
| `dinov2_vitb14` | 0.2720 | 1.0952 | 2.5143 | 0.6877 | 0.8917 | 1.8568 |
| `clip_vitb16` | 0.2545 | 1.1380 | 2.5329 | 0.6585 | 0.9265 | 1.9234 |
| `convnext_base` | 0.2476 | 1.1302 | 2.5204 | 0.4710 | 1.0901 | 2.2441 |
| `clip_convnext_base` | 0.2272 | 1.1030 | 2.5302 | 0.4710 | 1.0901 | 2.2441 |
| `siglip_vitb16` | 0.2247 | 1.1400 | 2.5499 | 0.6585 | 0.9265 | 1.9234 |
| `resnet18` | 0.2192 | 1.1624 | 2.5552 | 0.4710 | 1.0901 | 2.2441 |
| `clip_vitb32` | 0.2123 | 1.1250 | 2.5527 | 0.4710 | 1.0901 | 2.2441 |
| `resnet50` | 0.1825 | 1.1911 | 2.5646 | 0.4710 | 1.0901 | 2.2441 |

Ordered by `keypoint_correlation`, which **disagrees with `mae`, `rmse`** — this task does not rank its backbones the same way twice, so the row order is one of several defensible ones.

<sub>keypoints2d on taskonomy_keypoints2d/val, protocol=visbench_keypoint2d_regression+std, frozen [d9241334]</sub>
<!-- /visbench:board -->

## Run it

[`examples/keypoints.py`](https://github.com/turhancan97/VisBench/blob/main/examples/keypoints.py) is the whole path, end to end, on a real backbone.

```bash
python examples/keypoints.py --data /path/to/dataset
```
