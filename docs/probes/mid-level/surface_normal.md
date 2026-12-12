# `surface_normal`

**Per-pixel surface orientation, scored by angular error.**

probe3d's angular protocol, including its uncertainty-aware loss — kept exactly
as that paper wrote it, because silently substituting the plain one would make
these numbers incomparable with the published ones, which is the only reason to
borrow a protocol at all.

```{figure} /_static/gallery/surface_normal.png
:alt: surface_normal — a photograph and a normal map, RGB by the (n+1)/2 convention predicted from it; no target column

What `visbench show surface_normal` draws, minus the target column: surface_normal needs sensor or reconstruction geometry, which no redistributable photograph carries, so the prediction comes from a published Hub head instead. {doc}`How to read it </guides/visualising>`.
```

## Things that will bite

- Surface normals default to probe3d's uncertainty-aware loss, which has a
  failure mode near chance accuracy where it all but switches its own
  supervision off. VisBench detects it and warns; `--no-uncertainty` is the way
  out. See `SurfaceNormalTask.fit` for the measured dynamics.
- **Quote IoU, not pixel accuracy, for segmentation.** Objects are a minority of
  most frames, so a probe predicting background everywhere already scores high
  accuracy and zero IoU. `examples/segment.py` prints the foreground fraction
  and that baseline before it trains, so the comparison is unavoidable.
- **Two mIoUs are reported and they differ.** `miou` accumulates one confusion
  matrix over the whole split, which is what VOC and the literature define;
  `miou_per_image` averages each image's own mIoU, this codebase's convention

## Its board

**This probe disagrees with itself.** On Taskonomy normals DINOv2-S wins on
mean angular error while DINOv2-B wins on the 11.25° threshold, so quoting one
and dropping the other manufactures a result — read the whole row.

<!-- visbench:board task=surface_normal metrics=d1,d2,d3,mean,median,rmse heading=3 -->
### surface_normal

| backbone | `mean` | `d1` | `d2` | `d3` | `median` | `rmse` |
| --- | --- | --- | --- | --- | --- | --- |
| `mae_vitb16` | **26.6920** | **0.2748** | **0.5557** | **0.6687** | **20.3573** | **33.9892** |
| `dinov2_vits14` | 29.4519 | 0.2187 | 0.4847 | 0.6114 | 23.7981 | 36.4267 |
| `dinov2_vitb14` | 30.0925 | 0.2106 | 0.4733 | 0.5984 | 24.4300 | 37.0971 |
| `dino_vitb8` | 33.2513 | 0.1879 | 0.3950 | 0.5147 | 29.2397 | 39.9684 |
| `dino_vitb16` | 34.3352 | 0.1695 | 0.3758 | 0.4980 | 30.1909 | 41.0264 |
| `sam_vitb16` | 34.6622 | 0.1534 | 0.3668 | 0.4903 | 30.8057 | 41.0454 |
| `clip_vitb16` | 36.1851 | 0.1379 | 0.3397 | 0.4638 | 32.3716 | 42.5620 |
| `supervised_vitb16` | 36.8640 | 0.1239 | 0.3314 | 0.4574 | 32.8692 | 43.2117 |
| `clip_vitb32` | 37.0511 | 0.1422 | 0.3338 | 0.4521 | 33.1011 | 43.6973 |
| `siglip_vitb16` | 38.0449 | 0.1215 | 0.3044 | 0.4250 | 34.4506 | 44.3183 |
| `convnext_base` | 38.4127 | 0.1303 | 0.3186 | 0.4337 | 34.0770 | 45.1768 |
| `resnet50` | 38.4546 | 0.1436 | 0.3264 | 0.4368 | 34.2741 | 45.5225 |
| `clip_convnext_base` | 38.5120 | 0.1202 | 0.3099 | 0.4262 | 34.5215 | 44.9590 |
| `resnet18` | 38.5431 | 0.1259 | 0.3129 | 0.4277 | 34.6282 | 45.1157 |

Ordered by `mean`, which **disagrees with `d1`, `d2`, `d3`, `median`, `rmse`** — this task does not rank its backbones the same way twice, so the row order is one of several defensible ones.

<sub>surface_normal on test/test, protocol=probe3d, frozen [e4565174]</sub>
<!-- /visbench:board -->

## Run it

[`examples/normals.py`](https://github.com/turhancan97/VisBench/blob/main/examples/normals.py) is the whole path, end to end, on a real backbone.

```bash
python examples/normals.py --data /path/to/dataset
```
