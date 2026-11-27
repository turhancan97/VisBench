# `depth`

**Monocular metric depth, via probe3d's 256-bin expectation.**

Bins rather than one number: regressing a scalar per pixel pushes a linear head
towards the dataset's mean depth almost everywhere, and predicting a
distribution lets a *linear* map express a multi-modal belief. That is most of
why probe3d's linear probe is a fair baseline rather than a straw man.

**This board is not ranking by metric accuracy.** A readout that discards scale
and shift entirely reproduces its ordering at Spearman **+1.000**, so what it
ranks is ordering plus feature resolution — reported in metres. Not a defect:
it reproduces probe3d's protocol, which is the only reason its numbers compare
to anything. See `results/controls/relative_depth.jsonl`.

```{figure} /_static/gallery/depth.png
:alt: depth — a photograph and a depth map in metres predicted from it; no target column

What `visbench show depth` draws, minus the target column: depth needs sensor or reconstruction geometry, which no redistributable photograph carries, so the prediction comes from a published Hub head instead. {doc}`How to read it </guides/visualising>`.
```

## Data layout

Images and per-pixel targets paired by filename stem under `train/` and `val/`.

```bash
python examples/depth.py --data /path/to/dataset --target-scale 1000
```

**`--target-scale` is load-bearing.** Depth datasets ship millimetres in a
16-bit container, so 1000 is right for a PNG distribution and **wrong** for
`.npy` files already in metres — pass 1.0 there. `depth_metrics` reports RMSE
in whatever unit it is handed, so the mistake produces a superb-looking number
that means nothing.

## Its board

<!-- visbench:board task=depth metrics=abs_rel,d1,d2,d3,rmse heading=3 -->
### depth

| backbone | `d1` | `abs_rel` | `d2` | `d3` | `rmse` |
| --- | --- | --- | --- | --- | --- |
| `dinov2_vitb14` | **0.8101** | **0.1412** | **0.9756** | **0.9960** | **0.5086** |
| `dinov2_vits14` | 0.7917 | 0.1501 | 0.9692 | 0.9952 | 0.5257 |
| `mae_vitb16` | 0.7334 | 0.1760 | 0.9474 | 0.9891 | 0.5829 |
| `dino_vitb8` | 0.7015 | 0.1882 | 0.9343 | 0.9870 | 0.6335 |
| `dino_vitb16` | 0.6892 | 0.1946 | 0.9270 | 0.9846 | 0.6518 |
| `clip_convnext_base` | 0.6810 | 0.1964 | 0.9262 | 0.9839 | 0.6571 |
| `clip_vitb32` | 0.6738 | 0.1974 | 0.9232 | 0.9845 | 0.6723 |
| `clip_vitb16` | 0.6721 | 0.1983 | 0.9263 | 0.9857 | 0.6690 |
| `sam_vitb16` | 0.6712 | 0.2056 | 0.9145 | 0.9787 | 0.6769 |
| `siglip_vitb16` | 0.6576 | 0.2065 | 0.9149 | 0.9807 | 0.6945 |
| `supervised_vitb16` | 0.6463 | 0.2141 | 0.9066 | 0.9771 | 0.6992 |
| `convnext_base` | 0.6452 | 0.2177 | 0.9081 | 0.9770 | 0.7132 |
| `resnet50` | 0.5705 | 0.2713 | 0.8495 | 0.9523 | 0.8497 |
| `resnet18` | 0.5643 | 0.2642 | 0.8502 | 0.9567 | 0.8328 |

Ordered by `d1`, which **disagrees with `abs_rel`, `d2`, `d3`, `rmse`** — this task does not rank its backbones the same way twice, so the row order is one of several defensible ones.

<sub>depth on test/test, protocol=probe3d+std, frozen [d185f572]</sub>
<!-- /visbench:board -->

**Two of these rows are placed by their feature scale.** The linear head fits
raw features at a fixed learning rate, and `clip_convnext_base`'s features are
~9x smaller than `convnext_base`'s. Moved onto each other's scale — a
constant, which removes nothing a linear head could use — `clip_convnext_base`
goes from 12th to **6th** (`d1` 0.6552) and `convnext_base` from 11th to 12th,
so this board's ordering of that pair is the fit's. See
[`CORPUS_FINDINGS.md`](https://github.com/turhancan97/VisBench/blob/main/CORPUS_FINDINGS.md)
under 24b.

## Run it

[`examples/depth.py`](https://github.com/turhancan97/VisBench/blob/main/examples/depth.py) is the whole path, end to end, on a real backbone.

```bash
python examples/depth.py --data /path/to/dataset
```
