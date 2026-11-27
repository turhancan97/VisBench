# `orientation`

**Local gradient orientation — the first derived target that is a *direction*.**

`(cos 2θ, sin 2θ)` with its length set to the coherence, so it could not reuse
`DenseMagnitudeTask`: it needs a 2-channel L2-normalising activation and a
coherence-weighted angular loss. It measures **phase**, and no other probe here
does.

```{figure} /_static/gallery/orientation.png
:alt: orientation — image, target and prediction

What `visbench show orientation` draws. {doc}`How to read it </guides/visualising>`.
```

[`examples/orientation.py`](https://github.com/turhancan97/VisBench/blob/main/examples/orientation.py).
The fourth low-level probe and the second whose target is computed from the
frame — but the first whose target is a *direction*: the local orientation
structure runs, read as `2θ = atan2(2·Ixy, Ixx − Iyy)` from the same
Gaussian-windowed structure tensor whose smaller eigenvalue is the corner
response.

```bash
visbench run orientation --data /path/to/any/images --limit 600
```

The angle is defined **modulo π** — an edge and its reverse run the same way —
so the target is the unit vector `(cos 2θ, sin 2θ)`, which is single-valued
under that wrap, with its length set to the **coherence**
`(λ_max − λ_min) / (λ_max + λ_min)`. Loss and metric both weight by that length,
so a flat isotropic patch contributes ~0 rather than being masked out by a
threshold nobody chose. Only 1.4% of Taskonomy tiny val pixels fall below
coherence 0.1. The metric, `orientation_error`, is the coherence-weighted mean
angular error in degrees, halved into `[0, 90]` (45 is chance).

**It measures phase, which no other probe here does.** Per-image `|r|` with the
`edge_texture` target is 0.07 and with `corner` 0.08, where `corner` and `edge`
themselves sit at 0.53 — so an orientation score is close to independent
evidence about a backbone, unlike a corner score beside an edge score. Its board
uses the same pinned Taskonomy frames as `corner` and `edge`; `--orientation-sigma`
travels in `dataset_params` and splits the comparability groups on its own.

## Its board

<!-- visbench:board task=orientation metrics=orientation_error,d1,d2 heading=3 -->
### orientation

| backbone | `orientation_error` | `d1` | `d2` | `ceiling_d1` | `ceiling_d2` | `ceiling_orientation_error` |
| --- | --- | --- | --- | --- | --- | --- |
| `dino_vitb8` | **13.5582** | **0.6580** | **0.8181** | 0.8477 | 0.9391 | 6.6019 |
| `mae_vitb16` | 15.4775 | 0.6393 | 0.7828 | 0.7047 | 0.8450 | 12.1822 |
| `dino_vitb16` | 17.0570 | 0.5953 | 0.7567 | 0.7047 | 0.8450 | 12.1822 |
| `sam_vitb16` | 17.2727 | 0.5965 | 0.7532 | 0.7047 | 0.8450 | 12.1822 |
| `supervised_vitb16` | 19.6434 | 0.5358 | 0.7127 | 0.7047 | 0.8450 | 12.1822 |
| `dinov2_vits14` | 20.8544 | 0.5243 | 0.6926 | 0.7321 | 0.8652 | 11.0211 |
| `dinov2_vitb14` | 23.1471 | 0.4879 | 0.6535 | 0.7321 | 0.8652 | 11.0211 |
| `convnext_base` | 26.2012 | 0.4480 | 0.6095 | 0.5699 | 0.7348 | 18.5669 |
| `clip_vitb16` | 26.4718 | 0.4511 | 0.6085 | 0.7047 | 0.8450 | 12.1822 |
| `resnet18` | 28.2317 | 0.4317 | 0.5840 | 0.5699 | 0.7348 | 18.5669 |
| `siglip_vitb16` | 28.4788 | 0.4270 | 0.5774 | 0.7047 | 0.8450 | 12.1822 |
| `clip_vitb32` | 28.6195 | 0.4179 | 0.5757 | 0.5699 | 0.7348 | 18.5669 |
| `clip_convnext_base` | 29.1192 | 0.4082 | 0.5657 | 0.5699 | 0.7348 | 18.5669 |
| `resnet50` | 30.3945 | 0.3838 | 0.5434 | 0.5699 | 0.7348 | 18.5669 |

Ordered by `orientation_error`, which **disagrees with `d1`, `median`, `rmse`** — this task does not rank its backbones the same way twice, so the row order is one of several defensible ones.

<sub>orientation on val/val, protocol=visbench_structure_tensor_orientation_regression+std, frozen [dae73931]</sub>
<!-- /visbench:board -->

`orientation_error` is degrees, lower is better; chance is 45. The board spans
14.8° to 30.2° — every backbone is well clear of chance. `dino_vitb8` leads, its
784-token grid ahead of `mae_vitb16`; the bottom three are `siglip_vitb16`,
`clip_vitb32` and `resnet50`, where a semantic board puts the image-text ViTs
near the top; and DINOv2-S beats DINOv2-B. See `CORPUS_FINDINGS.md` for what that does to the low-level tier.

## Run it

[`examples/orientation.py`](https://github.com/turhancan97/VisBench/blob/main/examples/orientation.py) is the whole path, end to end, on a real backbone.

```bash
python examples/orientation.py --data /path/to/dataset
```
