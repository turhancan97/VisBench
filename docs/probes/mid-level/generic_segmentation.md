# `generic_segmentation`

**Binary figure-ground — is this pixel part of an object at all?**

The same 1449 VOC images as {doc}`semantic_segmentation </probes/high-level/semantic_segmentation>`, at the same resolution with the same linear head
and the same schedule, differing **only** in whether the target has 2 classes
or 21. That makes the pair a control, and they behave differently: this board
ranks by feature-grid area at **+0.936**, the semantic one at only +0.509 and
barely ahead of pretraining scale — so that difference is a property of the
target, not of the data or the protocol.

```{figure} /_static/gallery/generic_segmentation.png
:alt: generic_segmentation — image, target and prediction

What `visbench show generic_segmentation` draws. {doc}`How to read it </guides/visualising>`.
```

## Things that will bite

  elsewhere. On VOC they sit five points apart. Quote `miou` against published
  numbers, and say which one you mean.
- **Label maps are read without mode conversion, and getting this wrong is
  silent.** VOC's PNGs are palette images whose raw bytes are the class indices;
  resolving the palette turns classes `[0, 1, 15]` into `[0, 38, 147]`, which
  trains and scores perfectly happily against labels that mean nothing. Use
  `load_label_map`, not `load_mask`, for anything multi-class — including

## Its board

<!-- visbench:board task=generic_segmentation metrics=f1,iou,pixel_acc heading=3 -->
### generic_segmentation

| backbone | `iou` | `f1` | `pixel_acc` |
| --- | --- | --- | --- |
| `dino_vitb8` | **0.7790** | 0.8522 | 0.9310 |
| `dinov2_vitb14` | 0.7735 | **0.8537** | **0.9412** |
| `dinov2_vits14` | 0.7679 | 0.8463 | 0.9396 |
| `mae_vitb16` | 0.7302 | 0.8136 | 0.9238 |
| `dino_vitb16` | 0.7242 | 0.8138 | 0.9151 |
| `sam_vitb16` | 0.7167 | 0.8051 | 0.9152 |
| `clip_vitb16` | 0.7007 | 0.7987 | 0.9148 |
| `supervised_vitb16` | 0.6725 | 0.7686 | 0.9021 |
| `siglip_vitb16` | 0.6478 | 0.7633 | 0.8901 |
| `clip_vitb32` | 0.6154 | 0.7274 | 0.8887 |
| `clip_convnext_base` | 0.5871 | 0.7071 | 0.8748 |
| `convnext_base` | 0.5816 | 0.7005 | 0.8671 |
| `resnet50` | 0.5403 | 0.6659 | 0.8550 |
| `resnet18` | 0.5366 | 0.6624 | 0.8498 |

Ordered by `iou`, which **disagrees with `f1`, `pixel_acc`** — this task does not rank its backbones the same way twice, so the row order is one of several defensible ones.

<sub>generic_segmentation on voc_binary/val, protocol=visbench_binary_seg+std, frozen [b0bb7af7]</sub>
<!-- /visbench:board -->

**`clip_convnext_base`'s last place is a fact about the fit, not about its
features.** It is repeatable (t = +44 over the row above it), but the linear
head fits raw features at a fixed learning rate and this column's features
are ~9x smaller than `convnext_base`'s. Moved onto each other's scale — a
constant, which removes nothing a linear head could use — the two **swap**:
`clip_convnext_base` rises to 11th (IoU 0.5605) and `convnext_base` falls to
13th (0.4934). A seed sweep cannot see this, because every seed shares the
scale; the control is in
[`CORPUS_FINDINGS.md`](https://github.com/turhancan97/VisBench/blob/main/CORPUS_FINDINGS.md)
under 24b.

## Run it

[`examples/segment.py`](https://github.com/turhancan97/VisBench/blob/main/examples/segment.py) is the whole path, end to end, on a real backbone.

```bash
python examples/segment.py --data /path/to/dataset
```
