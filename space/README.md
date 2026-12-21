---
title: VisBench Leaderboard
emoji: 🔭
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: true
license: mit
short_description: 14 vision backbones probed on 20 computer vision tasks
tags:
  - leaderboard
  - computer-vision
  - benchmark
  - dinov2
  - clip
  - siglip
  - self-supervised-learning
  - linear-probing
---

# VisBench leaderboard

An interactive view of the [VisBench](https://github.com/turhancan97/VisBench)
corpus: fourteen pretrained vision backbones (DINOv2, DINO, CLIP, SigLIP, MAE,
SAM, supervised ViTs, ResNets, ConvNeXts), each probed on its frozen features
across twenty tasks in high-, mid- and low-level vision.

Every number is generated from the committed corpus by
[`scripts/export_space.py`](https://github.com/turhancan97/VisBench/blob/main/scripts/export_space.py),
using the same code that renders
[`LEADERBOARD.md`](https://github.com/turhancan97/VisBench/blob/main/LEADERBOARD.md).
Neighbouring rows carry their five-seed re-fit verdict, so a tie is never shown
as a ranking.

Probe your own backbone with `pip install visbench` — see the
[documentation](https://turhancan97.github.io/VisBench/).
