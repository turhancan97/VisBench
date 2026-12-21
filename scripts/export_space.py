"""Export the leaderboard as JSON for the Hugging Face Space (#191).

    python scripts/export_space.py            # writes space/data.json
    python scripts/export_space.py --check    # exit 1 if space/data.json is stale

The Space is a static page, so everything it shows is in this file, and this
file is generated, never hand-edited, from the same corpus and the same
functions as ``LEADERBOARD.md``: ``group_comparable`` and
``latest_per_backbone`` decide which cells form a board, ``rank`` orders it by
its ``HEADLINE_METRICS`` entry, and ``board_columns`` decides which columns may
be shown. A fast test pins the committed file against a fresh export, and every
board's row order against ``LEADERBOARD.md``.

Each adjacent pair carries its seed-sweep verdict (ordered / tied / reversed),
computed exactly as ``tests/results/test_sweep_totals.py`` computes the totals
the docs quote, so a reader is never shown a tie as a ranking. Boards with no
committed sweep (the three zero-shot probes, and ``scene_classification``,
whose sweep is held out) carry ``pairs: null`` and the page says so.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import visbench  # noqa: E402
from visbench.results.leaderboard import (  # noqa: E402
    group_comparable,
    latest_per_backbone,
    metric_direction,
    pinned_to_keys,
    rank,
)
from visbench.results.render import CAVEATS, HEADLINE_METRICS, board_columns  # noqa: E402
from visbench.results.writer import iter_records  # noqa: E402

CORPUS = ROOT / "results" / "corpus" / "visbench.jsonl"
SWEEP_DIR = ROOT / "results" / "controls" / "seeds"
POSE_SWEEP = ROOT / "results" / "controls" / "pose_seeds.jsonl"
OUT = ROOT / "space" / "data.json"

#: Two-sided 5% critical value of t with four degrees of freedom (five seeds),
#: the threshold ``test_sweep_totals.py`` uses.
T_CRITICAL_N5 = 2.776

LEVEL_ORDER = {"high_level": 0, "mid_level": 1, "low_level": 2}

#: How the page names each task, what it asks, and on which data. Display only:
#: the record's own ``task`` and ``dataset`` fields stay what the corpus says
#: (several say just ``val``, which is why the dataset is restated here).
TASKS: dict[str, tuple[str, str, str]] = {
    "classification": ("Object Classification", "Which object category?", "Imagenette"),
    "scene_classification": ("Scene Classification", "Which kind of place?", "Places365"),
    "fine_grained_classification": (
        "Fine-grained Classification",
        "Which bird species?",
        "CUB-200-2011",
    ),
    "vehicle_classification": (
        "Vehicle Classification",
        "Which car model?",
        "Stanford Cars (pinned split)",
    ),
    "retrieval": ("Image Retrieval", "Are nearest neighbours the same class?", "Imagenette"),
    "detection": ("Object Detection", "Where are the objects, and what are they?", "PASCAL VOC"),
    "semantic_segmentation": (
        "Semantic Segmentation",
        "Which class is each pixel?",
        "PASCAL VOC 2012",
    ),
    "instance_segmentation": (
        "Instance Segmentation",
        "Which pixels belong to each object?",
        "PASCAL VOC 2012",
    ),
    "scene_parsing": ("Scene Parsing", "Which of 40 indoor classes is each pixel?", "NYUv2-40"),
    "correspondence": (
        "Correspondence",
        "Which pixel matches which across two views?",
        "Imagenette homographies",
    ),
    "depth": ("Depth Estimation", "How far away is each pixel?", "NYUv2"),
    "surface_normal": ("Surface Normals", "Which way does each surface face?", "NYUv2"),
    "generic_segmentation": (
        "Figure-Ground Segmentation",
        "Object or background?",
        "PASCAL VOC 2012",
    ),
    "similarity": ("Perceptual Similarity", "Which image looks closer to people?", "NIGHTS"),
    "occlusion_edge": ("Occlusion Edges", "Where does depth break?", "Taskonomy"),
    "relative_pose": ("Relative Camera Pose", "How did the camera move?", "NAVI"),
    "edge": ("Texture Edges", "Where does intensity change?", "Taskonomy"),
    "corner": ("Corners", "Where are the corners?", "Taskonomy"),
    "keypoints2d": ("2D Keypoints", "Where are the salient points?", "Taskonomy"),
    "orientation": ("Local Orientation", "Which way does local structure run?", "Taskonomy"),
}

#: Display name and training family per backbone. ``sam_vitb16`` is timm's
#: ``vit_base_patch16_224.sam_in1k``: a supervised ViT trained with the
#: sharpness-aware minimisation optimiser, not Segment Anything.
BACKBONES: dict[str, tuple[str, str]] = {
    "dinov2_vits14": ("DINOv2 ViT-S/14", "self-supervised"),
    "dinov2_vitb14": ("DINOv2 ViT-B/14", "self-supervised"),
    "dino_vitb16": ("DINO ViT-B/16", "self-supervised"),
    "dino_vitb8": ("DINO ViT-B/8", "self-supervised"),
    "mae_vitb16": ("MAE ViT-B/16", "self-supervised"),
    "clip_vitb16": ("CLIP ViT-B/16", "image-text"),
    "clip_vitb32": ("CLIP ViT-B/32", "image-text"),
    "clip_convnext_base": ("CLIP ConvNeXt-B", "image-text"),
    "siglip_vitb16": ("SigLIP ViT-B/16", "image-text"),
    "supervised_vitb16": ("Supervised ViT-B/16", "supervised"),
    "sam_vitb16": ("ViT-B/16 (SAM optimiser)", "supervised"),
    "convnext_base": ("ConvNeXt-B", "supervised"),
    "resnet50": ("ResNet-50", "supervised"),
    "resnet18": ("ResNet-18", "supervised"),
}


def _sweeps() -> dict[str, Path]:
    found = {path.stem: path for path in SWEEP_DIR.glob("*.jsonl")}
    found["relative_pose"] = POSE_SWEEP
    return found


def _pairs(task: str, order: list[str], corpus: list) -> list[dict] | None:
    """Verdicts for each adjacent pair of ``order``, or ``None`` with no sweep."""
    path = _sweeps().get(task)
    if path is None:
        return None
    metric = HEADLINE_METRICS[task]
    sign = 1.0 if metric_direction(metric) == "higher" else -1.0
    sweep = [r for r in iter_records(path) if r.task == task]
    # The sweep is read against the board it was fitted on (23a); its order must
    # be the published one, or a verdict would describe a different pair.
    pinned = pinned_to_keys([r for r in corpus if r.task == task], sweep)
    (group,) = group_comparable(pinned).values()
    pinned_order = [r.backbone for r, _ in rank(latest_per_backbone(group), metric)]
    if pinned_order != order:
        raise RuntimeError(f"{task}: the sweep's board is ordered differently from the corpus")

    scores: dict[str, dict[int, float]] = {}
    for record in sweep:
        scores.setdefault(record.backbone, {})[record.seed] = record.metrics[metric]
    pairs = []
    for better, worse in zip(order, order[1:], strict=False):
        shared = sorted(set(scores.get(better, {})) & set(scores.get(worse, {})))
        if len(shared) < 2:
            pairs.append({"verdict": None, "t": None, "seeds": len(shared)})
            continue
        diffs = [sign * (scores[better][s] - scores[worse][s]) for s in shared]
        sd = statistics.stdev(diffs)
        t = statistics.mean(diffs) / (sd / len(diffs) ** 0.5) if sd else float("inf")
        verdict = "ordered" if t >= T_CRITICAL_N5 else "reversed" if t <= -T_CRITICAL_N5 else "tied"
        pairs.append({"verdict": verdict, "t": round(t, 2), "seeds": len(shared)})
    return pairs


def export() -> dict:
    corpus = list(iter_records(CORPUS))
    groups = group_comparable(corpus)
    boards = []
    for key, records in groups.items():
        cells = latest_per_backbone(records)
        task = cells[0].task
        headline = HEADLINE_METRICS[task]
        ranked, extra = board_columns(cells)
        ordered = [r for r, _ in rank(cells, headline)]
        order = [r.backbone for r in ordered]
        label, question, dataset_label = TASKS[task]
        boards.append(
            {
                "task": task,
                "label": label,
                "question": question,
                "dataset_label": dataset_label,
                "level": key.level,
                "protocol": key.protocol,
                "dataset": key.dataset,
                "split": key.split,
                "headline": headline,
                "metrics": [
                    {"name": m, "higher_is_better": metric_direction(m) == "higher"} for m in ranked
                ],
                "context": extra,
                "caveat": CAVEATS.get(task),
                "describe": key.describe(),
                "rows": [
                    {
                        "backbone": r.backbone,
                        "values": {m: r.metrics[m] for m in [*ranked, *extra]},
                    }
                    for r in ordered
                ],
                "pairs": _pairs(task, order, corpus),
            }
        )
    boards.sort(key=lambda b: (LEVEL_ORDER.get(b["level"], 9), b["task"]))
    backbones = sorted({row["backbone"] for b in boards for row in b["rows"]})
    return {
        "visbench_version": visbench.__version__,
        "corpus_records": len(corpus),
        "board_cells": sum(len(b["rows"]) for b in boards),
        "backbones": backbones,
        "backbone_info": {
            name: {"label": BACKBONES[name][0], "family": BACKBONES[name][1]} for name in backbones
        },
        "boards": boards,
    }


def render(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=False, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the file is stale")
    args = parser.parse_args(argv)
    text = render(export())
    if args.check:
        current = OUT.read_text() if OUT.is_file() else ""
        if current != text:
            print(f"{OUT.relative_to(ROOT)} is stale: run scripts/export_space.py")
            return 1
        print(f"{OUT.relative_to(ROOT)} is current")
        return 0
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
