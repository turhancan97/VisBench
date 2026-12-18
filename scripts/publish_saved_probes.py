#!/usr/bin/env python
"""Check heads saved by ``SAVE_DIR=... build_corpus.sh``, then (only if asked) publish them.

    python scripts/publish_saved_probes.py --heads DIR --results PARTS_DIR          # check only
    env -u HF_TOKEN python scripts/publish_saved_probes.py --heads DIR --results PARTS_DIR \\
        --publish --owner turhancan97                                                # upload

Why this exists (25c). The 32 published heads live in repositories that are
already **public**, and ``visbench run --push-to`` uploads with
``create_repo(exist_ok=True)``, which writes straight into an existing public
repository. "Push private, check, then flip public" cannot be done in place, so
the heads are saved locally first and every check runs before anything leaves
the machine:

1. **The run that trained the head reproduces its corpus cell**, within the
   board's measured seed-0 floor (``SEED_ZERO_TOLERANCE``): the head is the
   board's, not some adjacent configuration's.
2. **It loads back with no ``task=``** through :func:`visbench.hub.load_probe`,
   which is how a stranger loads it from the Hub; the 2026-11-25 publication
   found three probes that could not.

Only when every head passes, and only with ``--publish``, is each uploaded to
``<owner>/visbench-<probe>-<backbone>`` as a new commit -- the public step,
which the maintainer approves.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import visbench
from visbench.hub import load_probe
from visbench.results.leaderboard import group_comparable, latest_per_backbone
from visbench.results.render import HEADLINE_METRICS
from visbench.results.schema import ResultRecord
from visbench.results.writer import iter_records

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "results" / "corpus" / "visbench.jsonl"
sys.path.insert(0, str(ROOT / "tests" / "results"))
from test_seed_sweeps import SEED_ZERO_TOLERANCE  # noqa: E402


def published_cell(task: str, backbone: str) -> ResultRecord:
    corpus = [r for r in iter_records(CORPUS) if r.task == task]
    (group,) = group_comparable(corpus).values()
    cells = {cell.backbone: cell for cell in latest_per_backbone(group)}
    return cells[backbone]


def run_record(parts: Path, task: str, backbone: str) -> ResultRecord:
    lines = (parts / f"{task}__{backbone}.jsonl").read_text().splitlines()
    return ResultRecord(**json.loads(lines[-1]))


def check(head: Path, parts: Path) -> tuple[bool, str, ResultRecord, object, object]:
    task, backbone_name = head.stem.removeprefix("visbench-").rsplit("-", 1)
    record = run_record(parts, task, backbone_name)
    cell = published_cell(task, backbone_name)
    metric = HEADLINE_METRICS[task]
    delta = abs(record.metrics[metric] - cell.metrics[metric])
    tolerance = SEED_ZERO_TOLERANCE.get(task, 0.0)
    same_config = (
        record.task_params == cell.task_params
        and record.dataset_fingerprint == cell.dataset_fingerprint
    )
    backbone = visbench.get_backbone(backbone_name)
    probe = load_probe(head, backbone=backbone)  # no task=: as a stranger would
    ok = same_config and delta <= tolerance and probe.name == task
    note = (
        f"{task:22s} {backbone_name:14s} {metric} {record.metrics[metric]:.6f} vs corpus "
        f"{cell.metrics[metric]:.6f} (delta {delta:.1e}, floor {tolerance:.0e}) "
        f"config {'same' if same_config else 'DIFFERS'} load ok -> {'PASS' if ok else 'FAIL'}"
    )
    return ok, note, record, probe, backbone


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True, help="the run's parts dir")
    parser.add_argument("--publish", action="store_true", help="upload; the public step")
    parser.add_argument("--owner", default="turhancan97")
    args = parser.parse_args(argv)

    heads = sorted(args.heads.glob("visbench-*.pt"))
    if not heads:
        print(f"no heads under {args.heads}", file=sys.stderr)
        return 1
    results = [check(head, args.results) for head in heads]
    for _, note, *_ in results:
        print(note, flush=True)
    failed = [note for ok, note, *_ in results if not ok]
    print(f"\n{len(heads) - len(failed)} of {len(heads)} heads pass")
    if failed or not args.publish:
        return 1 if failed else 0

    from visbench.hub import push_probe

    for head, (_, _, record, probe, backbone) in zip(heads, results, strict=True):
        repo_id = f"{args.owner}/{head.stem}"
        url = push_probe(
            probe,
            repo_id,
            backbone=backbone,
            metrics=record.metrics,
            private=False,
            commit_message="Retrain under v0.29.0's protocol (25b-2: standardised features, "
            "aligned targets)",
        )
        print(f"published {url}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
