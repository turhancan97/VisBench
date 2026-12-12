"""Deciding which result records may be compared, and ranking the ones that may.

The schema has carried the fields a leaderboard needs since v0.1 (see
``schema.py``). What it has never carried is the *rules* — which pairs of
records answer the same question and which merely look alike. Those rules have
lived as prose in ``CLAUDE.md``, which means every table in this repository was
assembled by hand against them, and one of those tables had already drifted by
the time it was noticed.

This module is those rules as code. It deliberately does no rendering and no
I/O beyond what ``writer.py`` already provides: a number that should not have
been put in a table is wrong long before anyone formats it.

The governing idea is **comparability**, not similarity. Two records are
comparable when every choice that decides *what the number means* agrees, so
that the only remaining difference is the thing being ranked. Anything else is
refused rather than silently ranked, because the failure this module exists to
prevent looks exactly like a result.
"""

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import astuple, dataclass
from typing import Literal

from visbench.results.schema import ResultRecord

__all__ = [
    "CONTEXT_PREFIXES",
    "strip_context_prefix",
    "ComparabilityKey",
    "Direction",
    "IncomparableRecords",
    "UnknownMetric",
    "before_protocol_corrections",
    "comparability_key",
    "drop_superseded_protocols",
    "group_comparable",
    "is_context_metric",
    "latest_per_backbone",
    "metric_direction",
    "pinned_to_keys",
    "rank",
    "ranking_disagreements",
    "shared_metrics",
]

Direction = Literal["higher", "lower"]

#: Prefixes :meth:`BaseTask.context_metrics` uses for values that travel beside
#: a score without being one.
#:
#: **A context metric qualifies a score from either side, and both sides are
#: here.** ``ceiling_`` says what was *available*: ``recall@1px`` has a ceiling
#: of 0.015 on DINOv2 ViT-S/14 at 224px, so the score alone says the wrong
#: thing. ``floor_`` says what was *already free*: pose pairs drawn within 120
#: degrees have a median relative rotation near 65, so predicting a constant
#: scores about 67 and a backbone reading 66 is at chance rather than weak.
#:
#: Ranking backbones by either would rank the split rather than the
#: representation — a ceiling falls with the feature grid and a floor is a
#: property of the draw — so :func:`metric_direction` refuses both.
CONTEXT_PREFIXES: tuple[str, ...] = ("ceiling_", "floor_")

#: Which direction is better, per metric name.
#:
#: Names are deliberately listed rather than inferred from a suffix. ``mean``
#: and ``median`` are surface-normal *angular error* in degrees, where lower is
#: better; nothing about the word says so, and a heuristic that guessed from
#: "mean" would get it backwards and produce a leaderboard ranked upside down.
#:
#: Several names are shared by tasks that measure different things in different
#: units — ``rmse`` is metres for depth, degrees for surface normals and target
#: units for a magnitude probe; ``d1`` is a depth ratio threshold and an angular
#: one. They agree on *direction*, which is all this table claims. Keeping them
#: apart is :func:`comparability_key`'s job, and it does it by requiring the
#: task to match.
METRIC_DIRECTIONS: dict[str, Direction] = {
    # classification, retrieval, similarity
    "top1": "higher",
    "top5": "higher",
    "accuracy": "higher",
    "precision": "higher",
    "recall": "higher",
    "f1": "higher",
    # segmentation
    "iou": "higher",
    "binary_iou": "higher",
    "miou": "higher",
    "miou_per_image": "higher",
    "pixel_acc": "higher",
    "mean_acc": "higher",
    # depth and surface normals
    "d1": "higher",
    "d2": "higher",
    "d3": "higher",
    "abs_rel": "lower",
    "mean": "lower",
    "median": "lower",
    # gradient orientation (low-level) — degrees of angular error
    "orientation_error": "lower",
    # relative camera pose — geodesic rotation error in degrees, and the
    # translation residual in metres. Read either against `floor_`: a row at
    # the floor is at chance, which is a different claim from weak.
    "rotation_error_deg": "lower",
    "rotation_median_deg": "lower",
    "translation_error": "lower",
    # relative depth — the fraction of point pairs ordered correctly.
    # `ordinal_vertical` is deliberately NOT here: it is a baseline, so it goes
    # in DIAGNOSTIC_METRICS below and `metric_direction` refuses it.
    "ordinal_accuracy": "higher",
    # dense regression, shared by depth, normals and the magnitude probes
    "rmse": "lower",
    "mae": "lower",
    # magnitude probes
    "correlation": "higher",
    "edge_correlation": "higher",
    "keypoint_correlation": "higher",
    "corner_correlation": "higher",
    "occlusion_edge_correlation": "higher",
    # retrieval
    "mAP": "higher",
    # detection
    "map_50": "higher",
    "map_50_95": "higher",
    "mask_map_50": "higher",
    "mask_map_50_95": "higher",
    "box_map_50": "higher",
}

#: Directions for metrics whose names carry a **parameter** after ``@``.
#:
#: `retrieval` emits ``recall@1``/``recall@5``/``recall@10`` and
#: `correspondence` emits ``recall@1p`` and ``auc@0.5p`` — the k, or the pixel
#: threshold, is part of the name. Enumerating every value is impossible: the
#: thresholds are a constructor argument, so ``recall@3px`` is one CLI flag away
#: from existing.
#:
#: This is still a listed table, not the name heuristic the module refuses
#: elsewhere. The names are *generated*, by ``f"recall@{k}"`` in
#: ``metrics/retrieval.py`` and ``f"auc@{format_threshold(...)}"`` in
#: ``metrics/correspondence.py``, so the stem before ``@`` **is** the metric's
#: identity and the suffix is only which setting of it. Reading the stem is
#: parsing a known format, not guessing from a word.
#:
#: Found by running the real corpus: `retrieval` and `correspondence` both
#: ranked *nothing*, because every metric they emit is parametrised and none was
#: in the exact table. `shared_metrics` skips a name it cannot direct, so two of
#: twelve probes produced an empty leaderboard section rather than an error.
PARAMETRISED_METRIC_DIRECTIONS: dict[str, Direction] = {
    "recall": "higher",
    "auc": "higher",
    # relative_pose: `rotation_acc@15deg` / `@30deg`, generated by
    # `f"rotation_acc@{threshold:g}deg"` from a constructor argument.
    "rotation_acc": "higher",
}

#: Metrics that are diagnostics rather than scores, so ranking on one is
#: refused. These are not context metrics — they carry no ``ceiling_`` prefix
#: and a task returns them from ``evaluate`` like any other number.
#:
#: ``classes_scored`` is the sharp case. It is mAP's actual denominator, and it
#: is **not always** ``num_classes``: a class with no non-difficult objects
#: scores ``None`` and is excluded. So two detection runs whose
#: ``classes_scored`` differ have divided by different numbers, and comparing
#: their mAP compares two different averages. :func:`rank` checks it rather
#: than ranking it.
DIAGNOSTIC_METRICS: frozenset[str] = frozenset(
    {
        "classes_scored",
        "tie_rate",
        "num_corr",
        # How many detections survived the score threshold and NMS, and how many
        # correspondences were proposed. Both describe how much the probe emitted,
        # not how good any of it was: a head that fires everywhere scores higher
        # on these and worse on mAP.
        "detections_per_image",
        "num_matches",
        # What "the lower point in the image is nearer" scores on relative
        # depth's own pairs. It needs no features at all and reaches 65% on
        # NYUv2, because indoor depth increases with height in the frame -- so
        # it is the number that says whether an ordinal accuracy beat anything.
        # Ranking on it would order runs by how floor-dominated their frames
        # were.
        "ordinal_vertical",
    }
)

#: Diagnostics that must *agree* across a comparison, because they say what the
#: score averaged over. A mismatch is refused, not reported alongside.
GUARD_METRICS: tuple[str, ...] = ("classes_scored",)


class IncomparableRecords(ValueError):
    """Raised when records that do not answer the same question are compared."""


class UnknownMetric(KeyError):
    """Raised for a metric with no recorded direction.

    Deliberately fatal rather than defaulted to "higher is better". A new
    lower-is-better metric defaulting the wrong way produces a leaderboard
    ranked precisely backwards, which reads as a surprising finding rather than
    as a bug.
    """


@dataclass(frozen=True)
class ComparabilityKey:
    """Everything that must agree before two records may be ranked together.

    The backbone is deliberately **not** part of this key — it is the thing
    being compared. Everything else is.

    Attributes
    ----------
    task / level:
        Which probe. This is also what keeps ``rmse``-in-metres apart from
        ``rmse``-in-degrees, since both are recorded under the same name.
    protocol:
        From ``task_params["protocol"]``, or ``None`` for a task that declares
        none. Two probes can read the same dataset under the same task name and
        still not be comparable — v0.4.0 shipped a CLI that let ``edge`` record
        a keypoint number under ``visbench_edge_regression``.
    dataset / split / dataset_fingerprint:
        The data. The fingerprint is what distinguishes two runs over folders
        that share a name, and a limited split from a full one.
    finetuned / finetune_blocks / finetune_backbone_lr:
        A frozen score asks what a representation already carries; a fine-tuned
        one asks what it can be adapted into. Ranking across the two is
        meaningless, and this is the field that makes it impossible.
        ``trainable_params`` is deliberately excluded — it differs between
        ViT-S and ViT-B for the *same* setting, so including it would make two
        legitimately comparable runs look incomparable.
    pooling / feature_mode / layers:
        What representation the task **asked** the backbone for.

        ``pooling`` here is the *requested* value, not the resolved one the
        record's own ``pooling`` field carries, and the difference decides
        whether this library can compare a CNN to a ViT at all. ``"default"``
        resolves to ``cls`` on a ViT and ``mean`` on a CNN, so keying on the
        resolution splits every pooled-feature probe in half along an
        architectural line: measured on the six-backbone corpus, classification,
        retrieval, correspondence and similarity each became two groups, and
        ``resnet50`` — which tops two of those boards — could not be ranked
        against DINOv2 at all.

        The request is the protocol; the resolution is a property of the
        backbone. Two runs that both asked for ``default`` ran the same
        protocol. Two that named ``cls`` and ``mean`` explicitly did not, and
        still land in different groups, which is the behaviour worth keeping.

        Schema v6 and earlier recorded only the resolved value, so those records
        fall back to it — they are then comparable with each other exactly as
        before, and not with v7 records whose request differed.
    task_params / dataset_params:
        Everything else that decides what the number means, as sorted tuples so
        the key stays hashable. Conservative on purpose: ``dataset_params``
        carries ``target_transform``, which is what separates the ``log1p``
        occlusion-edge number from a linear-space one, and ``task_params``
        carries the training budget, which is what separates a probe trained for
        forty epochs from one trained for ten. Neither can be ranked against
        the other, and enumerating "the settings that matter" would mean this
        module needed editing every time a task grew one.
    """

    task: str
    level: str
    protocol: str | None
    dataset: str
    split: str
    dataset_fingerprint: str | None
    finetuned: bool
    finetune_blocks: int | None
    finetune_backbone_lr: float | None
    pooling: str
    feature_mode: str
    layers: tuple[int, ...] | None
    task_params: tuple[tuple[str, str], ...]
    dataset_params: tuple[tuple[str, str], ...]

    def short_id(self) -> str:
        """Stable 8-hex digest of the whole key.

        Exists because :meth:`describe` is lossy and cannot stop being: it names
        the handful of fields a reader cares about, while the key separates on
        every setting that changes the number's meaning. The real corpus already
        contains a pair this matters for — two `edge` groups identical in task,
        dataset, split, protocol and frozen-ness, differing only in
        ``target_scale`` (65535 against 1000, from 6d-1's sweep, where the first
        scored 0.047 and the second 0.456). Described alone they read as one
        group listed twice.

        A digest rather than a diff because a key has no privileged summary —
        which field differs depends on which two keys you hold.
        """
        payload = repr(astuple(self)).encode("utf-8")
        return hashlib.blake2b(payload, digest_size=4).hexdigest()

    def describe(self, *, with_id: bool = True) -> str:
        """One-line human summary, for error messages and group headings.

        Lossy by design — see :meth:`short_id`, which is appended so two groups
        are never described identically even when their readable parts agree.
        Pass ``with_id=False`` when the caller has already disambiguated.
        """
        parts = [f"{self.task} on {self.dataset}/{self.split}"]
        if self.protocol:
            parts.append(f"protocol={self.protocol}")
        if self.finetuned:
            parts.append(f"finetuned={self.finetune_blocks} blocks")
        else:
            parts.append("frozen")
        summary = ", ".join(parts)
        return f"{summary} [{self.short_id()}]" if with_id else summary


def _freeze(params: dict) -> tuple[tuple[str, str], ...]:
    """Sorted, hashable, comparable-by-value form of an open params dict.

    Values are stringified rather than kept as-is because these dicts hold
    lists (``iou_thresholds``, ``layers``) and nested dicts, neither of which
    is hashable, and because ``1`` and ``1.0`` arriving from JSON should not
    split a group. ``repr`` is stable within a run and that is all this needs —
    the value is never read back out, only compared.
    """
    return tuple(sorted((str(key), repr(value)) for key, value in params.items()))


def comparability_key(record: ResultRecord, *, ignore: Iterable[str] = ()) -> ComparabilityKey:
    """The key under which ``record`` may be ranked against others.

    Parameters
    ----------
    record:
        Any record, of any schema version. Fields a record predates come back
        as ``None`` and simply group with other records that also lack them,
        which is the additive-only schema working as intended.
    ignore:
        ``task_params`` / ``dataset_params`` keys to leave out of the key. The
        escape hatch for a setting that provably does not change what the number
        means — ``batch_size`` on a deterministic evaluation, say. Use it
        knowingly: every name passed here is a claim that two runs differing in
        it are still measuring the same thing.
    """
    ignored = set(ignore)
    task_params = {k: v for k, v in record.task_params.items() if k not in ignored}
    dataset_params = {k: v for k, v in record.dataset_params.items() if k not in ignored}

    finetune = record.finetune or {}
    return ComparabilityKey(
        task=record.task,
        level=record.level,
        protocol=record.task_params.get("protocol"),
        dataset=record.dataset,
        split=record.split,
        dataset_fingerprint=record.dataset_fingerprint,
        finetuned=record.finetune is not None,
        finetune_blocks=finetune.get("blocks"),
        finetune_backbone_lr=finetune.get("backbone_lr"),
        # The request, falling back to the resolution for schema v6 and earlier,
        # which never recorded one. See ComparabilityKey.pooling: keying on the
        # resolved value cannot rank a CNN against a ViT, because "default"
        # means cls on one and mean on the other.
        pooling=record.pooling_requested or record.pooling,
        feature_mode=record.feature_mode,
        layers=tuple(record.layers) if record.layers is not None else None,
        task_params=_freeze(task_params),
        dataset_params=_freeze(dataset_params),
    )


def group_comparable(
    records: Iterable[ResultRecord], *, ignore: Iterable[str] = ()
) -> dict[ComparabilityKey, list[ResultRecord]]:
    """Partition records into groups that may be ranked internally.

    Insertion order is preserved within each group, so a caller that read a
    JSONL file gets its runs back in the order they were written.
    """
    grouped: dict[ComparabilityKey, list[ResultRecord]] = defaultdict(list)
    for record in drop_superseded_protocols(records):
        grouped[comparability_key(record, ignore=ignore)].append(record)
    return dict(grouped)


def is_context_metric(name: str) -> bool:
    """Whether ``name`` is context travelling beside a score rather than a score.

    ``run()`` merges :meth:`BaseTask.context_metrics` into the same flat dict as
    the scores, under a prefix, and refuses a collision. A leaderboard must not
    rank on one: correspondence's ``ceiling_recall@1px`` measures how much of
    the split is *recoverable at all*, and `relative_pose`'s
    ``floor_rotation_error_deg`` what a constant already scores on it. Both are
    properties of the data.
    """
    return name.startswith(CONTEXT_PREFIXES)


def strip_context_prefix(name: str) -> str:
    """``name`` without whichever context prefix it carries, if any.

    ``ceiling_recall@5px`` -> ``recall@5px``; ``floor_rotation_error_deg`` ->
    ``rotation_error_deg``. One helper rather than a ``removeprefix`` per
    caller, since there is now more than one prefix and a caller stripping only
    the first would quietly keep a whole board's floors in its "extra" column.
    """
    for prefix in CONTEXT_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def metric_direction(name: str) -> Direction:
    """``"higher"`` or ``"lower"``, or raise :class:`UnknownMetric`.

    Context metrics raise too. They have a direction in the arithmetic sense
    and no meaning as a ranking, which is the more useful thing to refuse.
    """
    if is_context_metric(name):
        raise UnknownMetric(
            f"{name!r} is context, not a score: it describes the split rather than "
            "the representation, so ranking on it ranks the data."
        )
    if name in DIAGNOSTIC_METRICS:
        raise UnknownMetric(
            f"{name!r} is a diagnostic, not a score. Ranking on it would order runs "
            "by how much was measurable rather than by how well anything did."
        )
    if name in METRIC_DIRECTIONS:
        return METRIC_DIRECTIONS[name]

    # Parametrised names: the stem before "@" identifies the metric, the suffix
    # is which setting of it. Checked after the exact table so a literal name
    # containing "@" could still be listed outright if one ever needs to be.
    stem, separator, _ = name.partition("@")
    if separator and stem in PARAMETRISED_METRIC_DIRECTIONS:
        return PARAMETRISED_METRIC_DIRECTIONS[stem]

    raise UnknownMetric(
        f"No recorded direction for metric {name!r}. Add it to METRIC_DIRECTIONS "
        "(or PARAMETRISED_METRIC_DIRECTIONS if the name carries an '@parameter') "
        "rather than defaulting: a lower-is-better metric assumed "
        "higher-is-better ranks the leaderboard backwards, and that reads as a "
        "finding rather than a bug."
    )


def shared_metrics(records: Iterable[ResultRecord]) -> list[str]:
    """Rankable metric names present on *every* record, in sorted order.

    Context and diagnostic metrics are excluded, as are metrics with no
    recorded direction — this is the "what can I rank these on" question, so a
    name that cannot be ranked is not an answer to it.
    """
    records = list(records)
    if not records:
        return []
    common: set[str] = set(records[0].metrics)
    for record in records[1:]:
        common &= set(record.metrics)
    rankable = []
    for name in common:
        try:
            metric_direction(name)
        except UnknownMetric:
            continue
        rankable.append(name)
    return sorted(rankable)


def _check_comparable(records: list[ResultRecord], *, ignore: Iterable[str]) -> None:
    keys = {comparability_key(record, ignore=ignore) for record in records}
    if len(keys) > 1:
        described = sorted({comparability_key(r, ignore=ignore).describe() for r in records})
        raise IncomparableRecords(
            "These records do not answer the same question and must not be ranked "
            "together:\n  " + "\n  ".join(described)
        )


def _check_guards(records: list[ResultRecord], metric: str) -> None:
    for guard in GUARD_METRICS:
        values = {record.metrics[guard] for record in records if guard in record.metrics}
        if len(values) > 1:
            raise IncomparableRecords(
                f"{guard!r} differs across these records ({sorted(values)}), so their "
                f"{metric!r} values are averages over different denominators. "
                "Ranking them would compare two different quantities."
            )


def rank(
    records: Iterable[ResultRecord],
    metric: str,
    *,
    ignore: Iterable[str] = (),
) -> list[tuple[ResultRecord, float]]:
    """Records sorted best-first on ``metric``, or raise.

    Raises
    ------
    IncomparableRecords
        If the records do not share a :class:`ComparabilityKey`, or if a guard
        metric disagrees across them.
    UnknownMetric
        If ``metric`` has no recorded direction, or is context or a diagnostic.
    KeyError
        If any record lacks ``metric``. Skipping those would quietly rank a
        subset and present it as the whole comparison.

    Notes
    -----
    Ties keep their input order, since :func:`sorted` is stable — two backbones
    that genuinely tie should not be given an ordering by accident.
    """
    records = list(records)
    if not records:
        return []

    direction = metric_direction(metric)
    _check_comparable(records, ignore=ignore)

    missing = [r.backbone for r in records if metric not in r.metrics]
    if missing:
        raise KeyError(
            f"{metric!r} is missing from records for {sorted(set(missing))}. Ranking "
            "the rest would present a partial comparison as a complete one."
        )
    _check_guards(records, metric)

    return sorted(
        ((record, float(record.metrics[metric])) for record in records),
        key=lambda pair: pair[1],
        reverse=direction == "higher",
    )


def ranking_disagreements(
    records: Iterable[ResultRecord],
    *,
    metrics: Iterable[str] | None = None,
    ignore: Iterable[str] = (),
) -> dict[tuple[str, str], tuple[list[str], list[str]]]:
    """Pairs of metrics that order the same records differently.

    Returns ``{(metric_a, metric_b): (order_a, order_b)}`` for every pair whose
    backbone ordering differs, where each order is a list of backbone names
    best-first.

    This exists because **a task can disagree with itself**. On Taskonomy
    normals, DINOv2-S wins on mean angular error while DINOv2-B wins on the
    11.25-degree threshold; quoting one and dropping the other manufactures a
    result. A leaderboard that picks a headline metric silently will do exactly
    that, so the disagreement has to be visible to whatever renders it.

    An empty dict means every metric agrees, which is a real answer and not the
    absence of one.
    """
    records = list(records)
    if len(records) < 2:
        return {}

    names = sorted(metrics) if metrics is not None else shared_metrics(records)
    orders: dict[str, list[str]] = {}
    for name in names:
        orders[name] = [record.backbone for record, _ in rank(records, name, ignore=ignore)]

    disagreements: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            if orders[first] != orders[second]:
                disagreements[(first, second)] = (orders[first], orders[second])
    return disagreements


#: Backbone keys retired by a **correction**, mapped to the key that replaces
#: them. The only way one backbone name may legitimately carry two keys.
#:
#: Every timm row before 23a was preprocessed with its checkpoint's eval crop on
#: top of the dataset's own, so its features covered the central 87.5-95% of a
#: frame whose target spanned all of it (22c). 23a made ``crop_pct=1.0`` the
#: default, which moves the key, and re-ran those columns. The corpus is
#: append-only, so the old records stay in the file; this table is what lets a
#: board read the new one without the two-keys guard firing -- and **only** for
#: these pairs. An unlisted key change still raises, so this is not a general
#: escape hatch: a new entry is a claim that the old measurement was *wrong*,
#: not merely different, and must say which step showed it.
SUPERSEDED_KEYS: dict[str, str] = {
    f"timm/{model}/224": f"timm/{model}/224/crop1"
    for model in (
        "convnext_base/fb_in1k",
        "resnet18/a1_in1k",
        "resnet50/a1_in1k",
        "vit_base_patch16_224/mae",
        "vit_base_patch16_224/dino",
        "vit_base_patch8_224/dino",
        "vit_base_patch16_224/sam_in1k",
        "vit_base_patch16_224/augreg_in1k",
        "vit_base_patch16_siglip_gap_224/webli",
    )
}


#: Boards re-measured under a corrected protocol (25b-2), and the signature a
#: record must carry to be the correction. ``#172`` standardised the features
#: before the linear dense heads, at a learning rate chosen per board (25b-1);
#: ``#173`` put every dense target on its image. ``surface_normal`` and
#: ``instance_segmentation`` take the alignment only: the first failed the
#: standardisation bar (#201), the second does not use a dense head.
#:
#: Like :data:`SUPERSEDED_KEYS` this is a claim that the old measurement was
#: *wrong*, not merely different, and it applies **only** to these tasks. A
#: record of a listed task that lacks the signature is dropped only when the
#: same backbone has a record that carries it, so a column not yet re-run keeps
#: its old cell, and a board half re-run shows two groups and refuses to render
#: rather than mixing them.
SUPERSEDED_PROTOCOLS: dict[str, dict[str, dict[str, object]]] = {
    **{
        task: {
            "task_params": {"standardize": True},
            "dataset_params": {"target_resample": "pil_nearest"},
        }
        for task in (
            "depth",
            "edge",
            "generic_segmentation",
            "keypoints2d",
            "occlusion_edge",
            "scene_parsing",
            "semantic_segmentation",
        )
    },
    # Derived targets are computed after the crop and never resampled, so #173
    # cannot reach them and their records carry no `target_resample` at all.
    # Requiring it would leave these two boards unable to recognise their own
    # re-run -- which is what the first draft of this table did.
    **{task: {"task_params": {"standardize": True}} for task in ("corner", "orientation")},
    **{
        task: {"dataset_params": {"target_resample": "pil_nearest"}}
        for task in ("surface_normal", "instance_segmentation")
    },
}


def carries_successor_protocol(record: ResultRecord) -> bool:
    """Whether ``record`` is a listed task's corrected (25b-2) measurement."""
    signature = SUPERSEDED_PROTOCOLS.get(record.task)
    if signature is None:
        return False
    fields = {"task_params": record.task_params, "dataset_params": record.dataset_params}
    return all(
        fields[field].get(key) == value
        for field, wanted in signature.items()
        for key, value in wanted.items()
    )


def before_protocol_corrections(records: Iterable[ResultRecord]) -> list[ResultRecord]:
    """The records as the boards stood before 25b-2: every corrected cell removed.

    A control fitted against a pre-25b-2 board -- the 24b scale control, the
    resolution control -- must be read against the cells it was fitted on, not
    the corrected ones that replaced them, exactly as :func:`pinned_to_keys`
    gives a seed sweep the cells under its own keys. With the corrections gone,
    :func:`drop_superseded_protocols` has nothing to supersede, so the old
    boards group as they always did.
    """
    return [record for record in records if not carries_successor_protocol(record)]


def drop_superseded_protocols(records: Iterable[ResultRecord]) -> list[ResultRecord]:
    """Remove a listed task's pre-25b-2 records where the correction exists.

    Per (task, backbone): an old record is dropped only when that backbone has a
    record carrying :data:`SUPERSEDED_PROTOCOLS`' signature for that task. A
    *fine-tuned* record is never touched -- it is a different measurement, kept
    apart by ``finetune`` already.
    """
    records = list(records)
    corrected = {
        (record.task, record.backbone)
        for record in records
        if record.finetune is None and carries_successor_protocol(record)
    }
    return [
        record
        for record in records
        if not (
            record.finetune is None
            and record.task in SUPERSEDED_PROTOCOLS
            and (record.task, record.backbone) in corrected
            and not carries_successor_protocol(record)
        )
    ]


def drop_superseded(records: Iterable[ResultRecord]) -> list[ResultRecord]:
    """Remove records whose key a listed correction replaced, **if** the
    replacement is present under the same backbone name.

    A superseded record with no replacement beside it is kept: until a column
    has been re-run, its old measurement is the only one there is, and dropping
    it would delete the row rather than correct it.
    """
    records = list(records)
    present = {(record.backbone, record.backbone_key) for record in records}
    return [
        record
        for record in records
        if not (
            record.backbone_key in SUPERSEDED_KEYS
            and (record.backbone, SUPERSEDED_KEYS[record.backbone_key]) in present
        )
    ]


def pinned_to_keys(
    records: Iterable[ResultRecord], reference: Iterable[ResultRecord]
) -> list[ResultRecord]:
    """The records as a control fitted against them saw them.

    For every ``(task, backbone)`` the ``reference`` records carry -- a seed
    sweep, say -- keep only the records under the reference's own
    ``backbone_key``; every other record passes through. A sweep fitted before a
    listed correction (:data:`SUPERSEDED_KEYS`) is then compared with the cells
    it re-fitted rather than with their replacements, and a sweep re-run under
    the corrected key follows the board forward without an edit.

    Raises if the reference carries two keys for one ``(task, backbone)``,
    since there would be no single board it was fitted against.
    """
    keys: dict[tuple[str, str], str] = {}
    for record in reference:
        cell = (record.task, record.backbone)
        if keys.setdefault(cell, record.backbone_key) != record.backbone_key:
            raise ValueError(
                f"{cell} carries two backbone keys in the reference: "
                f"{keys[cell]} and {record.backbone_key}"
            )
    return [
        record
        for record in records
        if keys.get((record.task, record.backbone), record.backbone_key) == record.backbone_key
    ]


def latest_per_backbone(records: Iterable[ResultRecord]) -> list[ResultRecord]:
    """One record per backbone, keeping the newest by ``timestamp``.

    A results file accumulates re-runs — 6a alone wrote five records for one
    VOC configuration while chasing a timing question. Ranking them all would
    list one backbone several times and let a repeat outvote a single run.

    Timestamps are ISO 8601 UTC (``utc_timestamp``), so lexicographic ordering
    is chronological. Ties keep the last seen, matching "append-only file, later
    line wins".

    Raises
    ------
    ValueError
        If one ``backbone`` name arrives under two different ``backbone_key``
        values. A re-run is the same model measured again; two keys mean two
        *models* -- different weights, resolution or hub ref -- and collapsing
        them would let whichever ran last evict the other from every board it
        appears on, with no rendered field saying the configuration moved.

        This is the same posture ``METRIC_DIRECTIONS`` and ``style_for`` take.
        The alternative is not "a slightly wrong row": it is a corpus number
        replaced by a different measurement wearing its name, which is the one
        failure a leaderboard cannot be allowed to have. Give the second
        configuration its own name -- every backbone constructor takes one.

        The one exception is a key retired by a listed correction
        (:data:`SUPERSEDED_KEYS`): its records are dropped first, when the
        replacement is present, so the board shows the corrected measurement.
    """
    newest: dict[str, ResultRecord] = {}
    keys: dict[str, str] = {}
    for record in drop_superseded(records):
        seen = keys.setdefault(record.backbone, record.backbone_key)
        if seen != record.backbone_key:
            raise ValueError(
                f"{record.backbone!r} appears under two backbone_keys: "
                f"{seen!r} and {record.backbone_key!r}. These are different "
                "models, so ranking them as one row would silently drop one. "
                "Register or construct the second under its own name."
            )
        current = newest.get(record.backbone)
        if current is None or record.timestamp >= current.timestamp:
            newest[record.backbone] = record
    return list(newest.values())
