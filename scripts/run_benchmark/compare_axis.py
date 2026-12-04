#!/usr/bin/env python3
"""Compare methods on one preprocessing axis, using only the metrics that score it.

`run_benchmark` computes every metric on every chain, which is the right thing
to store: a chain is the baseline for one axis while it varies another, so the
workflow cannot know in advance which numbers a reader wants. It is the wrong
thing to *read* undifferentiated. Most ids in a score file say nothing about
most comparisons -- `median_signal_to_background_ratio` is an image-correction
metric, so ranking segmentation methods on it ranks how much background each
mask happens to include, not how well either found cells.

So this reads `score_uns.yaml` and, per axis, keeps the chains that vary that
axis (plus the baseline, which is a point on every axis) and the metrics whose
declared `task` includes it. Metrics that declare no direction are printed
below the ranked ones rather than hidden: they describe, and knowing that a
segmentation found 202 cells rather than 147 matters even though neither is
"better".

Usage:
    compare_axis.py output/mibi_test/score_uns.yaml
    compare_axis.py score_uns.yaml --axis segmentation --strong-only
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import yaml

#: Workflow step type -> the `Task` value sprotmetrics records for it. The two
#: vocabularies are separate on purpose: a step is a place in the pipeline, a
#: task is a question a metric can answer.
STEP_TO_TASK = {
    "image_correction": "image correction",
    "segmentation": "segmentation",
    "aggregation": "aggregation",
    "qc": "QC",
    "normalization": "normalization",
}

#: A metric declaring this scores every axis.
ALL_AXES = "all axes"

#: Written by src/utils/metric_annotations.py for an id with no registry entry.
UNREGISTERED = "unregistered"

TASK_SEP = ";"

RANKABLE = {"higher is better", "lower is better"}

ARROW = {"higher is better": "↑", "lower is better": "↓"}


def load(path: Path) -> list[dict]:
    records = yaml.safe_load(path.read_text())
    if not records:
        raise SystemExit(f"{path} is empty")
    if "metric_tasks" not in records[0]:
        raise SystemExit(
            f"{path} carries no metric_tasks; it predates the registry annotations. "
            "Re-run the benchmark, or filter by hand against sprotmetrics.list_metrics()."
        )
    return records


def component_at(record: dict, step_type: str) -> str | None:
    """The method variant this chain ran at one step."""
    for step in record["steps"]:
        if step.get("type") == step_type:
            return step.get("component_variant") or step.get("component_id")
    return None


def collect(records: list[dict], axis: str, *, keep_unregistered: bool) -> tuple[dict, dict]:
    """`{method: {metric_id: value}}` and `{metric_id: (direction, strength)}` for one axis."""
    task = STEP_TO_TASK[axis]
    by_method: dict[str, dict[str, float]] = defaultdict(dict)
    info: dict[str, tuple[str, str]] = {}

    for record in records:
        if record.get("varied_step") not in (axis, "baseline"):
            continue
        method = component_at(record, axis)
        if method is None:
            continue
        ids = record["metric_ids"]
        values = record["metric_values"]
        tasks = record["metric_tasks"]
        directions = record["metric_directions"]
        strengths = record["metric_strengths"]
        for metric_id, value, tasks_s, direction, strength in zip(
            ids, values, tasks, directions, strengths, strict=True
        ):
            declared = tasks_s.split(TASK_SEP)
            if tasks_s == UNREGISTERED:
                if not keep_unregistered:
                    continue
            elif task not in declared and ALL_AXES not in declared:
                continue
            by_method[method][metric_id] = value
            info[metric_id] = (direction, strength)

    return dict(by_method), info


def fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, float) and (abs(value) >= 1000 or (value and abs(value) < 0.001)):
        return f"{value:.3g}"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def report(axis: str, by_method: dict, info: dict, *, strong_only: bool) -> None:
    if not by_method:
        print(f"\n## {axis}: no chains varied this step\n")
        return

    methods = sorted(by_method)
    ranked = sorted(m for m, (d, _) in info.items() if d in RANKABLE)
    if strong_only:
        ranked = [m for m in ranked if info[m][1] == "strong"]
    descriptive = sorted(m for m in info if m not in ranked)

    width = max([len(m) for m in info] + [20]) + 3
    cols = max(len(m) for m in methods) + 2

    print(f"\n## {axis}  --  {len(methods)} methods, {len(info)} metrics score this axis\n")
    header = "metric".ljust(width) + "".join(m.rjust(cols) for m in methods)
    print(header)
    print("-" * len(header))

    def rows(ids: list[str], note: str) -> None:
        if not ids:
            return
        print(f"\n{note}")
        for metric_id in ids:
            direction, strength = info[metric_id]
            mark = ARROW.get(direction, " ")
            weak = "  (weak)" if strength == "weak" else ""
            label = f"{mark} {metric_id}{weak}"
            print(label.ljust(width) + "".join(fmt(by_method[m].get(metric_id)).rjust(cols) for m in methods))

    rows(ranked, "ranked:")
    rows(descriptive, "descriptive (no direction -- read, do not rank):")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scores", type=Path, help="score_uns.yaml from run_benchmark.")
    ap.add_argument("--axis", choices=sorted(STEP_TO_TASK), action="append", help="Repeatable; default is all.")
    ap.add_argument("--strong-only", action="store_true", help="Drop metrics the registry marks weak.")
    ap.add_argument(
        "--include-unregistered",
        action="store_true",
        help="Also show ids with no registry entry. Their axis is unknown, so they are shown on every axis.",
    )
    args = ap.parse_args()

    records = load(args.scores)

    unregistered = {
        metric_id
        for record in records
        for metric_id, tasks_s in zip(record["metric_ids"], record["metric_tasks"], strict=True)
        if tasks_s == UNREGISTERED
    }

    total = len({metric_id for record in records for metric_id in record["metric_ids"]})
    print(f"{args.scores}: {len(records)} records, {total} distinct metric ids")
    if unregistered:
        print(
            f"\n!! {len(unregistered)} ids have no sprotmetrics registry entry, so their axis, "
            f"direction and strength are unknown:\n   {', '.join(sorted(unregistered))}"
        )
        if not args.include_unregistered:
            print("   (excluded below; pass --include-unregistered to show them anyway)")

    for axis in args.axis or sorted(STEP_TO_TASK):
        by_method, info = collect(records, axis, keep_unregistered=args.include_unregistered)
        report(axis, by_method, info, strong_only=args.strong_only)


if __name__ == "__main__":
    main()
