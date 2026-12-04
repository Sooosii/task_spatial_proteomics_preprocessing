"""The `uns` block every metrics_proteomics component owes `file_score.yaml`.

A metric only ranks preprocessing methods on the axis it was designed for.
`median_signal_to_background_ratio`, for instance, declares
`task=(Task.IMAGE_CORRECTION,)`: comparing two *segmentation* methods on it
compares how much background each mask happens to include, not how well either
one found cells. The benchmark used to report all 82 ids against every chain,
which made that mistake easy to commit and impossible to see in the score file.

`sprotmetrics` already records the axis, the direction and the strength of each
id. This module copies them into `uns` next to the values, so the score file
carries enough to say which comparisons a number supports. Nothing is dropped
here: filtering is the reader's decision, and a chain is the baseline for one
axis while varying another.

Ids the registry does not know are reported with task `unregistered` rather
than guessed at or silently discarded, so the drift shows up in the output
instead of in a later analysis.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import sprotmetrics as spm

#: Placeholder task for an emitted id with no registry entry.
UNREGISTERED = "unregistered"

#: Separator inside a single metric's task string. `,` is taken: the task
#: values themselves contain spaces but no semicolons, and `;` is what Viash
#: uses for multiple values.
TASK_SEP = ";"


def annotate(metric_ids) -> dict[str, np.ndarray]:
    """Task, direction and strength for each id, in the order given."""
    tasks, directions, strengths = [], [], []
    for metric_id in metric_ids:
        try:
            info = spm.get_metric(metric_id)
        except KeyError:
            tasks.append(UNREGISTERED)
            directions.append(UNREGISTERED)
            strengths.append(UNREGISTERED)
            continue
        tasks.append(TASK_SEP.join(t.value for t in info.task))
        directions.append(info.direction.value)
        strengths.append(info.strength.value)
    return {
        "metric_tasks": np.array(tasks, dtype=object),
        "metric_directions": np.array(directions, dtype=object),
        "metric_strengths": np.array(strengths, dtype=object),
    }


def score_uns(scores: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Ids, values and annotations, from one component's scores mapping.

    The ids keep the mapping's order, which is the order the metric family
    emits them in and the order `file_score.yaml` requires the values to match.
    """
    metric_ids = list(scores)
    return {
        "metric_ids": np.array(metric_ids, dtype=object),
        "metric_values": np.array([scores[m] for m in metric_ids], dtype=float),
        **annotate(metric_ids),
    }
