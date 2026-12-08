"""Smoke test for the reference-agreement metric component.

Scores masks against the fixture store's own labels: the labels themselves
must agree perfectly, a degraded copy must not, a store without labels must
give NaN, and labels on another pixel grid must be refused.
"""

import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np

## VIASH START
meta = {
    "name": "segmentation_agreement",
    "executable": "target/executable/metrics_proteomics/segmentation_agreement/segmentation_agreement",
    "resources_dir": "src/testing",
}
## VIASH END

sys.path.insert(0, meta["resources_dir"])
import isp_fixtures  # noqa: E402

work = Path("test_work")
work.mkdir(exist_ok=True)

EXPECTED_IDS = [
    "object_f1_at_iou_50", "object_precision_at_iou_50", "object_recall_at_iou_50",
    "object_f1_at_iou_25", "foreground_dice", "merge_rate", "split_rate",
]

store = work / "fixture.zarr"
isp_fixtures.make_spatialdata_zarr(store)
reference = isp_fixtures.build_labels()


def score(labels, zarr, tag, check=True):
    labels_path = work / f"labels_{tag}.npy"
    out = work / f"agreement_{tag}.h5ad"
    np.save(labels_path, labels)
    res = subprocess.run(
        [meta["executable"], "--input_labels", str(labels_path), "--input_zarr", str(zarr), "--output", str(out)],
        capture_output=True, text=True,
    )
    if check:
        assert res.returncode == 0, res.stderr[-3000:]
        uns = ad.read_h5ad(out).uns
        assert list(uns["metric_ids"]) == EXPECTED_IDS, list(uns["metric_ids"])
        assert len(uns["metric_values"]) == len(EXPECTED_IDS)
        return dict(zip(uns["metric_ids"], uns["metric_values"])), uns, res
    return None, None, res


print(">> The reference agrees with itself", flush=True)
same, uns, _ = score(reference, store, "same")
for m in ("object_f1_at_iou_50", "object_precision_at_iou_50", "object_recall_at_iou_50",
          "object_f1_at_iou_25", "foreground_dice"):
    assert same[m] == 1.0, (m, same[m])
assert same["merge_rate"] == 0.0 and same["split_rate"] == 0.0
assert uns["labels_key"] == "fixture_cell"
assert uns["n_reference_objects"] == uns["n_predicted_objects"] == int(reference.max())
assert len(uns["metric_tasks"]) == len(EXPECTED_IDS)

print(">> Merging two cells lowers the scores", flush=True)
merged = reference.copy()
merged[merged == 2] = 1
worse, _, _ = score(merged, store, "merged")
assert worse["object_f1_at_iou_50"] < 1.0
assert worse["merge_rate"] > 0.0
assert worse["foreground_dice"] == 1.0, "merging moves no pixel, so the foreground still agrees"

print(">> A store without labels gives NaN", flush=True)
bare = work / "bare.zarr"
isp_fixtures.make_spatialdata_zarr(bare, with_labels=False)
nan, uns, _ = score(reference, bare, "bare")
assert all(np.isnan(v) for v in nan.values()), nan
assert uns["labels_key"] == "none"

print(">> Refusing reference labels on another grid", flush=True)
shifted = work / "shifted.zarr"
isp_fixtures.make_spatialdata_zarr(shifted, labels_offset=(7.0, 0.0))
_, _, res = score(reference, shifted, "shifted", check=False)
assert res.returncode != 0, "labels translated against the image must be refused"
assert "same pixel grid" in res.stderr, res.stderr[-2000:]

print(">> Refusing masks of another shape", flush=True)
_, _, res = score(reference[:32], store, "cropped", check=False)
assert res.returncode != 0, "masks that do not match the reference shape must be refused"

print(">> All checks passed", flush=True)
