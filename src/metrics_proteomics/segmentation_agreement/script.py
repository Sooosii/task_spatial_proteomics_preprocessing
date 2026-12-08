"""Segmentation scored against the dataset's reference masks. Thin wrapper over `sprotmetrics`.

`sprotmetrics.segmentation_agreement` reports every reference-based score; this
component publishes the ones that rank segmentations (object F1 and its
precision and recall, foreground Dice, merge and split rates) and leaves out the
raw pixel counts, which only restate the image size.
"""

import sys

import anndata as ad
import numpy as np
import spatialdata as sd
import sprotmetrics as spm

#: Published ids, in order.
METRIC_IDS = [
    "object_f1_at_iou_50",
    "object_precision_at_iou_50",
    "object_recall_at_iou_50",
    "object_f1_at_iou_25",
    "foreground_dice",
    "merge_rate",
    "split_rate",
]


def _clean(value):
    """Treat Viash's 'null' placeholder as absent."""
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in {"", "null", "none"} else text


def run(par: dict):
    predicted = np.load(par["input_labels"])
    if predicted.ndim != 2:
        raise ValueError(f"--input_labels must be a 2D label mask, got shape {predicted.shape}.")

    sdata = sd.read_zarr(par["input_zarr"])
    info = {
        "segmentation_source": str(sdata.attrs.get("segmentation_source") or "none"),
        "n_predicted_objects": int(np.count_nonzero(np.unique(predicted))),
    }

    if len(sdata.labels) == 0:
        # Nothing to compare against: NaN is the honest score, and the
        # reference-free metrics carry the comparison on this dataset.
        print(">> The store has no reference labels; reporting NaN.", flush=True)
        scores = {m: float("nan") for m in METRIC_IDS}
        info.update(labels_key="none", n_reference_objects=0)
    else:
        reference, labels_key, labels_grid = read_labels(sdata, _clean(par.get("labels_key")))
        image_key = pick_key(sdata.images, _clean(par.get("image_key")), "image")
        assert_same_grid(grid(sdata.images[image_key]), labels_grid, image_key=image_key, labels_key=labels_key)
        if predicted.shape != reference.shape:
            raise ValueError(
                f"The masks to score have shape {predicted.shape}, but the reference labels "
                f"{labels_key!r} have {reference.shape}; both must be on image {image_key!r}'s grid."
            )
        agreement = spm.segmentation_agreement(predicted, reference)
        scores = {m: float(agreement[m]) for m in METRIC_IDS}
        info.update(labels_key=labels_key, n_reference_objects=int(np.count_nonzero(np.unique(reference))))
        print(f">> {info}: {scores}", flush=True)

    out = ad.AnnData(uns={**score_uns(scores), "metric_group": "segmentation_agreement", **info})
    out.write_h5ad(par["output"], compression="gzip")


## VIASH START
par = {
    "input_labels": "segmentation_labels.npy",
    "input_zarr": "dataset.spatialdata.zarr",
    "labels_key": None,
    "image_key": None,
    "output": "metrics_segmentation_agreement.h5ad",
}
meta = {"name": "segmentation_agreement", "resources_dir": "src/utils"}
## VIASH END

# Shared helpers from src/utils, staged next to the script by Viash. Imported
# here rather than at the top because `meta` -- the only location both the
# executable and the nextflow runner provide -- is defined by the block above.
sys.path.insert(0, meta["resources_dir"])
from metric_annotations import score_uns  # noqa: E402
from spatialdata_io import assert_same_grid, grid, pick_key, read_labels  # noqa: E402

if __name__ == "__main__":
    run(par)
