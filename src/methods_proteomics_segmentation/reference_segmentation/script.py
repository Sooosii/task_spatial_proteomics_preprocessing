import json
import sys

import numpy as np
import spatialdata as sd


def run(par: dict):
    input_zarr = par.get("input_zarr")
    output_labels = par["output_labels"]
    output_metadata = par.get("output_metadata")

    if input_zarr is None or str(input_zarr).strip() == "":
        raise ValueError("reference_segmentation requires --input_zarr.")
    # The dataset's labels are whole cells; growing them is not what the
    # shared --expansion_um argument means, so refuse rather than ignore it.
    if float(par.get("expansion_um") or 0) > 0:
        raise ValueError("reference_segmentation returns the dataset's own cell masks; --expansion_um does not apply.")

    sdata = sd.read_zarr(input_zarr)
    labels, labels_key, labels_grid = read_labels(sdata, par.get("labels_key"))

    # Downstream, these labels are combined pixel-by-pixel with the image that
    # image correction read from this same store. Same shape is not enough --
    # a translated or rescaled mask has the same shape and measures the wrong
    # cells -- so the two transforms must agree as well.
    image_key = pick_key(sdata.images, par.get("image_key"), "image")
    image_grid = grid(sdata.images[image_key])
    assert_same_grid(image_grid, labels_grid, image_key=image_key, labels_key=labels_key)

    np.save(output_labels, labels)
    # The dataset has cell masks only; Viash fails a run whose requested output
    # is missing, so a requested nucleus mask is written empty ("none known").
    if par.get("output_nucleus_labels"):
        np.save(par["output_nucleus_labels"], np.zeros_like(labels))

    if output_metadata:
        # Reference label ids are deliberately preserved as-is (not renumbered),
        # so that predictions stay comparable to the dataset's own cell ids.
        unique_labels = np.unique(labels)
        n_objects = int((unique_labels > 0).sum())
        with open(output_metadata, "w") as f:
            json.dump(
                {
                    "method": "reference_segmentation",
                    "input_zarr": str(input_zarr),
                    "labels_key": str(labels_key),
                    "image_key": str(image_key),
                    "n_objects": n_objects,
                    "max_label": int(labels.max()) if labels.size else 0,
                    "relabeled": False,
                    "objects": "cells",
                    "has_nucleus_labels": False,
                    "labels_shape": list(labels.shape),
                    "grid": labels_grid.to_json(),
                },
                f,
                indent=2,
            )


## VIASH START
par = {
    "input_zarr": "data.zarr",
    "labels_key": None,
    "image_key": None,
    "output_labels": "segmentation_labels.npy",
    "output_metadata": None,
}
meta = {"name": "reference_segmentation", "resources_dir": "src/utils"}
## VIASH END

# Shared helpers from src/utils, staged next to the script by Viash. Imported
# here rather than at the top because `meta` -- the only location both the
# executable and the nextflow runner provide -- is defined by the block above.
sys.path.insert(0, meta["resources_dir"])
from spatialdata_io import assert_same_grid, grid, pick_key, read_labels  # noqa: E402

if __name__ == "__main__":
    run(par)
