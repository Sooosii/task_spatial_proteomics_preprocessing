import json
import sys

import numpy as np
import spatialdata as sd


def _as_bool(x) -> bool:
    if isinstance(x, bool):
        return x
    if x is None:
        return False
    return str(x).lower() in ["true", "1", "yes", "y"]


def run(par: dict):
    input_zarr = par["input_zarr"]
    image_key = par.get("image_key")
    rescale_max = _as_bool(par.get("rescale_max", False))
    output_image = par["output_image"]
    output_markers = par["output_markers"]

    sdata = sd.read_zarr(input_zarr)
    # by dim name, full resolution, transform recorded: see src/utils/spatialdata_io.py
    img_np, markers, image_key, image_grid = read_image(sdata, image_key)

    corrected = np.nan_to_num(img_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    corrected[corrected < 0] = 0

    if rescale_max:
        for c in range(corrected.shape[0]):
            mx = float(np.max(corrected[c]))
            if mx > 0:
                corrected[c] = corrected[c] / mx

    np.save(output_image, corrected)

    with open(output_markers, "w") as f:
        json.dump(
            {
                "method": "no_image_correction",
                "image_key": image_key,
                "markers": markers,
                "grid": image_grid.to_json(),
                "background_percentile": None,
                "rescale_max": rescale_max,
            },
            f,
            indent=2,
        )


## VIASH START
par = {
    "input_zarr": "input.zarr",
    "image_key": None,
    "rescale_max": False,
    "output_image": "corrected_image.npy",
    "output_markers": "markers.json",
}
meta = {"name": "no_image_correction", "resources_dir": "src/utils"}
## VIASH END

# Shared helpers from src/utils, staged next to the script by Viash. Imported
# here rather than at the top because `meta` -- the only location both the
# executable and the nextflow runner provide -- is defined by the block above.
sys.path.insert(0, meta["resources_dir"])
from spatialdata_io import read_image  # noqa: E402

if __name__ == "__main__":
    run(par)
