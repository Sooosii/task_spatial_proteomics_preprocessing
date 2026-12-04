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
    background_percentile = float(par.get("background_percentile", 1.0))
    rescale_max = _as_bool(par.get("rescale_max", False))
    output_image = par["output_image"]
    output_markers = par["output_markers"]

    sdata = sd.read_zarr(input_zarr)
    # by dim name, full resolution, transform recorded: see src/utils/spatialdata_io.py
    img_np, markers, image_key, image_grid = read_image(sdata, image_key)

    corrected = np.empty_like(img_np, dtype=np.float32)

    for c in range(img_np.shape[0]):
        x = np.nan_to_num(img_np[c].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        finite = x[np.isfinite(x)]
        bg = float(np.percentile(finite, background_percentile)) if finite.size else 0.0
        x = x - bg
        x[x < 0] = 0

        if rescale_max:
            mx = float(np.max(x))
            if mx > 0:
                x = x / mx

        corrected[c] = x

    np.save(output_image, corrected)

    with open(output_markers, "w") as f:
        json.dump(
            {
                "method": "basic_image_correction",
                "image_key": image_key,
                "markers": markers,
                "grid": image_grid.to_json(),
                "background_percentile": background_percentile,
                "rescale_max": rescale_max,
            },
            f,
            indent=2,
        )


## VIASH START
par = {
    "input_zarr": "input.zarr",
    "image_key": None,
    "background_percentile": 1.0,
    "rescale_max": False,
    "output_image": "corrected_image.npy",
    "output_markers": "markers.json",
}
meta = {"name": "basic_image_correction", "resources_dir": "src/utils"}
## VIASH END

# Shared helpers from src/utils, staged next to the script by Viash. Imported
# here rather than at the top because `meta` -- the only location both the
# executable and the nextflow runner provide -- is defined by the block above.
sys.path.insert(0, meta["resources_dir"])
from spatialdata_io import read_image  # noqa: E402

if __name__ == "__main__":
    run(par)
