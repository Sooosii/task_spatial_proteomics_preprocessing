import json
import sys

import numpy as np
import spatialdata as sd
from skimage import exposure


def _finite_percentile(x: np.ndarray, q: float) -> float:
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return 0.0
    return float(np.percentile(finite, q))


def _clahe_channel(
    x: np.ndarray,
    upper_percentile: float,
    kernel_size,
    clip_limit: float,
    nbins: int,
) -> np.ndarray:
    # No background subtraction: equalize_adapthist stretches its input to the
    # full range itself, so a constant offset would be removed anyway. Without it
    # this method differs from no_image_correction by CLAHE alone.
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x[x < 0] = 0

    # equalize_adapthist rejects floats outside [0, 1]. Scale by a high percentile
    # rather than the maximum so a few hot pixels do not squash the rest.
    upper = _finite_percentile(x, upper_percentile)
    if upper <= 0:
        upper = float(np.max(x))
    if upper <= 0:
        # Empty channel: nothing to equalize.
        return np.zeros_like(x, dtype=np.float32)
    x = np.clip(x / upper, 0.0, 1.0)

    out = exposure.equalize_adapthist(
        x,
        kernel_size=kernel_size,
        clip_limit=clip_limit,
        nbins=nbins,
    )
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def run(par: dict):
    input_zarr = par["input_zarr"]
    image_key = par.get("image_key")
    kernel_size = par.get("clahe_kernel_size")
    kernel_size = None if kernel_size is None else int(kernel_size)
    clip_limit = float(par.get("clahe_clip_limit", 0.01))
    nbins = int(par.get("clahe_nbins", 256))
    upper_percentile = float(par.get("clahe_upper_percentile", 99.9))
    output_image = par["output_image"]
    output_markers = par["output_markers"]

    if not 0.0 <= clip_limit <= 1.0:
        raise ValueError(f"clahe_clip_limit must be in [0, 1], got {clip_limit}.")
    if not 0.0 < upper_percentile <= 100.0:
        raise ValueError(f"clahe_upper_percentile must be in (0, 100], got {upper_percentile}.")

    sdata = sd.read_zarr(input_zarr)
    # by dim name, full resolution, transform recorded: see src/utils/spatialdata_io.py
    img_np, markers, image_key, image_grid = read_image(sdata, image_key)

    corrected = np.empty_like(img_np, dtype=np.float32)

    # --rescale_max is accepted (shared API argument) but ignored:
    # equalize_adapthist already stretches every non-empty channel to [0, 1],
    # so its maximum is 1 and rescaling would change nothing.
    for c in range(img_np.shape[0]):
        corrected[c] = _clahe_channel(
            img_np[c],
            upper_percentile=upper_percentile,
            kernel_size=kernel_size,
            clip_limit=clip_limit,
            nbins=nbins,
        )

    np.save(output_image, corrected)

    with open(output_markers, "w") as f:
        json.dump(
            {
                "method": "clahe_image_correction",
                "image_key": image_key,
                "markers": markers,
                "grid": image_grid.to_json(),
                "background_percentile": None,
                "clahe_kernel_size": kernel_size,
                "clahe_clip_limit": clip_limit,
                "clahe_nbins": nbins,
                "clahe_upper_percentile": upper_percentile,
                "rescale_max": None,
            },
            f,
            indent=2,
        )


## VIASH START
par = {
    "input_zarr": "input.zarr",
    "image_key": None,
    "clahe_kernel_size": None,
    "clahe_clip_limit": 0.01,
    "clahe_nbins": 256,
    "clahe_upper_percentile": 99.9,
    "output_image": "corrected_image.npy",
    "output_markers": "markers.json",
}
meta = {"name": "clahe_image_correction", "resources_dir": "src/utils"}
## VIASH END

# Shared helpers from src/utils, staged next to the script by Viash. Imported
# here rather than at the top because `meta` -- the only location both the
# executable and the nextflow runner provide -- is defined by the block above.
sys.path.insert(0, meta["resources_dir"])
from spatialdata_io import read_image  # noqa: E402

if __name__ == "__main__":
    run(par)
