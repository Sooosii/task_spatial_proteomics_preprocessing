import numpy as np


def run(par: dict):
    import torch
    from cellpose.models import CellposeModel

    image, nuc, mem, channel_info = load_image_and_channels(par, use_membrane=True)
    del image

    if mem is not None:
        x = np.stack([mem, nuc]).astype(np.float32)
        layout = {"channel_axis": 0}
    else:
        x = nuc.astype(np.float32)
        layout = {}

    use_gpu = torch.cuda.is_available()
    print(f"Using {'GPU' if use_gpu else 'CPU'}", flush=True)
    model = CellposeModel(gpu=use_gpu)

    # with a membrane channel the masks are whole cells, otherwise nuclei
    diameter, diameter_info = resolve_diameter(par, whole_cells=mem is not None)
    eval_params = {
        k: par[k]
        for k in ("flow_threshold", "cellprob_threshold", "niter", "min_size", "resample")
        if par.get(k) is not None
    }
    eval_params["diameter"] = diameter
    if eval_params.get("diameter") == 0:
        eval_params["diameter"] = None
    print(f"Running Cellpose-SAM with {layout} and {eval_params}", flush=True)
    masks, _, _ = model.eval(x, progress=True, **layout, **eval_params)

    labels = finalize_labels(masks)
    # Nuclear channel only: the masks are nuclei and double as the nucleus mask.
    write_outputs(par, labels, "cellposev4_segmentation", {"model": "cpsam", **eval_params, **diameter_info},
                  channel_info, nuclei=labels if mem is None else None)


## VIASH START
par = {
    "input_image": "corrected_image.npy",
    "input_markers": None,
    "nuclear_markers": None,
    "membrane_markers": None,
    "nuclei_channel": 0,
    "diameter": None,
    "cell_diameter_um": 10.0,
    "nucleus_diameter_um": 7.0,
    "pixel_size_um": None,
    "flow_threshold": 0.0,
    "cellprob_threshold": 0.0,
    "niter": 10,
    "min_size": -1,
    "resample": False,
    "output_labels": "segmentation_labels.npy",
    "output_metadata": None,
}
meta = {"name": "cellposev4_segmentation", "resources_dir": "src/utils"}
## VIASH END

import sys  # noqa: E402

sys.path.append(meta["resources_dir"])
from segmentation_utils import (  # noqa: E402
    finalize_labels,
    load_image_and_channels,
    resolve_diameter,
    write_outputs,
)

if __name__ == "__main__":
    run(par)
