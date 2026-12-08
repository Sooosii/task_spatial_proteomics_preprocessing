"""Shared steps of the scripts in this directory that create the task's datasets.

Each dataset has one uv script here (`exemplar_001.py`, `mibi_tonic.py`). It builds a
SpatialData store, checks it against `src/api/file_spatial_proteomics_dataset.yaml` with
`check_store()`, and stores it in LaminDB with `publish()`, which also writes a `state.yaml`
for `run_benchmark --input_states`.

LaminDB is only imported when a store is published, so `--dry-run` works without it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
API_FILE = ROOT / "src" / "api" / "file_spatial_proteomics_dataset.yaml"
TASK = yaml.safe_load((ROOT / "_viash.yaml").read_text())["name"]
DEFAULT_OUTPUT_DIR = ROOT / "resources" / TASK / "datasets"
STORE_NAME = "dataset.spatialdata.zarr"

sys.path.insert(0, str(ROOT / "src" / "utils"))
from spatialdata_io import assert_same_grid, read_image, read_labels  # noqa: E402

TYPES = {"string": str, "double": (int, float), "integer": int, "boolean": bool}


def attrs_spec() -> list[dict]:
    return yaml.safe_load(API_FILE.read_text())["info"]["format"]["attrs"]


def check_attrs(attrs: dict) -> list[str]:
    """Every problem with the dataset metadata in `attrs`, as messages."""
    errors = []
    for field in attrs_spec():
        name, required = field["name"], field.get("required", False)
        value = attrs.get(name)
        if value is None or value == "" or value == []:
            if required:
                errors.append(f"attrs[{name!r}] is required")
            continue
        values = value if field.get("multiple") and isinstance(value, list) else [value]
        kind = TYPES[field["type"]]
        if not all(isinstance(v, kind) and not (kind is not bool and isinstance(v, bool)) for v in values):
            errors.append(f"attrs[{name!r}] should be a {field['type']}, got {value!r}")
    return errors


def check_store(path: Path, image_key: str | None = None, labels_key: str | None = None) -> dict:
    """Check a written store against the dataset contract, and describe it.

    Fails with every problem found, rather than the first.
    """
    import spatialdata as sd

    sdata = sd.read_zarr(path)
    errors = check_attrs(dict(sdata.attrs))

    image, markers, image_key, image_grid = read_image(sdata, image_key)
    if image.ndim != 3:
        errors.append(f"image {image_key!r} has shape {image.shape}, expected (c, y, x)")
    if len(set(markers)) != len(markers) or not all(str(m).strip() for m in markers):
        errors.append(f"image {image_key!r} needs unique, non-empty marker names, got {markers}")

    n_labels = None
    if len(sdata.labels):
        labels, labels_key, labels_grid = read_labels(sdata, labels_key)
        assert_same_grid(image_grid, labels_grid, image_key=image_key, labels_key=labels_key)
        n_labels = int(labels.max())
        if not sdata.attrs.get("segmentation_source"):
            errors.append("attrs['segmentation_source'] is required when the store has labels")
    else:
        labels_key = None

    if errors:
        raise SystemExit(f"{path} does not match {API_FILE.relative_to(ROOT)}:\n  " + "\n  ".join(errors))

    summary = {
        "dataset_id": sdata.attrs["dataset_id"],
        "image_key": image_key,
        "labels_key": labels_key,
        "image_shape": list(image.shape),
        "markers": list(markers),
        "max_label": n_labels,
        "pixel_size_um": pixel_size_um(sdata.attrs.get("micrometers_per_unit"), image_grid),
    }
    print(f">> {path} matches the dataset contract: {summary}", flush=True)
    return summary


def pixel_size_um(micrometers_per_unit, image_grid) -> float | None:
    """Physical size of one image pixel, or None when the store gives no physical scale.

    `micrometers_per_unit` is the size of a coordinate unit, not of a pixel: a
    MACSima store keeps micrometres as its unit and scales pixels by 0.17. The
    pixel's size in units is the square root of the image transform's x/y
    determinant, as in `crop_store`.
    """
    import numpy as np

    if micrometers_per_unit is None:
        return None
    unit_per_pixel = float(np.sqrt(abs(np.linalg.det(np.asarray(image_grid.affine)[:2, :2]))))
    return round(float(micrometers_per_unit) * unit_per_pixel, 6)


def tissue_window(signal, size: int, step: int = 32) -> tuple[int, int]:
    """Top-left (y, x) of the size x size window with the most `signal` (a 2D array)."""
    import numpy as np

    h, w = signal.shape
    if h <= size and w <= size:
        return 0, 0
    size_y, size_x = min(size, h), min(size, w)
    hb, wb = h // step, w // step
    blocks = np.asarray(signal[: hb * step, : wb * step], dtype=np.float64)
    blocks = blocks.reshape(hb, step, wb, step).sum(axis=(1, 3))
    ky, kx = max(size_y // step, 1), max(size_x // step, 1)
    sums = np.lib.stride_tricks.sliding_window_view(blocks, (ky, kx)).sum(axis=(2, 3))
    by, bx = np.unravel_index(np.argmax(sums), sums.shape)
    return int(by * step), int(bx * step)


def crop_store(sdata, output: Path, *, size: int | None, attrs: dict, image_key: str | None = None,
               labels_key: str | None = None, window_marker: str | None = None, drop_channels=(),
               rename_channels: dict | None = None, pixel_size_um: float | None = None) -> dict:
    """Write `sdata` in the task's format to `output`, cropped to a size x size window of tissue.

    Reads lazily: only the `window_marker` channel is read in full, to choose the window with
    the most signal; the image and labels are then read only inside the window. The image keeps
    its dtype. The crop keeps its place in the slide (a translation, after the source's own
    transform), in the coordinate system `global`. With `size=None` the whole image is kept.

    `micrometers_per_unit` is set from `pixel_size_um` and the size of a pixel in the source's
    coordinate system. Returns the window and the attrs written.
    """
    import numpy as np
    import spatialdata as sd
    from spatialdata.models import Image2DModel, Labels2DModel
    from spatialdata_io import full_resolution, grid, pick_key

    sys.path.insert(0, str(ROOT / "scripts" / "create_resources" / "sddb"))
    from sddb_to_dataset import window_transform

    image_key = pick_key(sdata.images, image_key, "image")
    element = sdata.images[image_key]
    image = full_resolution(element)
    image = image.isel({d: 0 for d in image.dims if d not in ("c", "y", "x")}).transpose("c", "y", "x")
    image_grid = grid(element)
    rename_channels = rename_channels or {}
    names = [str(c) for c in image.coords["c"].values]
    keep = [i for i, n in enumerate(names) if n not in set(drop_channels)]
    markers = [rename_channels.get(names[i], names[i]) for i in keep]

    labels = labels_grid = None
    if labels_key is not None:
        labels_element = sdata.labels[labels_key]
        labels = full_resolution(labels_element)
        labels = labels.isel({d: 0 for d in labels.dims if d not in ("y", "x")}).transpose("y", "x")
        labels_grid = grid(labels_element, image_grid.coordinate_system)
        assert_same_grid(image_grid, labels_grid, image_key=image_key, labels_key=labels_key)

    h, w = image.sizes["y"], image.sizes["x"]
    if size is None:
        y0, x0, ch, cw = 0, 0, h, w
    else:
        marker = window_marker if window_marker in names else names[0]
        signal = np.asarray(image.isel(c=names.index(marker)).data)
        y0, x0 = tissue_window(signal, size)
        ch, cw = min(size, h), min(size, w)
    window = dict(y=slice(y0, y0 + ch), x=slice(x0, x0 + cw))
    crop = np.asarray(image.isel(c=keep, **window).data)
    transform = window_transform(image_grid, y0, x0)

    attrs = dict(attrs)
    if pixel_size_um is not None:
        unit_per_pixel = float(np.sqrt(abs(np.linalg.det(image_grid.affine[:2, :2]))))
        attrs["micrometers_per_unit"] = round(pixel_size_um / unit_per_pixel, 6)
    attrs["crop_window_yx"] = [y0, x0, ch, cw]

    elements = {"images": {"image": Image2DModel.parse(
        crop, dims=("c", "y", "x"), c_coords=markers, transformations={"global": transform})}}
    if labels is not None:
        labels_crop = np.asarray(labels.isel(**window).data)
        if labels_crop.size and labels_crop.max() > np.iinfo(np.int32).max:
            raise ValueError(f"Labels {labels_key!r} exceed the int32 range.")
        elements["labels"] = {"cell": Labels2DModel.parse(
            labels_crop.astype(np.int32), dims=("y", "x"), transformations={"global": transform})}

    print(f">> {image_key!r} {tuple(image.shape)} {image.dtype} -> window y={y0} x={x0} {ch}x{cw}, "
          f"{len(markers)} of {len(names)} channels" + (f", labels {labels_key!r}" if labels is not None else ""),
          flush=True)
    sd.SpatialData(**elements, attrs=attrs).write(output)
    return {"window_yx": [y0, x0, ch, cw], "attrs": attrs}


def make_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"where to write <dataset_id>/{STORE_NAME} (default: {DEFAULT_OUTPUT_DIR.relative_to(ROOT)})",
    )
    parser.add_argument("--dry-run", action="store_true", help="build and check the store, store nothing in LaminDB")
    return parser


def lamin_helpers():
    """`common/helper_functions/lamin_helpers.py`, which needs lamindb."""
    sys.path.insert(0, str(ROOT / "common" / "helper_functions"))
    import lamin_helpers

    return lamin_helpers


def artifact_key(dataset_id: str) -> str:
    return f"resources/{TASK}/datasets/{dataset_id}/{STORE_NAME}"


PANEL_KEYS = ("nuclear_markers", "segmentation_nuclear_markers", "membrane_markers", "exclusive_pairs")


def publish(store: Path, summary: dict, description: str, *, dry_run: bool, panel: dict | None = None) -> str | None:
    """Store a checked dataset in LaminDB and write its state.yaml; returns its lamin:// uri.

    `panel` holds the dataset's run_benchmark panel arguments (PANEL_KEYS), which go into the
    state.yaml so that a run over several datasets configures each one's metrics. Call
    `lamin_helpers().track(...)` before reading the inputs, so the run records them.
    """
    panel = check_panel(panel or {}, summary["markers"])
    key = artifact_key(summary["dataset_id"])
    if dry_run:
        print(f">> dry run: would store {store} as {key!r}, panel {panel}, "
              f"pixel size {summary.get('pixel_size_um')} um", flush=True)
        return None

    helpers = lamin_helpers()
    helpers.check_key_length(key)
    artifact = helpers.save_artifact(store, key=key, description=description)
    uri = helpers.artifact_uri(artifact)

    state = run_state(summary, uri, panel)
    state_file = store.parent / "state.yaml"
    state_file.write_text(yaml.safe_dump(state, sort_keys=False))
    print(f">> stored as {uri}\n>> wrote {state_file}", flush=True)
    return uri


def run_state(summary: dict, uri: str, panel: dict) -> dict:
    """The dataset's run_benchmark arguments, as written to its state.yaml.

    The pixel size goes in next to the panel, so that the segmentation methods
    get physical sizes without the workflow having to read the image transform.
    """
    state = {"id": summary["dataset_id"], "input_zarr": uri, "image_key": summary["image_key"]}
    if summary["labels_key"]:
        state["labels_key"] = summary["labels_key"]
    if summary.get("pixel_size_um") is not None:
        state["pixel_size_um"] = summary["pixel_size_um"]
    state.update(panel)
    return state


def check_panel(panel: dict, markers: list[str]) -> dict:
    """Fail on panel keys run_benchmark does not take, or on marker names the image lacks."""
    unknown = set(panel) - set(PANEL_KEYS)
    if unknown:
        raise SystemExit(f"Unknown panel keys {sorted(unknown)}; expected some of {PANEL_KEYS}")
    missing = []
    for key, value in panel.items():
        for item in str(value).split(","):
            for name in item.split(":") if key == "exclusive_pairs" else [item]:
                if name.strip() not in markers:
                    missing.append(f"{key}: {name.strip()!r}")
    if missing:
        raise SystemExit(f"Panel names not among the markers: {missing}")
    return {k: str(v) for k, v in panel.items()}
