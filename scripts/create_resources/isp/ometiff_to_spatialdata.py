#!/usr/bin/env python3
"""Convert a registered multiplexed OME-TIFF into a SpatialData Zarr store.

The ISP benchmark workflow takes a SpatialData Zarr store as its only input,
but nothing in the repository produces one: the published run used a local
conversion of the MCMICRO exemplar-001 dataset that was never committed. This
script closes that gap for any MCMICRO-style dataset.

Typical use, starting from the exemplar-001 download:

    # 1. register the raw cycles into one mosaic (what mcmicro's ashlar step does)
    ashlar raw/*.ome.tiff --ffp illumination/*-ffp.tif --dfp illumination/*-dfp.tif \
        --align-channel 0 -o exemplar-001-registered.ome.tif

    # 2. convert to the SpatialData store the workflow expects
    python ometiff_to_spatialdata.py \
        --image exemplar-001-registered.ome.tif \
        --markers exemplar-001/markers.csv \
        --output exemplar_001.spatialdata.zarr

Dataset metadata goes into the store's attrs with ``--attrs metadata.json``
(see ``src/api/file_spatial_proteomics_dataset.yaml``). The pixel size is read
from the OME-XML and stored as ``micrometers_per_unit`` unless given there.

Optionally attach a segmentation mask as a labels element, so that the
`reference` segmentation method has something to read:

    ... --labels segmentation/cell.tif --labels-key cell
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import spatialdata as sd
from spatialdata.models import Image2DModel, Labels2DModel


def read_markers(path: Path, n_channels: int) -> list[str]:
    """Read marker names from an MCMICRO-style markers.csv."""
    df = pd.read_csv(path)
    for col in ["marker_name", "Marker", "marker", "name"]:
        if col in df.columns:
            names = [str(x) for x in df[col].tolist()]
            break
    else:
        raise ValueError(
            f"No marker-name column in {path}. Columns present: {list(df.columns)}"
        )

    if len(names) != n_channels:
        raise ValueError(
            f"{path} lists {len(names)} markers but the image has {n_channels} channels."
        )
    return names


def read_image_cyx(path: Path) -> np.ndarray:
    """Read an OME-TIFF as a (channels, y, x) array."""
    with tifffile.TiffFile(path) as tif:
        arr = tif.series[0].asarray()

    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, got shape {arr.shape}.")

    # Registered mosaics are written channel-first, but be explicit about it
    # rather than trusting axis order silently: the channel axis is the short one.
    if arr.shape[0] > arr.shape[-1] and arr.shape[-1] <= 256:
        arr = np.moveaxis(arr, -1, 0)
    return arr


def read_pixel_size_um(path: Path) -> float | None:
    """The physical pixel size in micrometers from the OME-XML, or None.

    Only returned when x and y agree, since a single `micrometers_per_unit`
    cannot describe anisotropic pixels.
    """
    with tifffile.TiffFile(path) as tif:
        ome = tif.ome_metadata or ""
    sizes = {}
    for axis in ("X", "Y"):
        match = re.search(rf'PhysicalSize{axis}="([0-9.eE+-]+)"', ome)
        unit = re.search(rf'PhysicalSize{axis}Unit="([^"]+)"', ome)
        if not match:
            return None
        if unit and unit.group(1) not in ("\u00b5m", "\u03bcm", "um", "micron"):
            return None
        sizes[axis] = float(match.group(1))
    if not np.isclose(sizes["X"], sizes["Y"]):
        return None
    # OME stores float32, so 0.65 comes back as 0.6499999761581421
    return round(sizes["X"], 6)


def read_labels_yx(path: Path) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        arr = tif.series[0].asarray()
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D label mask, got shape {arr.shape}.")
    if arr.min() < 0:
        raise ValueError("Label masks must not contain negative values.")
    return arr.astype(np.int32, copy=False)


def convert(image_path: Path, markers_path: Path, output: Path, *, image_key: str = "image",
            labels_path: Path | None = None, labels_key: str = "cell", attrs: dict | None = None):
    """Write the image (and optional labels) as a SpatialData store at `output`."""
    if output.exists():
        raise SystemExit(f"{output} already exists; remove it first.")

    print(f">> Reading {image_path}", flush=True)
    image = read_image_cyx(image_path)
    print(f"   shape {image.shape}, dtype {image.dtype}", flush=True)

    markers = read_markers(markers_path, image.shape[0])
    print(f">> {len(markers)} markers: {', '.join(markers)}", flush=True)

    elements = {
        "images": {
            image_key: Image2DModel.parse(image, dims=("c", "y", "x"), c_coords=markers)
        }
    }

    if labels_path is not None:
        print(f">> Reading labels from {labels_path}", flush=True)
        labels = read_labels_yx(labels_path)
        if labels.shape != image.shape[1:]:
            raise ValueError(
                f"Label shape {labels.shape} does not match image spatial shape {image.shape[1:]}."
            )
        n_objects = int((np.unique(labels) > 0).sum())
        print(f"   {n_objects} objects", flush=True)
        elements["labels"] = {labels_key: Labels2DModel.parse(labels, dims=("y", "x"))}

    attrs = dict(attrs or {})
    if "micrometers_per_unit" not in attrs:
        pixel_size = read_pixel_size_um(image_path)
        if pixel_size is not None:
            attrs["micrometers_per_unit"] = pixel_size
            print(f">> pixel size from OME-XML: {pixel_size} um", flush=True)

    print(f">> Writing {output}", flush=True)
    sdata = sd.SpatialData(**elements, attrs=attrs)
    sdata.write(output)

    print(">> Done", flush=True)
    print(sdata, flush=True)
    return sdata


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, type=Path, help="Registered multichannel OME-TIFF.")
    ap.add_argument("--markers", required=True, type=Path, help="markers.csv listing one marker per channel.")
    ap.add_argument("--output", required=True, type=Path, help="Destination .zarr store.")
    ap.add_argument("--image-key", default="image", help="Key for the image element.")
    ap.add_argument("--labels", type=Path, default=None, help="Optional segmentation mask TIFF.")
    ap.add_argument("--labels-key", default="cell", help="Key for the labels element.")
    ap.add_argument("--attrs", type=Path, default=None, help="JSON file with dataset metadata for the store's attrs.")
    args = ap.parse_args()

    attrs = json.loads(args.attrs.read_text()) if args.attrs else None
    convert(args.image, args.markers, args.output, image_key=args.image_key,
            labels_path=args.labels, labels_key=args.labels_key, attrs=attrs)


if __name__ == "__main__":
    main()
