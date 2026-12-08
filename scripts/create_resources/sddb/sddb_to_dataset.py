#!/usr/bin/env python3
"""Convert a SpatialData DB store into this task's dataset format.

Reads a cached ``scverse/spatialdata-db`` store and writes a store matching
``src/api/file_spatial_proteomics_dataset.yaml``: one single-scale ``Images``
element ``(c, y, x)`` with marker names on the channel coordinate, plus the
reference ``Labels``. Optionally also a small crop for fast runs.

This used to be two scripts in two environments, because the benchmark pinned
spatialdata 0.5 / zarr 2 and could not open SpatialData DB's zarr-3 stores.
With the task on spatialdata 0.8 it is one step.

Alignment is the thing this script exists to get right, because a
misalignment here produces plausible numbers rather than an error:

* Image and labels are read through ``src/utils/spatialdata_io.py`` -- by dim
  name, at full resolution -- and refused unless they share a pixel grid.
* The crop slices both arrays at the same pixel window and records that
  window as a ``Translation``, so the crop keeps its place in the slide and
  anything plotted in the source's coordinates still lands on the right cells.
  It never uses ``SpatialData.query.bounding_box``: in spatialdata 0.8 that
  transposes or drops transformed elements (task_ist_preprocessing PR #206).
* After writing, every output store is read back and its label centroids are
  compared with the original authors' per-cell coordinates in the source
  table. A transposed or shifted store fails here, with the distances printed.

Channels that are not antibody measurements are dropped: feeding an
already-smoothed or already-masked channel to an image-correction benchmark
measures the original authors' pipeline instead of ours.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src" / "utils"))
from spatialdata_io import Grid, assert_same_grid, grid, read_image, read_labels  # noqa: E402

# Channel-name patterns that mark a non-marker channel in MIBI panels.
# Suffixes are products of the authors' own preprocessing; the exact names
# are instrument or pipeline channels rather than antibodies.
DEFAULT_DROP_SUFFIX = ("_smoothed", "_nuc_exclude", "_nuc_include")
DEFAULT_DROP_EXACT = ("Au", "Fe", "Noodle", "Nuclear")
DEFAULT_DROP_PREFIX = ("chan_",)

#: Label centroids and the authors' cell coordinates must agree this well, in
#: pixels. A raster centroid and a polygon centroid differ by well under a
#: pixel for real cells; a transposition or a crop offset is off by hundreds.
MAX_MEDIAN_OFFSET_PX = 2.0
MIN_MATCHED_FRACTION = 0.9


def classify(names, drop_suffix, drop_exact, drop_prefix):
    keep, dropped = [], []
    for i, n in enumerate(names):
        if n in drop_exact or n.startswith(tuple(drop_prefix)) or n.endswith(tuple(drop_suffix)):
            dropped.append(n)
        else:
            keep.append(i)
    return keep, dropped


def densest_window(labels: np.ndarray, size: int) -> tuple[int, int]:
    """Top-left (y, x) of the size x size window holding the most objects."""
    h, w = labels.shape
    if h <= size or w <= size:
        return 0, 0
    best, best_yx = -1, (0, 0)
    step = max(size // 4, 1)
    for y in range(0, h - size + 1, step):
        for x in range(0, w - size + 1, step):
            n = int((np.unique(labels[y : y + size, x : x + size]) > 0).sum())
            if n > best:
                best, best_yx = n, (y, x)
    return best_yx


def window_transform(source: Grid, y0: int, x0: int):
    """The source transform, preceded by the crop's pixel offset."""
    from spatialdata.transformations import Affine, Translation

    shift = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
    matrix = source.affine @ shift
    if np.allclose(matrix[:2, :2], np.eye(2)):
        return Translation([matrix[0, 2], matrix[1, 2]], axes=("x", "y"))
    return Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))


def write_store(path: Path, image, markers, labels, transform, coordinate_system, attrs,
                image_key="image", labels_key="cell") -> None:
    import spatialdata as sd
    from spatialdata.models import Image2DModel, Labels2DModel

    if path.exists():
        raise SystemExit(f"{path} already exists; remove it first.")
    sdata = sd.SpatialData(
        images={image_key: Image2DModel.parse(image, dims=("c", "y", "x"), c_coords=markers,
                                              transformations={coordinate_system: transform})},
        labels={labels_key: Labels2DModel.parse(labels, dims=("y", "x"),
                                                transformations={coordinate_system: transform})},
        attrs=attrs,
    )
    sdata.write(path)
    print(f">> wrote {path}  image {image.shape} {image.dtype}, labels {labels.shape}", flush=True)


def authors_coordinates(sdata, coordinate_system: str):
    """Per-cell (id -> x, y) from the source table, mapped into `coordinate_system`.

    The table's ``obsm['spatial']`` is in the intrinsic space of the element it
    annotates (its ``region``), so it goes through that element's transform.
    Returns None when the store carries nothing to check against.
    """
    from spatialdata.transformations import get_transformation

    for name, table in sdata.tables.items():
        attrs = table.uns.get("spatialdata_attrs", {})
        region, instance_key = attrs.get("region"), attrs.get("instance_key")
        if "spatial" not in table.obsm or instance_key not in table.obs.columns:
            continue
        if isinstance(region, list):
            if len(region) != 1:
                continue
            region = region[0]
        element = None
        for kind in ("shapes", "labels", "points"):
            container = getattr(sdata, kind)
            if region in container:
                element = container[region]
                break
        if element is None:
            continue
        transforms = get_transformation(element, get_all=True)
        if coordinate_system not in transforms:
            continue
        M = transforms[coordinate_system].to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        xy = np.asarray(table.obsm["spatial"], dtype=float)[:, :2]
        g = np.c_[xy, np.ones(len(xy))] @ np.asarray(M, dtype=float).T
        return {"table": name, "region": region, "ids": label_ids(table.obs[instance_key], element),
                "xy": g[:, :2]}
    return None


def label_ids(cell_ids, region_element) -> np.ndarray | None:
    """The label value of each table row, or None when the store cannot say.

    SpatialData DB keys cells by strings ('aaaaaaaa-1', spatialdata-io's
    encoding) and keeps the label value in the region shapes' `label` column.
    Some stores key by the label value itself.
    """
    try:
        return cell_ids.astype(int).to_numpy()
    except (TypeError, ValueError):
        pass
    if hasattr(region_element, "columns") and "label" in region_element.columns:
        lookup = region_element["label"]
        if cell_ids.isin(lookup.index).all():
            return lookup.loc[cell_ids.to_numpy()].astype(int).to_numpy()
    return None


def check_alignment(store: Path, reference: dict, label: str) -> dict:
    """Read a written store back and compare its label centroids with the authors'."""
    import spatialdata as sd
    from skimage.measure import regionprops_table

    sdata = sd.read_zarr(store)
    image, _, image_key, image_grid = read_image(sdata)
    labels, labels_key, labels_grid = read_labels(sdata)
    assert_same_grid(image_grid, labels_grid, image_key=image_key, labels_key=labels_key)

    props = regionprops_table(labels, properties=("label", "centroid"))
    px = np.c_[props["centroid-1"], props["centroid-0"], np.ones(len(props["label"]))]  # x=col, y=row
    ours = dict(zip(props["label"].astype(int), (px @ labels_grid.affine.T)[:, :2]))

    if reference["ids"] is not None:
        # by cell id: the strict check, since a wrong cell cannot stand in
        theirs = dict(zip(reference["ids"], reference["xy"]))
        common = [i for i in ours if i in theirs]
        if not common:
            raise SystemExit(f"{label}: no label id matches a cell id in table {reference['table']!r}.")
        a = np.array([ours[i] for i in common])
        b = np.array([theirs[i] for i in common])
        offset = np.linalg.norm(a - b, axis=1)
        swapped = np.linalg.norm(a - b[:, ::-1], axis=1)
        matching, n_matched = "cell id", len(common)
    else:
        # no ids to join on: nearest author coordinate. Weaker -- a shift of
        # under half the cell spacing could match a neighbour -- but a
        # transposition or a lost crop offset is still hundreds of pixels.
        from scipy.spatial import cKDTree

        a = np.array(list(ours.values()))
        offset, _ = cKDTree(reference["xy"]).query(a)
        swapped, _ = cKDTree(reference["xy"][:, ::-1]).query(a)
        matching, n_matched = "nearest neighbour", len(a)
    result = {
        "matching": matching,
        "objects_in_store": len(ours),
        "matched_to_table": n_matched,
        "matched_fraction": round(n_matched / len(ours), 4),
        "median_offset_px": round(float(np.median(offset)), 3),
        "p95_offset_px": round(float(np.percentile(offset, 95)), 3),
        "median_offset_if_xy_swapped_px": round(float(np.median(swapped)), 3),
    }
    print(f">> alignment vs authors' coordinates ({label}): {json.dumps(result)}", flush=True)
    if result["matched_fraction"] < MIN_MATCHED_FRACTION or result["median_offset_px"] > MAX_MEDIAN_OFFSET_PX:
        raise SystemExit(
            f"{label}: label centroids do not land on the authors' cell coordinates "
            f"(median offset {result['median_offset_px']} px, matched {result['matched_fraction']:.0%}). "
            "The store is misaligned; not using it."
        )
    return result


def convert(store: Path, output: Path, *, image_element: str | None = None,
            labels_element: str | None = None, crop: int = 0, crop_output: Path | None = None,
            keep_all_channels: bool = False, drop_suffix=DEFAULT_DROP_SUFFIX,
            drop_exact=DEFAULT_DROP_EXACT, drop_prefix=DEFAULT_DROP_PREFIX,
            skip_alignment_check: bool = False, attrs: dict | None = None,
            pixel_size_um: float | None = None) -> list[Path]:
    """Convert `store` to `output` (and an NxN crop if `crop`), returning the paths written.

    `attrs` is dataset metadata added to the attrs of every store written, next
    to the conversion provenance in `sddb_conversion`. `pixel_size_um`, the
    physical size of a source pixel, sets `attrs['micrometers_per_unit']`
    through the source's own pixel scale, as `dataset_store.crop_store` does.
    """
    import spatialdata as sd

    src = sd.read_zarr(store)

    if image_element is None and len(src.images) != 1:
        raise SystemExit(f"Several image elements, pass --image-element: {list(src.images)}")
    if labels_element is None:
        whole = [k for k in src.labels if "whole_cell" in k]
        labels_element = whole[0] if whole else None

    image, names, image_key, image_grid = read_image(src, image_element)
    labels, labels_key, labels_grid = read_labels(src, labels_element)
    assert_same_grid(image_grid, labels_grid, image_key=image_key, labels_key=labels_key)
    cs = image_grid.coordinate_system
    print(f">> image {image_key!r} {image.shape}, labels {labels_key!r} {labels.shape}, "
          f"shared grid in {cs!r}", flush=True)

    if keep_all_channels:
        keep, dropped = list(range(len(names))), []
    else:
        keep, dropped = classify(names, drop_suffix, drop_exact, drop_prefix)
    image = np.ascontiguousarray(image[keep])
    markers = [names[i] for i in keep]
    print(f">> {len(names)} channels -> {len(markers)} kept; dropped: {', '.join(dropped) or 'none'}", flush=True)

    reference = None if skip_alignment_check else authors_coordinates(src, cs)
    if reference is None and not skip_alignment_check:
        raise SystemExit("No table with per-cell coordinates to check alignment against; "
                         "pass --skip-alignment-check to convert anyway.")

    provenance = {
        "source_store": str(store),
        "source_attrs": {k: v for k, v in src.attrs.items() if k in ("sddb_provenance", "sddb")},
        "image_element": image_key,
        "labels_element": labels_key,
        "available_labels": list(src.labels),
        "markers": markers,
        "dropped_channels": dropped,
        "source_grid": image_grid.to_json(),
    }

    outputs = [(output, 0, 0, labels.shape[0], labels.shape[1], "full")]
    if crop:
        y0, x0 = densest_window(labels, crop)
        out = crop_output or output.with_name(output.name.split(".")[0] + f"_crop{crop}.zarr")
        outputs.append((out, y0, x0, crop, crop, f"crop{crop}"))

    attrs = dict(attrs or {})
    if pixel_size_um is not None:
        unit_per_pixel = float(np.sqrt(abs(np.linalg.det(image_grid.affine[:2, :2]))))
        attrs["micrometers_per_unit"] = round(pixel_size_um / unit_per_pixel, 6)

    for path, y0, x0, h, w, label in outputs:
        transform = window_transform(image_grid, y0, x0)
        store_attrs = {**attrs, "sddb_conversion": {**provenance, "window_yx": [y0, x0, h, w]}}
        write_store(path, image[:, y0 : y0 + h, x0 : x0 + w], markers,
                    labels[y0 : y0 + h, x0 : x0 + w], transform, cs, store_attrs)
        if reference is not None:
            check_alignment(path, reference, label)
    return [o[0] for o in outputs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, type=Path, help="Cached SpatialData DB .zarr store.")
    ap.add_argument("--output", required=True, type=Path, help="Destination .zarr store.")
    ap.add_argument("--image-element", default=None, help="Default: the only image element.")
    ap.add_argument("--labels-element", default=None, help="Default: the whole-cell labels if present.")
    ap.add_argument("--crop", type=int, default=0, help="Also write an NxN crop (0 disables).")
    ap.add_argument("--crop-output", type=Path, default=None)
    ap.add_argument("--keep-all-channels", action="store_true", help="Skip non-marker channel filtering.")
    ap.add_argument("--drop-suffix", nargs="*", default=list(DEFAULT_DROP_SUFFIX))
    ap.add_argument("--drop-exact", nargs="*", default=list(DEFAULT_DROP_EXACT))
    ap.add_argument("--drop-prefix", nargs="*", default=list(DEFAULT_DROP_PREFIX))
    ap.add_argument("--skip-alignment-check", action="store_true",
                    help="For stores with no per-cell coordinates to check against. Not for MIBI.")
    args = ap.parse_args()

    convert(args.store, args.output, image_element=args.image_element,
            labels_element=args.labels_element, crop=args.crop, crop_output=args.crop_output,
            keep_all_channels=args.keep_all_channels, drop_suffix=args.drop_suffix,
            drop_exact=args.drop_exact, drop_prefix=args.drop_prefix,
            skip_alignment_check=args.skip_alignment_check)


if __name__ == "__main__":
    main()
