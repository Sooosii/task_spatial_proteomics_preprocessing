"""Reading the benchmark's input store: the one place that knows SpatialData.

Four components open the input zarr (three image corrections and
`reference_segmentation`). Each used to turn a SpatialData element into a
numpy array by hand, and three things go wrong silently that way -- every one
of them produces numbers rather than an error:

1. **Axis order guessed from sizes.** The old `_ensure_cyx` decided which axis
   held the channels by comparing lengths, so a small image or a large panel
   would be read transposed. SpatialData names its dims; we read the names.

2. **Multiscale elements.** A store written with a pyramid -- every SpatialData
   DB store is -- holds a `DataTree`, and `np.asarray` on one raises. The full
   resolution level is `scale0`.

3. **Transforms.** Each element maps into a coordinate system through its own
   transform, so two arrays of identical shape need not cover the same tissue.
   The image and the labels are combined pixel-by-pixel downstream (aggregation,
   signal_background), so a translated or rescaled label mask measures the wrong
   cells without failing. We therefore refuse a store whose image and labels are
   not on the same pixel grid instead of quietly measuring the wrong cells.

The third is the raster cousin of a bug seen in task_ist_preprocessing, where
spatialdata 0.8's `bounding_box` query transposed or dropped transformed points
during a crop (their PR #206). The lesson carried over: never let a spatial
query or a shape heuristic decide alignment; compare the transforms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FULL_RESOLUTION = "scale0"

#: Preferred coordinate system when an element maps into several.
GLOBAL = "global"

_EMPTY = {None, "", "null", "None"}


@dataclass(frozen=True)
class Grid:
    """Where an element's pixels sit: its (y, x) shape and its x/y affine."""

    shape_yx: tuple[int, int]
    affine: np.ndarray  # 3x3, maps (x, y, 1) pixel coordinates into `coordinate_system`
    coordinate_system: str

    def to_json(self) -> dict:
        return {
            "shape_yx": list(self.shape_yx),
            "coordinate_system": self.coordinate_system,
            "affine_xy": np.asarray(self.affine, dtype=float).round(10).tolist(),
        }


def pick_key(mapping, key, kind: str) -> str:
    """`key` if given, else the first element -- the rule the components always used."""
    keys = list(mapping.keys())
    if not keys:
        raise ValueError(f"The SpatialData store has no {kind} elements.")
    if key in _EMPTY:
        return keys[0]
    if key not in mapping:
        raise KeyError(f"{kind} key {key!r} not found. Available: {keys}")
    return key


def full_resolution(element):
    """The full-resolution `DataArray` of a single- or multiscale element."""
    import xarray as xr

    if isinstance(element, xr.DataArray):
        return element
    try:
        node = element[FULL_RESOLUTION]
    except (KeyError, TypeError) as e:
        raise ValueError(
            f"Multiscale element has no {FULL_RESOLUTION!r} level; children are {list(element.keys())}."
        ) from e
    ds = node.to_dataset() if hasattr(node, "to_dataset") else node.ds
    variables = list(ds.data_vars)
    if len(variables) != 1:
        raise ValueError(f"Expected one array at {FULL_RESOLUTION!r}, found {variables}.")
    return ds[variables[0]]


def grid(element, coordinate_system: str | None = None) -> Grid:
    """The element's pixel grid in a coordinate system, from its own transform.

    `get_transformation` accepts the multiscale `DataTree` itself and returns
    the transform of its full-resolution level, which is the one we read.
    """
    from spatialdata.transformations import get_transformation

    transforms = get_transformation(element, get_all=True)
    if not transforms:
        raise ValueError("Element carries no transformation to any coordinate system.")
    if coordinate_system is None:
        if GLOBAL in transforms:
            coordinate_system = GLOBAL
        elif len(transforms) == 1:
            coordinate_system = next(iter(transforms))
        else:
            raise ValueError(
                f"Element maps into several coordinate systems {sorted(transforms)} and none is "
                f"{GLOBAL!r}; cannot tell which one the image and labels should be compared in."
            )
    if coordinate_system not in transforms:
        raise ValueError(f"Element has no transform to {coordinate_system!r}; it has {sorted(transforms)}.")
    affine = transforms[coordinate_system].to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
    da = full_resolution(element)
    shape_yx = (int(da.sizes["y"]), int(da.sizes["x"]))
    return Grid(shape_yx, np.asarray(affine, dtype=float), coordinate_system)


def assert_same_grid(image: Grid, labels: Grid, *, image_key: str, labels_key: str, atol: float = 1e-6) -> None:
    """Refuse an image and a label mask that do not cover the same pixels."""
    problems = []
    if image.coordinate_system != labels.coordinate_system:
        problems.append(f"coordinate systems differ ({image.coordinate_system!r} vs {labels.coordinate_system!r})")
    if image.shape_yx != labels.shape_yx:
        problems.append(f"shapes differ: image {image.shape_yx}, labels {labels.shape_yx}")
    if not np.allclose(image.affine, labels.affine, atol=atol):
        problems.append(
            "transforms differ:\n"
            f"  image  {image_key!r}: {np.asarray(image.affine).round(6).tolist()}\n"
            f"  labels {labels_key!r}: {np.asarray(labels.affine).round(6).tolist()}"
        )
    if problems:
        raise ValueError(
            f"Image {image_key!r} and labels {labels_key!r} are not on the same pixel grid, so "
            "combining them pixel-by-pixel would measure the wrong cells: "
            + "; ".join(problems)
            + ". Resample the labels onto the image grid when preparing the dataset."
        )


def read_image(sdata, image_key=None) -> tuple[np.ndarray, list[str], str, Grid]:
    """Full-resolution image as float32 (c, y, x), its marker names, key and grid."""
    key = pick_key(sdata.images, image_key, "image")
    element = sdata.images[key]
    da = full_resolution(element)
    missing = {"c", "y", "x"} - set(da.dims)
    if missing:
        raise ValueError(f"Image {key!r} has dims {da.dims}; expected c, y and x.")
    extra = [d for d in da.dims if d not in ("c", "y", "x")]
    for d in extra:
        if da.sizes[d] != 1:
            raise ValueError(f"Image {key!r} has a non-singleton {d!r} axis ({da.sizes[d]}); 2D images only.")
        da = da.isel({d: 0})
    da = da.transpose("c", "y", "x")
    markers = [str(v) for v in da.coords["c"].values] if "c" in da.coords else []
    if len(markers) != da.sizes["c"]:
        markers = [f"marker_{i}" for i in range(da.sizes["c"])]
    array = np.asarray(da.data if not hasattr(da.data, "compute") else da.data.compute(), dtype=np.float32)
    return array, markers, key, grid(element)


def read_labels(sdata, labels_key=None) -> tuple[np.ndarray, str, Grid]:
    """Full-resolution label mask as int32 (y, x), its key and grid."""
    key = pick_key(sdata.labels, labels_key, "labels")
    element = sdata.labels[key]
    da = full_resolution(element)
    if not {"y", "x"} <= set(da.dims):
        raise ValueError(f"Labels {key!r} have dims {da.dims}; expected y and x.")
    for d in [d for d in da.dims if d not in ("y", "x")]:
        if da.sizes[d] != 1:
            raise ValueError(f"Labels {key!r} have a non-singleton {d!r} axis ({da.sizes[d]}); 2D labels only.")
        da = da.isel({d: 0})
    da = da.transpose("y", "x")
    array = np.asarray(da.data if not hasattr(da.data, "compute") else da.data.compute())
    if array.size and array.min() < 0:
        raise ValueError(f"Labels {key!r} contain negative values.")
    if array.size and array.max() > np.iinfo(np.int32).max:
        raise ValueError(f"Labels {key!r} exceed the int32 range (max {array.max()}).")
    return array.astype(np.int32, copy=False), key, grid(element)
