"""Smoke test shared by every methods_proteomics_segmentation component."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

## VIASH START
meta = {
    "name": "basic_threshold_segmentation",
    "executable": "target/executable/methods_proteomics_segmentation/basic_threshold_segmentation/basic_threshold_segmentation",
    "resources_dir": "src/testing",
}
## VIASH END

sys.path.insert(0, meta["resources_dir"])
import isp_fixtures  # noqa: E402

name = meta["name"]
work = Path("test_work")
work.mkdir(exist_ok=True)

labels_path = work / "segmentation_labels.npy"
metadata_path = work / "segmentation_metadata.json"

cmd = [meta["executable"], "--output_labels", str(labels_path), "--output_metadata", str(metadata_path)]

# Methods with the classical threshold arguments; only these accept them.
THRESHOLD_METHODS = {"basic_threshold_segmentation", "watershed_expand_segmentation"}
# Per-method arguments that fit the 64x64 fixture, whose nuclei are ~10 px across.
FIXTURE_ARGS = {
    # min_area is set above the smallest fixture blob so that object removal,
    # and therefore the label-renumbering path, is actually exercised.
    "basic_threshold_segmentation": ["--min_area", "20"],
    "watershed_expand_segmentation": ["--min_area", "20"],
    "watershed_txsim_segmentation": ["--min_size", "20", "--threshold_func", "otsu"],
    "binning_segmentation": ["--bin_size", "16"],
    "cellpose_segmentation": ["--diameter", "10", "--model_type", "nuclei"],
    "cellposev4_segmentation": ["--diameter", "10"],
    "stardist_segmentation": [],
}

if name == "reference_segmentation":
    zarr_path = work / "fixture.zarr"
    isp_fixtures.make_spatialdata_zarr(zarr_path)
    cmd += ["--input_zarr", str(zarr_path), "--labels_key", "fixture_cell"]
else:
    image_path = work / "corrected_image.npy"
    markers_path = work / "corrected_markers.json"
    isp_fixtures.make_image(image_path)
    isp_fixtures.make_markers_json(markers_path)
    cmd += ["--input_image", str(image_path), "--nuclei_channel", "0"] + FIXTURE_ARGS.get(name, [])

print(f">> Running {name}", flush=True)
subprocess.run(cmd, check=True)

print(">> Checking output files exist", flush=True)
assert labels_path.exists(), "segmentation_labels.npy was not written"
assert metadata_path.exists(), "--output_metadata was requested but no file was written"

print(">> Checking label mask", flush=True)
labels = np.load(labels_path)
assert labels.ndim == 2, f"expected a 2D label mask, got shape {labels.shape}"
assert np.issubdtype(labels.dtype, np.integer), f"expected integer labels, got {labels.dtype}"
assert labels.min() >= 0, "label masks must not contain negative values"

present = np.unique(labels)
present = present[present > 0]
assert present.size > 0, "segmentation produced no objects on the fixture"

print(">> Checking metadata", flush=True)
with metadata_path.open() as f:
    metadata = json.load(f)
assert metadata["method"] == name, f"metadata reports method {metadata['method']}, expected {name}"
assert metadata["n_objects"] == present.size, (
    f"metadata n_objects={metadata['n_objects']} disagrees with "
    f"{present.size} distinct labels in the mask"
)
assert metadata["labels_shape"] == list(labels.shape)

if name == "reference_segmentation":
    # Reference ids are passed through unchanged so they stay comparable to the
    # dataset's own cell ids, so gapless numbering is not required here.
    assert metadata["relabeled"] is False
else:
    assert np.array_equal(present, np.arange(1, present.size + 1)), (
        f"labels must be a gapless 1..n range; got max={labels.max()} "
        f"for {present.size} objects"
    )
    assert int(labels.max()) == present.size, (
        f"max label ({labels.max()}) must equal the object count ({present.size})"
    )

if name == "reference_segmentation":
    expected = isp_fixtures.build_labels()

    def run_on(store_name, **store_kwargs):
        path = work / store_name
        isp_fixtures.make_spatialdata_zarr(path, **store_kwargs)
        out = work / f"{store_name}.npy"
        result = subprocess.run(
            [meta["executable"], "--input_zarr", str(path), "--labels_key", "fixture_cell",
             "--output_labels", str(out)],
            capture_output=True,
            text=True,
        )
        return result, out

    print(">> Accepting image and labels that share a translation", flush=True)
    # a crop that keeps its place in the slide: offset, but still aligned
    result, out = run_on("shared_offset.zarr", shared_offset=(100.0, 40.0))
    assert result.returncode == 0, result.stderr
    assert np.array_equal(np.load(out), expected), "a shared translation must not change the mask"

    print(">> Reading the full-resolution level of a multiscale store", flush=True)
    result, out = run_on("multiscale.zarr", multiscale=True)
    assert result.returncode == 0, result.stderr
    assert np.array_equal(np.load(out), expected), "multiscale labels must be read at full resolution"

    print(">> Refusing labels that are translated against the image", flush=True)
    # Same shape, different tissue: aggregation would measure the wrong cells
    # without any error, so this has to fail here.
    result, out = run_on("misaligned.zarr", labels_offset=(7.0, 0.0))
    assert result.returncode != 0, "labels offset from the image must be refused, not silently used"
    assert "same pixel grid" in result.stderr, result.stderr[-2000:]
    assert not out.exists(), "no mask may be written for a misaligned store"


if name == "binning_segmentation":
    print(">> Checking the bin grid", flush=True)
    n_bins = -(-labels.shape[0] // 16) * -(-labels.shape[1] // 16)
    assert present.size == n_bins, f"expected {n_bins} bins, got {present.size}"


def run_variant(tag, extra, overrides=None, drop=()):
    """Re-run the component with extra arguments, writing to separate outputs.

    `overrides` replaces the value of flags already in `cmd` (e.g. a different
    --model_type), rather than appending a second copy of the flag. `drop`
    removes flags (and their values) from `cmd`.
    """
    out_labels = work / f"labels_{tag}.npy"
    out_meta = work / f"metadata_{tag}.json"
    base = list(cmd)
    for flag in drop:
        if flag in base:
            i = base.index(flag)
            del base[i:i + 2]
    base[base.index("--output_labels") + 1] = str(out_labels)
    base[base.index("--output_metadata") + 1] = str(out_meta)
    for flag, value in (overrides or {}).items():
        if flag in base:
            base[base.index(flag) + 1] = value
        else:
            base += [flag, value]
    res = subprocess.run(base + extra, capture_output=True, text=True)
    if res.returncode != 0:
        return res, None, None
    with out_meta.open() as f:
        return res, np.load(out_labels), json.load(f)


if name != "reference_segmentation" and name != "binning_segmentation":
    print(">> Selecting the nuclear channel by marker name", flush=True)
    res, by_name, meta_name = run_variant("by_name", ["--input_markers", str(markers_path), "--nuclear_markers", "DNA_1"])
    assert res.returncode == 0, res.stderr
    # DNA_1 is channel 0, so naming it must give the same mask as the index.
    assert np.array_equal(by_name, labels), "--nuclear_markers DNA_1 differs from --nuclei_channel 0"
    assert meta_name["input_channels"]["nuclear"]["markers"] == ["DNA_1"]

    print(">> Max-projecting several nuclear markers", flush=True)
    res, two, meta_two = run_variant("two", ["--input_markers", str(markers_path), "--nuclear_markers", "dna_1, DNA_2"])
    assert res.returncode == 0, res.stderr
    assert two.shape == labels.shape
    # Both markers must actually be used, resolved case-insensitively.
    assert meta_two["input_channels"]["nuclear"] == {"markers": ["DNA_1", "DNA_2"], "channels": [0, 1]}, (
        meta_two["input_channels"]
    )
    assert meta_two["n_objects"] > 0, "max-projecting two replicate nuclear stains lost every object"

    print(">> Rejecting an unknown marker name", flush=True)
    res, _, _ = run_variant("bad", ["--input_markers", str(markers_path), "--nuclear_markers", "NOT_A_MARKER"])
    assert res.returncode != 0, "an unknown marker name must fail instead of falling back to the index"

    print(">> Rejecting marker names without a marker sidecar", flush=True)
    res, _, _ = run_variant("no_sidecar", ["--nuclear_markers", "DNA_1"])
    assert res.returncode != 0, "marker names without --input_markers must fail"

if name in ("cellpose_segmentation", "cellposev4_segmentation"):
    print(">> Running with a membrane channel", flush=True)
    membrane_args = ["--input_markers", str(markers_path), "--nuclear_markers", "DNA_1", "--membrane_markers", "ECAD"]
    # The fixture's nuclei model cannot use a membrane channel, so use a cyto model.
    overrides = {"--model_type": "cyto"} if name == "cellpose_segmentation" else None
    mem_nuclei_path = work / "membrane_nucleus_labels.npy"
    res, mem_labels, meta_mem = run_variant(
        "membrane", membrane_args + ["--output_nucleus_labels", str(mem_nuclei_path)], overrides
    )
    assert res.returncode == 0, res.stderr
    assert mem_labels.shape == labels.shape
    assert meta_mem["input_channels"]["membrane"] == {"markers": ["ECAD"], "channels": [3]}, meta_mem["input_channels"]

    print(">> Whole-cell masks have no nucleus mask", flush=True)
    assert meta_mem["objects"] == "cells", meta_mem["objects"]
    assert meta_mem["has_nucleus_labels"] is False
    mem_nuclei = np.load(mem_nuclei_path)
    assert mem_nuclei.shape == mem_labels.shape and not mem_nuclei.any(), "whole-cell runs write an empty nucleus mask"

    print(">> Converting the whole-cell diameter from µm", flush=True)
    res, _, meta_cell = run_variant(
        "membrane_um", membrane_args + ["--pixel_size_um", "2.0", "--cell_diameter_um", "20"], overrides,
        drop=["--diameter"],
    )
    assert res.returncode == 0, res.stderr
    assert meta_cell["diameter_source"] == "cell_diameter_um" and meta_cell["diameter"] == 10.0, meta_cell

    print(">> Refusing --expansion_um for whole-cell masks", flush=True)
    res, _, _ = run_variant(
        "membrane_expanded", membrane_args + ["--pixel_size_um", "0.5", "--expansion_um", "1.5"], overrides
    )
    assert res.returncode != 0, "whole-cell Cellpose masks must refuse --expansion_um"
    assert "whole cells" in res.stderr, res.stderr[-2000:]
    if name == "cellpose_segmentation":
        assert meta_mem["channels"] == [1, 2], "two-channel mode must be [membrane, nuclear]"

        print(">> The nuclei model ignores membrane markers", flush=True)
        res, _, meta_nuc = run_variant("nuclei_membrane", membrane_args)
        assert res.returncode == 0, res.stderr
        assert meta_nuc["input_channels"]["membrane"] is None
        assert meta_nuc["channels"] == [0, 0]

# Methods whose masks are nuclei with the fixture arguments, so they also write
# a nucleus mask and accept --expansion_um. watershed_expand only once its own
# pixel expansion is off.
NUCLEAR_ONLY = {
    "basic_threshold_segmentation", "watershed_txsim_segmentation", "stardist_segmentation",
    "cellpose_segmentation", "cellposev4_segmentation",
}
NUCLEAR_ARGS = {"watershed_expand_segmentation": ["--expansion_distance", "0"]}


def check_nuclei_inside_cells(nuclei, cells):
    """Every nucleus pixel carries the id of the cell it lies in."""
    assert nuclei.shape == cells.shape
    assert np.issubdtype(nuclei.dtype, np.integer)
    inside = nuclei > 0
    assert inside.any(), "the nucleus mask is empty"
    assert np.array_equal(nuclei[inside], cells[inside]), "nucleus ids must match their cells' ids"


if name != "reference_segmentation":
    nuclei_path = work / "nucleus_labels.npy"

    print(">> Recording what the masks are", flush=True)
    assert metadata["objects"] in {"nuclei", "cells", "expanded nuclei"}, metadata["objects"]
    assert metadata["expansion_um"] == 0 and metadata["pixel_size_um"] is None

    print(">> Writing the nucleus mask when the method has one", flush=True)
    res, nuc_cells, meta_nuc = run_variant(
        "nucleus_out", ["--output_nucleus_labels", str(nuclei_path)] + NUCLEAR_ARGS.get(name, [])
    )
    assert res.returncode == 0, res.stderr
    nuclei = np.load(nuclei_path)
    assert nuclei.shape == nuc_cells.shape and np.issubdtype(nuclei.dtype, np.integer)
    if name in NUCLEAR_ONLY or name in NUCLEAR_ARGS:
        assert meta_nuc["has_nucleus_labels"] is True
        assert meta_nuc["objects"] == "nuclei", meta_nuc["objects"]
        assert np.array_equal(nuclei, nuc_cells), "a nuclear-only method's nuclei are its labels"
    elif name == "binning_segmentation":
        assert meta_nuc["has_nucleus_labels"] is False
        assert not nuclei.any(), "binning has no nuclei, so its nucleus mask must be empty"

    if name == "watershed_expand_segmentation":
        print(">> Keeping nucleus ids equal to cell ids through the pixel expansion", flush=True)
        nuclei_path.unlink(missing_ok=True)
        res, cells_px, meta_px = run_variant("nucleus_px", ["--output_nucleus_labels", str(nuclei_path)])
        assert res.returncode == 0, res.stderr
        assert meta_px["objects"] == "expanded nuclei"
        check_nuclei_inside_cells(np.load(nuclei_path), cells_px)

        print(">> Refusing --expansion_um on top of the pixel expansion", flush=True)
        res, _, _ = run_variant("double_expansion", ["--pixel_size_um", "0.5", "--expansion_um", "1.5"])
        assert res.returncode != 0, "--expansion_um on already expanded nuclei must fail"
        assert "already expanded" in res.stderr, res.stderr[-2000:]

    if name in NUCLEAR_ONLY or name in NUCLEAR_ARGS:
        print(">> Growing nuclei into cells with --expansion_um", flush=True)
        nuclei_path.unlink(missing_ok=True)
        res, grown, meta_grown = run_variant(
            "expanded",
            ["--output_nucleus_labels", str(nuclei_path), "--pixel_size_um", "0.5", "--expansion_um", "1.5"]
            + NUCLEAR_ARGS.get(name, []),
        )
        assert res.returncode == 0, res.stderr
        assert meta_grown["objects"] == "expanded nuclei"
        assert meta_grown["expansion_px"] == 3.0, meta_grown["expansion_px"]
        nuclei = np.load(nuclei_path)
        check_nuclei_inside_cells(nuclei, grown)
        assert (grown > 0).sum() > (nuclei > 0).sum(), "expansion must grow the masks"
        assert grown.max() == nuclei.max(), "expansion must neither add nor drop objects"

        print(">> Refusing a negative --expansion_um", flush=True)
        res, _, _ = run_variant("expanded_negative", ["--pixel_size_um", "0.5", "--expansion_um", "-1"]
                                + NUCLEAR_ARGS.get(name, []))
        assert res.returncode != 0, "a negative --expansion_um must fail"

        print(">> Refusing --expansion_um without a pixel size", flush=True)
        res, _, _ = run_variant("expanded_no_px", ["--expansion_um", "1.5"] + NUCLEAR_ARGS.get(name, []))
        assert res.returncode != 0, "--expansion_um without --pixel_size_um must fail"
        assert "pixel_size_um" in res.stderr, res.stderr[-2000:]
    else:
        print(">> Refusing --expansion_um for whole-cell masks", flush=True)
        res, _, _ = run_variant("expanded_cells", ["--pixel_size_um", "0.5", "--expansion_um", "1.5"])
        assert res.returncode != 0, f"{name} returns whole cells and must refuse --expansion_um"

if name == "reference_segmentation":
    print(">> Writing an empty nucleus mask for the reference", flush=True)
    ref_nuclei = work / "ref_nucleus_labels.npy"
    res, ref_cells, meta_ref = run_variant("ref_nuclei", ["--output_nucleus_labels", str(ref_nuclei)])
    assert res.returncode == 0, res.stderr
    assert meta_ref["has_nucleus_labels"] is False
    assert np.load(ref_nuclei).shape == ref_cells.shape and not np.load(ref_nuclei).any()

    print(">> Refusing --expansion_um for the reference masks", flush=True)
    res, _, _ = run_variant("expanded_ref", ["--expansion_um", "1.5"])
    assert res.returncode != 0, "reference_segmentation must refuse --expansion_um"

if name in ("cellpose_segmentation", "cellposev4_segmentation"):
    print(">> Choosing the diameter", flush=True)
    assert metadata["diameter_source"] == "diameter" and metadata["diameter"] == 10.0
    # an explicit pixel diameter wins over the µm defaults
    res, _, meta_d = run_variant("diam_explicit", ["--pixel_size_um", "2.0"])
    assert res.returncode == 0, res.stderr
    assert meta_d["diameter"] == 10.0 and meta_d["diameter_source"] == "diameter"
    # without it, the nucleus diameter in µm is converted with the pixel size
    res, _, meta_d = run_variant(
        "diam_um", ["--pixel_size_um", "2.0", "--nucleus_diameter_um", "20"], drop=["--diameter"]
    )
    assert res.returncode == 0, res.stderr
    assert meta_d["diameter_source"] == "nucleus_diameter_um" and meta_d["diameter"] == 10.0, meta_d
    # a non-positive diameter in µm is refused rather than read as "let the model decide"
    res, _, _ = run_variant(
        "diam_zero", ["--pixel_size_um", "2.0", "--nucleus_diameter_um", "0"], drop=["--diameter"]
    )
    assert res.returncode != 0, "--nucleus_diameter_um 0 must fail"
    assert "nucleus_diameter_um" in res.stderr, res.stderr[-2000:]
    # and without a pixel size it falls back to the old 30 px default
    res, _, meta_d = run_variant("diam_fallback", [], drop=["--diameter"])
    assert res.returncode == 0, res.stderr
    assert meta_d["diameter_source"] == "pixel default" and meta_d["diameter"] == 30.0, meta_d

if name in THRESHOLD_METHODS:
    print(">> Rejecting an invalid --threshold_method", flush=True)
    bad = subprocess.run(
        cmd + ["--threshold_method", "not_a_method"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0, "an unknown --threshold_method must fail instead of silently falling back"

print(">> All checks passed", flush=True)
