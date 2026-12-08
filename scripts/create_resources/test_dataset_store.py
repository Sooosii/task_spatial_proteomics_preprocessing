"""Tests for the dataset creation scripts, on synthetic stores. Nothing touches LaminDB.

    python -m pytest scripts/create_resources/test_dataset_store.py

Needs spatialdata 0.8, tifffile, scikit-image, scipy and pytest.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "sddb"))
sys.path.insert(0, str(HERE / "isp"))
sys.path.insert(0, str(ROOT / "src" / "testing"))

import dataset_store  # noqa: E402
import isp_fixtures  # noqa: E402

ATTRS = {
    "dataset_id": "fixture",
    "dataset_name": "Fixture",
    "dataset_summary": "A synthetic store.",
    "dataset_description": "A synthetic store for the tests.",
    "dataset_organism": "homo_sapiens",
}


def write_attrs(path, attrs):
    import spatialdata as sd

    sdata = sd.read_zarr(path)
    sdata.attrs.update(attrs)
    sdata.write_attrs()


def test_contract_attrs_are_read_from_the_api_file():
    names = {f["name"] for f in dataset_store.attrs_spec() if f.get("required")}
    assert names == {"dataset_id", "dataset_name", "dataset_summary", "dataset_description", "dataset_organism"}


def test_check_attrs_reports_missing_and_wrong_types():
    errors = dataset_store.check_attrs({"dataset_id": "x", "dataset_name": "", "micrometers_per_unit": "0.65"})
    assert "attrs['dataset_name'] is required" in errors
    assert "attrs['dataset_summary'] is required" in errors
    assert any("micrometers_per_unit" in e for e in errors)
    assert dataset_store.check_attrs({**ATTRS, "micrometers_per_unit": 1, "dataset_reference": ["a", "b"]}) == []
    assert dataset_store.check_attrs({**ATTRS, "micrometers_per_unit": True})


def test_check_store_needs_metadata(tmp_path):
    path = tmp_path / "s.zarr"
    isp_fixtures.make_spatialdata_zarr(path)
    with pytest.raises(SystemExit, match="dataset_id"):
        dataset_store.check_store(path)

    # labels without saying where they come from
    write_attrs(path, ATTRS)
    with pytest.raises(SystemExit, match="segmentation_source"):
        dataset_store.check_store(path)

    write_attrs(path, {"segmentation_source": "derived"})
    summary = dataset_store.check_store(path)
    assert summary["dataset_id"] == "fixture"
    assert summary["image_key"] == "fixture_image"
    assert summary["labels_key"] == "fixture_cell"
    assert summary["markers"] == isp_fixtures.MARKERS
    assert summary["max_label"] == 5


def test_check_store_refuses_misaligned_labels(tmp_path):
    path = tmp_path / "s.zarr"
    isp_fixtures.make_spatialdata_zarr(path, labels_offset=(5, 0))
    write_attrs(path, {**ATTRS, "segmentation_source": "derived"})
    with pytest.raises(Exception):
        dataset_store.check_store(path)


def test_publish_dry_run_stores_nothing(tmp_path):
    summary = {"dataset_id": "fixture", "image_key": "image", "labels_key": None}
    summary["markers"] = ["DAPI"]
    assert dataset_store.publish(tmp_path / "x", summary, "Fixture", dry_run=True, panel={"nuclear_markers": "DAPI"}) is None
    assert not (tmp_path / "state.yaml").exists()
    assert dataset_store.artifact_key("fixture").endswith("/datasets/fixture/dataset.spatialdata.zarr")


def test_ometiff_conversion_writes_attrs_and_pixel_size(tmp_path):
    import tifffile

    import ometiff_to_spatialdata

    image = isp_fixtures.build_image().astype(np.uint16)
    tif = tmp_path / "image.ome.tif"
    tifffile.imwrite(tif, image, ome=True, metadata={"axes": "CYX", "PhysicalSizeX": 0.65, "PhysicalSizeY": 0.65})
    markers = tmp_path / "markers.csv"
    markers.write_text("cycle,marker_name\n" + "".join(f"1,{m}\n" for m in isp_fixtures.MARKERS))

    store = tmp_path / "dataset.spatialdata.zarr"
    ometiff_to_spatialdata.convert(tif, markers, store, attrs=ATTRS)
    summary = dataset_store.check_store(store)
    assert summary["labels_key"] is None
    assert summary["markers"] == isp_fixtures.MARKERS

    import spatialdata as sd

    assert sd.read_zarr(store).attrs["micrometers_per_unit"] == pytest.approx(0.65)
    assert summary["pixel_size_um"] == pytest.approx(0.65)


def make_sddb_store(path, *, string_ids=False):
    """A store shaped like a SpatialData DB MIBI store: extra channels, whole-cell labels, a table."""
    import anndata as ad
    import pandas as pd
    import spatialdata as sd
    from skimage.measure import regionprops_table
    from spatialdata.models import Image2DModel, Labels2DModel, TableModel

    image = isp_fixtures.build_image()
    image = np.concatenate([image, image[:1], image[:1]])
    names = isp_fixtures.MARKERS + ["Au", "DNA_1_smoothed"]
    labels = isp_fixtures.build_labels()
    props = regionprops_table(labels, properties=("label", "centroid"))
    ids = [f"cell-{i}" for i in props["label"]] if string_ids else props["label"].astype(int)
    obs = pd.DataFrame({"region": pd.Categorical(["whole_cell"] * len(ids)), "cell_id": ids})
    table = ad.AnnData(obs=obs, obsm={"spatial": np.c_[props["centroid-1"], props["centroid-0"]]})
    sd.SpatialData(
        images={"mibi": Image2DModel.parse(image, dims=("c", "y", "x"), c_coords=names)},
        labels={"whole_cell": Labels2DModel.parse(labels, dims=("y", "x")),
                "nuclear": Labels2DModel.parse(labels, dims=("y", "x"))},
        tables={"table": TableModel.parse(table, region="whole_cell", region_key="region", instance_key="cell_id")},
        attrs={"sddb_provenance": {"source": "fixture"}},
    ).write(path)


@pytest.mark.parametrize("string_ids", [False, True], ids=["cell id", "nearest neighbour"])
def test_sddb_conversion_with_attrs(tmp_path, string_ids):
    import spatialdata as sd

    import sddb_to_dataset

    source = tmp_path / "source.zarr"
    make_sddb_store(source, string_ids=string_ids)
    store = tmp_path / "dataset.spatialdata.zarr"
    # no crop: any window of the 64 px fixture cuts its cells, which the alignment check rightly refuses
    written = sddb_to_dataset.convert(source, store, attrs={**ATTRS, "segmentation_source": "author"})
    assert written == [store]

    summary = dataset_store.check_store(store)
    assert summary["markers"] == isp_fixtures.MARKERS
    assert summary["labels_key"] == "cell"
    attrs = sd.read_zarr(store).attrs
    assert attrs["dataset_id"] == "fixture"
    assert attrs["sddb_conversion"]["dropped_channels"] == ["Au", "DNA_1_smoothed"]
    assert attrs["sddb_conversion"]["source_attrs"] == {"sddb_provenance": {"source": "fixture"}}
    assert list(attrs["sddb_conversion"]["window_yx"]) == [0, 0, 64, 64]
    assert "micrometers_per_unit" not in attrs and summary["pixel_size_um"] is None

    # with a pixel size, the store gets a physical scale and the state.yaml a pixel size
    scaled = tmp_path / "scaled.spatialdata.zarr"
    sddb_to_dataset.convert(source, scaled, attrs={**ATTRS, "segmentation_source": "author"}, pixel_size_um=0.39)
    assert sd.read_zarr(scaled).attrs["micrometers_per_unit"] == pytest.approx(0.39)
    assert dataset_store.check_store(scaled)["pixel_size_um"] == pytest.approx(0.39)


def test_tissue_window_finds_the_brightest_block():
    signal = np.zeros((256, 320))
    signal[160:224, 96:160] = 1.0
    y0, x0 = dataset_store.tissue_window(signal, 64, step=32)
    assert (y0, x0) == (160, 96)
    assert dataset_store.tissue_window(signal, 512) == (0, 0)


def test_crop_store_keeps_dtype_place_and_labels(tmp_path):
    import spatialdata as sd
    from spatialdata.models import Image2DModel, Labels2DModel
    from spatialdata.transformations import Scale

    from spatialdata_io import grid, read_labels

    # a store like the spatialdata-io MACSima output: uint16, a scaled, non-global coordinate system
    image = (isp_fixtures.build_image() * 10).astype(np.uint16)
    image = np.concatenate([image, image[:1]])
    names = ["DAPI (1)", "DNA_2", "CD45", "ECAD", "DAPI_background"]
    labels = isp_fixtures.build_labels()
    scale = Scale([0.17, 0.17], axes=("x", "y"))
    source = sd.SpatialData(
        images={"OMAP_image": Image2DModel.parse(image, dims=("c", "y", "x"), c_coords=names,
                                                 transformations={"OMAP": scale})},
        labels={"masks": Labels2DModel.parse(labels, dims=("y", "x"), transformations={"OMAP": scale})},
    )
    out = tmp_path / "dataset.spatialdata.zarr"
    result = dataset_store.crop_store(
        source, out, size=32, attrs={**ATTRS, "segmentation_source": "author"},
        image_key="OMAP_image", labels_key="masks", window_marker="DAPI (1)",
        drop_channels=["DAPI_background"], rename_channels={"DAPI (1)": "DAPI_1"}, pixel_size_um=0.17,
    )
    summary = dataset_store.check_store(out)
    assert summary["markers"] == ["DAPI_1", "DNA_2", "CD45", "ECAD"]
    assert summary["image_shape"] == [4, 32, 32]

    written = sd.read_zarr(out)
    assert written.images["image"].dtype == np.uint16
    assert written.attrs["micrometers_per_unit"] == pytest.approx(1.0)  # the source unit is um
    # ...so a pixel is 0.17 units, and the attr alone would say 1 um
    assert summary["pixel_size_um"] == pytest.approx(0.17)
    y0, x0, h, w = result["window_yx"]
    assert written.attrs["crop_window_yx"] == [y0, x0, 32, 32]

    # the crop keeps its place: pixel (0, 0) of the crop is pixel (y0, x0) of the source
    g = grid(written.images["image"])
    assert g.coordinate_system == "global"
    assert np.allclose(g.affine @ [0, 0, 1], [0.17 * x0, 0.17 * y0, 1])
    cropped_labels, _, _ = read_labels(written, "cell")
    assert np.array_equal(cropped_labels, labels[y0 : y0 + 32, x0 : x0 + 32])
    assert np.array_equal(np.asarray(written.images["image"].data[0]), image[0, y0 : y0 + 32, x0 : x0 + 32])


def test_crop_store_without_size_keeps_the_whole_image(tmp_path):
    import spatialdata as sd

    path = tmp_path / "s.zarr"
    isp_fixtures.make_spatialdata_zarr(path, multiscale=True)
    out = tmp_path / "dataset.spatialdata.zarr"
    dataset_store.crop_store(sd.read_zarr(path), out, size=None, attrs=ATTRS)
    summary = dataset_store.check_store(out)
    assert summary["image_shape"] == [4, 64, 64]
    assert summary["labels_key"] is None
    assert "micrometers_per_unit" not in sd.read_zarr(out).attrs
    assert summary["pixel_size_um"] is None


def test_run_state_carries_the_pixel_size_and_panel():
    summary = {"dataset_id": "fixture", "image_key": "image", "labels_key": "cell", "pixel_size_um": 0.17}
    state = dataset_store.run_state(summary, "lamin://x", {"nuclear_markers": "DAPI"})
    assert state == {"id": "fixture", "input_zarr": "lamin://x", "image_key": "image", "labels_key": "cell",
                     "pixel_size_um": 0.17, "nuclear_markers": "DAPI"}
    state = dataset_store.run_state({**summary, "labels_key": None, "pixel_size_um": None}, "lamin://x", {})
    assert "pixel_size_um" not in state and "labels_key" not in state


def test_check_panel_refuses_unknown_keys_and_markers():
    markers = ["DAPI_1", "DAPI_2", "CD3", "CD20"]
    panel = {"nuclear_markers": "DAPI_1,DAPI_2", "exclusive_pairs": "CD3:CD20"}
    assert dataset_store.check_panel(panel, markers) == panel
    with pytest.raises(SystemExit, match="CD19"):
        dataset_store.check_panel({"exclusive_pairs": "CD3:CD19"}, markers)
    with pytest.raises(SystemExit, match="Unknown panel keys"):
        dataset_store.check_panel({"nuclear_marker": "DAPI_1"}, markers)
