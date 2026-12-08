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
    }
    print(f">> {path} matches the dataset contract: {summary}", flush=True)
    return summary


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


def publish(store: Path, summary: dict, description: str, *, dry_run: bool) -> str | None:
    """Store a checked dataset in LaminDB and write its state.yaml; returns its lamin:// uri.

    Call `lamin_helpers().track(...)` before reading the inputs, so the run records them.
    """
    key = artifact_key(summary["dataset_id"])
    if dry_run:
        print(f">> dry run: would store {store} as {key!r}", flush=True)
        return None

    helpers = lamin_helpers()
    helpers.check_key_length(key)
    artifact = helpers.save_artifact(store, key=key, description=description)
    uri = helpers.artifact_uri(artifact)

    state = {"id": summary["dataset_id"], "input_zarr": uri, "image_key": summary["image_key"]}
    if summary["labels_key"]:
        state["labels_key"] = summary["labels_key"]
    state_file = store.parent / "state.yaml"
    state_file.write_text(yaml.safe_dump(state, sort_keys=False))
    print(f">> stored as {uri}\n>> wrote {state_file}", flush=True)
    return uri
