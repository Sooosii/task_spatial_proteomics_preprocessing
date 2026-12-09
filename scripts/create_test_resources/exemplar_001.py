# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "lamindb==2.12.2",
#   "spatialdata==0.8.0",
#   "zarr>=3",
#   "anndata>=0.12,<0.13",
#   "pyyaml",
#   "scikit-image",
#   "scipy",
#   "sprotmetrics==0.1.0",
# ]
# ///
"""Test resources: a crop of MCMICRO exemplar-001.

Crops the stored exemplar-001 dataset to a small window of tissue and runs the default method
of every step of the benchmark on it, plus one metric. The outputs are an example of every file
format in `src/api`, so each component can be tested on the input it gets in the workflow.

Run from the root of the repository. The components run in Docker (`--engine docker`, the
default) or in this script's own environment (`--engine native`, for machines without Docker).
Storing needs write access to the LaminDB instance in `.lamin/current_instance`:

    uv run scripts/create_test_resources/exemplar_001.py --dry-run
    uv run scripts/create_test_resources/exemplar_001.py

The outputs are stored as one collection, whose uri is printed at the end. The collection gets
a new version when the outputs change; pin that version in `info.test_resources` of `_viash.yaml`.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "create_resources"))
import dataset_store  # noqa: E402

SCRIPT = "scripts/create_test_resources/exemplar_001.py"
INSTANCE = "openproblems-bio/openproblems-staging"
# the full dataset, stored by scripts/create_resources/exemplar_001.py
DATASET_UID = "km1eaqicR0gzKxk40000"
NAME = "exemplar_001"

# exemplar-001's panel: DNA restained in each of the three cycles, and lineage markers that
# should not be co-expressed by one cell
NUCLEAR_MARKERS = "DNA_6,DNA_7,DNA_8"
EXCLUSIVE_PAIRS = "ECAD:CD45,ECAD:CD11B,SMA:CD45"

FILES = [
    dataset_store.STORE_NAME,
    "corrected_image.npy",
    "corrected_markers.json",
    "segmentation_labels.npy",
    "segmentation_metadata.json",
    "cell_by_protein.h5ad",
    "cell_by_protein_qc.h5ad",
    "cell_by_protein_norm.h5ad",
    "score.h5ad",
]


def crop_store(source: Path, output: Path, size: int) -> None:
    """Write a size x size crop of `source` around the most DNA signal, keeping its dtype."""
    import spatialdata as sd

    sdata = sd.read_zarr(source)
    attrs = dict(sdata.attrs)
    attrs.update(
        dataset_name=f"{attrs['dataset_name']} ({size} px crop)",
        dataset_summary=f"A {size} x {size} px crop of: {attrs['dataset_summary']}",
    )
    dataset_store.crop_store(sdata, output, size=size, attrs=attrs, window_marker=NUCLEAR_MARKERS.split(",")[0])


def viash_run(component: str, engine: str, **args) -> None:
    """Run a component of this repository."""
    cmd = ["viash", "run", f"src/{component}/config.vsh.yaml", "--engine", engine, "--"]
    for name, value in args.items():
        cmd += [f"--{name}", str(value)]
    print(">> " + " ".join(cmd), flush=True)
    # with the native engine, components run with this script's python
    env = {**os.environ, "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"}
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "resources_test" / dataset_store.TASK / NAME,
                        help="where to write the outputs (default: resources_test/<task>/exemplar_001)")
    parser.add_argument("--size", type=int, default=512, help="side of the crop in pixels (default: 512)")
    parser.add_argument("--engine", choices=["docker", "native"], default="docker",
                        help="how to run the components (default: docker)")
    parser.add_argument("--dry-run", action="store_true", help="make the outputs, store nothing in LaminDB")
    args = parser.parse_args()

    import lamindb as ln

    if args.dry_run:
        # read the public instance anonymously, without recording a run
        dataset = ln.DB(INSTANCE).Artifact.get(DATASET_UID)
    else:
        helpers = dataset_store.lamin_helpers()
        helpers.track(SCRIPT)
        dataset = ln.Artifact.get(DATASET_UID)
    source = Path(dataset.cache())

    out = args.output_dir.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    store = out / dataset_store.STORE_NAME
    crop_store(source, store, args.size)
    dataset_store.check_store(store)

    viash_run("methods_image_correction/basic_image_correction", args.engine,
              input_zarr=store, output_image=out / "corrected_image.npy",
              output_markers=out / "corrected_markers.json")
    viash_run("methods_proteomics_segmentation/basic_threshold_segmentation", args.engine,
              input_image=out / "corrected_image.npy", input_markers=out / "corrected_markers.json",
              nuclear_markers=NUCLEAR_MARKERS.split(",")[0],
              output_labels=out / "segmentation_labels.npy", output_metadata=out / "segmentation_metadata.json")
    viash_run("methods_protein_aggregation/mean_intensity_aggregation", args.engine,
              input_image=out / "corrected_image.npy", input_labels=out / "segmentation_labels.npy",
              input_markers=out / "corrected_markers.json", output=out / "cell_by_protein.h5ad")
    viash_run("methods_proteomics_qc/basic_qc_filter", args.engine,
              input=out / "cell_by_protein.h5ad", output=out / "cell_by_protein_qc.h5ad")
    viash_run("methods_proteomics_normalization/total_log1p_normalization", args.engine,
              input=out / "cell_by_protein_qc.h5ad", output=out / "cell_by_protein_norm.h5ad")
    viash_run("metrics_proteomics/segmentation_quality", args.engine,
              input=out / "cell_by_protein_norm.h5ad", nuclear_markers=NUCLEAR_MARKERS,
              exclusive_pairs=EXCLUSIVE_PAIRS, output=out / "score.h5ad")

    missing = [f for f in FILES if not (out / f).exists()]
    if missing:
        raise SystemExit(f"Not written: {missing}")

    if args.dry_run:
        print(f">> dry run: would store {FILES} from {out} as a collection", flush=True)
        return

    helpers.save_collection(
        out, FILES,
        key=f"resources_test/{helpers.TASK}/{NAME}",
        description="MCMICRO exemplar-001, cropped, with the outputs of the default method of each step and one score",
    )
    ln.finish()


if __name__ == "__main__":
    main()
