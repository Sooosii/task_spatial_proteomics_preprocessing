# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "lamindb==2.12.2",
#   "spatialdata==0.8.0",
#   "zarr>=3",
#   "anndata>=0.12,<0.13",
#   "ashlar",
#   "tifffile",
#   "pandas",
#   "pyyaml",
#   "scikit-image",
# ]
# ///
"""Dataset: MCMICRO exemplar-001 (CyCIF, human lung adenocarcinoma, 12 channels).

Downloads the public exemplar-001 acquisition, registers its three cycles with ashlar
(isp/prepare_exemplar_001.sh), writes a SpatialData store with the dataset metadata in its
attrs, checks it against src/api/file_spatial_proteomics_dataset.yaml and stores it in the
LaminDB instance in `.lamin/current_instance`. The download and registration are cached in
the output directory, so a rerun only redoes the conversion.

Run from the root of the repository. ashlar needs a full JDK (javac) on PATH; storing needs
write access to the instance:

    uv run scripts/create_resources/exemplar_001.py --dry-run
    uv run scripts/create_resources/exemplar_001.py
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_store  # noqa: E402

SCRIPT = "scripts/create_resources/exemplar_001.py"
PREPARE = dataset_store.ROOT / "scripts" / "create_resources" / "isp" / "prepare_exemplar_001.sh"

ATTRS = {
    "dataset_id": "exemplar_001",
    "dataset_name": "MCMICRO exemplar-001",
    "dataset_summary": "CyCIF image of a small lung adenocarcinoma specimen from a tissue microarray, three cycles of four channels, from the MCMICRO exemplars.",
    "dataset_description": (
        "Exemplar-001 is the minimal test acquisition that MCMICRO ships with: a small human lung "
        "adenocarcinoma specimen taken from a larger tissue microarray, imaged by cyclic immunofluorescence "
        "(CyCIF) in three cycles of six four-channel tiles, one channel per cycle being a DNA stain. The raw "
        "tiles are stitched and registered with ashlar, using the illumination profiles that come with the "
        "download (precomputed on the whole TMA), into one 12-channel mosaic. The download has no "
        "segmentation, so the store has no labels element."
    ),
    "dataset_organism": "homo_sapiens",
    "dataset_url": "https://mcmicro.org/datasets/",
}

# run_benchmark's panel arguments, written to the state.yaml: DNA is restained in each cycle,
# ECAD and CD45 outline epithelial and immune cell membranes for whole-cell segmentation, and
# these lineage markers should not be co-expressed by one cell
PANEL = {
    "nuclear_markers": "DNA_6,DNA_7,DNA_8",
    "segmentation_nuclear_markers": "DNA_6",
    "membrane_markers": "ECAD,CD45",
    "exclusive_pairs": "ECAD:CD45,ECAD:CD11B,SMA:CD45",
}


def main():
    parser = dataset_store.make_parser(__doc__)
    args = parser.parse_args()

    if not args.dry_run:
        dataset_store.lamin_helpers().track(SCRIPT)

    work_dir = (args.output_dir / ATTRS["dataset_id"]).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    store = work_dir / dataset_store.STORE_NAME
    if store.exists():
        # the conversion is cheap and the attrs may have changed; the registration stays cached
        shutil.rmtree(store)
    attrs_file = work_dir / "attrs.json"
    attrs_file.write_text(json.dumps(ATTRS, indent=2))

    bin_dir = Path(sys.executable).parent
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "ASHLAR": shutil.which("ashlar") or str(bin_dir / "ashlar"),
        "ATTRS_JSON": str(attrs_file),
        "STORE": dataset_store.STORE_NAME,
    }
    subprocess.run(["bash", str(PREPARE), str(work_dir)], env=env, check=True)

    summary = dataset_store.check_store(store)
    dataset_store.publish(store, summary, ATTRS["dataset_name"], dry_run=args.dry_run, panel=PANEL)

    if not args.dry_run:
        import lamindb as ln

        ln.finish()


if __name__ == "__main__":
    main()
