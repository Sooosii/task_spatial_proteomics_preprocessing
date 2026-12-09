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
# ]
# ///
"""Dataset: MIBI TONIC (MIBI-TOF, metastatic triple-negative breast cancer, author segmentation).

Converts a SpatialData DB store of the TONIC MIBI data with sddb/sddb_to_dataset.py: drops
the channels that are not antibody measurements, keeps the authors' whole-cell labels, and
checks that the label centroids land on the authors' cell coordinates. Then adds the dataset
metadata to the attrs, checks the store against src/api/file_spatial_proteomics_dataset.yaml
and stores it in the LaminDB instance in `.lamin/current_instance`.

The source is a local copy of the SpatialData DB store (`--store`): Lamin access to
scverse/spatialdata-db is limited during its alpha. The source's `sddb_provenance` attrs
are kept in `attrs['sddb_conversion']['source_attrs']`.

Run from the root of the repository; storing needs write access to the instance:

    uv run scripts/create_resources/mibi_tonic.py --store <spatialdata-db store>.zarr --dry-run
    uv run scripts/create_resources/mibi_tonic.py --store <spatialdata-db store>.zarr
"""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "sddb"))
import dataset_store  # noqa: E402
import sddb_to_dataset  # noqa: E402

SCRIPT = "scripts/create_resources/mibi_tonic.py"

ATTRS = {
    "dataset_id": "mibi_tonic",
    "dataset_name": "MIBI TONIC",
    "dataset_summary": "MIBI-TOF images of metastatic triple-negative breast cancer from the TONIC trial, with the authors' whole-cell segmentation.",
    "dataset_description": (
        "Multiplexed ion beam imaging (MIBI-TOF) of biopsies from patients with metastatic triple-negative "
        "breast cancer in the phase 2 TONIC immunotherapy trial (nivolumab), taken from SpatialData DB. "
        "Channels that are not antibody measurements (the authors' smoothed or nucleus-masked derivatives, "
        "and instrument channels such as Au, Fe and Noodle) are dropped. The authors' whole-cell "
        "segmentation is kept as the reference labels, and its centroids are checked against the authors' "
        "per-cell coordinates."
    ),
    "dataset_organism": "homo_sapiens",
    "segmentation_source": "author",
}


# run_benchmark's panel arguments, written to the state.yaml (see dataset_store.PANEL_KEYS).
# Left empty until someone checks the converted store's channel names: MIBI panels have no
# DAPI, so segmentation needs its nuclear (e.g. histone or dsDNA) and membrane channels
# named here, and publish() refuses names the image lacks. Until then TONIC segments
# channel 0. The replicate metrics should stay unset: there is no repeated nuclear stain.
PANEL: dict[str, str] = {}


def main():
    parser = dataset_store.make_parser(__doc__)
    parser.add_argument("--store", required=True, type=Path, help="local copy of the SpatialData DB store")
    parser.add_argument("--image-element", help="image element of the source store (default: the only one)")
    parser.add_argument("--labels-element", help="labels element of the source store (default: the whole-cell labels)")
    parser.add_argument(
        "--pixel-size-um", type=float,
        help="physical size of a source pixel in um; sets attrs.micrometers_per_unit and the state.yaml's "
             "pixel_size_um (default: unset, so the segmentation methods use pixel defaults)",
    )
    args = parser.parse_args()

    if not args.dry_run:
        dataset_store.lamin_helpers().track(SCRIPT)

    work_dir = (args.output_dir / ATTRS["dataset_id"]).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    store = work_dir / dataset_store.STORE_NAME
    if store.exists():
        shutil.rmtree(store)

    sddb_to_dataset.convert(
        args.store, store, image_element=args.image_element, labels_element=args.labels_element, attrs=ATTRS,
        pixel_size_um=args.pixel_size_um,
    )

    summary = dataset_store.check_store(store)
    dataset_store.publish(store, summary, ATTRS["dataset_name"], dry_run=args.dry_run, panel=PANEL)

    if not args.dry_run:
        import lamindb as ln

        ln.finish()


if __name__ == "__main__":
    main()
