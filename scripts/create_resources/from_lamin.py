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
"""Datasets made from SpatialData stores that are already in LaminDB.

For each dataset in from_lamin.yaml, reads the source artifact, crops it to a window of tissue,
renames or drops channels, adds the dataset metadata, checks the result against
src/api/file_spatial_proteomics_dataset.yaml and stores it in the LaminDB instance in
`.lamin/current_instance`. The source artifacts are recorded as the inputs of the run.

Run from the root of the repository; storing needs write access to the instance:

    uv run scripts/create_resources/from_lamin.py --dry-run
    uv run scripts/create_resources/from_lamin.py [--only <dataset_id> ...]

The sources are downloaded to the lamindb cache once (the MACSima stores are 3-4 GB each).
"""

import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataset_store  # noqa: E402

SCRIPT = "scripts/create_resources/from_lamin.py"
CONFIG = Path(__file__).with_suffix(".yaml")


def main():
    parser = dataset_store.make_parser(__doc__)
    parser.add_argument("--only", nargs="+", help="only these dataset ids")
    args = parser.parse_args()

    specs = yaml.safe_load(CONFIG.read_text())["datasets"]
    if args.only:
        unknown = set(args.only) - {s["id"] for s in specs}
        if unknown:
            raise SystemExit(f"Not in {CONFIG.name}: {sorted(unknown)}")
        specs = [s for s in specs if s["id"] in args.only]

    import lamindb as ln
    import spatialdata as sd

    instance = (dataset_store.ROOT / ".lamin" / "current_instance").read_text().strip()
    if args.dry_run:
        # read anonymously, without recording a run
        get = ln.DB(instance).Artifact.get
    else:
        dataset_store.lamin_helpers().track(SCRIPT)
        get = ln.Artifact.get

    for spec in specs:
        print(f"\n== {spec['id']} <- {spec['source']}", flush=True)
        source = get(spec["source"])
        sdata = sd.read_zarr(source.cache())

        work_dir = (args.output_dir / spec["id"]).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        store = work_dir / dataset_store.STORE_NAME
        if store.exists():
            shutil.rmtree(store)

        attrs = {**spec["attrs"], "source_artifact": f"lamin://{instance}/artifact/{source.uid}"}
        dataset_store.crop_store(
            sdata, store, size=spec.get("crop"), attrs=attrs,
            image_key=spec.get("image_element"), labels_key=spec.get("labels_element"),
            window_marker=spec.get("window_marker"), drop_channels=spec.get("drop_channels", []),
            rename_channels=spec.get("rename_channels"), pixel_size_um=spec.get("pixel_size_um"),
        )
        summary = dataset_store.check_store(store)
        dataset_store.publish(store, summary, spec["attrs"]["dataset_name"], dry_run=args.dry_run,
                              panel=spec.get("panel"))

    if not args.dry_run:
        ln.finish()


if __name__ == "__main__":
    main()
