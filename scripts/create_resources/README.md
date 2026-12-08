# Datasets

The benchmark's datasets are SpatialData stores in the OpenProblems LaminDB instance named in
[`.lamin/current_instance`](../../.lamin/current_instance). Each dataset has one
[uv](https://docs.astral.sh/uv/) script here. The script builds the store from the dataset's
public source and writes the dataset metadata into the store's `attrs`. It then checks the store
against [`src/api/file_spatial_proteomics_dataset.yaml`](../../src/api/file_spatial_proteomics_dataset.yaml)
and saves it as `resources/task_spatial_proteomics_preprocessing/datasets/<id>/dataset.spatialdata.zarr`.
LaminDB records the script as the transform that made the dataset.

| Script | Dataset | Source |
|---|---|---|
| `exemplar_001.py` | MCMICRO exemplar-001, CyCIF, 12 channels, no labels | public MCMICRO download, registered with ashlar (`isp/prepare_exemplar_001.sh`) |
| `mibi_tonic.py` | MIBI TONIC, MIBI-TOF, author whole-cell labels | a local copy of the SpatialData DB store, converted with `sddb/sddb_to_dataset.py` |
| `from_lamin.py` | every dataset in `from_lamin.yaml`: OMAP-10, OMAP-21 and OMAP-23 (MACSima), Hickey 2023 (CODEX, author labels) | SpatialData stores collaborators put in LaminDB, cropped to 2048 px of tissue where larger |

Run them from the root of the repository:

```bash
uv run scripts/create_resources/exemplar_001.py --dry-run
uv run scripts/create_resources/mibi_tonic.py --store <spatialdata-db store>.zarr --dry-run
uv run scripts/create_resources/from_lamin.py --dry-run [--only <dataset_id> ...]
```

`--dry-run` builds and checks the store under `resources/` and stores nothing. Without it:

- You need write access to the instance. Set that up once per machine, from the root of the
  repository:

  ```bash
  uv tool install lamin-cli --with "lamindb==2.12.2"
  lamin login
  lamin connect openproblems-bio/openproblems-staging --here
  ```

  The `connect` is needed even though `.lamin/current_instance` names the instance: lamindb only
  connects automatically from that file once it has the instance's settings locally.
  `lamin info` should then show the instance.
- The script prints the dataset's `lamin://` uri.
- It writes a `state.yaml` next to the store, for `run_benchmark --input_states`.

## Adding a dataset

If the dataset is already a SpatialData store in LaminDB, add an entry to `from_lamin.yaml`:

- the source uid;
- the image and labels elements to use;
- the crop size and the channel that picks the crop window;
- channels to drop or rename;
- the pixel size in micrometers;
- the `dataset_*` metadata.

Then run `from_lamin.py --only <id>`. The source artifact is recorded as the run's input.

Otherwise:

1. Write `scripts/create_resources/<dataset_id>.py` with the same structure:
   - fill `ATTRS` with the required `dataset_*` fields;
   - add `segmentation_source` if the store has labels;
   - call `dataset_store.lamin_helpers().track(SCRIPT)` before reading the inputs;
   - write the store, then call `dataset_store.check_store()` and `dataset_store.publish()`.
2. Run it with `--dry-run`, then for real.
3. Add the dataset to `docs/tracker/tracker.yaml`.

`dataset_reference` takes a key from `common/library.bib`; add the paper there (in
openproblems-bio/common_resources) first.

## Tests

`test_dataset_store.py` checks the contract check and both converters on synthetic stores, without
LaminDB:

```bash
python -m pytest scripts/create_resources/test_dataset_store.py
```
