# Test resources

Small inputs for the component tests and `scripts/run_benchmark/run_test_local.sh`, stored in
LaminDB as one collection per dataset and synced into `resources_test/` by
`scripts/sync_resources.sh`. CI syncs them anonymously.

| Script | Collection | Contents |
|---|---|---|
| `exemplar_001.py` | `resources_test/task_spatial_proteomics_preprocessing/exemplar_001` | a 512 px crop of the stored exemplar-001 dataset, and the output of the default method of each step on it, plus one score |

The script reads the full dataset from LaminDB (`scripts/create_resources/`). It then runs the
default chain with `viash run`:

`basic_image_correction` → `basic_threshold_segmentation` → `mean_intensity_aggregation` →
`basic_qc_filter` → `total_log1p_normalization` → `segmentation_quality`

That gives one example of every file format in `src/api`:

- `dataset.spatialdata.zarr`
- `corrected_image.npy`, `corrected_markers.json`
- `segmentation_labels.npy`, `segmentation_metadata.json`
- `cell_by_protein.h5ad`, `cell_by_protein_qc.h5ad`, `cell_by_protein_norm.h5ad`
- `score.h5ad`

Run it from the root of the repository, after the one-time LaminDB setup in
[`scripts/create_resources/README.md`](../create_resources/README.md):

```bash
uv run scripts/create_test_resources/exemplar_001.py --dry-run
uv run scripts/create_test_resources/exemplar_001.py
```

The components run in Docker by default. Without Docker, pass `--engine native` to run them in the
script's own environment, which has the same Python packages.

The real run prints the collection's `lamin://` uri. Pin it in `info.test_resources` of
`_viash.yaml`. A rerun with different outputs makes a new version of the collection, and the
pinned uid keeps pointing at the old one until you update it.
