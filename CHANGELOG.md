# task_spatial_proteomics_preprocessing

## Unreleased

Initial port of the spatial proteomics preprocessing benchmark onto the
OpenProblems task structure. Developed in
`juliusstein77/task_isp_preprocessing`; only the proteomics surface was
carried across.

### Components

* Five method namespaces, each with interchangeable alternatives sharing one
  argument contract: `methods_image_correction`, `methods_proteomics_segmentation`,
  `methods_protein_aggregation`, `methods_proteomics_qc`,
  `methods_proteomics_normalization`.
* Six metric families in `metrics_proteomics`, wrapping
  [`sprotmetrics`](https://github.com/theislab/sprotmetrics) `0.1.0`.

### Segmentation methods ported from task_ist_preprocessing

* Five segmentation components adapted from
  `openproblems-bio/task_ist_preprocessing`: `cellpose_segmentation`
  (Cellpose 3: cyto, cyto2, cyto3 or nuclei), `cellposev4_segmentation`
  (Cellpose-SAM), `stardist_segmentation`, `watershed_txsim_segmentation`
  and `binning_segmentation`. The algorithms and default hyperparameters are
  kept. I/O is rewritten to this task's `.npy` contract (gapless int32
  labels and a metadata JSON). The txsim watershed and binning logic is
  inlined, so these components no longer depend on txsim, squidpy or
  rasterio. Integer-valued images (stored as float32 by image correction)
  are cast back to uint16 and take txsim's exact code path. Against
  `txsim.preprocessing.segment_watershed` with scikit-image 0.26 the masks
  were pixel-identical on 6 synthetic images × 6 option sets (IST defaults,
  equalize_hist, median blur, global Otsu, bg factor 0.9, compact
  watershed). Genuinely float images are scaled to [0, 1] first, which can
  shift a few boundary pixels. `custom_segmentation` was not ported because
  `reference_segmentation` already covers it.
* The deep-learning components carry the same GPU directive labels as in
  IST (`gpuhighmem` for both Cellpose components, `gpu` for StarDist). As in
  IST, these labels are not defined in `_viash.yaml`'s `config_mods`, so the
  Nextflow profile has to map them to GPU resources. StarDist and Cellpose
  weights are downloaded into the images at build time.
* `remove_small_objects` / `remove_small_holes` calls go through a
  version-agnostic helper. It uses `max_size` where scikit-image provides it
  (0.26+, where `min_size` / `area_threshold` are deprecated), with the same
  numeric value, which gives the same masks without the warning. Outputs of
  `basic_threshold_segmentation` and `watershed_expand_segmentation` were
  checked to be unchanged.
* Segmentation methods can select channels by marker name.
  `--input_markers` (the image-correction sidecar) together with
  `--nuclear_markers` and `--membrane_markers` replaces the IST components'
  hard-coded `image[0]`. Several names are percentile-scaled and
  max-projected. `--nuclei_channel` remains the fallback. Both Cellpose
  components run in two-channel [membrane, nuclear] mode when membrane
  markers are given.
* The segmentation API now carries only the arguments every method
  understands. The threshold and watershed arguments moved into
  `basic_threshold_segmentation` and `watershed_expand_segmentation`, whose
  behaviour is unchanged.
* `run_benchmark` runs all seven image-derived segmenters by default. It
  forwards the marker sidecar to segmentation and takes new
  `--segmentation_nuclear_markers` and `--membrane_markers` arguments.

### New methods

* `methods_proteomics_normalization/clr_normalization`: per-cell centred
  log-ratio, `log1p(x / exp(mean(log1p(x))))`, as in Seurat's CLR for
  antibody-derived tags. Part of `run_benchmark`'s default
  `--normalization_methods`, and covered by the shared normalization test.
* `methods_proteomics_normalization/zscore_normalization` and
  `log_zscore_normalization`: per-marker z-score across cells (population SD;
  a zero-variance marker becomes 0), of the raw intensities and of `log1p(x)`
  respectively. One shared script; the component name selects the log1p.
  Covered by the shared normalization test.
* `methods_proteomics_normalization/clip99_minmax_normalization`: per marker,
  clip at the 99th percentile across cells (`--percentile`, negatives set to
  0), then min-max scale to [0, 1]; a marker whose percentile equals its
  minimum becomes 0. No log transform, as in IMC and SPACEc workflows.
  Covered by the shared normalization test.
* `methods_proteomics_normalization/area_normalization`: cell-size
  correction adapted from task_ist_preprocessing's `normalize_by_volume`.
  `log1p` of each cell's per-pixel intensity times the median cell area
  (`--target_area`). A `sum` aggregation is divided by `obs['area']` first;
  `mean` and `median` are already per pixel, so sum and mean aggregation of the
  same cells give the same result. Covered by the shared normalization test,
  which also checks that equivalence.
* `run_benchmark` runs both z-score variants, 99th percentile clip + min-max
  and area normalization by default, next to CLR: each adds one chain per dataset that
  differs from the baseline in the normalization step. Every metric that reads
  the normalized layer was run on each method's output without error.

### Conformance to the OpenProblems structure

* `src/api/file_score.yaml` describes what a metric component actually writes:
  `metric_ids`, `metric_values` and the metric family. It no longer asks for
  `dataset_id`, `normalization_id` and `method_id`, which a metric here cannot
  know - the result is produced by a chain of five methods and the file a metric
  reads carries no record of the four steps before the last. Provenance is
  attached by the workflow instead, which is the only place that has it. The six
  metric API contracts merge this file into their `--output`, so the contract is
  wired rather than documentary.
* Every metric component declares the `info.metrics` block that
  `common/schemas/task_metric.yaml` requires - 66 metrics across six families,
  generated from the `sprotmetrics` registry by
  `scripts/create_component/generate_metric_info.py` rather than maintained by
  hand. Metrics with no direction are deliberately omitted from that block: the
  schema requires `maximize`, and has no way to express "descriptive", so
  declaring them would hand the scoring stage a ranking criterion they cannot
  support. They are still computed and still appear in the score file.
* The workflow moves from `src/workflows/run_benchmark_isp/main_isp.nf` to the
  conventional `src/workflows/run_benchmark/main.nf`.

### Workflow

* `run_benchmark` is now built on the OpenProblems `runEach` / `fromState` /
  `toState` idiom, replacing the hand-written processes that shelled out to
  `target/executable/...` with a `case` block per stage. A state threads down
  the chain carrying the files produced so far and a `steps` list recording
  which component produced each, and the workflow ends in a scoring stage.

  Two things had to change in the components first, and neither was visible
  while the workflow called executables:

  - No component declared a `nextflow` runner, only `executable`. Viash cannot
    emit a component as a Nextflow module without it, so composing modules was
    not an option at all. The failure does not say so: `viash ns build` reports
    the workflow's 21 dependencies as *missing*.
  - No output file argument declared an `example`. Viash takes the extension of
    an auto-generated output filename from `example`, so without one the file
    gets no extension - and `np.save` appends `.npy` to a path that lacks it.
    The component wrote `...output_image.npy` while the module looked for
    `...output_image` and reported it missing. The old workflow passed explicit
    paths that already carried the extension, which is why this never showed.

* One invocation now runs many method chains rather than one, and the choice of
  which is an argument rather than an outer bash loop. `--default_methods` names
  the baseline, one method per step, and a method that is not a default is only
  combined with the defaults - so each non-baseline chain differs from the
  baseline in exactly one step, which is what makes a difference in a metric
  attributable to a single choice. With the shipped defaults that is 10 chains
  rather than the 162 a cross-product would give.

* Per-method parameters are no longer workflow arguments. The 40-argument
  config collapses to the method-selection lists plus the three metric
  arguments that depend on the antibody panel; everything else comes from the
  component defaults, or from `--method_parameters_yaml`, which can also sweep
  one parameter across values. Sweeps expand only against the baseline, for the
  same reason non-default methods do.

* `--viash_engine` is gone. It existed because every process hardcoded
  `export VIASH_ENGINE_TYPE=docker`; the workflow now composes Viash modules, so
  the engine is a Nextflow profile (`-profile docker`, `-profile singularity`,
  or none to run against the local environment).

* The run publishes `score_uns.yaml`, `method_configs.yaml`,
  `metric_configs.yaml`, `dataset_uns.yaml` and `task_info.yaml`. Scores carry
  the dataset, the full chain, the normalization, the metric component and the
  run id of every step - the provenance the hand-written workflow could not
  produce, and the reason `file_score.yaml` no longer asks metric components
  for it.

  Verified end to end on a 512x512 crop of exemplar-001, under Viash's native
  engine: 10 chains x 6 metric families = 60 score records over 82 distinct
  metric ids, each chain differing from the baseline in exactly one step. The
  axes separate as they do on the full image - `n_cells` 239 for threshold
  against 293 for watershed, `qc_pass_rate` 1.00 / 0.91 / 0.55 across the three
  QC methods, and `variance_explained_by_covariate_counts` 0.788 for `sum`
  against 0.035 for `mean`. Chains differing only in normalization report
  identical segmentation metrics, as they must when normalization is per-cell.

* `src/api/file_spatial_proteomics_dataset.yaml` gives the input a contract.
  The workflow takes a SpatialData zarr and the repository described that only
  in prose.

* `scripts/run_benchmark/*.sh` run this task rather than the template's
  train/test/solution split, which was left over from the OpenProblems task
  template and referred to files this task has never produced.

### SpatialData 0.8 and zarr 3

* The task moves from spatialdata 0.5.0 / zarr 2 to **spatialdata 0.8.0 /
  zarr 3**. 0.5.0 was the last zarr-2 release and capped dask at 2024.11.2;
  every SpatialData DB store is written by 0.8.0. 0.8.0 still reads this
  task's existing zarr-2 stores (with a warning), so no dataset has to be
  re-converted.
* The pin lives in one place, `src/base/setup_spatialdata_partial.yaml`,
  merged into the four components that open a store. It is exact rather than
  `>=`, as in task_ist_preprocessing, where an unpinned spatialdata silently
  rebuilt onto 0.8.0 and its `bounding_box` query transposed and dropped
  transformed points.
* The twelve components that only read h5ad no longer pin zarr at all. They pin
  `anndata>=0.12.0,<0.13` instead: anndata 0.13 needs zarr >= 3.1, so the old
  `zarr<3` pin was what held anndata at 0.12, and dropping it alone would have
  upgraded anndata as a side effect. `setuptools<81` is gone; spatialdata 0.8
  no longer imports `pkg_resources`.
* Store reading goes through `src/utils/spatialdata_io.py`. It reads axes by
  dim name (the old `_ensure_cyx` guessed the channel axis from array sizes),
  reads the full-resolution level of multiscale elements (`np.asarray` on a
  pyramid raises), and records each element's pixel grid.
* `reference_segmentation` refuses labels that are not on the image's pixel
  grid. Equal shape is not enough: a translated or rescaled mask has the same
  shape, and aggregation would measure the wrong cells without any error. It
  takes a new `--image_key`, passed through by the workflow.
* Tests cover a translated store (accepted), a multiscale store (read at full
  resolution, identical to single-scale), and labels translated against the
  image (refused). 21/21 components pass under spatialdata 0.8.0.
* Verified end to end against the zarr-2 code on exemplar-001 (902 values) and
  MIBI TONIC (984 values): no value appears, disappears or changes NaN status,
  and every difference is rounding: at most 2.4e-7 relative, in float32
  `median_signal_to_background_ratio`, and about 1e-14 in the float64
  covariate metrics.

### SpatialData DB conversion

* `scripts/create_resources/sddb/sddb_to_dataset.py` converts a SpatialData DB
  store in one step; the two-environment split existed only because the task
  could not read zarr 3. Crops slice image and labels at the same window and
  keep that window as a `Translation`, never using `bounding_box`.
* Every written store is read back and its label centroids compared with the
  original authors' per-cell coordinates. On MIBI TONIC: 2002/2002 cells
  matched, median offset 0.001 px. A crop that loses its offset (932 px) and
  transposed labels (211 px) are both refused.
* The re-converted MIBI crop gives bit-identical benchmark results to the
  earlier two-stage conversion.

### Score file

* Metric components write `uns['metric_tasks' | 'metric_directions' |
  'metric_strengths']` from the `sprotmetrics` registry, via
  `src/utils/metric_annotations.py`, and every score record carries
  `varied_step` / `varied_component`. A metric only ranks methods on the axis
  it scores, and the score file now says which axis that is.
  `scripts/run_benchmark/compare_axis.py` does the per-axis selection.
* 26 of the 82 emitted metric ids have no `sprotmetrics` registry entry: its
  bundle functions name their keys differently from the ids the registry
  holds. They are reported as `unregistered` rather than guessed at.

### Datasets in LaminDB

* Datasets are stored in the OpenProblems LaminDB instance
  `openproblems-bio/openproblems-staging` (`.lamin/current_instance`), as in
  `task_template` and `task_spatial_denoising`. `scripts/create_resources/`
  has one uv script per dataset (`exemplar_001.py`, `mibi_tonic.py`). Each
  builds the store, checks it against the dataset contract and stores it,
  tracked by `ln.track()`. `--dry-run` builds and checks without storing.
* The dataset contract has `attrs`: `dataset_id`, `dataset_name`,
  `dataset_summary`, `dataset_description` and `dataset_organism` are
  required. The names follow the spatial datasets in openproblems-bio/datasets.
  `run_benchmark` copies them into `dataset_uns.yaml`; for a store without
  them, it falls back to the run id as before.
* The stores are named `dataset.spatialdata.zarr`, which LaminDB records as
  SpatialData, and exemplar-001's image element is now `image` instead of
  `exemplar-001_image`.
* `scripts/sync_resources.py` (from task_spatial_denoising) syncs `lamin://`
  test resources, and CI uses `edaro/viash-actions` v7, which does the same.
  The `common` submodule is bumped for `lamin_helpers.py`.
* `sddb_to_dataset.py` raised a `NameError` when it had to match cells by
  nearest neighbour (no cell ids to join on). Fixed and covered by
  `scripts/create_resources/test_dataset_store.py`.
* The template's `resources.sh` and `test_resources.sh` are removed.
* `scripts/create_resources/from_lamin.py` turns SpatialData stores that are
  already in LaminDB into task datasets, driven by `from_lamin.yaml`. Each
  source is cropped to the 2048 px window with the most nuclear signal, keeping
  its dtype and its place in the slide. Channel names are normalised, the
  metadata is added and the source artifact is recorded as the run's input.
  First datasets: OMAP-10 and OMAP-21 palatine tonsil and OMAP-23 appendix
  (MACSima).
* `scripts/create_test_resources/exemplar_001.py` crops the stored exemplar-001
  dataset to 512 px and runs the default method of each step on it, plus the
  `segmentation_quality` metric. Its outputs, one example of every file format
  in `src/api`, are stored as one collection. The components run in Docker,
  or with `--engine native` in the script's own environment.

### Segmentation groundwork

* The segmentation API takes `--pixel_size_um`. `run_benchmark` passes it to
  the image-derived methods from a new `--pixel_size_um` argument, which the
  dataset scripts write to each state.yaml. `check_store` derives it from
  `micrometers_per_unit` and the image's own pixel scale, because the attr is
  the size of a coordinate unit: the MACSima stores keep micrometres as their
  unit and scale pixels by 0.17, so the attr alone would say 1 µm.
  `sddb_to_dataset.convert` and `mibi_tonic.py` take an optional pixel size.
* `cellpose_segmentation` and `cellposev4_segmentation` take
  `--cell_diameter_um` (default 10) and `--nucleus_diameter_um` (default 7),
  used for whole-cell and nuclear masks respectively and converted with the
  pixel size. `--diameter` in pixels has no default any more and overrides
  them; without a pixel size the diameter stays 30 px, so results only change
  on datasets that have one. **This changes the Cellpose results** once the
  datasets are re-published with a pixel size. Both Cellpose versions rescale
  the image by 30 px / diameter, so the new diameters also change their cost:
  on exemplar-001 (0.65 µm/px), which now has membrane markers, cells become
  about 15 px instead of 30, and both methods upsample about 2x per axis
  (about 4x the pixels, where Cellpose-SAM previously did not rescale at all);
  on the MACSima crops (0.17 µm/px) cells become about 59 px and nuclei about
  41 px, and the image is downsampled instead.
* New optional `--output_nucleus_labels`: methods that segment nuclei write
  them with the ids of their cells, and `watershed_expand_segmentation` writes
  its nuclei from before the expansion. Methods without nuclei (whole-cell
  Cellpose, binning, the reference labels) write an all-zero mask, since Viash
  fails a run whose requested output is missing; `has_nucleus_labels` and
  `objects` in the metadata JSON say which case applies. `run_benchmark`
  carries it in the state as `output_nucleus_labels`; no metric reads it yet.
* New `--expansion_um` on every segmentation method grows nuclear masks into
  approximate cells, a distance in µm, so any nuclear method can be compared
  with the whole-cell ones and swept through `--method_parameters_yaml`.
  Methods that already return whole cells refuse it.
* New metric component `segmentation_agreement` scores the masks against the
  dataset's reference labels with `sprotmetrics.segmentation_agreement`:
  `object_f1_at_iou_50` (with its precision and recall),
  `object_f1_at_iou_25`, `foreground_dice`, `merge_rate` and `split_rate`.
  It reports NaN on stores without labels, refuses labels on another pixel
  grid, and runs in `run_benchmark` for every chain. Only the two object F1
  ids are in the `sprotmetrics` 0.1.0 registry; the other five are reported
  as `unregistered`, so `compare_axis.py` leaves them out unless given
  `--include-unregistered`, and the score file carries no direction for
  `merge_rate` and `split_rate` (lower is better, as the component config
  says).
* exemplar-001's panel names `ECAD,CD45` as membrane markers, so the Cellpose
  methods segment whole cells there. `src/workflows/run_benchmark/test.sh`
  passes `SEGMENTATION_NUCLEAR_MARKERS`, `MEMBRANE_MARKERS` and
  `PIXEL_SIZE_UM`.

### Known gaps

* exemplar-001, the three `from_lamin.yaml` datasets and the exemplar-001 test
  resource collection (pinned in `_viash.yaml`) are stored in LaminDB. MIBI
  TONIC is not yet: it needs its panel and pixel size. The component tests
  still build synthetic fixtures; none reads the synced test resources yet.
* The `attrs` in the dataset contract need `attrs` support in the common
  file-format schema (openproblems-bio/common_resources#44, open).
* There is no `workflows/process_datasets`. The template's version implements a
  train/test/solution split for label projection, which is not the shape of this
  task - the input is a SpatialData store, and preprocessing is what is being
  benchmarked rather than prediction. It was removed rather than left dangling
  against deleted API files. The per-dataset scripts in
  `scripts/create_resources/` take its place for now.
