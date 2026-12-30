# Changelog

All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Every `karak run` profiles each step in `run.json` (record version 2):
  phase times (`load_inputs`, `to_device`, `compute` with a device sync on
  cuda, `to_host`, `cache_read`), the background cache-write time, CPU
  seconds and effective cores for the process and its workers, peak and
  net RSS, bytes copied to and from the device, and on cuda steps the
  peak device memory, mean and maximum utilization, mean power and
  energy. The record gets a `hardware` block (CPU, RAM, GPUs with
  compute capability, driver and CUDA versions). A thread samples every
  0.1 s; `--profile-interval 0` stops it. `karak profile RUN [RUN_B]`
  prints a run's profile, or B's speedup over A for each step, and writes
  `--json`/`--csv`. GPU access goes through a probe interface (NVML now;
  another vendor adds a probe). New dependencies: `psutil`, and
  `nvidia-ml-py` in the `cuda` extra.

- The `paper` builtin flow carries the six hand steps of the published
  NWA 4587 analysis as nodes: `src_hires` (Ca and Mg at 1x), `names`,
  `oliv` (olivine threshold), `weath` (weathering GMM), `pyx` (1x
  pyroxene split with the lamellae map) and `phos` (phosphate GMM). One
  run gives the published phases (15 with pixels; the published file keeps
  a 16th label for 92 unresolved pyroxene pixels). Real-data check on
  NWA 4587: every phase within 0.51 pp of Table 1 (largest: Weathering
  Assemblage, -0.50 pp); the 1x pyroxene map gives 272 grains against the
  published 128. The published count rests on a stale setting: the paper's
  lamellae script read a downsample factor of 4 against a factor-2 file, so
  its pyroxene mask was the top-left quarter of the section. With the
  correct factor the same script gives 272 grains on the published labels,
  and karak's 1x map agrees with it at 99.25 %.
- `split_hires` stage and `HiresLabels` payload: a GMM on a full-resolution
  channel or ratio inside a set of phases, with the full-resolution label
  map as a second output (`clusters/hires/labels` in the export). Working
  pixels take the majority of their children; ties go to the child at
  (r·ds, c·ds); pixels with no defined child keep the parent label. This
  is the published 1x pyroxene split, fitted once instead of three times.
- `name_phases` stage and `Labels.names`/`Labels.history`: mineral names
  and split records travel with the labels; `fingerprints` copies the
  names, `qc_fingerprints` and `qc_named_phase_map` use them when their
  `mineral_names` param is null or `{}`, and `export_h5` writes
  `clusters/mineral_names`, the `cluster_N_name` attributes and
  `clusters/subclustering`. `Stage.check_params` lets a stage report
  errors in text params; `karak validate` shows them.
- `hdbscan_tiled` warns when it runs on cuda: on full tiles, cuML can
  select different clusters than the cpu (NWA 4587 with the paper's tiled
  settings: 12 phases and 4.2 M noise pixels on cuda against 11 and 2.8 M
  on the cpu, adjusted Rand index 0.57; one 733 k-pixel tile gives 2
  clusters against 8). The user guide and the `device` help text say so.
- `paper` builtin flow: `tiled-rare` with the settings of the published
  NWA 4587 run (`cmap:jet`, 100 px header trim, the valid mask,
  `min_cluster_size` 100, `min_samples` 25, 1024 px tiles, merge 0.88,
  float32 sums; the tile-grid QC figure keeps tiles from 200 pixels, as the
  clustering does). On the CPU, load through normalize are bit-identical to
  the published run and the tiled pass matches its per-tile cluster
  counts; the rare-phase pass reproduces the published raw labels once the
  deferred tile is left to kNN (the published file had that tile reset by
  hand).
- `rare_phase` runs its pass-2 HDBSCAN on the GPU with `device: cuda`
  (new param; `--device cuda` sets it), with cuML's subsample fit and
  batched prediction; fingerprints and the registry merge stay on the
  host. On NWA 4587 `tiled-rare` (5.47 M unassigned pixels) the step takes
  92 s instead of 684 s on 16 CPU threads (2,493 s serial), with the same
  11 phases (ARI 0.988 against the cpu labels, 0.998 after noise
  reassignment). In `tiled-rare` the `rare`, `knn`, `stats` and `fp`
  recipe hashes changed.
- The cpu HDBSCAN fit checks its memory before it starts: about 32 bytes
  per fitted pixel and `min_samples` neighbour (measured 31.3 to 33.0 on
  NWA 4587). Above 80 % of the available memory the step stops with an
  error that names `subsample_n` and the full-scale settings, instead of
  swapping. The `global` values at full NWA 4587 scale would need 400 GB.
  The host-memory reader moved from `karak.flow.budget` to `karak.memory`.
- `stepwise` is fixed as the dashboard flow: `global` without the HDF5
  export and the QC figures. A test pins the same nodes, parameters and
  wiring, and the user guide shows how `karak run --builtin global` with
  the same settings writes the outputs from the cache after a stepwise
  run.
- User guide: "HDBSCAN settings for full-scale runs". On NWA 4587 at full
  scale, `subsample_n` 50000 with `min_cluster_size` = `min_samples` = 1000
  finds 5 phases; with 125 it finds the 7 phases of a fit on every pixel
  at `downsample_factor` 8, in 15 s on a GPU. The builtins keep the
  `global` values.
- `noise_assign` runs on the GPU with `device: cuda` (new param; `--device
  cuda` sets it). A CuPy kernel finds each noise pixel's nearest labelled
  pixels by brute force from direct differences (so exact matches survive
  far from the origin), recomputes their distances in float64 and votes
  as sklearn's `KNeighborsClassifier(weights="distance")` does, for any
  `k` up to about 680 and any feature count. On NWA
  4587 (2.4 M noise pixels, 10.1 M labelled) it takes 24 s instead of
  281 s, with identical labels. The recipe hashes of `knn` and its
  downstream nodes (`stats`, `fp`) changed.
- Device-resident payloads: with `--device cuda`, stage outputs stay on the
  GPU for the next GPU step. The executor places every input on the
  consuming step's device; CPU steps always see host arrays; the cache gets
  a host copy. `payload.device` and `payload.to()`; `--gpu-budget GB`
  (default 80 % of free device memory) with host fallback for outputs held
  between steps (the freed device memory returns to the driver before the
  next step); the run record and the dashboard show placement and device
  memory. Running out of device memory while moving a step's inputs or
  inside a step fails that step with a named error.
- normalize and pca gained a `device` param and GPU paths: a CuPy z-score
  (matches the CPU path within 1e-4 on the test scenes) and a CuPy port of sklearn's covariance PCA (features
  within 1e-3, explained variance ratios within 1e-5). cuML HDBSCAN now
  takes and returns device arrays. cuML HDBSCAN on the global flow at
  NWA 4587 scale runs out of memory on a 24 GB GPU; `subsample_n` is
  ignored on cuda. The recipe hashes of `nrm`, `pca` and downstream nodes
  changed; the shipped flows were regenerated.
- API change for notebook callers: `denoise_cube(..., device="cuda")`,
  `run_hdbscan(..., device="cuda")` and `fit_pca` with CuPy input now return
  CuPy arrays.
- Cache writes run on a background thread: the next step starts while the
  previous outputs are written; the run drains the writer before it
  returns, also on failure and Ctrl-C. Log lines report each write.
- Cache files default to the HDF5 `lzf` filter (NWA 4587 denoise output:
  written in 8.8 s and 972 MB, against about 35 s and 842 MB for the
  previous gzip file); `karak run --cache-compression {lzf,gzip,none}`.
  Datasets are chunked (512, 512). Existing gzip cache files stay
  readable.
- A total RAM budget for outputs held between steps (`--ram-budget GB`,
  default half of the available memory) replaces the fixed 256 MB
  per-payload spill threshold; spills are logged. Writes waiting in the
  cache writer's queue are bounded by the same amount: a step that
  produces faster than the disk writes waits. The writer drops each
  payload as soon as it is written.
- A failed cache write (a full disk) stops the run at the next step with
  an `error: cache writer: ...` line; runs delete `.tmp` files left in the
  cache by killed runs.
- `karak flow init --builtin NAME -o FILE` writes a builtin flow with every
  parameter listed; `karak flow complete FILE [-o OUT]` fills missing
  parameters from the stage templates, prints what it added, and upgrades
  format version 1 flows.
- `Stage.template()` returns a stage's template parameter values.
- `docs/flow.schema.json`: a JSON Schema for flow files, generated from the
  stage registry (`uv run python -m karak.flow.schema`; a test pins it).
  One node variant per stage, every parameter required, with types,
  choices, bounds, nullability, and template values as `default`
  annotations. Groundwork for a visual pipeline composer.
- Run records: every `karak run` writes `{out}/runs/<UTC time>/flow.json`
  (the complete flow as executed, after overrides) and `run.json` (status,
  times, argv, paths, settings, overrides, karak version and git commit,
  library versions, host, and per node the resolved parameters, recipe
  hash, cache status, time, and output files). Failed and interrupted runs
  are recorded too; `{out}/runs/latest` points at the newest. The dashboard
  and `--plain` output show the record path.

- `karak run` shows a live dashboard on a terminal: run context, the
  running step's parameters (changed ones first), per-file progress for
  the load step, output summaries, cache status with recipe hashes,
  memory use, and the latest log lines. The final frame stays on screen
  as the run summary. `--plain` (automatic when stdout is not a terminal)
  prints the same information as lines.
- `stepwise` builtin flow, which grows one step at a time; it currently
  runs the load, mask, denoise, normalize, PCA, HDBSCAN, noise
  reassignment, cluster statistics, and fingerprint steps.
- `karak view` also prints the statistics (each phase's pixels, share and
  mean probability) and fingerprints (each phase's three strongest mean
  element intensities, and the cosine-similar pairs) computed from the
  cleaned labels.
- `ClusterStats` and `Fingerprints` summaries count phases (`ClusterStats
  5 phases · 0 noise`, `Fingerprints 5 phases · top Ti, Ba, Fe-K · 0
  similar pairs`) instead of dictionary keys.
- `karak view` also opens the noise-reassignment step's labels as a hidden
  `knn: phases` labels layer (the same colours as `hdb: phases`), and
  prints the pixels per phase after reassignment with each phase's gain.
- `karak view` also opens the HDBSCAN step's raw labels: the phases as a
  visible `hdb: phases` labels layer, the noise pixels as `hdb: noise`, and
  the membership probabilities as `hdb: probability` (both hidden), and it
  prints the phase count, the noise share and the pixels per phase.
- `karak view` also opens the PCA step's features: each kept component
  becomes a hidden `pca: PC<k>` layer (scores scattered into the image,
  contrast limits from the 1st and 99th percentiles of the scores), and
  the command prints the explained variance of each kept component.
- `karak view` also opens the normalize step's cube as `nrm: <element>`
  layers, with contrast limits from the 1st and 99th percentiles of the
  mineral pixels.
- Bilateral filter core (`karak.preprocessing.bilateral`): a numpy
  reference and a CuPy kernel for the bilateral and the joint (guided)
  bilateral filter. `--device cuda` on the denoise step now runs this
  kernel for every bilateral method (cuCIM is no longer used there).
- Denoise `method` choices `bilateral_sym` (symmetric Gaussian kernel),
  `joint_bilateral_total` (range weight from the summed channels) and
  `joint_bilateral_bse` (range weight from the BSE image, wired to the
  stage's new optional `bse` input port). `bilateral` is unchanged and
  stays scikit-image on the CPU. For the new methods the colour lookup
  table covers the differences to the zero padding, so border pixels are
  weighted correctly, and a constant guide (a flat BSE image or a constant
  channel sum) still applies the spatial kernel.
- Finding: scikit-image's `denoise_bilateral` (0.19 through 0.26) applies
  an off-centre spatial kernel. `_compute_spatial_lut` builds an
  (n+1) x (n+1) table for an n x n window (`np.arange(-n // 2, ...)`) and
  the Cython loop reads it with stride n, so for the default 7 x 7 window
  the unit weight sits at offset (+2, -2) and the top row has zero weight.
  karak keeps that behaviour under `bilateral` because the published
  baseline used it; the CUDA `bilateral` reproduces it to 1e-5.
- The denoise step reports progress per element channel to the dashboard,
  also with `--workers` (channels complete in any order) and on CUDA;
  `denoise_cube` and the per-method functions take an `on_channel` callback.
- Payloads have `summary()`; the cache stores it next to each payload.
- `karak view PATH` opens the newest cached element cube and its BSE image
  in napari (optional `karak[view]` extra): one gray layer per element,
  placed in full-resolution coordinates, plus an optional napari shapes
  CSV (`--mask`) such as the valid-area mask. `PATH` is a run's `--out`
  base, its work or cache directory, or a single cached `.h5` file. With
  an `--out` base it opens the outputs of the latest run record.
- `karak view` also opens the mask step's output: the mineral mask as a
  labels layer, and the valid mask as a hidden labels layer when the flow
  set one. Cached payloads record the recipes of the outputs they consumed
  (an `upstream` attribute), so a cache scan overlays only masks computed
  from the cube it opens.
- `karak view` also opens the denoise step's cube as `dn: <element>`
  layers next to the raw elements, visible for the same `--show` elements.
  Cubes are told apart by their space tag, so a cache scan never mistakes
  a denoised cube for a raw one, also for files written before upstream
  recipes were recorded. A cache scan shows a denoised cube with the masks
  it consumed, never a newer mask from an interrupted rerun.
- Exit codes for `karak run`: 1 when a step fails, 130 on Ctrl-C.
- Warnings raised while loading maps (for example PIL's
  `DecompressionBombWarning` on 104 Mpx exports) are logged once through
  the `karak` logger, in serial and `--workers` runs alike, so they show
  in the dashboard log panel instead of breaking the live display.

- `colormap: tima:jet`, the 256-entry palette TIMA renders element maps
  with, recovered from the NWA 4587 exports (all 256 entries occur there).
  Level k inverts to exactly k/255.
- `split_threshold` and `split_gmm` stages replace `refine`. Each names
  its new labels in its own params, carries a `note`, and appends a
  record to the labels' split history (parent, new labels, pixel counts,
  method, component means). `split_gmm` can give every component a new
  label (`keep_parent: false`) and order them by a feature's mean
  (`order_by`), as the published phosphate split did. `new_names`
  entries are separated by ';', so a formula such as (Cl,F,OH) may
  contain commas.

### Changed

- Tiles with fewer than `min_clusters_per_tile` clusters are now skipped by
  `rare_phase` and filled by `noise_assign`. Pass 2 used to recluster them
  with the rest of the noise, which on NWA 4587 put 99 % of a 1,043,317
  pixel tile into one phase as a square block; the published run removed
  that block by hand. `hdbscan_tiled` records the deferred tiles
  (`TileResult.deferred`, `TiledArtifacts.deferred_pixels`, HDF5
  `clusters/tiled/tile_deferred`). Recipe revision `deferred-1` on both
  stages: `hdb`, `rare` and downstream recipes change in `tiled`,
  `tiled-rare` and `paper`.
- User guide: the stepwise paragraph says that the builtin HDBSCAN values
  stop at once on the CPU at full scale (since the fit memory check),
  instead of "takes hours".
- User guide: "Which flow and settings for which goal" at full scale (NWA
  4587, CPU): `global` 50k/125 for the main phases in 267 s (7 phases),
  `--builtin paper` for every small phase in 1,775 s (11 phases), tiled
  50k/125 in between (9 phases); a per-tile subsample speeds up the paper
  settings but does not keep their small-phase recovery. README: the paper reproduction claim states what
  reproduces (load through normalization bit for bit, the tiled pass per
  tile) and that the rare-phase pass reproduces the published raw labels
  once the deferred tile is left to kNN (6 of 12,495,787 pixels differ when
  replayed on the published pass-1 noise).
- `export_h5` writes faster and smaller: compressed datasets use 256 × 256
  pixel chunks with every element in one chunk, and the denoised and
  normalized cubes add HDF5's shuffle filter. On NWA 4587 at full scale
  the gzip export takes 67 s instead of 89 s and the file is 2.06 GB
  instead of 2.24 GB, with the same data. New param `compression`
  (`gzip` default, `lzf`, `none`; lzf takes 28 s). The `exp` recipe hash
  changes; no other node's does. `karak.io.storage` writers take a
  required `compression` keyword.
- `rare_phase` uses `--workers` for its pass-2 HDBSCAN on the cpu (N
  core-distance jobs, N prediction processes), with identical labels. On
  NWA 4587 `tiled-rare` (5.47 M unassigned pixels, 500 k fitted) it takes
  684 s with 16 workers instead of 2,493 s.
- `hdbscan_global` on the cpu uses `--workers`: N jobs for the core
  distances and N processes for `approximate_predict` after a
  `subsample_n` fit, with identical labels. The prediction also runs in
  memory-bounded chunks (2 GB for all workers together) instead of one
  query of `2 * min_samples` neighbors for every pixel, which needed about
  25 GB for 782 k pixels. On NWA 4587 at `downsample_factor` 8 with 16
  workers, the prediction takes 35 s instead of 360 s and the full fit
  117 s instead of 238 s. Without `--workers` the stage keeps hdbscan's
  default of 4 core-distance jobs. Recipe hashes do not change.
- `compute_tile_grid` (the tiled flows and the tile QC figure) finds each
  tile's pixels with one stable sort by tile number instead of one mask over
  all mineral pixels per tile. On NWA 4587 it takes 0.16 s instead of 3.05 s
  at `tile_size` 512 (12.05 s at 256), with identical tiles; recipe hashes
  do not change.
- An explicit `--set NODE.device=...` now overrides `--device`: `--device
  cuda --set hdb.device=cpu` runs HDBSCAN on the CPU and the other device
  steps on the GPU.

- **Flows are complete (format version 2).** A flow JSON lists every
  parameter of every node, and a run takes no value from code: `karak
  validate` and `karak run` reject a flow with a missing parameter or a
  version-1 (sparse) flow, and name the fix (`karak flow complete`). The
  shipped flows list every parameter and are the source of truth; the code
  that built them is gone. Recipe hashes are unchanged, so existing caches
  stay valid.
- JSON `null` is a value only for parameters whose template value is
  `null`; elsewhere it is an error instead of meaning "use the default".
- `--set` of a parameter the stage does not declare is an error.
- Node `ui` metadata (canvas positions) no longer affects flow equality.
- `rare_phase.merge_threshold` is an explicit value (template 0.92, range
  0.5 to 1). Its old `0` meant "reuse the tiled threshold" but actually took
  0.92 from code, whatever the tiled node said; a flow that still says 0
  now fails validation. In `tiled-rare` the recipe hashes of `rare` and its
  downstream nodes change once; results are the same.
- The core argument bundles moved from `karak.config` (Pydantic, with
  default values) to `karak.core_params` (frozen dataclasses with no
  defaults), built by the stages from their params (`downsample_config`,
  `loader_config`, `denoise_config`, `pca_config`, `hdbscan_config`,
  `tiled_config`, `rare_phase_config`, `refinement_config`). Core functions
  no longer default their data arguments either (for example
  `create_mineral_mask(min_object_size=...)`, `assign_noise_pixels(k=...)`,
  `load_element_maps(bse_channel=..., include_elements=...,
  loader_config=...)`). `run_tiled_hdbscan` and `recluster_unassigned` take
  explicit bundles in place of `ClusterConfig`.
- The export sink records each group's parameters from the complete
  executing flow, and fails when the producing node is missing, instead of
  filling values from code.

- The default colormap is now `tima:jet` instead of `cmap:jet`.
  Matplotlib's jet cuts the cyan and yellow corners of TIMA's ramp and
  places its segment breakpoints differently, so on TIMA exports it merged
  22 of 255 levels and shifted intensities by 1.2 levels on average (max 8
  levels, 0.032).
- The default `header_trim_px` is now 0 instead of 100. TIMA element-map
  exports carry no header band; the old trim removed 100 rows of sample.
  Valid-mask CSVs are in full-resolution coordinates and still align.
- To reproduce results from 0.2.0 and earlier exactly, set
  `colormap: cmap:jet` and `header_trim_px: 100`
  (`--set src.colormap=cmap:jet --set src.header_trim_px=100`).

### Fixed

- `CITATION.cff` spelled co-author Tingyao Luo's given name "Tinyao" in
  both the author list and the preferred citation.
- The QC fingerprint chart, phase map and named phase map looked colours
  up by the label value. Labels can be non-contiguous after a split empties
  its parent (the `paper` flow has labels 0 to 6 and 8 to 16), which
  crashed the fingerprint chart. Colours now follow the label's position in
  the sorted labels.
- With `--workers N`, the tiled flows fitted N tiles at once on the cpu
  regardless of memory: each full 512 px tile at `min_samples` 1000 holds
  about 8.4 GB, so 16 workers needed about 134 GB. The pool now runs only
  as many workers as the largest tile fits need together within 80 % of
  the available memory, and warns when it lowers the count (2 of 16 on
  NWA 4587 with the `global` values, all 16 with the full-scale settings).
  Results do not depend on the worker count.
- The tiled flows summed tile fingerprints and rare-cluster (pass 2)
  fingerprints in float32 along axis 0, the error #12 fixed in the
  fingerprints step. New `accumulate` param on `hdbscan_tiled` and
  `rare_phase` (`float64` default; `float32` reproduces the published
  baseline exactly). In `tiled` and `tiled-rare`, the `hdb`, `rare`,
  `knn`, `stats` and `fp` recipe hashes changed; `global` and `stepwise`
  did not.
- `hdbscan_global` and `hdbscan_tiled` on `device: cuda` ignored
  `subsample_n` and fitted cuML HDBSCAN on every pixel, which does not fit
  in GPU memory at NWA 4587 scale. cuda now fits the same random subsample
  as the cpu path (one shared seeded draw) and assigns every pixel with
  cuML `approximate_predict`, in batches sized from the free device memory.
  A cuML out-of-memory error is now a stage error that names `subsample_n`.
  The `hdb` recipe hash (and its downstream hashes) changes only for cuda
  nodes with `subsample_n` set, so a cached full fit from the old code is
  not reused; cpu and full-fit cuda recipes do not change.
- `karak bench` applied `--set` before each config's `device`, so an
  explicit `--set NODE.device=...` was lost when a config set `device`.
  Bench now uses the same order as `karak run` (device first, then
  `--set`) through the shared `apply_overrides`. A `--set` that names an
  unknown node or param now exits with a message, and the CUDA check also
  covers a `--set NODE.device=cuda`.
- The fingerprints step summed each cluster's means and standard deviations
  in float32 along axis 0, row by row, the same error the normalize step
  had. On the NWA 4587 denoised cube, groups of about 3.4 M pixels came out
  with means up to 1.8 % off and standard deviations up to 1.1 % off. The
  sums now run in float64 (new fingerprints param `accumulate`, default
  `float64`). `accumulate: float32` reproduces the published baseline
  exactly. Only the `fp` recipe hash changes.
- The normalize step summed the mineral-pixel means and standard deviations
  in float32 along a 12.5 M-row axis, row by row. On the NWA 4587 denoised
  cube the means were off by up to 0.013 (0.13 z-units) and the standard
  deviations by up to 3.6 %. The sums now run in float64 (new normalize
  param `accumulate`, default `float64`). `accumulate: float32` reproduces
  the published baseline exactly. The recipe hashes of `nrm` and every
  downstream node changed, so cached normalize outputs are recomputed.
- The GPU bilateral path never ran: cucim (25.6 through 26.8) ships no
  `denoise_bilateral`. `--device cuda` on the denoise step now uses
  karak's own CuPy kernel (see Added).
- `load_valid_mask` failed with a string path (every flow run with
  `mask.valid_mask_path` set) after the shapes-CSV refactor.
- The mask step no longer triggers scikit-image's `min_size` deprecation
  warning; `max_size = min_object_size - 1` keeps the same objects.

### Removed

- The legacy YAML mode: `karak -c config.yaml`, `--test-mode`,
  `--emit-flow`, `--clean`, `--from-stage`, `load_config`, `save_config`,
  `PipelineConfig`, and the YAML-to-flow shim.
- `rare_phase.noise_reassign_k`, which had no effect.
- The `pydantic` dependency. Write the pipeline as a flow
  JSON instead (`karak flow init`). `karak` with no command prints usage.
- The `refine` stage. Its core functions stay in
  `clustering/refinement.py`; `split_threshold` and `split_gmm` call them.

## [0.2.0] - 2026-08-22

Modular re-architecture into three layers (numeric core, stages, flow),
emulating the chainable-modules + JSON-flow-graph style. The science is
unchanged; parity tests pin every stage to the core function it wraps.

### Added

- `karak.stages`: one self-describing class per processing step with typed,
  bounded `Param`s and named `Port`s carrying immutable payloads
  (`ElementCube`, `MaskSet`, `PCAFeatures`, `Labels`, ...). Auto-registry;
  `karak schema` prints the full palette as JSON.
- `karak.flow`: JSON flow graphs (nodes + edges), a standalone structural
  validator, and a headless executor with content-addressed per-node
  caching, refcounted memory eviction, and spill-to-cache for large arrays.
- Builtin flows `global`, `tiled`, and `tiled-rare`, shipped both as code
  and as JSON under `karak/flow/flows/`.
- New CLI: `karak run (FLOW.json | --builtin NAME) --input DIR --out BASE
  [--set NODE.PARAM=VALUE ...]`, `karak validate`, `karak schema`, mirrored
  by `python -m karak.flow`.
- `karak --emit-flow -c config.yaml` prints the flow equivalent of a legacy
  YAML config for migration.
- The cluster stage split into `pca`, `hdbscan_global`/`hdbscan_tiled`,
  `rare_phase`, `noise_assign`, `refine`, `cluster_stats`, and
  `fingerprints` (chemical fingerprinting is now part of the standard
  flows).
- QC figures are now sink stages (`qc_*`), including `qc_named_phase_map`
  for researcher-assigned mineral names.
- Test suite grew from 4 to 20 files: Param coercion, registry, payload
  HDF5 round-trips, per-stage parity, graph JSON round-trip, one test per
  validation rule, executor caching/invalidation/eviction, and end-to-end
  flow runs on a synthetic scene.

### Changed

- The provenance HDF5 is now a product written by the `export_h5` sink; the
  executing flow JSON is embedded in its root attributes. The group layout
  is unchanged.
- `karak -c config.yaml` converts the YAML to a flow via
  `flow_from_config()` and runs on the flow engine. Results are identical.
- `io.storage` save functions take plain dicts instead of config objects.
- The PCA component heuristic (95% cumulative variance, minimum 5) moved
  from the runner into `clustering.pca.auto_n_components()`.

### Deprecated

- `--from-stage`: per-node caching resumes automatically from whatever
  changed. The flag prints a warning and is otherwise ignored.

### Removed

- The `_run_*` stage functions, shared `ctx` dict, and HDF5
  `stage_completed` checkpoint attributes
  (`mark_stage_complete`/`get_completed_stages`).

## [0.1.0] - 2026-08-05

Initial release accompanying the manuscript *"Unsupervised mineral phase
mapping from SEM-EDS element maps: a density-based clustering pipeline with
multi-resolution refinement"* (submitted to Computers & Geosciences, 2026).

### Added

- Five-stage checkpointed pipeline (`load -> mask -> denoise -> normalize ->
  cluster`) driven by the `karak` CLI with Rich TUI, HDF5 checkpoints, and
  `--from-stage` resume support.
- Colormap inversion of false-color SEM-EDS element maps (jet or any
  matplotlib colormap, or custom `.npy` LUT) to scalar [0, 1] intensities
  via a cached 256^3 RGB-to-scalar lookup table.
- Background/epoxy masking from a napari valid-region polygon CSV combined
  with all-channel-zero detection.
- Edge-aware denoising (bilateral filter or anisotropic diffusion) on raw
  intensities, followed by per-channel z-score normalization over mineral
  pixels.
- PCA dimensionality reduction and HDBSCAN density-based phase discovery
  with two strategies: `global` (with optional subsample +
  `approximate_predict`) and `tiled` (per-tile HDBSCAN with cosine-similarity
  phase-registry merging).
- Optional two-pass rare-phase reclustering and post-clustering refinement
  (threshold-based olivine extraction, GMM sub-phase splitting).
- kNN distance-weighted reassignment of HDBSCAN noise pixels.
- Per-cluster chemical fingerprinting with cosine-similarity flagging of
  potentially over-split clusters, plus human-in-the-loop mineral naming.
- QC figure generation at every stage (mask overlays, denoise comparisons,
  scree plots, phase maps, fingerprint charts).
- Full provenance: pipeline config YAML, library versions, platform info,
  and per-stage timestamps embedded in every HDF5 output.
- Pydantic-validated YAML configuration covering every pipeline parameter,
  with seeded randomness (`random_state`) for reproducible runs.
- Fast pytest suite (config round-trip, colormap inversion, mask utilities,
  synthetic end-to-end smoke test) and GitHub Actions CI.
