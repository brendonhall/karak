# Reproduction Notebooks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Seven notebooks in `nwa4587-karak-paper` that walk the paper pipeline from `paperflow.h5` and end in the publication figures, with a `paper notebooks` command that renders them to HTML.

**Architecture:** Each figure stage splits into `analyze()` (slow, returns a result object) and `figure_*()` (fast, returns a matplotlib Figure); the CLI and notebook 07 call the same pair. A tested `explore` module holds every selection and plot helper for notebooks 01 to 06, so notebook cells stay one call long. Notebooks are jupytext `.py` files executed by `paper notebooks` and by CI on the synthetic dataset.

**Tech Stack:** Python 3.12, uv, h5py, numpy, matplotlib (Agg), scikit-learn, karak pinned at `7ccd7a7`, jupytext, nbclient, nbconvert, pytest.

**Spec:** `docs/superpowers/specs/2026-12-27-reproduction-notebooks-design.md` (karak repository). One name differs from the spec: the spec's `compute()` is `analyze()` here, because `fingerprints.compute(run)` already exists with another meaning.

**Working directory:** `~/Projects/science/nwa4587-karak-paper`, on `main` at `24e0baf` or later. All paths below are relative to it. The real file is `results/paperflow.h5`; the raw PNGs are under `data/eds`.

## Global Constraints

- karak stays pinned at `7ccd7a7`. No change to `[tool.uv.sources]`.
- `expected/numbers.json` does not change. `uv run paper numbers --check` passes after every task.
- Every number a stage's `run()` returns is byte-identical before and after Task 2.
- No notebook needs a GPU or more than 16 GB of RAM. A notebook holds at most one full cube at a time.
- A notebook never hard-codes the real sample's shape, tile count, element count or phase count.
- No figure or analysis logic lives only in a notebook cell: a cell calls `explore`, a stage module, or matplotlib's `display`.
- Notebooks are stored as jupytext percent-format `.py`. No `.ipynb` and no outputs in git.
- Notebook 07 writes drafts to `OUT/notebooks/drafts/` only, never to `OUT/figures/`.
- Workflow: one branch and one PR per part (three PRs), conventional-commit titles, `uv run pytest -q` green before each push, the user merges. Do not stack the PRs: open each from `main` after the previous one merges. If the previous PR is not merged yet, stop and report.
- Prose in READMEs and notebook markdown: short declarative sentences, no em dashes.

## Review Focus

1. A collaborator's `paperflow.h5` from an older karak lacks `normalized/` or `clusters/tiled/`: each `explore` function raises `io.MissingInput` naming the missing group, and the notebook cell prints that one line and continues. Test in Task 5.
2. No raw PNGs (`data/eds` absent): notebook 07 prints "fig1: skipped (no elemental PNG directory)" for Figs 1 and 7 and still draws the others. Test in Task 9.
3. A style override with a misspelled key: `figure_*()` raises `TypeError` listing the valid keys, and does not draw the default silently. Test in Task 2.
4. A crop window that runs past the image edge or has zero area: `explore.crop` clips to the image and raises `ValueError` on an empty result. Test in Task 5.
5. A phase with zero pixels in the file (the published 16th label): `explore.phase_summary` returns a count of 0 and empty regions and does not divide by zero. Test in Task 6.

---

## Part 1: PR `refactor: public analyze and figure functions`

Branch: `refactor/public-figure-functions`.

### Task 1: Baseline figure hashes and the shared render helpers

**Files:**
- Modify: `src/nwa4587_paper/render.py`
- Test: `tests/test_render.py`
- Create (not committed): `/tmp` or scratch file `baseline_hashes.json`

**Interfaces:**
- Produces:
  - `render.style(defaults: dict, overrides: dict) -> types.SimpleNamespace`: the merged values; `TypeError(f"unknown style key 'x'; valid keys: a, b, c")` for a key not in `defaults`.
  - `render.save(fig: Figure, base: Path, **savefig_kw) -> None`: writes `base.pdf` and `base.png` with `dpi=300, facecolor="white"` plus `savefig_kw`, then closes the figure.
  - `render.pixel_hash(png: Path) -> str`: sha256 of the decoded RGBA array bytes plus its shape.

- [ ] **Step 1: Record the baseline before any refactor.** On `main`: `uv run paper synth base && uv run paper figures --h5 base/results/paperflow.h5 --out base/results --data base/data --tima-offset 19,51`. Then repeat with the real data into a scratch `--out` directory (skip if `results/paperflow.h5` is absent, and say so in the PR). Keep both output trees outside the repository until Task 3.
- [ ] **Step 2: Write failing tests** in `tests/test_render.py`:

```python
def test_style_merges_and_rejects_unknown():
    s = render.style({"title_pt": 8, "width_in": 7.0}, {"title_pt": 10})
    assert (s.title_pt, s.width_in) == (10, 7.0)
    with pytest.raises(TypeError, match="unknown style key 'titel_pt'; valid keys: title_pt, width_in"):
        render.style({"title_pt": 8, "width_in": 7.0}, {"titel_pt": 10})

def test_save_writes_pdf_and_png_and_closes(tmp_path):
    fig = plt.figure(); render.save(fig, tmp_path / "f")
    assert (tmp_path / "f.pdf").stat().st_size > 0 and (tmp_path / "f.png").stat().st_size > 0
    assert not plt.fignum_exists(fig.number)

def test_pixel_hash_ignores_metadata(tmp_path):
    # the same array saved twice with different PNG text chunks gives one hash
```

- [ ] **Step 3:** Run `uv run pytest tests/test_render.py -q`; expect 3 failures (attribute missing).
- [ ] **Step 4:** Implement the three functions. `pixel_hash` decodes with Pillow to RGBA.
- [ ] **Step 5:** Run the tests; expect PASS. Commit `refactor: style, save and pixel-hash helpers in render`.

### Task 2: Split every figure stage into `analyze` and `figure_*`

**Files:**
- Modify: `src/nwa4587_paper/workflow.py`, `fingerprints.py`, `tima.py`, `xenotime.py`, `pyroxene.py`, `lamellae.py`
- Create: `src/nwa4587_paper/figures.py`
- Test: `tests/test_figures.py`

**Interfaces:**
- Consumes: `render.style`, `render.save`.
- Produces, in each stage module:
  - a frozen dataclass `Result` with a field `numbers: dict` (exactly what `run()` returns today) and every array or value the drawing needs. A `figure_*` function reads nothing from disk and takes no `Run`.
  - `STYLE: dict[str, object]`: the layout defaults that module's figure functions accept as overrides. It holds at least the figure width, every font size and the legend column count where the module has such a constant today. Scientific values stay in `constants.py` and are not in `STYLE`.
  - `analyze(run: Run, data: DataPaths, ...) -> Result` and the figure functions in the table.
  - `run()` keeps its signature and return value: it calls `analyze`, then `render.save(figure_x(result), figs / NAME, ...)` with that module's present `savefig` keywords, then writes its tables.

| Module | `analyze` extra parameters | Figure functions | File stem |
|---|---|---|---|
| `workflow` | none | `figure_workflow(result, **style)` | `fig1_workflow` |
| `fingerprints` | none | `figure_fingerprints(result, **style)` | `fig2_fingerprints` |
| `tima` | `dx: int = C.TIMA_DX, dy: int = C.TIMA_DY` | `figure_phase_comparison`, `figure_agreement_map`, `figure_pyroxene_window` | `fig3_phase_comparison`, `fig4_agreement_map`, `fig5_pyroxene_tima` |
| `xenotime` | none | `figure_callout` | `fig6_xenotime_callout` |
| `pyroxene` | none | `figure_refinement` | `fig7_pyroxene_refinement` |
| `lamellae` | `*, settings: C.LamellaeSettings = C.LAMELLAE` | `figure_lamellae` | `fig8_lamellae` |

  - `fingerprints.compute(run)` stays as it is; `fingerprints.analyze` calls it.
  - `tima.Result` also carries what `run()` needs for Tables 3 and 4 and the confusion CSVs. The three TIMA figure functions apply `plt.rc_context(RC)` themselves.
  - `tima.analyze` raises the same `MissingInput` errors `run()` raises today. The `print` of the Fig 5 window stays in `run()`.
  - `figures.FIGURES: dict[str, FigureSpec]`, keys `"fig1"` to `"fig8"` in order, where `FigureSpec(stage: str, function: str, stem: str)`.
  - `figures.module(stage: str) -> ModuleType`.

- [ ] **Step 1: Write failing tests** in `tests/test_figures.py`, using the `synth_h5`, `synth_eds`, `synth_tima` fixtures and `synth.SYNTH_TIMA_DX/DY`:

```python
@pytest.fixture(scope="module")
def results(synth_h5, synth_eds, synth_tima):
    """{stage: Result} for the six stages, each analyzed once."""

@pytest.mark.parametrize("key", list(figures.FIGURES))
def test_figure_equals_cli_output(key, results, cli_out, tmp_path):
    # cli_out: a module fixture that ran each stage's run() into one directory
    spec = figures.FIGURES[key]
    fig = getattr(figures.module(spec.stage), spec.function)(results[spec.stage])
    fig.savefig(tmp_path / "f.png", **SAVE_KW[spec.stage], dpi=300, facecolor="white")
    assert render.pixel_hash(tmp_path / "f.png") == render.pixel_hash(cli_out / "figures" / f"{spec.stem}.png")

@pytest.mark.parametrize("key", list(figures.FIGURES))
def test_unknown_style_key_raises(key, results):
    with pytest.raises(TypeError, match="unknown style key 'no_such_key'"): ...

@pytest.mark.parametrize("key", list(figures.FIGURES))
def test_override_changes_the_figure(key, results):
    # doubling the first numeric entry of STYLE gives a different pixel hash

def test_figure_functions_take_no_run(results):
    # inspect.signature of every figure function: first parameter is named "result"

def test_run_numbers_unchanged(results, cli_numbers):
    # results[stage].numbers == what run() returned, for every stage
```

`SAVE_KW` is a test-local dict of each module's `savefig` keywords; the modules export theirs as `SAVE_KW` too, and the test reads that.

- [ ] **Step 2:** Run `uv run pytest tests/test_figures.py -q`; expect collection failure (`figures` missing).
- [ ] **Step 3:** Refactor one module at a time in the table's order. For each: move every read of `run` or `data` out of the drawing code into `analyze`, replace the layout constants the drawing code reads with `s = render.style(STYLE, style)`, return the Figure and do not save or close it in `figure_*`. After each module run that module's existing test file plus `tests/test_figures.py -k <stem>` and commit `refactor: <module> analyze and figure functions`.
- [ ] **Step 4:** Create `figures.py`. Run `uv run pytest -q`; expect all PASS.

### Task 3: Identity check against the baseline, and the PR

- [ ] **Step 1:** Regenerate the synthetic and the real figure trees on the branch with the Task 1 commands into new directories. Compare `render.pixel_hash` of every `figures/*.png` and `diff -r` of `numbers/`, `tables/` between baseline and branch. Expected: 8 of 8 figures identical in both trees, no diff in numbers or tables. A difference is a bug in Task 2: fix it there.
- [ ] **Step 2:** `uv run paper numbers --check` on the real output; expected exit 0.
- [ ] **Step 3:** Add a "Using the figure functions" section of about ten lines to `README.md` (the `analyze` then `figure_*` pattern, one example with a style override).
- [ ] **Step 4:** Push and open the PR. The body lists the 8 hash comparisons for both trees and the `--check` result. Wait for CI. Stop.

---

## Part 2: PR `feat: explore module and notebooks 01 to 06`

Branch: `feat/explore-notebooks`, from `main` after Part 1 merges.

### Task 4: A synthetic file with the same groups as a real run

**Files:**
- Modify: `src/nwa4587_paper/synth.py`
- Test: `tests/test_synth.py`

**Interfaces:**
- Produces, in the file from `synth.write_synthetic_h5`:
  - `raw/<element>` = the present cube plus seeded noise (`np.random.default_rng(0)`, sigma 0.02, clipped to [0, 1]); `denoised/cube` = the present clean cube. Every stage test and the smoke outputs read `denoised` or labels, so they stay unchanged; if one reads `raw`, keep that channel clean and note it.
  - `normalized/cube`, `normalized/means`, `normalized/stds` from `karak.preprocessing.compositional.zscore_normalize(denoised, mineral_mask, accumulate="float64")`, with attrs `element_order` (JSON list), `method="zscore"`, `n_elements`.
  - `clusters/pca_variance_ratio` = the full-rank ratio of a PCA of the normalized mineral pixels (length = number of elements); `clusters.attrs["n_pca_components_used"]` = the count that reaches the flow's `pca.variance_threshold`, at least 1.
  - `clusters/raw_labels` = cleaned labels with every 50th mineral pixel set to -1; `clusters/probabilities` = 0.0 at those pixels.
  - `SYNTH_FLOW_YAML` with `hdb.tile_size` set so `karak.clustering.tiling.compute_tile_grid` gives at least 2 tiles on the synthetic image.
  - `clusters/tiled/` with the real file's datasets (`tile_ids`, `tile_n_pixels`, `tile_n_clusters`, `tile_n_noise`, `tile_n_new_phases`, `tile_deferred`, `phase_ids`, `phase_n_pixels`, `phase_fingerprints`, `phase_discovered_in_tile`) and attrs (`n_tiles`, `n_phases`, `n_major_phases`, `n_rare_phases`), consistent with that grid and with the pre-split labels.

- [ ] **Step 1: Write failing tests** in `tests/test_synth.py`:

```python
def test_synth_has_the_groups_of_a_real_run(synth_h5):
    with h5py.File(synth_h5) as f:
        for path in ("normalized/cube", "normalized/means", "normalized/stds", "clusters/tiled/tile_ids",
                     "clusters/tiled/phase_fingerprints"):
            assert path in f
        assert int(f["clusters/tiled"].attrs["n_tiles"]) >= 2
        assert f["clusters/pca_variance_ratio"].shape == (len(synth.ELEMENTS),)
        assert abs(f["clusters/pca_variance_ratio"][:].sum() - 1.0) < 1e-6
        assert (f["clusters/raw_labels"][:] == -1).sum() > 0
        assert (f["clusters/cleaned_labels"][:] == -1).sum() == 0
        assert not np.array_equal(f["raw/Ca"][:], f["denoised/cube"][:, :, 0])
        assert f["clusters/tiled/tile_n_pixels"][:].sum() == f["clusters/mineral_indices"].shape[0]
```

- [ ] **Step 2:** Run it; expect FAIL on the first missing path.
- [ ] **Step 3:** Implement. Group and attribute names must match the real file; compare with `h5py` against `results/paperflow.h5` when it is present.
- [ ] **Step 4:** `uv run pytest -q`; expect all PASS, with no change to any other test's expected value. Then run the CI smoke commands from `.github/workflows/ci.yml` locally; expect the same files.
- [ ] **Step 5:** Commit `test: synthetic file carries normalized, tile and noise data`.

### Task 5: `explore`: crops, channels, PCA, tiles

**Files:**
- Create: `src/nwa4587_paper/explore.py`
- Modify: `src/nwa4587_paper/io.py` (two small readers), `src/nwa4587_paper/constants.py` (named windows)
- Test: `tests/test_explore.py`, `tests/test_io.py`

**Interfaces:**
- Produces:
  - `constants.WINDOWS: dict[str, tuple[int, int, int, int]]`, `(row0, col0, height, width)` in working (2x) pixels. Entries: `"xenotime"` (from the Fig 6 region constants) and `"pyroxene"` (from the frozen Fig 5 window, converted to 2x).
  - `Run.cube(stage: str, window=None, elements: list[str] | None = None) -> np.ndarray` for `stage` in `"raw"`, `"denoised"`, `"normalized"`; reads by HDF5 slice; `MissingInput("paperflow.h5 has no 'normalized' group; regenerate it with `paper karak`")` when absent.
  - `Run.raw_labels -> np.ndarray` (2-D, -2 outside the mask, like `Run.labels`) and `Run.probabilities -> np.ndarray` (2-D, NaN outside the mask).
  - `explore.Window = tuple[int, int, int, int]`
  - `explore.crop(run, window: Window | str) -> tuple[slice, slice]`: resolves a name through `C.WINDOWS`, clips to the image, `ValueError` on an empty or unknown window.
  - `explore.channel_stats(run, stage: str) -> dict[str, dict]`: per element `mean`, `std`, `p01`, `p99` over mineral pixels, read one channel at a time.
  - `explore.show_channels(run, elements: list[str], window=None, stage="raw", **style) -> Figure`
  - `explore.show_before_after(before, after, titles: tuple[str, str], **style) -> Figure`: two panels and their difference.
  - `@dataclass PCAResult: variance_ratio (C,), loadings (C, C), scores (N, k) float32, n_used: int, elements: list[str]`
  - `explore.pca_scores(run) -> PCAResult`: full-rank PCA of the normalized mineral pixels; `n_used` from `clusters.attrs["n_pca_components_used"]`; `scores` holds the first `n_used` components.
  - `explore.score_map(run, pca: PCAResult, component: int) -> np.ndarray`: 2-D, NaN outside the mask.
  - `explore.tile_summary(run) -> list[dict]`: per tile `id`, `row0`, `col0`, `height`, `width`, `n_pixels`, `n_clusters`, `n_noise`, `n_new_phases`, `deferred`; the geometry from `compute_tile_grid` with the flow's `hdb.tile_size` and `min_tile_pixels`, joined to `clusters/tiled/*` by tile id.
  - `explore.show_tiles(run, **style) -> Figure` and `explore.show_tile(run, tile_id: int, **style) -> Figure` (raw labels, cleaned labels and probability for that tile).

- [ ] **Step 1: Write failing tests** in `tests/test_explore.py` on `synth_h5`:

```python
def test_crop_clips_and_rejects_empty(run):
    h, w = run.mask.shape
    rs, cs = explore.crop(run, (h - 5, w - 5, 50, 50))
    assert (rs.stop, cs.stop) == (h, w)
    with pytest.raises(ValueError): explore.crop(run, (h + 1, 0, 10, 10))
    with pytest.raises(ValueError, match="unknown window 'nowhere'"): explore.crop(run, "nowhere")

def test_pca_matches_the_stored_variance_ratio(run):
    p = explore.pca_scores(run)
    np.testing.assert_allclose(p.variance_ratio, run.node("clusters/pca_variance_ratio")[:], atol=1e-4)
    assert p.scores.shape == (run.n_mineral_pixels, p.n_used) and p.scores.dtype == np.float32

def test_channel_stats_of_the_normalized_cube(run):
    s = explore.channel_stats(run, "normalized")
    assert all(abs(v["mean"]) < 1e-3 and abs(v["std"] - 1) < 1e-3 for v in s.values() if v["std"] > 0)

def test_tile_summary_joins_geometry_and_counts(run):
    t = explore.tile_summary(run)
    assert len(t) == int(run.attr("clusters/tiled", "n_tiles")) >= 2
    assert sum(x["n_pixels"] for x in t) == run.n_mineral_pixels

def test_missing_group_names_the_group(tmp_path, synth_h5):
    # copy the file, delete "normalized", then:
    with pytest.raises(MissingInput, match="no 'normalized' group"): explore.pca_scores(run2)
    # delete "clusters/tiled": tile_summary raises MissingInput matching "no 'clusters/tiled' group"

def test_show_functions_return_figures(run):
    # each show_* returns a Figure with at least one axes; unknown style key raises TypeError
```

- [ ] **Step 2:** Run; expect ImportError.
- [ ] **Step 3:** Implement. PCA: use `karak.clustering.pca.fit_pca` with `PCAConfig(n_components=None, subsample_fraction=None, random_state=<flow pca.random_state>)` if the variance-ratio test passes with it on the real file; otherwise `sklearn.decomposition.PCA(svd_solver="covariance_eigh")`. Every `show_*` takes its style through `render.style`.
- [ ] **Step 4:** Run; expect PASS. If `results/paperflow.h5` exists, also run `pca_scores` on it once and record the time, the peak RSS and the largest variance-ratio difference for the PR body. Expected: under 2 minutes, under 6 GB, difference under 1e-4.
- [ ] **Step 5:** Commit `feat: explore helpers for channels, PCA and tiles`.

### Task 6: `explore`: splits, phases, crop reruns

**Files:**
- Modify: `src/nwa4587_paper/explore.py`
- Test: `tests/test_explore.py`

**Interfaces:**
- Consumes: `Run.split_node_ids`, `Run.split_record`, `Run.labels_before`, `Run.keys_before`, `Run.flow_param`, `fingerprints.compute`.
- Produces:
  - `@dataclass SplitView: node_id, kind ("split_threshold" | "split_gmm" | "split_hires"), params: dict, record: dict, before: np.ndarray, after: np.ndarray, moved: np.ndarray (bool), features: dict[str, np.ndarray]` where `features` holds the values of each split variable at the parent phase's pixels. For `split_hires`, `before`/`after` are the working-resolution maps and `features` is empty unless the raw PNGs are present.
  - `explore.split_view(run, node_id: str, data: DataPaths | None = None) -> SplitView`
  - `explore.show_split(view: SplitView, window=None, **style) -> Figure`: before, after, and a histogram per feature with the recorded threshold or component means drawn on it.
  - `explore.phase_summary(run, key: str) -> dict`: `label`, `name`, `n_pixels`, `pct_of_mineral`, `mean` and `std` per element, `regions` (the 5 largest connected regions as `(row0, col0, height, width, n_pixels)`). For a phase with 0 pixels: `n_pixels 0`, `pct_of_mineral 0.0`, empty `mean`, `std`, `regions`.
  - `explore.show_phase(run, key: str, window=None, **style) -> Figure`: the phase in its colour over the BSE image, and its mean spectrum.
  - `explore.abundance_table(run) -> list[dict]`: returns `tables.table2_rows(run)` (fields `label`, `phase`, `name`, `pixels`, `pct`; phases with pixels only, largest first). It exists so notebooks import one module.
  - `explore.rerun_denoise(run, window, **params) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: raw crop, stored denoised crop, newly denoised crop. Defaults come from the flow's `dn` node through `karak.core_params.DenoiseConfig`; `params` overrides them; unknown key raises `TypeError`.
  - `explore.rerun_split(run, node_id: str, window, **params) -> tuple[np.ndarray, np.ndarray]`: stored after-map crop and the new one, for `split_threshold` nodes only (`ValueError` naming the node kind otherwise). It calls `karak.clustering.refinement.threshold_split` on the crop with the flow's rule, with `params` allowed to replace `rule`.

- [ ] **Step 1: Write failing tests:**

```python
def test_split_views_cover_the_history(run):
    for node_id in run.split_node_ids:
        v = explore.split_view(run, node_id)
        assert v.before.shape == v.after.shape == run.mask.shape
        assert v.moved.sum() == (v.before != v.after).sum() > 0
    np.testing.assert_array_equal(explore.split_view(run, run.split_node_ids[-1]).after, run.labels)

def test_phase_summary_of_an_empty_phase(run, monkeypatch):
    # a key present in run.keys with a count of 0: n_pixels 0, pct 0.0, regions []

def test_abundance_table_matches_table2(run):
    assert explore.abundance_table(run) == tables.table2_rows(run)

def test_rerun_denoise_with_flow_params_reproduces_nothing_wild(run):
    raw, stored, new = explore.rerun_denoise(run, (0, 0, 64, 64))
    assert raw.shape == stored.shape == new.shape and np.isfinite(new).all()
    with pytest.raises(TypeError): explore.rerun_denoise(run, (0, 0, 64, 64), sigma_spatail=2.0)

def test_rerun_split_same_rule_same_crop(run):
    node = next(n for n in run.split_node_ids if explore.split_view(run, n).kind == "split_threshold")
    stored, new = explore.rerun_split(run, node, (0, 0, 64, 64))
    assert ((stored == new).mean()) == 1.0

def test_rerun_split_rejects_gmm_nodes(run): ...
```

- [ ] **Step 2:** Run; expect AttributeError. **Step 3:** Implement. **Step 4:** Run; expect PASS.
- [ ] **Step 5:** Commit `feat: explore helpers for splits, phases and crop reruns`.

### Task 7: `paper notebooks`, notebooks 01 to 06, CI

**Files:**
- Create: `src/nwa4587_paper/notebooks.py`, `notebooks/01_load_and_mask.py`, `02_denoise_and_normalize.py`, `03_pca.py`, `04_clusters.py`, `05_phase_splits.py`, `06_phases_and_fingerprints.py`
- Modify: `src/nwa4587_paper/cli.py`, `pyproject.toml`, `.gitignore`, `.github/workflows/ci.yml`
- Test: `tests/test_notebooks.py`

**Interfaces:**
- Produces:
  - `notebooks.NOTEBOOK_DIR: Path` (the repository's `notebooks/`, found from the current directory; `MissingInput` if absent).
  - `notebooks.config() -> NotebookConfig(h5: Path, data: DataPaths, out: Path, tima_offset: tuple[int, int] | None, with_tima: bool)`: from `PAPER_H5`, `PAPER_DATA`, `PAPER_OUT`, `PAPER_TIMA_OFFSET`, `PAPER_WITH_TIMA`, with the CLI defaults `results/paperflow.h5`, `data`, `results`, none, false. Every notebook's first code cell is `cfg = notebooks.config(); run = Run.open(cfg.h5)`.
  - `notebooks.guard(label: str)`: a context manager that catches `MissingInput` and `MissingPhase`, prints `f"{label}: skipped ({error})"`, and lets every other exception through.
  - `notebooks.execute(only: list[str] | None, h5, data_dir, out, tima_offset) -> list[Path]`: converts each `.py` with jupytext, executes with nbclient (kernel `python3`, working directory = repository root, timeout 900 s per cell), writes `out/notebooks/<stem>.html` with nbconvert. It sets the five environment variables for the kernel; `PAPER_WITH_TIMA=1` when the TIMA raster exists. On a failing cell it raises `NotebookError(stem, cell_index, first line of the cell, the error)`.
  - CLI: `paper notebooks [--only NN ...]` with the common options; exit 0 and one `wrote PATH` line per notebook; exit 6 and `notebooks: 03_pca cell 4 (<first line>): <error>` on a failure.
  - `pyproject.toml`: `[dependency-groups] notebooks = ["jupyterlab>=4", "jupytext>=1.16", "nbconvert>=7", "nbclient>=0.10", "ipykernel>=6"]`. `notebooks.py` imports them inside `execute` and exits 2 with "install with `uv sync --group notebooks`" when missing.
  - `.gitignore`: `/notebooks/*.ipynb`, `/notebooks/.ipynb_checkpoints/`.

**Notebook content.** Each notebook: a title, two or three sentences on what the step does and the flow parameters it used (read with `run.flow_param`, never typed), then the cells below, then a final "Checks" cell of plain `assert`s. Every figure cell is one `explore` call followed by `display(fig)`. A cell that needs optional data sits inside `with notebooks.guard(...)`.

| Notebook | Cells | Checks cell asserts |
|---|---|---|
| 01 | geometry and element list; `show_channels` for all elements at reduced size; BSE; both masks with coverage; a `WINDOW` variable and `show_channels` for 3 chosen elements in it | mask pixel counts equal the `masks` attrs |
| 02 | `channel_stats` for raw and denoised as a table; `show_before_after` raw against denoised in `WINDOW`; `rerun_denoise` with a `PARAMS = {}` cell; normalized `channel_stats` against `normalized/means`, `stds` | normalized means within 1e-3 of 0 over mineral pixels |
| 03 | `pca_scores`; scree with the `n_used` cut; loadings heat map; `score_map` for a `COMPONENT` variable | variance ratio within 1e-4 of the stored one |
| 04 | `show_tiles`; `tile_summary` table; `show_tile` for a `TILE` variable; noise share before and after cleanup; probability map | tile pixel counts sum to the mineral pixel count; cleaned labels have no -1 |
| 05 | one section per `run.split_node_ids` entry, generated in a loop: `show_split` in a window; then `rerun_split` with a `RULE` cell for the first threshold node | the last split's after-map equals `run.labels` |
| 06 | named phase map (`render.colorize`) with legend; `abundance_table`; a `PHASE` variable with `phase_summary` and `show_phase`; `fingerprints.figure_fingerprints`; the 1x pyroxene map in the `"pyroxene"` window | abundance table equals `results/numbers.json` Table 2 entries when that file exists |

- [ ] **Step 1: Write failing tests** in `tests/test_notebooks.py`:

```python
nb = pytest.importorskip("jupytext")   # the dev group in CI gets the notebooks group too, see Step 4

def test_config_reads_environment_with_cli_defaults(monkeypatch): ...
def test_guard_prints_one_line_and_swallows_missing_input(capsys): ...
def test_guard_lets_other_errors_through(): ...

@pytest.mark.parametrize("stem", ["01_load_and_mask", "02_denoise_and_normalize", "03_pca", "04_clusters",
                                  "05_phase_splits", "06_phases_and_fingerprints"])
def test_notebook_runs_on_synthetic_data(stem, synth_tree, tmp_path):
    # synth_tree: `paper synth` output in a session temp directory
    html = notebooks.execute([stem[:2]], synth_tree / "results/paperflow.h5", synth_tree / "data", tmp_path, (19, 51))
    assert html[0].name == f"{stem}.html" and html[0].stat().st_size > 10_000

def test_failing_cell_is_named(tmp_path, monkeypatch):
    # point NOTEBOOK_DIR at a directory with one notebook whose second cell is `1/0`
    with pytest.raises(notebooks.NotebookError, match="cell 2 .*ZeroDivisionError"): ...

def test_cli_exit_6_on_failure(...): ...

def test_notebooks_hold_no_logic():
    # every code cell of every notebook: at most 12 lines, and no `def ` or `class `
```

- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement `notebooks.py` and the CLI command, then the six notebooks one at a time, running `uv run paper notebooks --only NN` on the synthetic tree after each.
- [ ] **Step 4:** CI: the `test` job runs `uv sync --group dev --group notebooks`. The `smoke` job runs `uv sync --group notebooks` and, after the figures step, `uv run paper notebooks --h5 smoke/results/paperflow.h5 --data smoke/data --out smoke/results --tima-offset 19,51`, then `test -s smoke/results/notebooks/06_phases_and_fingerprints.html`.
- [ ] **Step 5:** `uv run pytest -q`; expect PASS. Run `uv run paper notebooks` on the real data if present; record the time and peak RSS per notebook for the PR body. Expected: each under 5 minutes and under 16 GB. A notebook over either limit is a defect: fix it by reading crops or one channel at a time.
- [ ] **Step 6:** Commit `feat: notebooks 01 to 06 and the paper notebooks command`. Push, open the PR, wait for CI. Stop.

---

## Part 3: PR `feat: figures notebook and collaborator guide`

Branch: `feat/figures-notebook`, from `main` after Part 2 merges.

### Task 8: Notebook 07

**Files:**
- Create: `notebooks/07_figures.py`
- Modify: `src/nwa4587_paper/notebooks.py`
- Test: `tests/test_notebooks.py`

**Interfaces:**
- Consumes: `figures.FIGURES`, `figures.module`, each stage's `analyze`, `STYLE`, `SAVE_KW`; `notebooks.config`, `notebooks.guard`.
- Produces:
  - `notebooks.analyze_all(run, cfg: NotebookConfig) -> dict[str, object]`: `{stage: Result}` for workflow, fingerprints, xenotime, pyroxene, lamellae, and tima only when `cfg.with_tima`. Each stage runs inside `guard(stage)`, so a missing input skips that stage with one line.
  - `notebooks.draw(key: str, results: dict, **style) -> Figure | None`: the figure for `"fig1"` to `"fig8"`; prints `f"{key}: skipped (no result for stage '{stage}')"` and returns `None` when the stage has no result.
  - `notebooks.save_draft(fig, key: str, cfg) -> Path`: writes `cfg.out/notebooks/drafts/<stem>.pdf` and `.png` with the stage's `SAVE_KW`; does not close the figure.
  - `notebooks.same_as_cli(fig, key: str, cfg) -> bool | None`: pixel-hash equality with `cfg.out/figures/<stem>.png`; `None` when that file is absent.

**Notebook content:** the configuration cell with a visible `WITH_TIMA = cfg.with_tima` line and a comment giving the 16.4 GB peak; `results = notebooks.analyze_all(run, cfg)`; Tables 1 and 2 shown from `tables.table1_rows` and `table2_rows`; then for each of the 8 figures three cells: `fig = notebooks.draw("figN", results)` with `display`, a cell `STYLE_FIGN = {}` followed by `draw("figN", results, **STYLE_FIGN)`, and a `save_draft` cell that is commented out. Above each override cell, a markdown cell lists that module's `STYLE` keys and defaults, generated by a one-line call (`notebooks.style_table(stage)`), not typed. Checks cell: for every drawn figure, `same_as_cli(...)` is `True` or `None`.

- [ ] **Step 1: Write failing tests:**

```python
def test_analyze_all_skips_tima_by_default(synth_tree): ...        # "tima" not in results
def test_draw_without_result_prints_and_returns_none(capsys): ...
def test_no_eds_directory_skips_fig1_and_fig7_only(synth_tree_without_eds, capsys):
    # results has fingerprints, xenotime, lamellae; output has "workflow: skipped (" and "pyroxene: skipped ("
def test_save_draft_writes_under_drafts_only(synth_tree, tmp_path):
    # after save_draft: out/notebooks/drafts/fig2_fingerprints.png exists; out/figures is unchanged (same mtimes)
def test_default_draw_equals_cli_output(synth_tree): ...            # same_as_cli is True for all 8 with with_tima
def test_notebook_07_runs_on_synthetic_data(synth_tree, tmp_path): ...
```

- [ ] **Step 2:** Run; expect failures. **Step 3:** Implement. **Step 4:** Run; expect PASS. Add `test -s smoke/results/notebooks/07_figures.html` to the CI smoke job.
- [ ] **Step 5:** Commit `feat: figures notebook`.

### Task 9: Collaborator guide, real-data render, hand-off

**Files:**
- Create: `notebooks/README.md`
- Modify: `README.md` (a "Notebooks" section of five lines that links to it)

- [ ] **Step 1:** Write `notebooks/README.md`: install (`uv sync --group notebooks`); get `paperflow.h5` from the Dropbox folder `Projects/izawa/karak_runs/nwa4587_paper_2026-10-07_cpu/` into `results/`; optional raw PNGs with `uv run paper data --from PATH`; start with `uv run jupyter lab` and open a `.py` file as a notebook; a table of the seven notebooks with the inputs each needs, its run time and its peak memory (the measured values from Step 2); how to change a figure (edit the `STYLE_FIGN` cell, save a draft, send the dictionary or open a PR that changes the module's `STYLE`); the TIMA switch and its 32 GB requirement; where the rendered HTML copy is.
- [ ] **Step 2:** Run `uv run paper notebooks` on the real data on brentium. Expected: 7 `wrote` lines, exit 0, `same_as_cli` true for every drawn figure. Record the time and the peak RSS per notebook and put them in the README table and the PR body.
- [ ] **Step 3:** Copy `results/notebooks/*.html` to `~/Dropbox/Projects/izawa/karak_runs/nwa4587_paper_2026-10-07_cpu/notebooks/`. Do not copy drafts.
- [ ] **Step 4:** `uv run pytest -q`, commit `docs: collaborator guide for the notebooks`, push, open the PR, wait for CI. Stop. Report to the user: the three PR links, the measured times and memory, and the Dropbox path.

## Out of scope

The lamellae spacing bias, PR 8 (`feat/submission-analysis`), the Zenodo deposit, the manuscript repository, and any change to karak.
