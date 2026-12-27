# Reproduction notebooks for the NWA 4587 paper: design

Date: 2026-12-27. Target repository: `brendonhall/nwa4587-karak-paper`.
Status: approved by the user on 2026-12-27.

## Intent

The paper's collaborators need to see how the published classification of NWA 4587
came out of the raw element maps, one pipeline step at a time, and to work on the
publication figures together. The `paper` CLI already proves that the run reproduces:
`paper karak` regenerates `paperflow.h5` in about 45 minutes on a CPU, and
`paper figures` builds Figs 1 to 8 and Tables 1 to 4 from it. A CLI shows that the
result is the same. It does not let anyone look inside a step or adjust a figure.
The notebooks do that.

Readers today: the project collaborators only. They run the notebooks on their own
computers. A rendered HTML copy serves anyone who does not install.

## Goals

1. Seven notebooks that walk the pipeline in order from the finished run, ending in
   the publication figures.
2. A collaborator with a 16 GB laptop and no GPU runs any notebook in under 5 minutes
   after `uv sync --group notebooks` and one file copy.
3. The figures in notebook 07 come from the same functions the `paper` CLI calls, so a
   style change made in a notebook lands in one place and reaches the manuscript.
4. `paper notebooks` executes every notebook and writes HTML.
5. CI executes every notebook on the synthetic dataset, so they cannot rot.

## Non-goals

- Running the pipeline from a notebook. `paper karak` does that.
- Reading the karak node cache. Notebooks read `paperflow.h5` and the raw PNGs only.
- A karak tutorial. karak's own `notebooks/01` and `02` stay as they are.
- New scientific results, new numbers in `numbers.json`, or changes to
  `expected/numbers.json`.
- A decision on the lamellae spacing bias. Notebook 07 shows Fig 8 as the CLI makes it.
- Interactive widgets that need a running kernel to be useful in the HTML copy.

## Anti-goals

- A figure in a notebook that differs from the same figure made by the CLI.
- Figure or analysis logic that exists only in a notebook cell.
- A notebook that needs more than 16 GB of RAM or a GPU.
- Notebook outputs committed to git.

## Constraints

- Data: `results/paperflow.h5` (2.1 GB) holds the 19 raw channels, `denoised/cube`,
  `normalized/cube` (each 6475 x 3990 x 19 float32, about 2 GB in memory), both masks,
  raw and cleaned labels, per-tile statistics, `clusters/subclustering` history and
  `clusters/hires/labels`. It holds no PCA scores and no fingerprints.
- Figs 1, 7 and 8 also read the raw element PNGs (`data/eds`). Figs 3 to 5 read the
  TIMA raster, which is under the TESCAN agreement and optional. The TIMA stage needs
  about 17 GB of RAM.
- karak stays pinned at `7ccd7a7`.
- The repository's workflow applies: branch, PR, green CI, the user merges.
- The existing `expected/numbers.json` check must pass unchanged after the refactor
  in "Figure functions" below.

## Approaches considered

A. One file. Notebooks read `paperflow.h5` through `io.Run`, recompute the PCA scores
   from the normalized cube, and rebuild the pre-split label maps from the stored
   history. One file to hand to a collaborator, the same file planned for the Zenodo
   deposit, shared code with the figures. The clustering notebook shows the fit
   results and cannot refit.

B. The karak cache. Notebooks read each node's exact output from the 4 GB cache.
   Every intermediate is exact, but the cache is an internal karak format with
   hashed names and ties the notebooks to one karak commit.

C. Live steps on an 8x downsampled copy. Good for exploration; the results differ
   from the paper, so it is not a reproduction.

Chosen by the user on 2026-12-27: A, plus one piece of C where it is cheap. Two
notebooks carry a cell that reruns one step on a small crop (denoise in 02, one
split in 05) so a setting's effect is visible.

## Design

### Layout

```
notebooks/
  01_load_and_mask.py
  02_denoise_and_normalize.py
  03_pca.py
  04_clusters.py
  05_phase_splits.py
  06_phases_and_fingerprints.py
  07_figures.py
  README.md
src/nwa4587_paper/explore.py      # selection and plot helpers, tested
src/nwa4587_paper/notebooks.py    # the `paper notebooks` command
```

Notebooks are stored as jupytext percent-format `.py` files, paired to `.ipynb` on
open. Git holds text with no outputs; `*.ipynb` under `notebooks/` is ignored.
(Builder's call, reason: reviewable diffs and no output-stripping hook.)

A new dependency group `notebooks`: `jupyterlab`, `jupytext`, `nbconvert`,
`nbclient`, `ipykernel`.

### Configuration cell

Every notebook starts with the same cell: paths for the HDF5, the data
directory and the output directory, read from the environment variables
`PAPER_H5`, `PAPER_DATA`, `PAPER_OUT` with the CLI's defaults (`results/paperflow.h5`,
`data`, `results`), and `PAPER_TIMA_OFFSET` with the CLI's default offset (CI passes
`19,51` for the synthetic raster). `paper notebooks` and CI set these variables to point a run at
the synthetic dataset.

### What each notebook shows

| Notebook | Content | The reader can |
|---|---|---|
| 01 Load and mask | the 19 raw channels, BSE, valid and mineral masks, pixel size and geometry | pick an element and a region |
| 02 Denoise and normalize | one channel before and after denoise; per-channel means and stds against `normalized/means`, `stds` | rerun denoise on a crop with other settings |
| 03 PCA | recomputed variance per component checked against `clusters/pca_variance_ratio`; loadings; score maps | map any component |
| 04 Clusters | the 22 tiles and their statistics, raw labels, noise pixels, membership probability, raw against cleaned labels | pick a tile and see its clusters |
| 05 Phase splits | for each split node in the history: the map before and after, the histogram or GMM behind it, the recorded threshold | move a threshold on a crop and see the effect |
| 06 Phases and fingerprints | the named phase map, abundances against Table 2, fingerprints, the 1x pyroxene map | pick a phase: its pixels, mean spectrum, location, size |
| 07 Figures | Figs 1 to 8 and Tables 1 to 4, each from its stage's public function | pass style overrides, compare with the CLI output, save |

Each notebook ends with a short "checks" cell that asserts what it showed matches the
stored result (for example the PCA variance ratio to 1e-4, the abundance table to
`results/numbers.json` when that file exists).

Memory rule: a notebook holds at most one cube at a time and reads crops from HDF5
by slice where a crop is enough.

### `explore.py`

Small pure functions over `io.Run`, each tested on the synthetic dataset:

- `crop(run, window)` and a named-window lookup from `constants`
- `channel_panel(run, element, window=None, stage="raw"|"denoised"|"normalized")`
- `pca_scores(run)` returning scores, loadings and variance ratio, using the flow's
  PCA parameters from `run.flow_param`
- `tile_grid(run)` and `tile_summary(run)` from `clusters/tiled/*`
- `split_view(run, node_id)` returning before, after, the split variable's values
  and the recorded parameters
- `phase_summary(run, key)` returning pixel count, share, mean spectrum, bounding
  boxes of the largest regions
- `rerun_denoise(run, window, **params)` and `rerun_split(run, node_id, window, **params)`,
  which call the karak core function with the flow's parameters as defaults

The exact signatures are the builder's to settle.

### Figure functions

Today each stage module has `run(run, out, data)`, which computes, draws to a file
and returns numbers, and a private `_draw`. Notebook 07 needs the figure object.
Each stage that draws splits into two public functions: `analyze(run, data) -> result`
(named `analyze` because `fingerprints.compute(run)` already exists)
(the analysis, a plain dataclass or dict) and one `figure_*(result, **style) ->
matplotlib.figure.Figure` per figure. `run()` calls both and saves. The split exists
because the analysis is slow (pyroxene about 60 s, TIMA about 114 s) and a notebook
redraws a figure many times from one result. Stages and their figures: workflow
(Fig 1), fingerprints (Fig 2), tima (Figs 3, 4 and 5 from one alignment), xenotime
(Fig 6), pyroxene (Fig 7), lamellae (Fig 8). `tables` and `colormap` draw nothing;
notebook 07 shows the tables from `tables` and leaves `colormap` (196 s) to the CLI. Style values that a
collaborator is likely to change (figure size, fonts, colours outside the canonical
phase palette, legend placement, crop windows) become keyword arguments whose
defaults are today's values. Scientific values stay in `constants.py`.

The acceptance test for this refactor: `paper figures` followed by
`paper numbers --check` passes with no change to `expected/numbers.json`, and the
PNG of each figure is pixel-identical before and after on the synthetic dataset.

Notebook 07 computes each stage once, shows each figure with defaults, then has one
cell per figure with an empty override dictionary for the reader to fill. A changed
default goes back into the stage module through a normal PR. The notebook saves
drafts to `PAPER_OUT/notebooks/drafts/` and never writes into `PAPER_OUT/figures/`,
which the manuscript import reads.

The TIMA figures and tables are off by default in notebook 07 (`WITH_TIMA = False`
in the configuration cell), because the stage peaks at 16.4 GB. The README says to
turn it on only with 32 GB of RAM. `paper notebooks` turns it on when the raster is
present. The package forces the Agg backend, so notebooks show figures with
`display(fig)`.

Figures whose inputs are missing (no TIMA raster, no raw PNGs) print one line that
names the missing input and continue.

### `paper notebooks`

`paper notebooks [--only NN ...]` converts each `.py` to a notebook,
executes it with the standard `--h5`, `--data`, `--out` and `--tima-offset` options
passed through the environment variables, and writes `OUT/notebooks/NN_name.html`
(`results/notebooks/` by default).
It exits non-zero on the first failing notebook and names the cell.

The rendered copy for collaborators is made on brentium with the real data and
copied by hand to `Dropbox/Projects/izawa/karak_runs/nwa4587_paper_2026-10-07_cpu/notebooks/`.

### CI

The `smoke` job gains `uv sync --group notebooks` and
`uv run paper notebooks --h5 smoke/results/paperflow.h5 --data smoke/data --out smoke/results --tima-offset 19,51`.
The notebooks must therefore run on the synthetic dataset from `paper synth`.

Today's synthetic file cannot exercise notebooks 02 to 04: it has no `normalized`
group and no `clusters/tiled` group, its raw and denoised cubes are the same array,
its raw labels equal its cleaned labels, and its `pca_variance_ratio` is a typed
constant. PR 2 extends `synth.py` so the file has the same groups as a real run: a
denoised cube that differs from the raw one, a normalized cube with means and stds,
a variance ratio computed from that cube, a tile grid of at least two tiles with
its statistics, and some noise pixels in the raw labels. Existing tests and the
smoke outputs must stay green; values that tests pin may change only where the
test pins the old constant itself. (My call, reason: goal 5 is empty for three
notebooks otherwise.)

A notebook never hard-codes the real sample's shape, tile count or phase count.

### Collaborator instructions

`notebooks/README.md`: install, copy `paperflow.h5` from the Dropbox run folder into
`results/`, optionally place the raw PNGs with `paper data --from PATH`, run
`uv run jupyter lab`. It states which notebooks need which input and the RAM each needs.

## Delivery

Three PRs in `nwa4587-karak-paper`, in this order:

1. `refactor: public analyze and figure functions` (the refactor and its identity test).
2. `feat: explore module and notebooks 01 to 06`, with `paper notebooks` and CI.
3. `feat: figures notebook` (07) and the collaborator README.

After PR 3: one real-data run of `paper notebooks` on brentium, the HTML copied to
Dropbox, and a note of the run time and peak memory per notebook in the PR body.

## Left to the builder

- Function signatures in `explore.py`; which style values each `figure_*()` exposes.
- Plot layout inside notebooks 01 to 06.
- How `pca_scores` reproduces the flow's PCA (the same karak function if the pin
  exposes one, otherwise scikit-learn with the flow's parameters), provided the
  variance-ratio check passes.
- Whether the crop reruns use fixed windows from `constants` or the reader's window.

## Open items for the user

- PR 8 (`feat/submission-analysis`, draft) stays unmerged. If the agent server keeps
  working on it, that branch must be rebased onto the new `main` there.
- Other machines need `git pull` after these PRs. The agent server owns the
  manuscript work; this work touches only `nwa4587-karak-paper`.
