# CIRCE — SPECS

The reasoning and the user's decisions are in this folder: `architecture.md`
(the baseline), `decisions.md`, and the question files `01`–`06`. This file is
the checklist. Paths are relative to the repository root.

Shared rules:

- **Every `verify:` starts with `cd ~/01_PROJECTS/DynVision-circe`**, because
  `familiar orchestration verify` runs commands from the 06_SYSTEM root.
- **Python environment:** `~/.miniforge3/envs/dynvision/bin/python`. Every
  `verify:` uses it.
- **Population names** are `{area}_{layer}` with area in `V1, V2, V4, IT` and
  layer in `L23, L4, L56`, e.g. `V1_L23`. Responses are recorded under these
  names.
- **Config keys and values** follow the workflow's wildcard rules
  (`dynvision/workflow/snake_utils.smk`): category names match `[a-z]+`,
  values are lower case with digits and dots. The variant names are fixed in
  `06-variants.md`.
- **CIRCE overrides `TemporalBase._forward`** (decision 2026-11-10). Shared code
  changes only where an item says so.
- **Regression baseline, 2026-11-12:** `pytest tests` gives 838 passed, 3
  failed. The 3 failures are FFCV transform tests that fail on this machine
  without CIRCE. Regression checks exclude them with `-k "not ffcv"`.
- **Local dry runs** need the raw data folders, which exist only on the
  cluster. Run them with a throwaway home that holds empty folders:
  `HOME=/tmp/circe-fakehome` with
  `/tmp/circe-fakehome/01_PROJECTS/Modeling_Dynamical_Vision/data/raw/imagenette/{train,val,test}`.
- **Training and testing run on the cluster** through
  `dynvision/cluster/snakecharm.sh` and the rules of `snake_circe.smk`
  (user, 2026-11-13).

## Phase 1 — the model

- [ ] **C1 · population sizes in code.**
  `dynvision/models/circe_sizes.py` holds the neurons per area and laminar
  population as constants. They are the output of
  `docs/development/planning/circe/scripts/population_estimates.py` with V1
  layer 4C as L4 (`scale_estimates.v1_l4c`), and each constant cites its
  source. A function `circe_channels(alpha, cbase, v1_grid)` returns the
  channel number and grid size per population, using the formula of
  `04-population-sizes.md` §Channels: square channel numbers for populations
  with a `local`/`localdepthwise` recurrence, and `ceil_mode` grids. The test
  asserts that `circe_channels(0.6, 25, 56)` equals the table in
  `architecture.md` §Sizes, and that it matches `scale_estimates.channels` for
  α ∈ {0.5, 0.75, 1.0}.
  touches: dynvision/models/circe_sizes.py, tests/models/test_circe_sizes.py
  depends: —
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/models/test_circe_sizes.py -q

- [ ] **C2 · the CIRCE model, baseline wiring.**
  `dynvision/models/circe.py`, class `CIRCE`, exported by
  `dynvision/models/__init__.py`. It implements `architecture.md` exactly:
  - 12 populations, each a `RecurrentConnectedConv2d` with its own history
    buffer and the recurrence of §Populations: `localdepthwise` (kernel 5) for
    L2/3 and L5/6, `local` for L4.
  - Paths 1–7 with the kernels, strides and resampling of the table. Paths
    4–7 use `Feedback`/`Skip` with `force_conv=True`. Upsampling goes to the
    target's grid size.
  - Path 5 integrates multiplicatively. All other paths integrate additively.
  - The skip starts at 1/30 (V1 → V4) and 1/10 (V2 → IT) of path 1's initial
    weight scale (`02-skip-connections.md`).
  - One rectification per population, after integration.
  - The Euler step at L4 only (`taumode=l4`, the slide's default).
  - Its own `_forward`, with the per-step order L4, L2/3, L5/6 per area. Paths
    against this order read the source's history with a delay of at least one
    step. FB uses `t_feedback`, which defaults to 30 ms.
  - Records responses per population name. `feedforward_only` skips
    recurrences and paths 4–6. Idle steps and null input behave as in
    `TemporalBase.forward`.
  - Readout from `IT_L23`.
  - Learning-rate groups follow `lr_parameter_groups` (substring of the
    parameter name): recurrences keep `recurrence` in their names (×0.2);
    paths 4, 5 and 6 are named `addfeedback_*` (×0.5); skips `addskip_*` and
    FF paths get the base rate.
  - `shuffle_presentation_pattern` defaults to true, as in DyRCNN.

  Tests:
  - Shapes, and the 12 response keys plus the classifier.
  - Parameter count within ±15% of 5.8 M at α = 0.6, c₀ = 25, 224 px.
  - FB reaches V1 only from step `t_feedback/dt` on.
  - With `feedforward_only`, the output equals that of a model whose FB and
    recurrent weights are zero.
  touches: dynvision/models/circe.py, dynvision/models/__init__.py, tests/models/test_circe.py
  depends: C1
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/models/test_circe.py -q

- [ ] **C3 · the variants as constructor parameters.**
  `CIRCE` accepts every category of `06-variants.md` §Variant table, under its
  short name via `alias_kwargs`, with the listed values:
  - `sktarget`: `l4`, `l23`.
  - `nlmode`: `pop`, `path`. In `path` mode, every path is conv followed by
    ReLU and integrates additively, as on slide 1/6. This needs an optional
    `nonlinearity` argument on `ConnectionBase`, default `None`, with no
    change for existing models.
  - `fbint`: `mul`, `add`.
  - `taumode`: `l4`, `all`, `l4l56`. The Euler step goes into the listed
    populations; the others use `tau = dt`.
  - `rcsup`, `rcgran`, `rcinf`: the recurrence type per layer.
  - `rctype`: `bio` uses the three per-layer types; any DynVision recurrence
    type (`full`, `self`, `none`, …) applies to all 12 populations.
  - `lgninf`: `false`, `true`. When true, a 7×7 stride-2 conv plus pool from
    the image is added into `V1_L56`.
  - `alpha`, `cbase`.

  The test builds and runs a 64 px forward for every value of every category,
  and asserts that each value changes the module structure or the output. The
  existing tests of `layer_connections` still pass.
  touches: dynvision/models/circe.py, dynvision/model_components/layer_connections.py, tests/models/test_circe_variants.py
  depends: C2
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/models/test_circe_variants.py -q && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"

- [x] **C4a · the scan rules.**
  `dynvision/configs/config_circe.yaml` holds the baseline model args, the
  four waves of `06-variants.md`, the experiments and plots, and the benchmark
  configurations. `dynvision/workflow/snake_circe.smk` (included by the
  Snakefile) has the rules `circe_benchmark`, `circe_train`, `circe_test` and
  `circe_wave`, which request the outputs of the generic training, testing and
  plotting rules. The target paths come from pure functions in
  `dynvision/workflow/circe_targets.py`. Shared changes:
  - `MODEL_CATEGORIES` and `get_category_values` in `snake_utils.smk`, so a
    `{category}=*` path expands to the model family's own values. Models
    without an entry keep the global values.
  - The `layer_name` and `focus_layer` wildcards accept population names.
  - `config_circe.yaml` is in the list of loaded configs.
  - `project_paths.py`: the local working directory follows `Path.home()`
    (user, 2026-11-13).
  touches: dynvision/configs/config_circe.yaml, dynvision/workflow/snake_circe.smk, dynvision/workflow/circe_targets.py, dynvision/workflow/Snakefile, dynvision/workflow/snake_utils.smk, dynvision/workflow/snake_processing.smk, dynvision/workflow/snake_visualizations.smk, dynvision/project_paths.py, tests/workflow/test_circe_targets.py
  depends: —
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/workflow/test_circe_targets.py -q && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"
  *Done 2026-11-13 (Opus).* `familiar orchestration verify
  docs/development/planning/circe/SPECS.md C4a --class edit --effort medium`
  -> `attempt 2: PASS (exit 0)`. Attempt 1 failed because the command ran
  from the 06_SYSTEM root (fixed: every verify now starts with `cd`).
  `test_circe_targets.py`: 17 passed; full suite: 841 passed. Dry runs with a
  throwaway home exit 0. They request 8, 8, 4 and 5 models × 3 seeds for waves
  1–4 (1,176 / 1,176 / 588 / 735 test jobs). DyRCNN's `rctype` scan still
  requests its 7 values × 3 seeds. The dry runs found that `{category}=*`
  figures took their values from the global category list, which would have
  trained six unwanted CIRCE models; `MODEL_CATEGORIES` fixes it. Not yet run
  on the cluster.

- [ ] **C4 · CIRCE parameters resolve through the config system.**
  - `ModelParams` resolves the CIRCE short names without an "Unknown kwargs"
    warning.
  - The plotting utilities order population names by area, then by layer
    (L4, L2/3, L5/6), and display them as `V1 L2/3` etc.

  A test builds `CIRCE` from a resolved `ModelParams` with the baseline of
  `config_circe.yaml` and one non-baseline value per category, and checks the
  layer ordering. A local dry run of `circe_benchmark` and of `circe_wave` for
  each wave (shared rules: throwaway home) exits 0.
  touches: dynvision/params/model_params.py, dynvision/utils/visualization_utils.py, tests/workflow/test_circe_params.py
  depends: C3, C4a
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/workflow/test_circe_params.py -q && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"

- [ ] **C5 · temporal response measures per population.**
  `dynvision/processing/temporal_metrics.py` computes, from the wide
  `{layer}_response_avg` columns the existing processing writes:
  - **onset latency:** first time at which the evoked response reaches half of
    its peak above the pre-stimulus baseline;
  - **decay time:** time from stimulus offset until the response falls to 1/e
    of its offset value above baseline;
  - **FB effect:** mean response in the second half of the stimulus window,
    full model minus `ffonly`.

  All times are in ms, via `dynvision/processing/time_base.py`. A CLI writes
  one CSV per experiment, with one row per model, seed and population. Tests
  use synthetic exponential responses with known latency and decay.
  touches: dynvision/processing/temporal_metrics.py, tests/processing/test_temporal_metrics.py
  depends: —
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/processing/test_temporal_metrics.py -q

## Phase 2 — budget check and scans (on the cluster)

- [ ] **C6 · benchmark before any scan.**
  `./snakecharm.sh circe_benchmark --config epochs=3` on the cluster: three
  short trainings (seed 9900) of the baseline, `alpha=0.75`, and
  `alpha=1 cbase=16`, batch 192. Record
  minutes per epoch, peak GPU memory and the GPU type. Write the results and
  the estimate of `04-population-sizes.md` §Training budget side by side in
  `docs/development/planning/circe/benchmark.md`. If the baseline projects
  above 12 h per 300 epochs, stop and resize with the user before C8.
  touches: docs/development/planning/circe/benchmark.md
  depends: C4, C4a
  model: user
  verify: manual: benchmark.md lists minutes per epoch, memory and GPU for the three configurations, and the projected hours per run are below 24

- [ ] **C7 · wave 1 trained and tested.**
  `./snakecharm.sh circe_wave --config circe_wave=1`: 8 models × 3 seeds
  (24 runs), each tested on the experiments of `config_circe.yaml`, and the
  figures per category.
  touches: docs/development/planning/circe/runs.md
  depends: C6, C5
  model: user
  verify: manual: runs.md lists the 24 runs with their status, and the wave 1 figures exist for every category

- [ ] **C8 · the dynamics are decided.**
  The discussion of `01-dynamics.md`, using wave 1's `taumode` and `tfb`
  results. The decision goes into `decisions.md`. The CIRCE defaults change if
  the decision differs from the slide's setting.
  touches: docs/development/planning/circe/decisions.md, docs/development/planning/circe/01-dynamics.md, dynvision/models/circe.py, dynvision/configs/config_circe.yaml
  depends: C7
  model: user
  verify: manual: decisions.md has a dynamics entry, and CIRCE's defaults and config_circe.yaml's baseline for taumode and tfb match it

- [ ] **C9 · waves 2, 3 and 4 trained and tested.**
  `circe_wave` with `circe_wave=2`, `3` and `4`, after C8's defaults are in
  `config_circe.yaml`. Wave 2: recurrence per layer and `lgninf`. Wave 3:
  sizes. Wave 4: activity loss and presentation pattern.
  touches: docs/development/planning/circe/runs.md
  depends: C8
  model: user
  verify: manual: runs.md lists every run of waves 2-4 with its status, and their figures exist for every category

## Phase 3 — results and documentation

- [ ] **C10 · the comparison, written up.**
  `docs/development/planning/circe/results.md`: per category, behavior and
  response measures (`06-variants.md` §What is compared), each with the plot
  it rests on and its cortical reference. A variant that changes a default
  gets an entry in `decisions.md`, and the question file it settles is
  updated. Interpretations are labeled as such.
  touches: docs/development/planning/circe/results.md, docs/development/planning/circe/decisions.md, docs/development/planning/circe/0*.md
  depends: C7, C9
  model: claude-opus-5-5
  verify: manual: results.md covers every category of 06-variants.md with a figure and a cortical reference per measure, and decisions.md records each default change

- [ ] **C11 · user documentation.**
  A reference page for CIRCE in `docs/reference/`: architecture, sizes,
  variants, the degrees-per-pixel assumption, and links to the planning
  folder. Add it to the mkdocs navigation. A `CHANGELOG.md` entry under
  Unreleased.
  touches: docs/reference/circe.md, docs/mkdocs.yml, CHANGELOG.md
  depends: C4
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m mkdocs build --strict -f docs/mkdocs.yml -d /tmp/circe-site

## Goldfish findings — 2026-11-13, answered, fixes awaiting approval

A fresh claude-haiku-5-5 child read the open items. Its report is
`2026-11-13-goldfish.md`. Each row has one answer: FIX (the edit), CONTEST
(the proof), ESCALATE (the user decides) or DECLINE. The session checked
findings 7, 12, 15 and 25 against the code; they hold as stated, with the
correction noted at 15.

| # | Item | Sev. | Answer |
|---|---|---|---|
| 19, 20 | C3 | blocking | **ESCALATE.** What `nlmode=path` means is the slide's intent. Proposal: the slide literally. Every path is conv + ReLU, all paths add (`fbint` is ignored), and populations get no own rectification. Their sums of ReLU outputs stay non-negative. |
| 1, 5 | C1 | blocking | FIX: commit the three pinned tables as a test fixture under `tests/models/data/circe/` (with their source commit). The test imports the two scripts by path (`importlib`), not as a package. |
| 2 | C1 | blocking | FIX: constants are floats in millions of neurons, unrounded, as printed by `population_estimates.py` with `v1_l4c`. Names: `NEURONS[area][layer]`. |
| 3 | C1 | should-fix | FIX: `circe_channels` returns `dict[str, PopulationSize]`, keyed by population name. `PopulationSize` is a frozen dataclass with fields `channels` and `grid`. |
| 4 | C1 | should-fix | FIX: nearest square (`scale_estimates.nearest_square`), minimum 4. |
| 6 | C1 | should-fix | FIX: grids by `scale_estimates.grids` (ceil). `population_estimates.grid` floors, but only feeds that script's own printout; the item cites `scale_estimates`. |
| 7, 8 | C2 | blocking | FIX: each population's own `RecurrentConnectedConv2d` convolution is its main input path: path 1 for L4 (V1: 7×7 stride 2 from the image, then maxpool 2), path 2 for L2/3 (3×3, then the maxpool 2 as a `pool_*` step), path 3 for L5/6 (1×1). Paths 4–7 are `Feedback`/`Skip`. The 5.8 M count already includes paths 1–3. |
| 9 | C2 | blocking | FIX: `recurrence_target="output"` for every population, no `mid_channels`. |
| 10 | C2 | blocking | FIX: pass `recurrence_kernel_size` explicitly: 5 for `localdepthwise`, 3 for `full`, `depthpointwise` and `pointdepthwise`. `local` and `self` ignore it. |
| 11 | C2 | blocking | FIX: recurrences read at `t_recurrence` (`trc`, 6 ms). Path 4 reads L5/6 at `delay_index=1` (the previous step). FB paths 5 and 6 read at `t_feedback`. The skip reads at `t_skip` (0 ms, `+1` as in `ConnectionBase`). |
| 12 | C2 | blocking | FIX: `ConnectionBase` gains an optional `upsample_size: tuple[int, int]`, default `None`. When set, it builds `nn.Upsample(size=...)` at construction. No `auto_adapt`. Touches `layer_connections.py`, which moves into C2. |
| 13 | C2 | should-fix | FIX: the skip passes `stride=2, scale_factor=1`. |
| 14 | C2 | blocking | FIX: paths 1–3 use the `RecurrentConnectedConv2d` default init. Paths 4–6 use the `ConnectionBase` default. The skip's weights are multiplied by 1/30 (V1→V4) or 1/10 (V2→IT) after the `ConnectionBase` init. |
| 15 | C2 | blocking | FIX, with a correction: the factors already live in `configs/config_defaults.yaml:211` (`recurrence` ×0.2, `feedback` ×0.5), matched as substrings of parameter names. The ModelParams fallback (`recurrent`) applies only when the config is empty. The item will name modules exactly: `addfeedback_{population}` for paths 4–6, each population having at most one, and `addskip_{population}` for path 7. Recurrences sit in `{population}.recurrence`. |
| 16 | C2 | should-fix | FIX: `CIRCE(DyRCNN)`. It inherits the delay setup, `setup()`'s loop over `addfeedback_*`/`addskip_*` (compatible with the names above), and `reset()`. It overrides `_define_architecture` and `_forward`. |
| 17 | C2 | should-fix | FIX: the readout is DyRCNN's: `AdaptiveAvgPool2d(1)`, flatten, `Linear(IT_L23 channels, n_classes)`. |
| 18 | C2 | should-fix | FIX: "zero" covers weights and biases of paths 4–6 and of every recurrence. |
| 21 | C3 | should-fix | FIX: with 7/8, paths 1–3 get the ReLU of `path` mode as a `nonlin_{population}`-style step inside CIRCE's `_forward`, not via `ConnectionBase`. `nonlinearity` on `ConnectionBase` is validated as a callable or `None`. |
| 22 | C3 | blocking | FIX: `lgninf` is 7×7 stride 2, then maxpool 4, giving 28×28 = V1 L5/6. Out channels = V1 L5/6 channels. Module `addlgn_V1_L56`. |
| 23 | C3 | blocking | FIX: the skip's stride is source grid / target grid: 2 for `l4`, 4 for `l23`. With padding, V2 L2/3 at 14 gives 4 = IT L2/3. |
| 24 | C3 | nit | FIX: `mul` → `"multiplicative"`, `add` → `"additive"`. |
| 25 | C4 | blocking | FIX: add `"bio"` to the `recurrence_type` Literal in `model_params.py`, documented as CIRCE's per-layer mode. `rctype` keeps mapping to `recurrence_type`. Moves into C3, which needs it to build from config. |
| 26 | C4 | should-fix | FIX: add `"CIRCE"` to `valid_models`. |
| 27 | C4 | should-fix | FIX: the test asserts that `filter_kwargs` returns no unknown keys, not a log record. |
| 28 | C4 | should-fix | FIX: ordering and display names go into `config_visualization.yaml` (`ordering.layers`, `naming`). Code changes only if `order_layers` cannot express it. Add the file to `touches`. |
| 29 | C4 | should-fix | FIX: verify adds the dry runs (`circe_benchmark`, `circe_wave` 1–4 with the throwaway home). |
| 30, 31, 32 | C5 | blocking | FIX: the session reads `process_single_test.py`'s output columns and writes the windows, the pairing (`ffonly` column of `responseffonly`), the CLI (`python -m dynvision.processing.temporal_metrics --data <test_data.csv>... --output <csv>`), the CSV columns and the `dt` source (`time_base.ensure_time_base`) into the item before dispatch. |
| 33 | C5 | nit | DECLINE: `peak_time` is argmax on tensors; the measures need thresholds on data frames. |
| 34 | C6 | blocking | FIX: one gate. The verify passes when the baseline projects at or below 12 h per 300 epochs and every configuration fits in the GPU's memory at batch 192. |
| 35 | C10 | should-fix | FIX: `depends: C5, C7, C9`. |
| 36 | C11 | should-fix | FIX: the page names files outside `docs/` as code paths, not links. |
| 37 | C11 | nit | FIX: `Reference` has no models section; add `CIRCE Model: reference/circe.md` after `Integration Strategies`. |
| 38 | — | nit | FIX: architecture.md: `DataBuffer` is in `base/storage.py`. |
| 39 | — | nit | FIX: 04 says the code pads non-square counts with a warning; CIRCE picks squares so no channel is duplicated. |
