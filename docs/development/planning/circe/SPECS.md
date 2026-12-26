# CIRCE — SPECS

The reasoning and the user's decisions are in this folder: `architecture.md`
(the baseline), `decisions.md`, and the question files `01`–`07`. The work
tracks and their order are in `tracks.md`; the scientific record is
`progress.md` with its `log/`. This file is the checklist. Paths are relative
to the repository root.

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
- **Every item that produces a scientific result writes a log entry**
  `log/<id>.md` (date in its heading) with the sections of `progress.md`
  §How this record is kept. The name carries no date, so that parallel items
  never share a `touches` glob. Research items keep their sources in their own file, in the
  table format of `references.md`. The orchestrating session, not the worker,
  updates `progress.md` and `tracks.md` when it ticks an item.
- **Track of each item:** M (model), F (feedback), N (nonlinearity), S (scan
  design), B (measures), E (empirical targets); see `tracks.md`.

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
  - `nlmode`: `pop`, `path`, `relay` (`07-column-nonlinearities.md`).
    - `pop`: as C2.
    - `path`: every path (1–7, and `lgninf`) is conv followed by ReLU. Paths
      4–7 get it through an optional `nonlinearity` argument on
      `ConnectionBase`, default `None`, with no change for existing models.
    - `relay`: paths 4, 5 and 6 compute $\mathrm{ReLU}(W^+ * r) -
      \mathrm{ReLU}(W^- * r)$ with two convolutions of the same shape. For
      path 5 the difference is the $h$ of the gain. The modules keep their
      `addfeedback_` names, so the learning-rate group applies.
    - In every mode, each population keeps its own nonlinearity, and `fbint`
      applies to path 5 (07 §Answers to findings 19 and 20).
  - `fbint`: `mul`, `add`.
  - `supralin`: `1`, `2`. With `2`, DynVision's `SupraLinearity` (n = 2,
    default k) follows each population's ReLU, as in DyRCNN; `1` is the ReLU
    alone.
  - `taumode`: `l4`, `all`, `l4l56`. The Euler step goes into the listed
    populations; the others use `tau = dt`.
  - `rcsup`, `rcgran`, `rcinf`: the recurrence type per layer.
  - `rctype`: `bio` uses the three per-layer types; any DynVision recurrence
    type (`full`, `self`, `none`, …) applies to all 12 populations.
  - `lgninf`: `false`, `true`. When true, a 7×7 stride-2 conv plus pool from
    the image is added into `V1_L56`.
  - `alpha`, `cbase`.

  The test builds and runs a 64 px forward for every value of every category,
  and asserts that each value changes the module structure or the output. It
  also asserts that with `nlmode=path, fbint=mul` the gain of path 5 is at
  least 1 everywhere, and that `relay` doubles the weights of paths 4–6. The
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

- [ ] **C5 · temporal response measures per population (Track B).**
  Rewritten 2026-12-26 on the metrics pipeline merged from
  `fix/temporal-units`; it supersedes review findings 30–32. New metrics in
  `_trace_metrics` of `dynvision/visualization/plot_dynamics.py`, listed in
  `ONSET_METRICS`, so that `calculate_metrics` computes each one per
  (category, seed, parameter value) from the sample-averaged trace and
  `metric_summary` reports the spread over seeds and samples:
  - **`onset_latency`:** time from stimulus onset (defined as for
    `peak_time`: `time_ms - dt` of the first stimulus sample) until the evoked
    response (`subtract_prestimulus_level`) first reaches half its peak,
    interpolated linearly between samples.
  - **`decay_time`:** time from stimulus offset (the `time_ms` of the last
    stimulus sample) until the evoked response first falls to 1/e of its
    value there. It raises `ValueError` (left empty with the existing warning)
    when the value at offset is not positive or the response does not fall
    that far within the trace. It is the model's analog of the intrinsic
    timescale (`progress.md`, I31).
  - **`late_response`:** mean evoked response over the second half of the
    stimulus samples.

  `dynvision/processing/temporal_metrics.py` adds:
  - `fb_effect(table)`: from a `metric_table` of `late_response` with
    parameter `ffonly`, the value at `false` minus the value at `true`, per
    category value and seed.
  - A CLI, `python -m dynvision.processing.temporal_metrics --data
    <test_data.csv>... --layers <population>... --parameter <column>
    --category <column> --metrics <name>... --output <csv>`, which writes the
    concatenated `tidy_metric_summary` tables.

  Tests: synthetic traces with known onset (a delayed exponential rise) and
  known decay (an exponential fall after offset), at dt = 2 and dt = 1 ms; an
  undefined decay stays empty and warns; `fb_effect` on two synthetic arms.
  The existing tests of `test_dynamics_metrics.py` still pass.
  touches: dynvision/visualization/plot_dynamics.py, dynvision/processing/temporal_metrics.py, tests/processing/test_temporal_metrics.py
  depends: —
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/processing/test_temporal_metrics.py tests/visualization/test_dynamics_metrics.py -q

- [ ] **P1 · CPU pilot harness (Track M).**
  `docs/development/planning/circe/scripts/pilot.py` trains a small CIRCE on a CPU: 96 px input, α = 0.5,
  c₀ = 9 by default, any CIRCE constructor keyword from the command line, a
  fixed number of steps and a seed. It writes one CSV row per logged step:
  - loss and accuracy;
  - gradient norm per parameter group (FF paths 1–3, `recurrence`,
    `addfeedback`, `addskip`) and per weight;
  - per population: mean rate, the fraction of silent units (zero over the
    whole trial) and of runaway units (non-finite or above 1e3).

  `--smoke` runs 3 steps on random input without a dataset. Track F and
  Track N use it. Where the pilots run is the user's ruling: a local
  ImageNette-160 download (about 94 MB, estimate) or the cluster.
  touches: docs/development/planning/circe/scripts/pilot.py
  depends: C3
  model: claude-sonnet-5-5
  needs: ruling
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python docs/development/planning/circe/scripts/pilot.py --smoke --out /tmp/circe-pilot-smoke.csv && test -s /tmp/circe-pilot-smoke.csv

## Tracks F, N, S, B, E — the science before the waves (2026-12-26)

Reasoning and order: `tracks.md`. Every item here writes a log entry.

- [ ] **F1 · reading: training regimes under which feedback learns (Track F).**
  `docs/development/planning/circe/feedback-learning.md`: in recurrent and feedback CNN models of vision,
  which tasks, losses, delays and initializations make FB weights matter,
  with the effect sizes the papers report. It covers at least: occlusion and
  clutter; noise; images that IT solves late; a loss on every step vs. on late
  steps; auxiliary or reconstruction losses; FB initialization. Each claim is
  cited and labeled as in `README.md` §Format, with a sources table in the
  format of `references.md`. It ends with a ranked list of interventions for
  CIRCE. Each has a cost (code, GPU time) and the measure that would show it
  works. Hypothesis H2 and ideas I28, I29.
  touches: docs/development/planning/circe/feedback-learning.md, docs/development/planning/circe/log/F1.md
  depends: —
  model: claude-opus-5-5
  verify: manual: feedback-learning.md ranks at least three interventions, each with sources whose check status is stated, a cost and a success measure; log/F1.md exists

- [ ] **F2 · gradient probe of the feedback paths (Track F).**
  `docs/development/planning/circe/scripts/gradient_probe.py` builds the baseline CIRCE at 224 px. It
  measures the gradient norm per weight for each path (1–7) and each
  recurrence, averaged over 10 random-input batches, at initialization. It
  does so for `tfb` ∈ {30, 4} × `fbint` ∈ {mul, add}. With a dataset (P1), it
  repeats the measurement after 200 training steps. It also reports which time
  steps carry the loss (the loss reaction window). The log entry gives the
  FB-to-FF ratio per weight and its interpretation, and tests H2.
  `--smoke` runs one configuration at 64 px.
  touches: docs/development/planning/circe/scripts/gradient_probe.py, docs/development/planning/circe/log/F2.md
  depends: C3
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python docs/development/planning/circe/scripts/gradient_probe.py --smoke && test -s docs/development/planning/circe/log/F2.md

- [ ] **F3 · pilot the feedback interventions (Track F).**
  This item runs only if F2 finds the FB gradient per weight more than 10×
  below the FF gradient (threshold: estimate); otherwise its log entry says
  so. It pilots F1's two cheapest interventions on P1, each against the
  baseline over 3 seeds. It measures the FB gradient share and the FB effect
  (C5's `late_response` with and without FB) after training. A proposed
  change to the training protocol goes into the log entry. It goes into
  `decisions.md` only after the user rules.
  touches: docs/development/planning/circe/log/F3.md
  depends: F1, F2, P1, C5
  model: claude-opus-5-5
  verify: manual: log/F3.md compares both interventions with the baseline over 3 seeds, or records that F2 made F3 unnecessary

- [x] **N1 · the nonlinearities of the column (Track N).**
  *Done 2026-12-26 (agent, Opus).* `07-column-nonlinearities.md`: the
  biology by site, the reading of the slide's per-path ReLU, the answers to
  findings 19 and 20, and the plausible designs `pop`, `path`, `relay` and
  `supralin=2`. 16 sources checked against Crossref, 9 abstracts read.

- [ ] **N3 · toy column (Track N).**
  `docs/development/planning/circe/scripts/toy_column.py` models one area as three rate populations on a
  16×16 grid with 8 channels each. It has paths L4 → L2/3 → L5/6 → L4, a
  recurrence per population, and FB into L2/3 from a fixed external source,
  with random weights at C2's initial scales. Euler steps at dt = 2 ms, tau =
  5 ms, per `taumode` (l4, all, l4l56). For each `nlmode` (pop, path, relay)
  × `supralin` (1, 2) × `taumode`, over 20 weight draws, it reports:
  - the fraction of runs that diverge or fall silent within 200 ms;
  - the step response (onset, peak, steady state);
  - summation against input strength: sublinear, linear or supralinear.

  The log entry names the designs that diverge in most draws and tests H4.
  `--smoke` runs one configuration.
  touches: docs/development/planning/circe/scripts/toy_column.py, docs/development/planning/circe/log/N3.md
  depends: —
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python docs/development/planning/circe/scripts/toy_column.py --smoke && test -s docs/development/planning/circe/log/N3.md

- [ ] **N4 · pilots of the nonlinearity designs (Track N).**
  Each wave-2 model (6) trained with P1 over 3 seeds and the same step
  budget. It records final accuracy, the silent and runaway fractions per
  population, the gradient share of paths 4–6, and, once B3 is done, surround
  suppression on the size-tuning stimuli. A design fails at chance
  accuracy, with more than 50% silent units in any population, or with
  divergence. A failed design leaves wave 2 (`config_circe.yaml` and its
  test), with an entry in `decisions.md` that cites the log.
  touches: docs/development/planning/circe/log/N4.md, docs/development/planning/circe/decisions.md, dynvision/configs/config_circe.yaml, tests/workflow/test_circe_targets.py
  depends: C3, P1, N3
  model: claude-opus-5-5
  verify: manual: log/N4.md reports every wave-2 design over 3 seeds, and each removed design has a decisions.md entry

- [ ] **S1 · predictions register (Track S).**
  `docs/development/planning/circe/predictions.md` covers every non-baseline value of every wave (06
  §Variant table). For each, it gives the expected direction (up, down,
  none) of each measure in 06 §What is compared, its basis (a citation, a
  manuscript result, or a labeled inference), and the result that would
  change the default or refute one of H1–H6. Numbers come from E1 where they
  exist. It is committed before wave 1 starts. Later edits are appended with
  their date and never overwrite a row.
  touches: docs/development/planning/circe/predictions.md
  depends: —
  model: claude-opus-5-5
  verify: manual: predictions.md has a row per non-baseline value of waves 1-5, each with direction, basis and decision rule per measure

- [ ] **S2 · seeds per wave (Track S).**
  From B2's seed SD per measure and S1's smallest difference that matters,
  it computes the seeds each wave needs (two-sided, α = 0.05, power 0.8, with
  the method stated). If a wave needs more than 3 seeds, 06 says so and the
  wave's seeds change before it runs.
  touches: docs/development/planning/circe/log/S2.md, docs/development/planning/circe/06-variants.md
  depends: B2, S1
  model: claude-opus-5-5
  verify: manual: log/S2.md lists per wave the detectable difference and the seed count, and 06 states the seed count per wave

- [x] **S3 · waves restructured (Track S).**
  *Done 2026-12-26 (agent, Opus; user: "as Track D proposes").* Waves 1
  dynamics and laminar recurrence (13 models), 2 nonlinearity (6), 3 input
  routing (3), 4 sizes (4), 5 protocol (5). `test_circe_targets.py`: 21
  passed. Dry runs of `circe_wave` 1–5 exit 0 with 39, 18, 9, 12 and 15
  training runs.

- [ ] **B2 · calibrate the measures on DyRCNNx8 (Track B).**
  `docs/development/planning/circe/scripts/calibrate_dyrcnn.py` applies C5's metrics, plus
  `peak_ratio`, `summed_response` and `peak_time`, to the per-seed
  `test_data.csv` files of DyRCNNx8 in
  `~/01_PROJECTS/Modeling_Dynamical_Vision/reports/{response,duration,contrast,interval}/`.
  For each measure and area the log entry reports:
  - the mean, the SD over seeds and the SD over samples;
  - whether onset latency orders V1 < V2 < V4 < IT;
  - the differences between the `rctype` and `rctarget` variants the
    manuscript scanned, in units of seed SD.
  touches: docs/development/planning/circe/scripts/calibrate_dyrcnn.py, docs/development/planning/circe/log/B2.md
  depends: C5
  model: claude-sonnet-5-5
  verify: manual: log/B2.md has the table per measure and area, the latency ordering, and the variant differences in seed SD

- [ ] **B3 · size-tuning and long feedback experiments (Track B).**
  - **`sizetuning` and `sizetuningffonly`:** ImageNette images seen
    through a centered circular aperture, with mean gray outside. The
    parameter is the radius: 8 values from 0.05 to 1 of the image half-width.
    `tintro` 10, `tstim` 60, `tidle` 30 ms. The data loader is a new
    `StimulusAperture` in `dynvision/data/dataloader.py`, modeled on
    `StimulusContrast`.
  - **`response_resolution: center`:** a new option in
    `dynvision/base/storage.py`. It stores the mean over the central
    ⌈g/4⌉ × ⌈g/4⌉ grid positions of each population (g is its grid size).
    Size tuning needs the center units: the mean over all units grows with
    the aperture.
  - **`feedbackeffect`:** `StimulusDuration` with `tseq` 120, `tintro` 10,
    `tstim` 80, `tidle` 30 ms, and parameter `ffonly` ∈ {true, false}. It
    replaces `responseffonly` (8 ms, shorter than `tfb`) in
    `config_circe.yaml`.

  All three are added to `config_circe.yaml` `experiments` and `plots`. Tests
  cover the aperture mask at two radii, the center reduction on a known
  tensor, and the CIRCE target counts.
  touches: dynvision/data/dataloader.py, dynvision/base/storage.py, dynvision/configs/config_experiments.yaml, dynvision/configs/config_circe.yaml, tests/data/test_stimulus_aperture.py, tests/base/test_center_resolution.py, tests/workflow/test_circe_targets.py
  depends: —
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/data/test_stimulus_aperture.py tests/base/test_center_resolution.py tests/workflow/test_circe_targets.py -q && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"

- [ ] **E1 · quantitative targets (Track E).**
  `docs/development/planning/circe/targets.md` gives numbers, with sources, for each measure in 06 §What
  is compared and B3:
  - onset latency per area and per V1 layer;
  - decay and intrinsic timescales per area;
  - FB effect size;
  - surround suppression per layer;
  - the values of Groen et al. (2022).

  Each number states the species, recording method, stimulus and its
  conversion to model ms. A section gives the tau anchors per area that C8
  needs (01 §Open points). Claims are labeled as in `README.md` §Format, with
  a sources table in the format of `references.md`.
  touches: docs/development/planning/circe/targets.md, docs/development/planning/circe/log/E1.md
  depends: —
  model: claude-opus-5-5
  verify: manual: targets.md has a number with source, species, method and ms conversion for every measure of 06 and B3, and a tau section

- [ ] **E2 · open laminar datasets (Track E).**
  `docs/development/planning/circe/datasets.md` lists open recordings from macaque V1 and V4 with laminar
  resolution. For each: the stimuli, the time resolution, the access and
  license, the size, and whether a time-resolved, layer-resolved comparison
  with CIRCE's populations is feasible. It ends with a recommendation:
  which dataset, if any, and what CIRCE would need to be compared with it.
  touches: docs/development/planning/circe/datasets.md, docs/development/planning/circe/log/E2.md
  depends: —
  model: claude-opus-5-5
  verify: manual: datasets.md lists candidates with stimuli, access and feasibility, and ends with a recommendation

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
  `./snakecharm.sh circe_wave --config circe_wave=1`: 13 models × the seeds
  of S2 (39 runs at 3 seeds). Each is tested on the experiments of
  `config_circe.yaml`, B3's included, with the figures per category.
  `predictions.md` (S1) is committed before the wave starts.
  touches: docs/development/planning/circe/runs.md
  depends: C6, C5, B3, F2, S1, S2
  model: user
  verify: manual: runs.md lists every wave-1 run with its status, and the wave 1 figures exist for every category

- [ ] **C7b · wave 2 (nonlinearity designs) trained and tested.**
  `./snakecharm.sh circe_wave --config circe_wave=2`, with the designs that
  survived N4.
  touches: docs/development/planning/circe/runs.md
  depends: C6, C5, B3, N4, S1, S2
  model: user
  verify: manual: runs.md lists every wave-2 run with its status, and the wave 2 figures exist for every category

- [ ] **C8 · the dynamics are decided.**
  The discussion of `01-dynamics.md`, using wave 1's `taumode` and `tfb`
  results and E1's tau anchors. The decision goes into `decisions.md`. The
  CIRCE defaults change if the decision differs from the slide's setting. If
  `taumode` or `tfb` changes, the laminar ablations (`rcsup=none`,
  `rcgran=none`, `rcinf=none`, and both off) are retrained under the new
  defaults (progress.md, I40).
  touches: docs/development/planning/circe/decisions.md, docs/development/planning/circe/01-dynamics.md, dynvision/models/circe.py, dynvision/configs/config_circe.yaml
  depends: C7
  model: user
  verify: manual: decisions.md has a dynamics entry, and CIRCE's defaults and config_circe.yaml's baseline for taumode and tfb match it

- [ ] **C9 · waves 3, 4 and 5 trained and tested.**
  `circe_wave` with `circe_wave=3`, `4` and `5`. They run on the slide's
  dynamics and do not wait for C8 (user, 2026-12-26). Wave 3: input routing.
  Wave 4: sizes. Wave 5: activity loss and presentation pattern.
  touches: docs/development/planning/circe/runs.md
  depends: C6, C5, S1, S2
  model: user
  verify: manual: runs.md lists every run of waves 3-5 with its status, and their figures exist for every category

## Phase 3 — results and documentation

- [ ] **C10 · the comparison, written up.**
  `docs/development/planning/circe/results.md`: per category, behavior and
  response measures (`06-variants.md` §What is compared), each with the plot
  it rests on and its cortical reference, against `predictions.md` and the
  numbers of `targets.md`. Each hypothesis H1–H6 and each idea tested gets its
  status in `progress.md`. A variant that changes a default
  gets an entry in `decisions.md`, and the question file it settles is
  updated. Interpretations are labeled as such.
  touches: docs/development/planning/circe/results.md, docs/development/planning/circe/decisions.md, docs/development/planning/circe/0*.md
  depends: C5, C7, C7b, C8, C9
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

## Goldfish findings — 2026-11-13, answered; FIX rows await approval

A fresh claude-haiku-5-5 child read the open items. Its report is
`2026-11-13-goldfish.md`. Each row has one answer: FIX (the edit), CONTEST
(the proof), ESCALATE (the user decides) or DECLINE. The session checked
findings 7, 12, 15 and 25 against the code; they hold as stated, with the
correction noted at 15.

| # | Item | Sev. | Answer |
|---|---|---|---|
| 19, 20 | C3 | blocking | **DECIDED 2026-12-26 by the biological analogy** (`07-column-nonlinearities.md`). Every population keeps its nonlinearity; `fbint` applies in every `nlmode`; slide 1/6 exactly is the combo `nlmode=path, fbint=add`; `relay` and `supralin` join wave 2. C3 updated. |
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
| 30, 31, 32 | C5 | blocking | SUPERSEDED 2026-12-26 by the rewrite of C5 on the merged metrics pipeline. Earlier answer: FIX: the session reads `process_single_test.py`'s output columns and writes the windows, the pairing (`ffonly` column of `responseffonly`), the CLI (`python -m dynvision.processing.temporal_metrics --data <test_data.csv>... --output <csv>`), the CSV columns and the `dt` source (`time_base.ensure_time_base`) into the item before dispatch. |
| 33 | C5 | nit | DECLINE: `peak_time` is argmax on tensors; the measures need thresholds on data frames. |
| 34 | C6 | blocking | FIX: one gate. The verify passes when the baseline projects at or below 12 h per 300 epochs and every configuration fits in the GPU's memory at batch 192. |
| 35 | C10 | should-fix | DONE 2026-12-26: `depends: C5, C7, C7b, C8, C9`. |
| 36 | C11 | should-fix | FIX: the page names files outside `docs/` as code paths, not links. |
| 37 | C11 | nit | FIX: `Reference` has no models section; add `CIRCE Model: reference/circe.md` after `Integration Strategies`. |
| 38 | — | nit | FIX: architecture.md: `DataBuffer` is in `base/storage.py`. |
| 39 | — | nit | FIX: 04 says the code pads non-square counts with a warning; CIRCE picks squares so no channel is duplicated. |
