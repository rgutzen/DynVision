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
- **Where work runs** (user, 2026-12-26): on this machine when it is cheap
  enough, so it needs no manual step on the cluster; on the cluster when it
  needs more compute, time or resources. The thresholds (agent, 2026-12-26):
  a job runs locally if it needs no GPU, takes at most 2 h of wall time, its
  item at most 12 h in total, and at most 32 GB of memory (this machine: 24
  cores, 61 GB, no GPU). Anything above that is a `model: user` item that the
  user starts on the cluster.
  - Local: C1–C5, C11, P1, F1–F3, N3, N4, S1, S2, B2, B3, E1, E2, and the
    analyses C8 and C10.
  - Cluster: C6 (GPU timing is its purpose), C7, C7b, C9.
- **Local pilot data:** ImageNette-160 (fast.ai `imagenette2-160.tgz`,
  sha256 `64d0c485…db02fe5`) is extracted in this worktree under
  `data/raw/imagenette2-160/{train,val}` (9,469 and 3,925 images, 10 classes;
  `/data/` is gitignored). Scripts take the path as an argument.
- **Every item that produces a scientific result writes a log entry**
  `log/<id>.md` (date in its heading) with the sections of `progress.md`
  §How this record is kept. The name carries no date, so that parallel items
  never share a `touches` glob. Research items keep their sources in their own file, in the
  table format of `references.md`. The orchestrating session, not the worker,
  updates `progress.md` and `tracks.md` when it ticks an item.
- **Track of each item:** M (model), F (feedback), N (nonlinearity), S (scan
  design), B (measures), E (empirical targets), D (excitatory–inhibitory
  separation); see `tracks.md`.

## Phase 1 — the model

- [x] **C1 · population sizes in code.**
  Fixes decided 2026-12-26 (rows 1–6, `2026-12-26-fix-decisions.md`) are
  part of this text.
  - **Constants:** `dynvision/models/circe_sizes.py` holds
    `NEURONS: dict[str, dict[str, float]]`, read as `NEURONS[area][layer]`,
    with areas `V1, V2, V4, IT` and layers `L23, L4, L56`, in millions of
    neurons per hemisphere. The values are the full-precision floats of
    `scale_estimates.v1_l4c(population_estimates.neuron_counts(DATA_DIR))`
    (V1 layer 4C as L4), written with `repr`. The docstring cites the sources
    and `population_estimates.COMMIT`. The printout of
    `population_estimates.py` is not the source: it rounds to 0.1 M and does
    not apply `v1_l4c`.
  - **Channels:** `circe_channels(alpha, cbase, v1_grid)` returns
    `dict[str, PopulationSize]`, keyed by population name. `PopulationSize` is
    a frozen dataclass with the fields `channels` and `grid`. Channels follow
    `04-population-sizes.md` §Channels. Populations with a
    `local`/`localdepthwise` recurrence get the nearest square, at least 4
    (`scale_estimates.nearest_square`). Grids follow `scale_estimates.grids`
    (ceil).
  - **Tests:**
    - `circe_channels(0.6, 25, 56)` equals the table in `architecture.md`
      §Sizes.
    - For α ∈ {0.5, 0.75, 1.0} it equals
      `scale_estimates.channels(NEURONS, scale_estimates.grids(56), alpha, 25)`.
      The test puts `docs/development/planning/circe/scripts` on `sys.path`
      (`monkeypatch.syspath_prepend`) and imports both scripts, because
      `scale_estimates` imports its sibling at top level.
    - `test_neurons_match_tables` runs only when the environment variable
      `CIRCE_MAM_DATA` names a folder with the three tables
      (`population_estimates.py <dir> --fetch`); otherwise it skips. It
      asserts that `NEURONS` equals `v1_l4c(neuron_counts(dir))` within a
      relative 1e-12. The tables are not committed, because their license is
      unchecked.
  touches: dynvision/models/circe_sizes.py, tests/models/test_circe_sizes.py
  depends: —
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python docs/development/planning/circe/scripts/population_estimates.py /tmp/circe-mam --fetch > /dev/null && CIRCE_MAM_DATA=/tmp/circe-mam ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/models/test_circe_sizes.py -q
  *Done 2026-12-26 (claude-sonnet-5-5 child; reviewed by the orchestrating
  session, black applied).* `familiar orchestration verify … C1 --class edit
  --effort medium` -> `attempt 1: PASS (exit 0)`, `12 passed`. Flagged by the
  child: every population gets a square channel count, also under the
  `rc*=none` variants, because `circe_channels` has no recurrence argument;
  harmless, revisit in C3 if unrounded counts are wanted.

- [x] **C2 · the CIRCE model, baseline wiring.**
  `dynvision/models/circe.py`, class `CIRCE(DyRCNN)`, exported by
  `dynvision/models/__init__.py`. It implements `architecture.md` exactly.
  Fixes decided 2026-12-26 (rows 7–18 and the cross-cutting concerns,
  `2026-12-26-fix-decisions.md`) and D1's hooks for a later E/I separation
  (`log/D1.md`) are part of this text.
  - **Populations:** 12, each a `RecurrentConnectedConv2d` (RCC) with its
    own history buffer, `recurrence_target="output"` and no `mid_channels`.
    The recurrence is `localdepthwise` for L2/3 and L5/6 and `local` for L4.
    `recurrence_kernel_size` is passed explicitly: 5 for `localdepthwise`; 3
    for `full`, `depthpointwise` and `pointdepthwise` (`local` and `self`
    ignore it).
  - **Paths 1–3 are each population's own RCC convolution**, stride 1 unless
    stated:
    - L4 = path 1. In V1: 7×7 stride 2 from the image, with
      `mid_modules=nn.MaxPool2d(2, ceil_mode=True)`. In V2–IT: 3×3 from L2/3
      of the area below.
    - L2/3 = path 2: 3×3 on the L4 grid, with
      `mid_modules=nn.MaxPool2d(2, ceil_mode=True)`.
    - L5/6 = path 3: 1×1.
    - `forward_feedforward` applies `mid_modules` after the conv and before
      the recurrence, so recurrence and history run on the population's grid.
      The RCC sizes its recurrence with `_calculate_feedforward_output_dims`,
      which ignores `mid_modules`. So pass `dim_y`/`dim_x` such that it
      returns the population's grid: twice the grid for V1 L4, the own grid
      for L2/3, the conv input grid for the others.
    - The 5.8 M parameter estimate includes paths 1–3.
  - **Grid from the input:** `v1_grid = ceil(ceil(H/2)/2)` for an input of
    height H (stem stride 2, then pool 2 with `ceil_mode`), passed to
    `circe_channels`.
  - **Paths 4–7** use `Feedback`/`Skip` with `force_conv=True`.
    - `ConnectionBase` gains `upsample_size: tuple[int, int] | None`,
      default `None`. When set, it builds `nn.Upsample(size=...)` at
      construction, without `auto_adapt`. Paths 4–6 upsample to the target's
      grid size.
    - The skip passes `stride=2, scale_factor=1`.
  - **Integration, in one method and one order:** the RCC output (paths 1–3
    and the recurrence), plus every additive path, times the gain of path 5
    where there is one ($x(1+\tanh h)$, `multiplicative`), then the Euler
    step, then the rectification. This is the order of DyRCNN's
    `layer_operations`. A later inhibitory term joins the additive paths
    (D1).
  - **Delays are buffer indices:** index k reads k steps back from the
    newest stored state. Pass `delay_index`, never `t_connection`, because
    `ConnectionBase` adds +1 to `t_connection`.
    - Recurrences: `t_recurrence=self.t_recurrence` (`trc`, 6 ms = 3 steps).
    - Path 4: `delay_index=1`.
    - Paths 5 and 6: `delay_index=self.delay_index_feedback` from
      `DyRCNN._set_connection_delay_indices` (t_feedback/dt).
    - Skip: `delay_index=self.delay_index_skip` (t_skip/dt + 1).
    - Every RCC gets `history_length=self.history_length`, and CIRCE passes
      `feedback=True, skip=True` to `super().__init__`. Otherwise the RCC
      history defaults to max(t_recurrence, t_feedforward), and a 15-step FB
      read returns `None` without an error.
  - **Initialization**, all of it in `CIRCE._init_parameters` after
    `super()._init_parameters()`, because `TemporalBase` re-initializes
    every child after `_define_architecture`:
    - Paths 1–3 keep the RCC init (`kaiming_normal_`, ReLU gain, bias 0).
    - Every recurrence is initialized by CIRCE itself: each of its
      convolutions (for `localdepthwise` both `local_conv.conv` and
      `patchy_conv`; for `local` its `conv`) gets U(±`max_weight_init`),
      DyRCNN's default 0.001 (corrected in review; 0.05 is
      `RecurrenceBase`'s default), and bias 0. Reason: `LocalSeparableConnection`
      has no `_init_parameters`, and `RecurrentConnectedConv2d._init_parameters`
      swallows the error (`recurrence.py:1002–1005`), so its sheet
      convolution keeps PyTorch's default init with non-zero biases; the
      `local` type also keeps its default bias (found by N3, checked by the
      orchestrating session). A test asserts the bounds and the zero
      biases.
    - Paths 4–6 keep the `ConnectionBase` init (truncated normal, std 0.001,
      bias 0).
    - The skip is drawn from normal(0, f·√(2/fan_in₁)), bias 0, where fan_in₁
      = in_channels × 9 of path 1 into the area the skip enters (`V4_L4`,
      `IT_L4`), and f = 1/30 (V1 → V4) or 1/10 (V2 → IT).
    - Every weight that CIRCE initializes goes through one helper,
      `_init_weight(conv, init_fn)`. It writes to
      `conv.parametrizations.weight.original` when
      `torch.nn.utils.parametrize.is_parametrized(conv, "weight")`, and to
      `conv.weight` otherwise. Reason: an in-place init of a parametrized
      `conv.weight` is lost without an error (checked by D1, re-checked by
      the orchestrating session).
    - Paths 4–7 are built by one method, `_make_path(...)`, which passes an
      optional `parametrization` to `ConnectionBase`.
  - **One rectification per population**, after integration. The Euler step
    at L4 only (`taumode=l4`, the slide's default).
  - **Population table and its own `_forward`.** `_define_architecture`
    fills `self.populations`, an ordered dict from population name to a spec
    with the fields `module` (the RCC), `inputs` (names of the additive path
    modules into it), `gain` (the name of the gain path, or `None`), `tstep`
    (the `EulerStep`, or `None`) and `record` (bool). `_forward` iterates the
    table in the per-step order L4, L2/3, L5/6 per area, and names no
    population. It records responses per population name. `feedforward_only`
    skips recurrences and paths 4–6. Idle steps and null input behave as in
    `TemporalBase.forward`. Reason: a later inhibitory population is one more
    entry (D1).
  - **Base class:** CIRCE inherits `_set_connection_delay_indices`, the
    aliases and `setup()` from `DyRCNN`. It overrides `_define_architecture`,
    `_forward`, `_init_parameters` and `reset()`; `reset` resets each
    population and each `EulerStep`, as `DyRCNNx4.reset` does. It passes
    `recurrence_type="bio"`, `feedback=True`, `skip=True` to
    `super().__init__`.
  - **Readout:** `AdaptiveAvgPool2d(1)`, flatten, `Linear(IT_L23 channels,
    n_classes)`, as in DyRCNN.
  - **Names and learning-rate groups:** paths 4–6 are `addfeedback_{population}`
    (each population receives at most one), the skip is
    `addskip_{population}`, recurrences sit in `{population}.recurrence`. The
    factors come from `configs/config_defaults.yaml` (`recurrence` ×0.2,
    `feedback` ×0.5), matched as substrings of parameter names.
  - `shuffle_presentation_pattern` defaults to true, as in DyRCNN.

  Tests in `tests/models/test_circe.py`:
  - Shapes, and the 12 response keys plus the classifier.
  - Parameter count within ±15% of 5.8 M at α = 0.6, c₀ = 25, 224 px.
  - Every recurrence's sheet dims equal `circe_channels(...)[name].grid`.
  - The population table lists the 12 populations in the per-step order, and
    each population's inputs match the path table of `architecture.md`.
  - `_init_weight` changes the original of a parametrized convolution.
  - FB reaches V1 only from step `t_feedback/dt` on.
  - The skip's std divided by path 1's std is within ±20% of f.
  - With `feedforward_only`, the output equals that of a model whose FB and
    recurrent weights and biases are zero. The weights are copied with
    `load_state_dict(strict=False)`, because without recurrence the RCC
    builds no recurrence module.

  New `tests/model_components/test_layer_connections.py` (none exists yet):
  `upsample_size` gives the target grid, including 4 → 7.
  touches: dynvision/models/circe.py, dynvision/models/__init__.py, dynvision/model_components/layer_connections.py, tests/models/test_circe.py, tests/model_components/test_layer_connections.py
  depends: C1, D1
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/models/test_circe.py tests/model_components/test_layer_connections.py -q && XDG_CACHE_HOME=/tmp/circe-xdgcache ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"
  *Done 2026-12-26 (claude-opus-5-5 child; reviewed and corrected by the
  orchestrating session).* `familiar orchestration verify … C2 --class edit
  --effort high` -> `attempt 1: PASS (exit 0)`, `986 passed`. 5,798,951
  parameters at 224 px. Corrections in review: the recurrence bound defaults
  to DyRCNN's 0.001, not 0.05 (the spec's parenthesis was wrong); the readout
  gets DyRCNN's init (truncated normal, std 0.004). Child's choices kept:
  tables as read-only properties (`BaseModel` deep-copies public dicts); the
  skip stays on under `feedforward_only`; non-square input raises. Open: every
  connection registers its source population as a submodule, so a path's
  `parameters()` and the `state_dict` repeat the source's weights (shared
  `ConnectionBase` behavior; learning-rate groups are unaffected). Smoke run:
  224 px, batch 2, 7 s forward on this CPU with other jobs running.

- [x] **C3 · the variants as constructor parameters.**
  `CIRCE` accepts every category of `06-variants.md` §Variant table, under its
  short name via `alias_kwargs`, with the listed values. Fixes decided
  2026-12-26 (rows 21–25 and the cross-cutting concerns,
  `2026-12-26-fix-decisions.md`) are part of this text.
  - `sktarget`: `l4`, `l23`. Both keep stride 2 and `scale_factor=1`. For
    `l23` the skip also sets `upsample_size` to the target L2/3 grid, with
    `upsample_mode="bilinear"`: 28 → 14 → 7 (V1 → V4) and 14 → 7 → 4
    (V2 → IT). The kernel shape matches `l4`; the weight count is larger,
    because L2/3 has more channels than L4 (+0.54 M at 224 px, C3). Modules `addskip_V4_L23`,
    `addskip_IT_L23`; init as for the `l4` skip (C2).
  - `nlmode`: `pop`, `path`, `relay` (`07-column-nonlinearities.md`).
    - `pop`: as C2.
    - `path`: every path (1–7, and `lgninf`) is conv followed by ReLU.
      - Paths 1–3: the ReLU goes into the population's `mid_modules`, after
        the conv and after the pool where there is one. It then acts on the
        path before the recurrence is added.
      - Paths 4–7: an optional `nonlinearity` argument on `ConnectionBase`,
        default `None`, applied to h after conv and upsample and before
        `integrate_signal`. So path 5 with `fbint=mul` has the gain
        1+tanh(ReLU(·)) ∈ [1, 2). `nonlinearity` must be a callable or
        `None`; anything else raises `TypeError`.
      - `lgninf`: a ReLU after its module.
    - `relay`: paths 4, 5 and 6 compute $\mathrm{ReLU}(W^+ * r) -
      \mathrm{ReLU}(W^- * r)$. Mechanism: a `relay: bool` option on
      `ConnectionBase`, default `False`, builds a second convolution
      `conv_neg` of the same shape, and `forward` forms the difference before
      `integrate_signal`. For path 5 the difference is the $h$ of the gain.
      Both convolutions get the `ConnectionBase` init. `conv_neg` receives
      the same `parametrization` as `conv`, so a Dale-compliant `relay` (both
      non-negative) needs no new code (D1). The modules keep their
      `addfeedback_` names, so the learning-rate group applies.
    - In every mode, each population keeps its own nonlinearity, and `fbint`
      applies to path 5 (07 §Answers to findings 19 and 20).
  - `fbint`: `mul` → `"multiplicative"`, `add` → `"additive"`.
  - `supralin`: `1`, `2`. With `2`, DynVision's `SupraLinearity` (n = 2,
    default k) follows each population's ReLU, as in DyRCNN; `1` is the ReLU
    alone.
  - `taumode`: `l4`, `all`, `l4l56`. The Euler step goes into the listed
    populations; the others use `tau = dt`.
  - `rcsup`, `rcgran`, `rcinf`: the recurrence type per layer.
  - `rctype`: `bio` uses the three per-layer types; any DynVision recurrence
    type (`full`, `self`, `none`, …) applies to all 12 populations. `"bio"`
    is added to the `recurrence_type` Literal in `model_params.py`,
    documented as CIRCE's per-layer mode; `rctype` keeps mapping to
    `recurrence_type`.
  - `lgninf`: `false`, `true`. When true,
    `addlgn_V1_L56 = nn.Sequential(nn.Conv2d(3, C_V1_L56, 7, stride=2,
    padding=3), nn.MaxPool2d(4, ceil_mode=True))`, which gives ceil(H/8), the
    V1 L5/6 grid at every input size. Its output is added to V1 L5/6's input
    before the time step, from the current image, with no delay. It is
    initialized like path 1 in `CIRCE._init_parameters` and gets the base
    learning rate.
  - `alpha`, `cbase`.
  - **`fboff`**, a test-time switch like `ffonly`, not a scan category:
    `false` by default, alias `fboff` of a new `ModelParams` field
    `feedback_off`. When true, `_forward` skips paths 5 and 6 (FB between
    areas) and keeps the recurrences and path 4. The modules stay, so a
    trained state dict loads unchanged. Reason: `ffonly` also removes every
    recurrence and path 4, so it does not isolate FB (S1,
    `predictions.md` §Known confound). The test asserts that the output with
    `fboff` equals that of a model whose paths 5 and 6 have zero weights and
    biases.

  The test builds and runs a 64 px forward for every value of every category,
  and asserts that each value changes the module structure or the output. It
  also asserts that with `nlmode=path, fbint=mul` the gain of path 5 is at
  least 1 everywhere, and that `relay` doubles the weights of paths 4–6.
  `tests/model_components/test_layer_connections.py` (from C2) gains cases
  for `nonlinearity` (including the `TypeError`) and `relay`.
  touches: dynvision/models/circe.py, dynvision/model_components/layer_connections.py, dynvision/params/model_params.py, tests/models/test_circe_variants.py, tests/model_components/test_layer_connections.py
  depends: C2
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/models/test_circe_variants.py tests/model_components/test_layer_connections.py -q && XDG_CACHE_HOME=/tmp/circe-xdgcache ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"
  *Done 2026-12-26 (claude-opus-5-5 child; reviewed).* `familiar
  orchestration verify … C3 --class edit --effort high` -> `attempt 1: PASS
  (exit 0)`, `1079 passed`. Exact costs at 224 px: `relay` +3,647,983
  parameters (+62.9%); `sktarget=l23` +543,534 (+9.4%; the spec's "weight
  count matches" was wrong). Long names: `skip_target`, `nonlinearity_mode`,
  `feedback_integration`, `tau_mode`, `recurrence_supragranular`,
  `recurrence_granular`, `recurrence_infragranular`, `lgn_infragranular`,
  `feedback_off`. The gain bound is tested as ≤ 2 (tanh saturates in
  float32).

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
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/workflow/test_circe_targets.py -q && XDG_CACHE_HOME=/tmp/circe-xdgcache ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"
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

- [x] **C4 · CIRCE parameters resolve through the config system.**
  Fixes decided 2026-12-26 (rows 26–29, `2026-12-26-fix-decisions.md`) are
  part of this text.
  - `"CIRCE"` is in `valid_models` of `model_params.py`.
  - The test calls `filter_kwargs(CIRCE, params.get_model_kwargs())` on a
    `ModelParams` resolved from the baseline of `config_circe.yaml` plus one
    non-baseline value per category. It asserts that none of `sktarget,
    nlmode, fbint, supralin, taumode, rctype, rcsup, rcgran, rcinf, lgninf,
    alpha, cbase` (short or long name) is in `unknown`, and builds `CIRCE`
    from the result. It does not assert on a log record (that message is
    logged at debug level).
  - Ordering and display names are config only: 12 `naming` entries in
    `config_visualization.yaml` (e.g. `V1_L23: "V1 L2/3"`), and the display
    names in `ordering.layers`, keeping the file's direction (higher area
    first) and the order L4, L2/3, L5/6 within an area. The test checks the
    ordering through `order_layers`.
  - FB experiments use `fboff` (C3) instead of `ffonly`: `feedbackeffect`
    sweeps `fboff` ∈ {true, false}, and `sizetuningffonly` becomes
    `sizetuningnofb` with `fboff: 'true'`, in `config_experiments.yaml` and
    `config_circe.yaml` (experiments and plots). Display names for
    `onset_latency`, `decay_time` and `late_response` go into
    `config_visualization.yaml` (C5's open point).
  touches: dynvision/params/model_params.py, dynvision/configs/config_visualization.yaml, dynvision/configs/config_experiments.yaml, dynvision/configs/config_circe.yaml, tests/workflow/test_circe_params.py, tests/workflow/test_circe_targets.py
  depends: C3, C4a
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/workflow/test_circe_params.py -q && XDG_CACHE_HOME=/tmp/circe-xdgcache ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv" && mkdir -p /tmp/circe-fakehome/01_PROJECTS/Modeling_Dynamical_Vision/data/raw/imagenette/{train,val,test} && SM=~/.miniforge3/envs/dynvision/bin/snakemake && cd dynvision/workflow && HOME=/tmp/circe-fakehome XDG_CACHE_HOME=/tmp/circe-xdgcache $SM -n circe_benchmark -c1 > /dev/null && for w in 1 2 3 4 5; do HOME=/tmp/circe-fakehome XDG_CACHE_HOME=/tmp/circe-xdgcache $SM -n circe_wave --config circe_wave=$w -c1 > /dev/null || exit 1; done
  *Done 2026-12-26 (claude-sonnet-5-5 child; reviewed).* `familiar
  orchestration verify … C4` -> `attempt 1: PASS (exit 0)`, `1111 passed`,
  dry runs of `circe_benchmark` and waves 1–5 exit 0. Found and fixed: the
  string `none` of `rcsup`/`rcgran`/`rcinf` became `None` as an extra and was
  dropped, so the laminar ablations would have run the baseline recurrence;
  the three keys are now typed `ModelParams` fields. The orchestrating session
  moved `fb_effect`'s default parameter to `fboff`.

- [x] **C5 · temporal response measures per population (Track B).**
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
  *Done 2026-12-26 (claude-sonnet-5-5 child; reviewed).* `familiar
  orchestration verify … C5 --class edit --effort medium` -> `attempt 1: PASS
  (exit 0)`, `49 passed`. Flagged by the child: the peak for
  `onset_latency` is taken over the whole trace after onset, not only up to
  offset; `fb_effect` is not computed by the CLI. Open: display names for
  the three metrics in `config_visualization.yaml`, when plots label them.

- [x] **P1 · CPU pilot harness (Track M).**
  `docs/development/planning/circe/scripts/pilot.py` trains a small CIRCE on a CPU: 96 px input, α = 0.5,
  c₀ = 9 by default, any CIRCE constructor keyword from the command line, a
  fixed number of steps and a seed. It writes one CSV row per logged step:
  - loss and accuracy;
  - gradient norm per parameter group (FF paths 1–3, `recurrence`,
    `addfeedback`, `addskip`) and per weight;
  - per population: mean rate, the fraction of silent units (zero over the
    whole trial) and of runaway units (non-finite or above 1e3).

  It reads `--data` (default `data/raw/imagenette2-160`) and logs the
  seconds per step, from which F3 and N4 set their step budgets so that each
  run takes at most 1 h on this machine. `--smoke` runs 3 steps on random
  input without a dataset. Track F and Track N use it. It runs locally (user,
  2026-12-26).
  touches: docs/development/planning/circe/scripts/pilot.py
  depends: C3
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python docs/development/planning/circe/scripts/pilot.py --smoke --out /tmp/circe-pilot-smoke.csv && test -s /tmp/circe-pilot-smoke.csv
  *Done 2026-12-26 (claude-sonnet-5-5 child, two attempts; reviewed, black
  applied).* verify PASS. Rejects unknown keywords, stops on a non-finite
  loss. A 600-step baseline reaches 0.58 val accuracy; about 1,400 steps per
  hour under load, 2,500 on a quiet machine. Every population is 32–60%
  silent already at step 1, so N4's criterion uses the change from step 1
  (below).

## Tracks F, N, S, B, E — the science before the waves (2026-12-26)

Reasoning and order: `tracks.md`. Every item here writes a log entry.

- [x] **F1 · reading: training regimes under which feedback learns (Track F).**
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
  *Done 2026-12-26 (claude-opus-5-5 child, second attempt after a quota
  cut-off; read by the orchestrating session).* Eight ranked interventions,
  22 sources. Finding: under coupled-L2 Adam the gradient size is normalized
  away; decay outweighing the gradient stalls a weight. F2, F3 and H2 were
  changed accordingly; the per-group `weight_decay` key reaching the
  optimizer was checked in `lightning.py`.

- [x] **F2 · gradient probe of the feedback paths (Track F).**
  `docs/development/planning/circe/scripts/gradient_probe.py` builds the baseline CIRCE at 224 px. It
  measures the gradient norm per weight for each path (1–7) and each
  recurrence, averaged over 10 random-input batches, at initialization. It
  does so for `tfb` ∈ {30, 4} × `fbint` ∈ {mul, add}, and for `taumode=all`
  with `tfb=30`, where FB from V2 may reach V1 only after the 40 ms training
  window (S1, `predictions.md` §Cascade estimate). With a dataset (P1), it
  repeats the measurement after 200 training steps. It also reports which time
  steps carry the loss (the loss reaction window). Because the optimizer is
  Adam with coupled weight decay (`config_defaults.yaml`: `Adam`,
  `weight_decay` 5e-4), the gradient's size alone says little (F1). So the
  log entry reports, per path and per weight: the gradient's mean and SD
  across batches, and its ratio to the decay term wd·|w| and to Adam's ε;
  plus the FB-to-FF ratio. It tests H2 in that form.
  `--smoke` runs one configuration at 64 px.
  touches: docs/development/planning/circe/scripts/gradient_probe.py, docs/development/planning/circe/log/F2.md
  depends: C3
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python docs/development/planning/circe/scripts/gradient_probe.py --smoke && test -s docs/development/planning/circe/log/F2.md
  *Done 2026-12-27 (claude-sonnet-5-5 child, three attempts; read by the
  orchestrating session).* H2 holds for path 6 only (gradient 0.004 × decay
  at `tfb=30`); the L5/6 recurrence also collapses. F3's trigger fires.
  About 17 h of process time under load, above the 12 h local rule.

- [ ] **F3 · pilot the feedback interventions (Track F).**
  This item runs only if F2 finds that the decay term wd·|w| outweighs the
  FB gradient's mean (F1); otherwise its log entry says so. It pilots F1's
  ranks 1 and 2 (`feedback-learning.md`: degraded-input training; no weight
  decay in the `feedback` group, which passes to the optimizer as a group
  key, checked) on P1, each against the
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

- [x] **N3 · toy column (Track N).**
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
  *Done 2026-12-26 (claude-opus-5-5 child; reviewed).* `familiar
  orchestration verify … N3` -> `attempt 1: PASS (exit 0)`. Result: every
  `supralin=2` design diverges in 20/20 draws (the loops cause it); every
  `supralin=1` design is stable; `nlmode` and `taumode` make no difference at
  C2's initial weights; H4 refuted in the toy at initialization. Found the
  shared-code recurrence init bug (C2 now initializes recurrences itself).

- [x] **N4 · pilots of the nonlinearity designs (Track N).**
  Each wave-2 model (6) trained with P1 over 3 seeds and the same step
  budget. It records final accuracy, the silent and runaway fractions per
  population, the gradient share of paths 4–6, and, once B3 is done, surround
  suppression on the size-tuning stimuli. A design fails at chance
  accuracy, with a silent share in any population more than 20 points above
  the baseline's at the same step, or with divergence. "Silent" counts against the design's own step-1 value and
  the baseline's at the same step, not as an absolute share: the untrained
  baseline is already 32–60% silent per population (P1). A failed design
  leaves wave 2 (`config_circe.yaml` and its
  test), with an entry in `decisions.md` that cites the log. N3 found that
  every `supralin=2` design diverges at initialization; N4 trains it to
  confirm, and it stays in wave 2 only if training stabilizes it or a
  stabilizer (I15, or D2's E/I populations) is paired with it.
  touches: docs/development/planning/circe/log/N4.md, docs/development/planning/circe/decisions.md, dynvision/configs/config_circe.yaml, tests/workflow/test_circe_targets.py
  depends: C3, P1, N3
  model: claude-opus-5-5
  verify: manual: log/N4.md reports every wave-2 design over 3 seeds, and each removed design has a decisions.md entry
  *Done 2026-12-27 (claude-opus-5-5 child, two attempts; reviewed).*
  `supralin=2` fails (chance, runaway) and leaves wave 2; the other five
  designs train as well as the baseline. Scripts in `scripts/n4/`.

- [x] **S1 · predictions register (Track S).**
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
  *Done 2026-12-26 (claude-opus-5-5 child; read by the orchestrating
  session).* 26 rows (12, 5, 2, 3, 4 per wave), 369 cells, 107 primary. The
  timing predictions rest on a series-filter estimate until E1's numbers are
  appended. Its open problems changed the plan (log/2026-12-26-wave1-review.md).

- [x] **S2 · seeds per wave (Track S).**
  From B2's seed SD per measure and S1's smallest difference that matters,
  it computes the seeds each wave needs (two-sided, α = 0.05, power 0.8, with
  the method stated). If a wave needs more than 3 seeds, 06 says so and the
  wave's seeds change before it runs.
  It also amends `predictions.md` (§Amendments, dated): measures that B2
  found unusable are replaced (`peak_time`: quantized to dt and saturating;
  onset latency against contrast stands in for time to peak), and the H5
  rows use the latency step per area that B2 measured.
  touches: docs/development/planning/circe/log/S2.md, docs/development/planning/circe/06-variants.md, docs/development/planning/circe/predictions.md
  depends: B2, S1
  model: claude-opus-5-5
  verify: manual: log/S2.md lists per wave the detectable difference and the seed count, and 06 states the seed count per wave
  *Done 2026-12-26 (claude-opus-5-5 child; read by the orchestrating
  session).* 5 seeds per variant and 10 for the shared baseline in every
  wave; at 3 seeds a 2-point accuracy drop has power 0.46. Cost about 460
  GPU hours instead of 305 (estimate), pending the user's ruling. Verdicts
  use Welch's test, "none" cells an equivalence test (`predictions.md` A2).
  Its 06 edits were committed with C4 (3ad3920).

- [x] **S3 · waves restructured (Track S).**
  *Done 2026-12-26 (agent, Opus; user: "as Track D proposes").* Waves 1
  dynamics and laminar recurrence (13 models), 2 nonlinearity (6), 3 input
  routing (3), 4 sizes (4), 5 protocol (5). `test_circe_targets.py`: 21
  passed. Dry runs of `circe_wave` 1–5 exit 0 with 39, 18, 9, 12 and 15
  training runs.

- [x] **B2 · calibrate the measures on DyRCNNx8 (Track B).**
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
  *Done 2026-12-26 (claude-sonnet-5-5 child; read by the orchestrating
  session).* DyRCNNx8 already orders onset latency V1 < V2 < V4 < IT in every
  seed, so only the step per area discriminates; `peak_time` is unusable
  (quantized to dt, saturates); seed SD differs up to 70× between training
  regimes; δ = 2 seed SD at 80% power needs about 5 seeds per arm. Found the
  `none` category bug (B4).

- [x] **B3 · size-tuning and long feedback experiments (Track B).**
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
  touches: dynvision/data/dataloader.py, dynvision/base/storage.py, dynvision/configs/config_experiments.yaml, dynvision/configs/config_circe.yaml, tests/data/test_stimulus_aperture.py, tests/base/test_center_resolution.py, tests/workflow/test_circe_targets.py, dynvision/params/model_params.py, dynvision/processing/process_single_test.py, tests/workflow/test_experiment_configs_ms.py
  depends: —
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/data/test_stimulus_aperture.py tests/base/test_center_resolution.py tests/workflow/test_circe_targets.py -q && XDG_CACHE_HOME=/tmp/circe-xdgcache ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"
  *Done 2026-12-26 (claude-opus-5-5 child; completed by the orchestrating
  session).* The child's first verify failed: 7 tests in
  `test_experiment_configs_ms.py` compare every experiment with its legacy
  form, and the item's `touches` missed three files (the spec's error). The
  session added them to `touches` and made the changes: `center` and the alias
  `respres` in `model_params.py`, the pre-averaged fast path for `center` in
  `process_single_test.py`, and the legacy comparison restricted to migrated
  experiments. `familiar orchestration verify … B3 --class edit --effort
  medium` -> `attempt 1: PASS (exit 0)`, `953 passed`. Wave 1 dry run: exit 0,
  2,535 test jobs (+624 = 39 models × 16 new specs). Child's choices: radii
  log-spaced 0.05–1.0; `tseq` 100 ms for size tuning; hard aperture edge; the
  center window sits half a position off-center when g and ⌈g/4⌉ differ in
  parity.

- [x] **B4 · `none` survives aggregation (Track B).**
  A category value `none` (e.g. `rctype=none`, CIRCE's `rcsup=none`) is
  written as an empty field by `aggregate_experiment_data.py`, because the
  resolved config turns the string into `None` (`type_utils.py:100`).
  `pd.read_csv` reads the empty field as missing, and `groupby` drops those
  rows, so plots and metric tables lose the variant without a warning (found
  by B2, checked by the orchestrating session on a manuscript file: the
  `rctype` column holds `''` where `none` should be).
  - The writer stores the string `none` when the category value is `None`.
  - `load_result_data` gains an optional `category` argument; when given, it
    maps missing values of that column to `none`, so result files written
    before the fix load correctly. The plotting and metric callers that know
    their category pass it.
  - Tests: a round trip of `rctype=none` through the aggregation writer and
    `load_result_data`, and an old-format file with an empty field.
  touches: dynvision/processing/aggregate_experiment_data.py, dynvision/utils/visualization_utils.py, dynvision/visualization/plot_dynamics.py, dynvision/visualization/plot_responses.py, dynvision/visualization/plot_performance.py, tests/processing/test_aggregate_none.py
  depends: —
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/processing/test_aggregate_none.py -q && XDG_CACHE_HOME=/tmp/circe-xdgcache ~/.miniforge3/envs/dynvision/bin/python -m pytest tests -q -k "not ffcv"
  *Done 2026-12-26 (claude-sonnet-5-5 child; reviewed).* `familiar
  orchestration verify … B4` -> `attempt 1: PASS (exit 0)`, `1087 passed`.
  The orchestrating session also passed `category` in the C5 CLI
  (`temporal_metrics.py`). Callers not yet passing it: `plot_training.py`,
  `plot_response_tripytch.py`, and the feedforward-only load in
  `plot_performance.py`; old files read there still lose `none`.

- [x] **E1 · quantitative targets (Track E).**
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
  *Done 2026-12-26 (claude-opus-5-5 child; read by the orchestrating
  session).* Every measure has a sourced number except top-1 accuracy (no
  cortical number exists) and six named gaps (§9). Main finding: model ms are
  compressed cortical ms, k ≈ 10 (range 9–15), to be measured in C8.

- [x] **E2 · open laminar datasets (Track E).**
  `docs/development/planning/circe/datasets.md` lists open recordings from macaque V1 and V4 with laminar
  resolution. For each: the stimuli, the time resolution, the access and
  license, the size, and whether a time-resolved, layer-resolved comparison
  with CIRCE's populations is feasible. It ends with a recommendation:
  which dataset, if any, and what CIRCE would need to be compared with it.
  touches: docs/development/planning/circe/datasets.md, docs/development/planning/circe/log/E2.md
  depends: —
  model: claude-opus-5-5
  verify: manual: datasets.md lists candidates with stimuli, access and feasibility, and ends with a recommendation
  *Done 2026-12-26 (claude-opus-5-5 child, second attempt; read by the
  orchestrating session).* 13 candidates. Recommendation: the Nurminen et al.
  size-tuning set first (layer labels, 1 ms trials, CC0; anesthetized), then
  the multi-area oddball set for areas. Dryad needs a token or a browser
  download (E3).

## Track D — excitatory–inhibitory separation (2026-12-26)

User: "evaluate whether it is worthwhile to implement excitatory-inhibitory
connection separation, and when (first or at a later step)". C2 waits for D1,
so that the hooks a later separation needs are in C2 from the start.

- [x] **D1 · E/I separation: evidence, options, cost and timing (Track D).**
  `docs/development/planning/circe/ei-separation.md`, in the format of a question file (`README.md`
  §Format of a question file):
  - *Cortex:* the inhibitory share per layer; the interneuron classes (PV,
    SOM, VIP) and what they target per layer; whether interareal and
    feedback projections are excitatory; evidence for an inhibition-stabilized
    regime in visual cortex; which phenomena need separate inhibition (surround
    suppression, normalization, the paradoxical response, gamma oscillations,
    adaptation), and which of them CIRCE measures (06 §What is compared, B3).
  - *ANNs:* what is known about training networks under Dale's principle
    (separate E and I units with fixed signs): accuracy cost, initialization,
    and parametrizations that avoid the cost; E/I separation in convolutional
    and recurrent vision models.
  - *Options at CIRCE's abstraction*, each with parameters, compute, code
    changes and training risk:
    a. mixed populations with signed weights (now);
    b. signed relays on the backward paths (`nlmode=relay`, 07);
    c. a local inhibitory subpopulation per population, acting as an
       inhibitory recurrence, with non-negative interareal and feedback paths;
    d. interneuron classes (PV, SOM, VIP), with FB targeting VIP and SOM.
  - *Timing:* the decisions in C2 and C3 that would make a later separation
    expensive, and the minimal hooks C2 needs now to keep it cheap.
  - *Recommendation:* worthwhile or not; first (before C2) or later (after
    which wave); and what result would change the recommendation.

  Claims are labeled as in `README.md` §Format, with a sources table in the
  format of `references.md`. The log entry summarizes the recommendation and
  lists the C2 hooks, if any, as edits to C2's text.
  touches: docs/development/planning/circe/ei-separation.md, docs/development/planning/circe/log/D1.md
  depends: —
  model: claude-opus-5-5
  verify: manual: ei-separation.md covers cortex, ANN evidence, options a-d with cost, a timing section that names C2 hooks or says none are needed, and a recommendation with the result that would change it
  *Done 2026-12-26 (claude-opus-5-5 child; read by the orchestrating
  session).* Recommendation: option c worth testing later, not first, after
  wave 2 (C7b); option d stays a toy question (D2). The manual criteria are
  met. C2 gained three hooks (population table, one integration order,
  `_init_weight` and `_make_path`) and C3 one sentence. The session
  re-ran D1's two code checks; both reproduce. 47 sources, 37 newly checked;
  no ANN full text was reachable, so no effect sizes are quoted.

- [x] **D2 · E/I in the toy column (Track D).**
  `docs/development/planning/circe/scripts/toy_column_ei.py` extends N3's toy column (imports
  `toy_column.py`, does not edit it) with options c and d of D1. At a matched
  parameter count, it compares them with `pop` and `relay` on:
  - stability (the fraction of weight draws that diverge or fall silent);
  - the paradoxical response (driving the inhibitory population lowers its
    steady state, the signature of an inhibition-stabilized network);
  - oscillations (a peak in the power spectrum of the response);
  - surround suppression against stimulus size on the toy grid;
  - summation against input strength.

  `--smoke` runs one configuration. The log entry interprets the result
  against D1's recommendation.
  touches: docs/development/planning/circe/scripts/toy_column_ei.py, docs/development/planning/circe/log/D2.md
  depends: N3, D1
  model: claude-opus-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python docs/development/planning/circe/scripts/toy_column_ei.py --smoke && test -s docs/development/planning/circe/log/D2.md
  *Done 2026-12-26 (claude-opus-5-5 child; read by the orchestrating
  session).* Option c is the only design that keeps `supralin=2` stable
  (0/20 draws diverge at G = 1 with `taumode=all`); it then shows H4's
  summation pattern (20/20), contrast-dependent surround suppression and a
  59 Hz spectral peak. A linear, instantaneous I (`clin`) diverges in 20/20,
  so the inhibitory units' own nonlinearity and time constant carry the
  effect. No design shows the paradoxical response at C2's scales. Option d
  is worse than c on every measure. All at initialization.

- [x] **D3 · trainability pilot of an E/I CIRCE (Track D).**
  Only if D1 and D2 recommend option c or d; otherwise the log entry says
  so. The option becomes the CIRCE variant `eimode` (values `none` and the
  option's name), built on the hooks of C2. It is trained with P1 against the
  baseline over 3 seeds and the same step budget. The log entry reports
  accuracy, gradient health, silent and runaway fractions, and, once B3 is
  done, surround suppression.
  touches: dynvision/models/circe.py, tests/models/test_circe_variants.py, docs/development/planning/circe/log/D3.md
  depends: C3, P1, D2
  model: claude-opus-5-5
  verify: manual: log/D3.md compares the E/I variant with the baseline over 3 seeds, or records that D1/D2 made the pilot unnecessary
  *Done 2026-12-27 (claude-opus-5-5 child, three attempts; read by the
  orchestrating session).* `eimode=c` trains to 0.185 ± 0.088 whole-val
  accuracy against the baseline's 0.455 ± 0.052 (3 seeds, 700 steps); D2's
  candidate `cs2all` diverges in the full model (0.116, runaway units).
  Cause: from V2 on, every E/I population starts with one shared feature
  (channel correlations 0.97–1.00). `eimode` stays in the code, opt-in, and
  bit-identical at its default; it enters no wave.

- [ ] **D4 · ruling on E/I separation (Track D).**
  The user decides from D1, D2 and, if it ran, D3: whether CIRCE separates
  E and I, which option, and when (a wave, or a later model version). The
  decision goes into `decisions.md`; a positive decision adds `eimode` to a
  wave in `06-variants.md` and `config_circe.yaml`.
  touches: docs/development/planning/circe/decisions.md, docs/development/planning/circe/06-variants.md, dynvision/configs/config_circe.yaml
  depends: D1, D2, D3
  model: user
  needs: ruling
  verify: manual: decisions.md has an E/I entry that states worthwhile or not, the option and the timing

- [x] **C4b · seeds per wave in the workflow (Track M).**
  *Resolved 2026-12-26 by the user's ruling: 3 seeds.* Every model of every
  wave keeps 3 seeds, which the workflow already requests, so no code change
  is needed. Accepted cost (S2): at 3 seeds a 2-point accuracy drop is
  detected with power 0.46 and a 1 ms decay change with 0.31; verdicts on
  such effects stay inconclusive rather than negative. S4 recalibrates after
  wave 1.

- [x] **B5 · size-tuning measures per population (Track B).**
  In `dynvision/processing/temporal_metrics.py`, from a `sizetuning` table
  (center resolution, B3): per population and seed, the preferred radius
  (the aperture with the largest late response, the model's summation field)
  and the suppression index (1 − response at the largest radius / response
  at the preferred radius), with and without FB (`sizetuningnofb`). Sizes
  can then be normalized by each population's summation field, as Nurminen
  et al. (2018) do (E2). The CLI writes both. Tests on synthetic size-tuning
  curves with a known peak and known suppression.
  touches: dynvision/processing/temporal_metrics.py, tests/processing/test_size_tuning.py
  depends: —
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m pytest tests/processing/test_size_tuning.py tests/processing/test_temporal_metrics.py -q
  *Done 2026-12-26 (claude-sonnet-5-5 child; reviewed).* verify PASS, 50 tests. Preferred radius from the late response, on the 8-radius grid (no
  interpolation); the two FB arms come as two file sets (`--data`,
  `--data-nofb`).

- [ ] **E3 · per-layer targets from the Nurminen et al. size-tuning data (Track E).**
  The user downloads the dataset recommended by E2 (`datasets.md`, D1) into
  `data/raw/nurminen2018/` (Dryad's API answers HTTP 401 to an anonymous
  download, checked 2026-12-26): open
  <https://doi.org/10.5061/dryad.hqbzkh1x4>, choose "Download full dataset"
  (1.39 GB zip), and unzip it into
  `~/01_PROJECTS/DynVision-circe/data/raw/nurminen2018/`.
  `docs/development/planning/circe/scripts/reduce_nurminen.py` reduces it to per-layer targets in model
  terms: summation field, suppression index, and the time course of
  suppression, with and without FB where the data allow. The numbers go into
  `targets.md` §5 (dated amendment) and replace gap G3.
  touches: docs/development/planning/circe/scripts/reduce_nurminen.py, docs/development/planning/circe/targets.md, docs/development/planning/circe/log/E3.md
  depends: E2
  model: claude-opus-5-5
  needs: work
  verify: manual: targets.md §5 has per-layer summation field and suppression index from the data, with the reduction script named

- [ ] **S4 · seeds recalibrated on CIRCE's own wave-1 seeds (Track S).**
  After wave 1, S2's computation (`log/S2.md` appendix) runs again on
  CIRCE's seed SDs. The waves that have not started get adjusted seed
  counts in `config_circe.yaml` and 06.
  touches: docs/development/planning/circe/log/S4.md, docs/development/planning/circe/06-variants.md, dynvision/configs/config_circe.yaml
  depends: C7
  model: claude-opus-5-5
  verify: manual: log/S4.md compares CIRCE's seed SDs with DyRCNN's and states the seed count of each remaining wave

## Phase 2 — budget check and scans (on the cluster)

- [ ] **C6 · benchmark before any scan.**
  `./snakecharm.sh circe_benchmark --config epochs=3` on the cluster: three
  short trainings (seed 9900) of the baseline, `alpha=0.75`, and
  `alpha=1 cbase=16`, batch 192. Record
  minutes per epoch, peak GPU memory and the GPU type. Write the results and
  the estimate of `04-population-sizes.md` §Training budget side by side in
  `docs/development/planning/circe/benchmark.md`. One gate (row 34): it
  passes when the baseline projects at or below 12 h per 300 epochs and
  every configuration fits in the GPU's memory at batch 192. Otherwise stop
  and resize with the user before any wave.
  touches: docs/development/planning/circe/benchmark.md
  depends: C4, C4a
  model: user
  verify: manual: benchmark.md lists minutes per epoch, memory and GPU for the three configurations; the baseline projects at or below 12 h per 300 epochs and every configuration fits in memory at batch 192

- [ ] **C7 · wave 1 trained and tested.**
  `./snakecharm.sh circe_wave --config circe_wave=1`: 13 models × the seeds
  of the user's ruling (3 seeds: 39 runs). Each is tested on the experiments of
  `config_circe.yaml`, B3's included, with the figures per category.
  `predictions.md` (S1) is committed before the wave starts.
  touches: docs/development/planning/circe/runs.md
  depends: C6, C5, B3, F2, S1, S2, B5
  model: user
  verify: manual: runs.md lists every wave-1 run with its status, and the wave 1 figures exist for every category

- [ ] **C7b · wave 2 (nonlinearity designs) trained and tested.**
  `./snakecharm.sh circe_wave --config circe_wave=2`, with the designs that
  survived N4.
  touches: docs/development/planning/circe/runs.md
  depends: C6, C5, B3, N4, S1, S2, B5
  model: user
  verify: manual: runs.md lists every wave-2 run with its status, and the wave 2 figures exist for every category

- [ ] **C8 · the dynamics are decided.**
  The discussion of `01-dynamics.md`, using wave 1's `taumode` and `tfb`
  results and E1's tau anchors. The decision goes into `decisions.md`. The
  CIRCE defaults change if the decision differs from the slide's setting. If
  `taumode` or `tfb` changes, the laminar ablations (`rcsup=none`,
  `rcgran=none`, `rcinf=none`, and both off) and `lgninf=true` are retrained
  under the new defaults (progress.md, I40; S1: `lgninf`'s effect is at most
  one step on the slide's dynamics). C8 also measures the time compression k
  between model ms and cortical ms on the trained baseline (`targets.md`
  §Model time; E1 estimates k ≈ 10), and states every tau and delay in both.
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

- [x] **C11 · user documentation.**
  A reference page for CIRCE in `docs/reference/`: architecture, sizes,
  variants, the degrees-per-pixel assumption, and links to the planning
  folder. Files outside `docs/` are named as code paths, not links, because
  `--strict` fails on unrecognized links (row 36). The navigation entry
  `- CIRCE Model: reference/circe.md` goes directly after
  `- Models & Architectures: reference/models.md` (row 37). A `CHANGELOG.md`
  entry under Unreleased. The strict build passed on 2026-12-26 before this
  item.
  touches: docs/reference/circe.md, docs/mkdocs.yml, CHANGELOG.md
  depends: C4
  model: claude-sonnet-5-5
  verify: cd ~/01_PROJECTS/DynVision-circe && ~/.miniforge3/envs/dynvision/bin/python -m mkdocs build --strict -f docs/mkdocs.yml -d /tmp/circe-site
  *Done 2026-12-26 (claude-sonnet-5-5 child; reviewed).* verify PASS.
  Degrees per pixel stays labeled from memory. The child's DOI correction
  for Felleman & Van Essen (1991) was checked against Crossref and applied.

## Goldfish findings — 2026-11-13, answered; FIX rows decided 2026-12-26

**The FIX rows are decided.** A fresh claude-opus-5-5 decided them on
2026-12-26 (user: "dispatch a new model to decide"): 17 approved, 13 amended,
0 rejected, no escalation. Its report is `2026-12-26-fix-decisions.md`. The
decided text is folded into items C1–C4, C6 and C11, together with five of
its cross-cutting concerns (v1 grid, connection tests, the `relay`
mechanism, init in `_init_parameters`, non-strict state-dict load). Rows 38
and 39 are applied to architecture.md and 04. The items are authoritative;
the table below keeps the 2026-11-13 answers as history.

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
