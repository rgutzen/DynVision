# CIRCE decision log

Newest first. Each entry: date, decision, reason, source of the decision.

## 2026-12-27 — `supralin=2` leaves wave 2

- **Decision:** wave 2 no longer scans `supralin`. It trains 5 models:
  `nlmode` ∈ {pop, path, relay}, `fbint` ∈ {mul, add}, and the slide combo.
  The baseline keeps `supralin: 1`.
- **Reason:** `supralin=2` fails N4 at all 3 seeds. Its accuracy on the
  whole val split is at chance (0.09, 0.10, 0.10), and 98–100% of the units
  of at least one population are runaway at step 700. Training does not
  stabilize it: the cross-entropy stays near 10¹⁰ for all 700 steps. This
  confirms N3, where it diverged in every draw at initialization
  ([log/N4.md](log/N4.md), [log/N3.md](log/N3.md)).
- **Condition to return:** `supralin=2` re-enters a wave only paired with a
  stabilizer, as SPECS N4 says: explicit divisive normalization (I15) or
  E/I populations (D2's option c, D3's `eimode`). It returns as a combo with
  that stabilizer, not as a lone category value.
- **Consequence:** H4 (contrast-dependent summation) has no model in wave 2.
  Its test moves with the stabilized design.
- **By:** agent, by the failure criterion of SPECS N4.

## 2026-12-26 — Seeds, E/I ruling deferred, shared fixes on their own branch

- **Seeds (user):** 3 seeds per model in every wave, not S2's 5 + 10. Cost
  accepted: small effects (2 accuracy points, 1 ms decay) stay
  inconclusive at 3 seeds; S4 recalibrates after wave 1.
- **E/I (user):** D4 waits for D3's trainability pilot.
- **Shared-code fixes (user):** the recurrence init and the `none` category
  fixes go on their own branch from `main`, as a PR that merges into this
  and other branches.
- **Errors outside this repository** (Groen data README, `jang_2021.py`
  docstring): fixed later (user).

## 2026-12-26 — Plan changes from the first dispatch batch

- **Decision (agent, flagged to the user):**
  - Wave 5 gains two combos for H1's adaptation half: full recurrence in
    each layer, with and without the L2/3 recurrence, at activity loss 1.0
    and pattern 1011. Reason: the baseline regime shows no adaptation, so the
    wave-1 ablation cannot remove it (S1).
  - A test-time switch `fboff` (C3) replaces `ffonly` in the FB experiments
    (C4). Reason: `ffonly` also removes recurrences and path 4 (S1).
  - C2 initializes every recurrence itself. Reason: the shared
    `localdepthwise` init is silently skipped (N3, checked).
  - F2 adds `taumode=all, tfb=30`; C8 measures the time compression k and
    reruns `lgninf` under new dynamics.
  - C2 gains D1's three hooks; E/I separation is deferred to after wave 2.
- **Open for the user:** whether to fix the recurrence init in shared code
  (it changes new DyRCNN runs with `local`/`localdepthwise` relative to the
  manuscript's).
- **By:** agent, from the items' results (log/2026-12-26-wave1-review.md).

## 2026-12-26 — Track D: evaluate excitatory–inhibitory separation; dispatch starts

- **Decision (user):** a separate track evaluates whether separating
  excitatory and inhibitory connections is worthwhile, and whether it comes
  first or at a later step. Dispatch of the first batch starts.
- **Decision (agent):** C2 depends on D1, so the hooks that keep a later
  separation cheap are known before the model is built. If D1 recommends
  "first", the user rules before C2 starts. Idea I17, dropped on 2026-11-12,
  is reopened.
- **By:** user (track, dispatch), agent (the C2 dependency).

## 2026-12-26 — Where work runs

- **Decision (user):** what is cheap enough runs on this machine, so it needs
  no manual step on the cluster. What needs more compute, time or resources
  is started by the user on the cluster.
- **Thresholds (agent):** a job runs locally if it needs no GPU, takes at most
  2 h of wall time, its item at most 12 h in total, and at most 32 GB of
  memory. Local: code, pilots (P1, F2, F3, N3, N4), reading, analyses.
  Cluster: C6, C7, C7b, C9.
- **Consequence:** ImageNette-160 is downloaded for the pilots
  (`data/raw/imagenette2-160` in the worktree). P1's ruling is resolved.
- **By:** user (rule), agent (thresholds, placement of each item).

## 2026-12-26 — Work tracks and a scientific record

- **Decision:** the open work is organized in six tracks: M model, F
  feedback, N nonlinearity, S scan design, B measures, E empirical targets
  ([tracks.md](tracks.md)). Their items are in SPECS.md. [progress.md](progress.md)
  keeps the ideas register, the hypotheses and what worked or did not. `log/`
  holds one entry per item or session.
- **Plan changes that come with it:**
  - C5 is rewritten on the metrics pipeline merged from `fix/temporal-units`.
  - Wave 1 needs a FB experiment longer than `responseffonly` (8 ms) and the
    F2 gradient probe first.
  - Predictions (S1) are committed before wave 1.
- **By:** user (tracks, documentation), agent (track content and order).

## 2026-12-26 — Waves restructured (Track S)

- **Decision:**
  - The laminar ablations `rcsup`, `rcgran` and `rcinf` (`none` among their
    values) move into wave 1.
  - Waves 2–5 no longer wait for the dynamics decision (C8).
  - The nonlinearity designs get their own wave.
  - Two 2×2 corners are added: `taumode=all, tfb=4` and
    `rcsup=none, rcgran=none`.
  - Waves: 1 dynamics and laminar recurrence, 2 nonlinearity, 3 input routing
    (`sktarget`, `lgninf`), 4 sizes, 5 protocol.
- **Reason:** the laminar dissociation (H1, 06 §A laminar reading) is the
  plan's most original hypothesis, and gating it on C8 serialized the project
  on one discussion. One-factor scans cannot detect interactions where they
  are expected.
- **Cost accepted:** waves 2–5 run on the slide's dynamics. If C8 changes
  `taumode` or `tfb`, the laminar ablations are retrained (C8).
- **By:** user ("as Track D proposes"), on the agent's proposal.

## 2026-12-26 — Nonlinearities decided by the biological analogy (findings 19, 20)

- **Rule (user):** an architecture design question is answered by the
  biological analogy. When several designs are plausible, a track tests them
  against each other.
- **Decision, by that rule:**
  - Every population keeps its nonlinearity in every mode.
  - `fbint` applies in every `nlmode`, because the FB gain belongs to the
    apical compartment.
  - Slide 1/6 exactly is the combo `nlmode=path, fbint=add`.
  - Plausible designs that wave 2 compares: `pop` (baseline), `path`,
    `relay` (signed relays on paths 4–6), and `supralin=2`.
- **Reasoning:** [07-column-nonlinearities.md](07-column-nonlinearities.md).
  The slide's `conv → ReLU` per path corresponds to an excitatory relay
  population, which cannot suppress. Suppression by FB and layer 6 is
  documented.
- **By:** user (rule), agent (decision under the rule).

## 2026-11-13 — Scans run on the cluster through `snake_circe.smk`

- **Decision:** training and testing run on the cluster, started by the user
  with `dynvision/cluster/snakecharm.sh`. The rules live in the DynVision
  workflow (`snake_circe.smk`, included by the Snakefile), as
  `snake_manuscript.smk` did for the manuscript. The scans are configured in
  `config_circe.yaml`.
- `project_paths.py` may change on this branch. Its local working directory
  now follows `Path.home()`.
- **By:** user.

## 2026-11-13 — Lessons from the DyRCNN manuscript enter the scans

- **Decision:**
  - Full recurrence in every population (`rctype=full`) runs in wave 1. It was
    the best recurrence type throughout the manuscript.
  - Wave 4 scans the manuscript's training protocol (activity loss 1.0,
    pattern 1011).
  - The Groen et al. 2022 dynamics and the Gaussian-noise robustness join the
    comparison.
- **Reasoning:** [06-variants.md](06-variants.md) §Lessons from the DyRCNN
  manuscript.
- **By:** user (full recurrence), agent (wave 4, measures).

## 2026-11-12 — Ambiguous choices become variants

- **Decision:** design choices that are ambiguous but crucial are implemented
  as config parameters and compared as scans. The comparison judges each by
  the model's behavior and its response activity.
- **Plan:** [06-variants.md](06-variants.md).
- **By:** user.

## 2026-11-12 — Recurrence per population, chosen by biology

- **Decision:** each area-layer population has its own recurrence type, chosen
  from DynVision's options by the cortical pattern of intralaminar
  connections.
  - L2/3: `localdepthwise`.
  - L4: `local`.
  - L5/6: `localdepthwise`.
  - Alternatives are scan variants.
- **Reasoning:** [05-missing-pathways.md](05-missing-pathways.md) §Recurrence
  per population.
- **By:** user (principle), agent (assignment).

## 2026-11-12 — Size scaled to a training budget

- **Decision:** CIRCE's size is chosen so that one training run on ImageNette
  takes less than 24 h on one GPU.
  - Baseline: α = 0.6, c₀ = 25, V1 L4 grid 56 (224 px input, stem stride 2 plus
    pool 2).
  - Estimated cost: 3.2 h per 300 epochs on an A100, 32 GB at batch 192, 5.8 M
    parameters.
  - V1 L4 stands for layer 4C. Layers 4A and 4B count toward L2/3.
- **Reasoning:** [04-population-sizes.md](04-population-sizes.md) §Training
  budget. The estimate is checked by a benchmark before any scan (SPECS C6).
- **By:** user (budget), agent (sizes).

## 2026-11-12 — Skip target, nonlinearity, IT

- **Skip:** L1/2/3 of V1 → L4 of V4, and L1/2/3 of V2 → L4 of IT. The slide's
  target L1/2/3 is kept as a variant.
- **Nonlinearity:** one rectification per population. Paths have signed
  weights. FB into L1/2/3 acts as a gain (`multiplicative`). Per-path
  rectification (the slide) is kept as a variant.
- **IT:** a single stage. It is not split into PIT and AIT.
- **Dynamics:** still to be discussed. The candidate settings run as variants
  ([01](01-dynamics.md)), so the discussion can use their results.
- **By:** user.

## 2026-11-10 — Execution graph: CIRCE overrides `_forward`

- **Decision:** CIRCE implements its own per-step loop instead of the chain in
  `TemporalBase._forward`.
- **Reason:** the architecture is still being explored. A local override keeps
  the shared loop of the other models untouched. Once the architecture is
  settled, an explicit input map per population moves into `TemporalBase`.
- **Overruled alternative:** generalize `TemporalBase` now (the agent's
  recommendation). Cost of the chosen path: CIRCE duplicates record, delay,
  idle-step and null-input handling until the generalization.
- **By:** user.

## 2026-11-10 — Guiding principle and documentation

- **Decision:** every architecture choice is grounded in how the cortex
  realizes it, modeled faithfully at CIRCE's abstraction level, subject to
  implementation practicality. Planning, reasoning, specs and references live
  in `docs/development/planning/circe/`.
- **By:** user.

## 2026-11-10 — Target architecture and wiring

- **Decision:** the target is slide 1/6. L5/6 is a population with its own
  transformations. It acts as the area's hidden state and is the source of
  feedback. Slide 1/7 only relates CIRCE to DyRCNN.
- **Wiring:**
  - FF: L1/2/3 of area n → L4 of area n+1.
  - FB: L5/6 of area n+1 → L1/2/3 of area n.
  - FB: L5/6 of area n+1 → L5/6 of area n.
  - Skip: V1 → V4 and V2 → IT. On the slide, the skip ends in L1/2/3. The
    source population is open ([02](02-skip-connections.md)).
- **Open:** where the dynamics live ([01](01-dynamics.md)).
- **By:** user.
