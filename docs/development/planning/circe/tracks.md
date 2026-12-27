# CIRCE work tracks

Status: plan, 2026-12-26 (user: "write them into the planning folder").
The tracks group the open work so that agents can work on them in parallel.
Each item is a SPECS.md item with `touches`, `depends`, `model` and `verify`.
This file holds the reasoning and the order. Results go to
[progress.md](progress.md).

## Order of value

Tracks are ranked by how much each one can change the scientific outcome.
Track M is the critical path and starts now, whatever its rank.

| Rank | Track | Question it answers | Why this rank |
|---|---|---|---|
| — | **M · Model** | does CIRCE exist and run within budget? | nothing is measured until C2 exists |
| 1 | **F · Feedback** | will the FB paths learn at all? | FB paths 4–6 hold 3.65 M of the 5.8 M parameters (07 §Cost). DyRCNNx8's FB barely trained (06 §Lessons). If CIRCE's FB stays near zero, `fbint`, `tfb`, the FB effect and the laminar order of Self et al. (2013) all come out empty |
| 2 | **S · Scan design** | will each scan decide its question? | without predictions written beforehand and seeds sized to the effects, about 305 GPU hours (estimate, 06) give descriptions, not decisions |
| 2 | **B · Measures** | can the measures tell the variants apart? | the FB-effect experiment is too short to contain FB (8 ms against `tfb=30`); there is no surround-suppression experiment; seed variance is unknown |
| 3 | **N · Nonlinearity** | which of the column's nonlinearities matter for behavior and dynamics? | user's rule (2026-12-26): plausible designs are tested against each other. It touches every path |
| 3 | **D · E/I separation** | is separating excitatory and inhibitory units worth it, and when? | user, 2026-12-26. It decides whether C2 needs hooks now; suppression, normalization and the inhibition-stabilized regime may depend on it |
| 4 | **E · Empirical targets** | what numbers should the model match? | most comparisons in 06 are orderings (V1 < V2 …), a weak test. Numbers make the comparison quantitative and set C8's taus |

## Dependencies

```mermaid
flowchart TD
  C1 --> C2 --> C3 --> C4 --> C6["C6 benchmark (user)"]
  C3 --> F2["F2 gradient probe"]
  P1["P1 pilot harness"] --> N4["N4 design pilots"]
  C3 --> N4
  N3["N3 toy column"] --> N4
  F1["F1 reading"] --> F3["F3 FB interventions"]
  F2 --> F3
  C5["C5 measures"] --> B2["B2 calibration"] --> S2["S2 seeds"]
  E1["E1 targets"] --> S1["S1 predictions"]
  C6 --> W1["C7 wave 1"]
  F2 --> W1
  S2 --> W1
  B3["B3 experiments"] --> W1
  N4 --> W2["C7b wave 2"]
  C6 --> W2
  W1 --> C8["C8 dynamics decision"]
```

Not drawn, to keep the figure narrow: S1 gates every wave (C7, C7b, C9). C9
(waves 3–5) needs C6, S1 and S2, and not C8. C10 needs every wave and C5. C11
needs C4.

**Dispatch status (2026-12-26):** batch 1 done except F1 and E2, which a
quota limit cut off and which were relaunched: C1, C5, B3, D1, N3, S1, E1
are ticked in SPECS. Batch 2: C2, B2, D2. Research items keep their sources
in their own file, so they do not all write one file.

## Track M · Model (critical path)

- **Goal:** CIRCE as specified in architecture.md and 07, buildable from the
  config, and a harness that trains it small on a CPU.
- **Items:** C1 sizes → C2 model → C3 variants (now with `relay` and
  `supralin`, 07) → C4 config → C6 benchmark (user, cluster). P1 is the CPU
  pilot harness. C11 is the user documentation.
- **Unblocked 2026-12-26:** a fresh model decided the review's FIX rows
  (`2026-12-26-fix-decisions.md`); C1–C4 carry the decided text.
- **Where work runs** (user, 2026-12-26): pilots, probes, toy models,
  analyses and code run on this machine; full trainings, the GPU benchmark
  and the waves run on the cluster. Thresholds: SPECS §Shared rules. The
  pilot data is local (`data/raw/imagenette2-160`).
- **Done when:** C4 passes and C6's benchmark projects at most 12 h per run.
- **Risk:** the cost model can be off by 2–3× (04 §Uncertainty). C6 measures
  it before any wave.

## Track F · Will feedback learn?

- **Goal:** know before wave 1 whether paths 4–6 receive enough gradient,
  and have a fix ready if they do not.
- **Why it ranks first:** see the table above. In DyRCNNx8 the stated cause
  was that FB "only contribute[s] to the final few model outputs" (manuscript
  §3.6). With `tfb=30` and 20 steps of 2 ms, CIRCE's FB reaches only the last
  5 steps as well.
- **Items:**
  - **F1, reading:** training regimes and tasks under which FB and
    recurrence carry weight in CNN models. Examples are occlusion, clutter,
    noise, images that IT solves late, losses on every time step, and
    auxiliary losses. Candidates, from memory: Spoerer et al. 2017/2020,
    Kietzmann et al. 2019, Kar et al. 2019.
  - **F2, gradient probe:** gradient norms per parameter group (FF,
    recurrence, `addfeedback`, `addskip`), at initialization and after a few
    hundred steps, for `tfb` ∈ {30, 4} and `fbint` ∈ {mul, add}.
  - **F3, interventions:** if F2 shows FB gradients far below FF ones, pilot
    F1's two cheapest interventions on P1.
- **Feeds:** C7 waits for F2. If F2 fails, F3's result changes the training
  protocol of every wave. That change goes to decisions.md.
- **What would change the plan:** FB gradients comparable to FF already at
  `tfb=30`. Then F3 is dropped and progress.md records the result.

## Track S · Scans that decide

- **Goal:** each wave can change a default or refute a hypothesis.
- **Done:** S3, the wave restructure (user, 2026-12-26). The laminar
  ablations move into wave 1 and no longer wait for the dynamics decision.
  The nonlinearity designs get their own wave. Two 2×2 corners are added.
  Waves are now 1 dynamics and laminar recurrence, 2 nonlinearity, 3 input
  routing, 4 sizes, 5 protocol (06).
- **Items:**
  - **S1, predictions register** (`predictions.md`): for every variant, the
    expected direction of each measure, its basis, and the result that would
    change the default. It is written and committed before wave 1 starts.
  - **S2, seeds:** the number of seeds per wave from B2's seed variance and
    the smallest effect worth detecting.
- **Cost of the restructure (accepted):** waves 2–5 run on the slide's
    dynamics (`taumode=l4`, `tfb=30`). If C8 changes them, the three laminar
    ablations are retrained under the new dynamics (C8 says so).

## Track B · Measures that discriminate

- **Goal:** every measure of 06 §What is compared is computable per
  population and seed, and its noise floor is known.
- **Items:**
  - **C5, rewritten:** onset latency, decay time and late response become
    metrics of the merged `plot_dynamics` pipeline (per category, seed and
    parameter value). The FB effect is late response with FB minus without.
    Decay time is the model's analog of the intrinsic timescale. The model
    is deterministic, so an autocorrelation timescale is undefined
    (progress.md, idea I31).
  - **B2, calibration:** the measures applied to DyRCNNx8's per-seed test
    data (`~/01_PROJECTS/Modeling_Dynamical_Vision/reports/`). This gives the
    seed SD per measure, and whether DyRCNN already shows the latency
    hierarchy. An ordering that DyRCNN already shows cannot tell CIRCE apart.
  - **B3, two new experiments:** a size-tuning experiment (aperture radius)
    for surround suppression, with and without FB, which separates the
    nonlinearity designs. And a FB comparison long enough to contain FB.
- **Feeds:** S2 (seeds), C7 and C7b (the experiments), N4 (suppression
  capacity).

## Track N · Nonlinearity designs of the column

- **Goal:** test the plausible designs of 07 against each other: `pop`,
  `path`, `relay`, `supralin=2`, and `fbint`. *Result (N4, 2026-12-27):*
  `path`, `relay`, `add` and the slide combo train as well as the baseline;
  `supralin=2` fails and leaves wave 2.
- **Done:** N1, the biology and the decision on findings 19/20 (07).
- **Items:**
  - **N3, toy column:** one area's L4 → L2/3 → L5/6 → L4 loop with gain FB, in
    a few hundred lines of torch. It checks stability, response shape and
    summation against input strength, per design and `taumode`. It needs no
    C2.
  - **N4, design pilots:** each design trained small on P1. It records
    accuracy, silent and runaway populations, gradient flow, and suppression
    capacity.
  - **C7b, wave 2:** on the cluster, with the designs that survive N3 and N4.
- **What would change the plan:** `supralin=2` unstable in N3. Then explicit
  divisive normalization replaces it (07 §Not adopted, idea I15).

## Track D · Excitatory–inhibitory separation

- **Goal:** decide whether CIRCE should separate excitatory and inhibitory
  units, how, and when: before C2 is built, or after a wave (user,
  2026-12-26).
- **Why now:** a separation built later is cheap only if C2 leaves room for
  it. So C2 waits for D1, and D1's timing section names the hooks C2 needs.
- **Items:**
  - **D1, reading and cost:** cortex, ANN evidence on Dale's principle,
    options a–d (mixed signed now; `relay`; a local inhibitory subpopulation;
    interneuron classes), cost, timing, recommendation.
  - **D2, toy test:** options c and d in the toy column against `pop` and
    `relay`: stability, paradoxical response, oscillations, surround
    suppression, summation.
  - **D3, trainability pilot:** only if D1 and D2 recommend a separation.
  - **D4, your ruling.** Ready since 2026-12-27: D3 found option c
    undertrained (0.19 vs. 0.46) with collapsed channels.
- **Relation to Track N:** `relay` (07) is the cheap stand-in for
  disynaptic inhibition. D tests whether explicit inhibitory units add
  something `relay` cannot.
- **What would change the plan:** if D1 recommends "first", C2's
  architecture changes before it is dispatched, and the user rules on that
  before C2 starts.

## Track E · Numbers to compare against

- **Items:**
  - **E1, targets** (`targets.md`): numbers with sources for each measure.
    These are onset latency per area and per V1 layer, decay and intrinsic
    timescales per area, FB effect size, surround suppression per layer, and
    Groen et al. (2022) values. Each number states the species, method and
    conversion to model ms. It also gives the tau anchors C8 needs.
  - **E2, laminar datasets** (`datasets.md`): open macaque laminar
    recordings of V1/V4. For each: the stimuli, the access, and whether a
    time-resolved, layer-resolved comparison with CIRCE is possible.
    Candidates, from memory: Westerberg et al., Nandy et al. 2017.
- **Feeds:** S1 (predictions in numbers), C8 (taus), C10 (the comparison).

## Ranked low, with reasons

| Item | Why low |
|---|---|
| Wave 4, sizes (α) | real question, but it changes no other decision |
| Wave 5, protocol | mostly replicates the manuscript |
| `sktarget` (wave 3) | the manuscript found skips small; expected effect small |
| V2 → TEO laminar origin (02 open point) | changes neither design nor scan |
| IT split into PIT/AIT | decided against on 2026-11-12; reopen only if IT measures fail |
| Synaptic depression per path (07, I14) | high value, but a new component; after wave 2 |

## Keeping this file current

- The orchestrating session updates the track status here when it ticks an
  item in SPECS.md.
- A new idea goes into progress.md's register first. It becomes a track item
  when someone decides to pursue it.
