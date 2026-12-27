# 06 — Variants: scans of the ambiguous choices

Status: plan, 2026-11-13; waves restructured 2026-12-26 (user, Track S in
[tracks.md](tracks.md)); seeds per wave set 2026-12-26 (S2). Workflow: `dynvision/workflow/snake_circe.smk` and
`dynvision/configs/config_circe.yaml` (SPECS C4a). Model support: SPECS C3.

## Principle

Choices that are ambiguous but crucial become config parameters (user,
2026-11-12). Each one runs as a scan category: the category takes each of its
values while every other key keeps its baseline value. The comparison judges
each variant by the model's behavior and its response activity, against
measurements from the cortex where they exist.

## Lessons from the DyRCNN manuscript

Gutzen & Lindsay (2026, preprint, `Modeling_Dynamical_Vision/manuscript`)
scanned DyRCNNx8's parameters on ImageNette with the same toolbox. The
findings that shape CIRCE's scans:

| Finding (DyRCNNx8) | Section | Consequence for CIRCE |
|---|---|---|
| Recurrence types train to similar accuracy (0.81–0.85). Only `full` recurrence shows adaptation to repeated stimuli (peak ratio < 1, as in Groen et al. 2022 ECoG data), and it shows the strongest sublinear temporal summation (with activity loss 1.0, pattern 1011) | 3.5, 3.10.2 | `rctype=full` (full recurrence in every population) runs in wave 1, beside the laminar assignment `rctype=bio` |
| Contrast-dependent reaction time appears only for `local` recurrence, or `full` with little activity loss | 3.10.2 | the `contrast` experiment and its time-to-peak are part of every comparison |
| The recurrence **target** shapes dynamics more than the type. `middle` (between an area's two convolutions) gives noise robustness close to human data and contrast-dependent reaction times; `output` with activity loss 1.0 gives normalization-like adaptation | 3.5, 3.10.3, 4 | see §A laminar reading of the target result |
| Activity loss weight trades normalization against noise robustness; weights above ~0.5 cost accuracy | 3.3, 3.10.3 | wave 5 scans activity loss and the presentation pattern |
| Pattern 1011 (shuffled) gives cleaner null responses; 1000 gives artifacts | 3.3, 3.6 | wave 5 uses `pattern=1011`; CIRCE shuffles the pattern by default, as DyRCNN does |
| Feedback had minimal effect: "feedback weights receive fewer gradient signals updates since they only contribute to the final few model outputs" | 3.6 | `tfb=4` runs in wave 1; with `tfb=30` FB reaches only the last 5 of 20 steps |
| Skip weights stay small and skips change little | 3.6 | expect small `sktarget` effects; judge them on response measures, not accuracy |
| τ < 9 ms gives onset overshoots; τ and the recurrence delay hardly change accuracy | 3.7 | τ stays 5 ms until the dynamics discussion |
| Loss reaction time 4 ms, 20 training steps, no idle period are stable defaults | 3.4 | CIRCE keeps them |
| Recurrent weights learn at 0.2× and feedback weights at 0.5× the base rate | Table 1 | CIRCE's module names put each path in the right group (SPECS C2) |

**A laminar reading of the target result (inference).** In DyRCNNx8 an area
has two convolutions. Recurrence at `middle` enters between them; at `output`
it enters after the second. In CIRCE, the area's first convolution feeds L4
(path 1), and the second feeds L1/2/3 (path 2). So CIRCE's L4 recurrence and
the L5/6 → L4 loop sit at DyRCNN's `middle` position. CIRCE's L1/2/3
recurrence sits at the `output` position. CIRCE has both at once. If the
manuscript's dissociation transfers, `rcgran=none` should cost noise
robustness and contrast-dependent reaction time. `rcsup=none` should instead
cost adaptation and sublinear summation. Wave 1 tests this prediction
(hypothesis H1 in progress.md). It was moved from wave 2 on 2026-12-26 so
that it does not wait for the dynamics decision. A
positive result would tie the two functional regimes to laminar circuit
motifs, the question the manuscript's discussion leaves open.

## Variant table

Workflow constraints (`dynvision/workflow/snake_utils.smk`): a category name
matches `[a-z]+`; a value is lower case with digits and dots. The baseline
value comes first.

| Wave | Category | Values | Question | Source |
|---|---|---|---|---|
| 1 | `taumode` | `l4`, `all`, `l4l56` | which populations integrate (`l4` = slide) | [01](01-dynamics.md), to be discussed |
| 1 | `tfb` | `30`, `4` | FB delay in ms: DyRCNN default vs. conduction only | [01](01-dynamics.md), to be discussed |
| 1 | `rctype` | `bio`, `full` | laminar recurrence types vs. `full` everywhere | §Lessons |
| 1 | `rcsup` | `localdepthwise`, `full`, `none` | L1/2/3 recurrence | [05](05-missing-pathways.md), §A laminar reading |
| 1 | `rcgran` | `local`, `self`, `none` | L4 recurrence | [05](05-missing-pathways.md), §A laminar reading |
| 1 | `rcinf` | `localdepthwise`, `full`, `none` | L5/6 recurrence | [05](05-missing-pathways.md) |
| 1 | combos | `taumode=all, tfb=4`; `rcsup=none, rcgran=none` | corners of the 2×2 designs `taumode` × `tfb` and `rcsup` × `rcgran` | Track S |
| 2 | `nlmode` | `pop`, `path`, `relay` | population threshold vs. per-path ReLU vs. signed relays on the backward paths | [07](07-column-nonlinearities.md) |
| 2 | `fbint` | `mul`, `add` | FB into L1/2/3 as gain vs. additive drive | [03](03-path-nonlinearity.md), [07](07-column-nonlinearities.md) |
| — | `supralin` | ~~`2`~~ | removed from wave 2 on 2026-12-27: chance accuracy and runaway units at all 3 N4 seeds; returns only paired with a stabilizer (decisions.md) | [07](07-column-nonlinearities.md) |
| 2 | combo | `nlmode=path, fbint=add` | slide 1/6 exactly | [07](07-column-nonlinearities.md) |
| 3 | `sktarget` | `l4`, `l23` | where the bypass enters | [02](02-skip-connections.md) |
| 3 | `lgninf` | `false`, `true` | image input also into V1 L5/6 | [05](05-missing-pathways.md) (c) |
| 4 | `alpha` | `0.6`, `0.5`, `0.75`; combo `alpha=1, cbase=16` | channel compression; the combo has exact cortical ratios | [04](04-population-sizes.md) |
| 5 | `activityloss` | `0.0002`, `1.0` | metabolic constraint | §Lessons |
| 5 | `pattern` | `1`, `1011` | null input during training | §Lessons |
| 5 | combos | `activityloss=1.0, pattern=1011`; the same with `rctype=full` | the manuscript's normalization regime | §Lessons |

- `rctype=bio` uses `rcsup`, `rcgran` and `rcinf`. Any other `rctype` value
  applies that DynVision type to all 12 populations.
- **Dynamics defaults follow the slide** (`taumode=l4`, `tfb=30`) until the
  dynamics discussion decides them (SPECS C8). The agent's recommendation
  (`all`, `4`) runs as a combo, so the discussion can use its results.
- **Waves 2–5 do not wait for C8** (user, 2026-12-26). They run on the
  slide's dynamics. If C8 changes the defaults, the three laminar ablations
  are retrained under the new dynamics (C8); the other waves are not.
- **Wave 2 runs only the designs that survive the CPU pilots** (N3, N4 in
  tracks.md).

## Seeds per wave

Status: S2, 2026-12-26 ([log/S2.md](log/S2.md)). This replaces the 3 seeds
of the earlier plan.

| Wave | Seeds per variant | Seeds of the baseline |
|---|---|---|
| 1 | 5 (7000–7004) | 10 (7000–7009) |
| 2 | 5 | the same 10, trained once |
| 3 | 5 | the same 10 |
| 4 | 5 | the same 10 |
| 5 | 5 | the same 10 |

- **Every wave needs more than 3 seeds.** At 3 seeds per arm, a 2-point
  accuracy drop is detected with power 0.46, and a 1 ms change of decay time
  with 0.31 (log/S2.md; two-sided Welch test, α = 0.05, seed SD from
  DyRCNNx8).
- **The baseline gets more seeds because every wave shares it.** Its model
  identifier is the same in all waves, so its extra seeds are paid once, and
  they raise the power of all 26 comparisons against it.
- **Power 0.8 at the smallest difference that matters** holds for accuracy,
  adaptation, summation (V1), contrast-dependent onset (V1), laminar onset,
  decay and its gradient. It does not hold for accuracy over time, noise
  robustness, summation in V2 and the area latency step; their detectable
  differences are in log/S2.md. FB effect, surround suppression, stability
  and `crf` have no calibration yet.
- **After wave 1, the seed counts are recomputed** from CIRCE's own wave-1
  seeds with log/S2.md's script. A wave that has not started gets the
  smallest count that reaches power 0.8; wave 1 is topped up if its own
  primary measures fall short.
- **The baseline's extra seeds need a workflow change.** Variant seeds pass
  on the command line (§Running it). No target yet trains only the baseline
  for seeds 7005–7009 (log/S2.md §Consequence).

## Runs and cost

| Wave | Models | New runs (S2 seeds) | Training GPU hours (estimate) | Test jobs |
|---|---|---|---|---|
| 1 | 13 | 70 (60 + 10 baseline) | ~210 | 3,430 |
| 2 | 6 | 25 | ~84 | 1,225 |
| 3 | 3 | 10 | ~34 | 490 |
| 4 | 4 | 15 | ~76 | 735 |
| 5 | 5 | 20 | ~59 | 980 |

- Model counts come from Snakemake dry runs of `circe_wave` (agent,
  2026-12-26, after the restructure; log/2026-12-26-merge-and-tracks.md).
  Runs and test jobs are new models × seeds, with the baseline counted once
  in wave 1 (S2).
- Hours for waves 1 and 2 are new estimates (agent, 2026-12-26). They sum the
  per-variant hours below and count every variant without its own figure at
  the baseline's 3.2 h. `relay` is not estimated: its paths add about 60%
  parameters (07), so it may cost more. S2 scaled the 3-seed hours to its
  seeds and counted the baseline once.
- All five waves together: about 460 GPU hours (estimate). At 3 seeds they
  were about 270 hours with the baseline counted once; the earlier figure of
  305 counted it in every wave.
- Hours use `scripts/scale_estimates.py` on an A100: baseline 3.2 h,
  `rctype=full` 1.4 h, `rcsup=none` 2.2 h, `alpha=0.75` 5.0 h, the α = 1 combo
  7.0 h. `full` is cheaper than the topographic types because those carry a
  large gather/scatter overhead.
- Each model runs 49 test specs over the 8 experiments. Test time per job is
  not estimated.
- The benchmark (SPECS C6) replaces the training estimates with a
  measurement.

## Running it

From `dynvision/cluster` on the cluster:

```bash
./snakecharm.sh circe_benchmark --config epochs=3   # time and memory, seed 9900
./snakecharm.sh circe_wave --config circe_wave=1    # train, test and plot wave 1
./snakecharm.sh circe_train --config circe_wave=3   # training only
./snakecharm.sh circe_test --config circe_wave=3    # training and testing, no plots
```

The default seeds are 7000–7002 (`config_workflow.yaml`). For S2's 5 seeds
per variant, add `seed='[7000,7001,7002,7003,7004]'` to `--config`; a dry run
of wave 3 with it gives 15 training jobs (log/S2.md §Checks).

Figures: `figures/{experiment}/CIRCE{args with category=*}_{seeds}/imagenette:all_trained-best/`.
A `{category}=*` path expands to CIRCE's own values for that category
(`MODEL_CATEGORIES` in `snake_utils.smk`), not to DyRCNN's.

## What is compared

All measures come from the test experiments in `config_experiments.yaml`.
They are recorded per population (`V1_L23`, `V1_L4`, …), not per area.

**Behavior.**

| Measure | Experiment | Reference |
|---|---|---|
| Top-1 accuracy, ImageNette validation | test | task competence; no variant may lose it badly |
| Accuracy over time steps | `response` | how fast evidence accumulates |
| Accuracy vs. Gaussian noise (SSNR), with and without recurrence | `gaussiannoise`, `gaussiannoiseffonly` | human data as in the manuscript, Fig. 13D |
| Accuracy vs. stimulus duration | `duration` | temporal integration |

**Response activity.**

| Measure | Experiment | Cortical reference |
|---|---|---|
| Adaptation: peak ratio for repeated stimuli vs. interval | `interval` | Groen et al. 2022 (as in the manuscript, Fig. 12) |
| Sublinear summation over stimulus duration | `duration` | Groen et al. 2022 |
| Onset latency vs. contrast (time to peak is quantized to `dt` and saturates; B2, S2) | `contrast` | Groen et al. 2022 |
| Onset latency per area: V1 < V2 < V4 < IT | `response` | Schmolesky et al. 1998 |
| Laminar onset order in V1: L4 first, L2/3 next, FB-recipient populations last | `response` | Self et al. 2013 |
| Decay time after stimulus offset, per area and layer | `response`, `stability` | areas: Murray et al. 2014; layers: Halgren et al. 2021 (preprint) |
| Late response with FB minus without (FB effect) | `feedbackeffect` (B3), sweeping `fboff` (C3, C4): FB paths off, recurrences on; `responseffonly` lasted only 8 ms and `ffonly` also removes recurrences | Self et al. 2013; Nurminen et al. 2018 |
| Surround suppression per population, with and without FB | new size-tuning experiment (B3) | Nurminen et al. 2018; Rubin et al. 2015 |
| Stability: no runaway or silent populations over long stimuli | `stability` | manuscript, Fig. 11 |

The Groen et al. comparison plots (`dynamics_{population}`) already exist in
DynVision. Latency, decay and FB effect need the analysis step of SPECS C5.
Decay time also stands in for the intrinsic timescale, because the model has
no spontaneous fluctuations (progress.md, I31). Numbers to compare against
come from E1 (`targets.md`).

## Reading the results

- A variant wins on biology only when it keeps behavior. An accuracy drop of
  more than ~2 points against the baseline needs a reason (threshold:
  estimate, to be revisited after wave 1).
- Each comparison goes to `results.md` in this folder, with the plots it rests
  on. The decision it supports goes to `decisions.md`.
