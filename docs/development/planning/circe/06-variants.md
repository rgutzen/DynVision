# 06 — Variants: scans of the ambiguous choices

Status: plan, 2026-11-13. Workflow: `dynvision/workflow/snake_circe.smk` and
`dynvision/configs/config_circe.yaml` (written; SPECS C4a). Model support:
SPECS C3.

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
| Activity loss weight trades normalization against noise robustness; weights above ~0.5 cost accuracy | 3.3, 3.10.3 | wave 4 scans activity loss and the presentation pattern |
| Pattern 1011 (shuffled) gives cleaner null responses; 1000 gives artifacts | 3.3, 3.6 | wave 4 uses `pattern=1011`; CIRCE shuffles the pattern by default, as DyRCNN does |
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
cost adaptation and sublinear summation. Wave 2 tests this prediction. A
positive result would tie the two functional regimes to laminar circuit
motifs, the question the manuscript's discussion leaves open.

## Variant table

Workflow constraints (`dynvision/workflow/snake_utils.smk`): a category name
matches `[a-z]+`; a value is lower case with digits and dots. The baseline
value comes first.

| Wave | Category | Values | Question | Source |
|---|---|---|---|---|
| 1 | `sktarget` | `l4`, `l23` | where the bypass enters | [02](02-skip-connections.md) |
| 1 | `nlmode` | `pop`, `path` | one rectification per population vs. per path (slide) | [03](03-path-nonlinearity.md) |
| 1 | `fbint` | `mul`, `add` | FB into L1/2/3 as gain vs. additive drive | [03](03-path-nonlinearity.md) |
| 1 | `taumode` | `l4`, `all`, `l4l56` | which populations integrate (`l4` = slide) | [01](01-dynamics.md), to be discussed |
| 1 | `tfb` | `30`, `4` | FB delay in ms: DyRCNN default vs. conduction only | [01](01-dynamics.md), to be discussed |
| 1 | `rctype` | `bio`, `full` | laminar recurrence types vs. `full` everywhere | §Lessons |
| 2 | `rcsup` | `localdepthwise`, `full`, `none` | L1/2/3 recurrence | [05](05-missing-pathways.md) |
| 2 | `rcgran` | `local`, `self`, `none` | L4 recurrence | [05](05-missing-pathways.md) |
| 2 | `rcinf` | `localdepthwise`, `full`, `none` | L5/6 recurrence | [05](05-missing-pathways.md) |
| 2 | `lgninf` | `false`, `true` | image input also into V1 L5/6 | [05](05-missing-pathways.md) (c) |
| 3 | `alpha` | `0.6`, `0.5`, `0.75`; combo `alpha=1, cbase=16` | channel compression; the combo has exact cortical ratios | [04](04-population-sizes.md) |
| 4 | `activityloss` | `0.0002`, `1.0` | metabolic constraint | §Lessons |
| 4 | `pattern` | `1`, `1011` | null input during training | §Lessons |
| 4 | combos | `activityloss=1.0, pattern=1011`; the same with `rctype=full` | the manuscript's normalization regime | §Lessons |

- `rctype=bio` uses `rcsup`, `rcgran` and `rcinf`. Any other `rctype` value
  applies that DynVision type to all 12 populations.
- **Dynamics defaults follow the slide** (`taumode=l4`, `tfb=30`) until the
  dynamics discussion decides them (SPECS C8). The agent's recommendation
  (`all`, `4`) runs as a variant, so the discussion can use its results.

## Runs and cost

| Wave | Models | Runs (3 seeds) | Training GPU hours (estimate) | Test jobs |
|---|---|---|---|---|
| 1 | 8 | 24 | ~70 | 1,176 |
| 2 | 8 | 24 | ~70 | 1,176 |
| 3 | 4 | 12 | ~55 | 588 |
| 4 | 5 | 15 | ~45 | 735 |

- Model and job counts come from Snakemake dry runs of `circe_wave` (agent,
  2026-11-13).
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
./snakecharm.sh circe_train --config circe_wave=2   # training only
./snakecharm.sh circe_test --config circe_wave=2    # training and testing, no plots
```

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
| Time to peak vs. contrast | `contrast` | Groen et al. 2022 |
| Onset latency per area: V1 < V2 < V4 < IT | `response` | Schmolesky et al. 1998 |
| Laminar onset order in V1: L4 first, L2/3 next, FB-recipient populations last | `response` | Self et al. 2013 |
| Decay time after stimulus offset, per area and layer | `response`, `stability` | areas: Murray et al. 2014; layers: Halgren et al. 2021 (preprint) |
| Late minus early response (FB effect): full model vs. `ffonly` | `responseffonly` | Self et al. 2013; Nurminen et al. 2018 |
| Stability: no runaway or silent populations over long stimuli | `stability` | manuscript, Fig. 11 |

The Groen et al. comparison plots (`dynamics_{population}`) already exist in
DynVision. Latency, decay and FB effect need the analysis step of SPECS C5.

## Reading the results

- A variant wins on biology only when it keeps behavior. An accuracy drop of
  more than ~2 points against the baseline needs a reason (threshold:
  estimate, to be revisited after wave 1).
- Each comparison goes to `results.md` in this folder, with the plots it rests
  on. The decision it supports goes to `decisions.md`.
