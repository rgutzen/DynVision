# CIRCE — predictions register

Status: written 2026-12-26 (SPECS S1), before wave 1. The register is
append-only: a later edit goes to §Amendments with its date and never
overwrites a row.

This file states, for every non-baseline value of waves 1–5
([06](06-variants.md) §Variant table), what each measure of 06 §What is
compared should do, why, and which result would change a default or refute
one of the hypotheses H1–H6 ([progress.md](progress.md)). C10 judges the
waves against it.

## How to read this register

- **Rows.** One row per non-baseline value or combo: 12 in wave 1, 5 in
  wave 2, 2 in wave 3, 3 in wave 4, 4 in wave 5. Each row compares the
  variant with the baseline of the same wave, trained under the same
  protocol.
- **Directions.** `up`, `down` or `none`: the sign of Δ, the variant's seed
  mean minus the baseline's seed mean. "Up" means the measure's scalar grows
  (§Measures says what that means for each one).
- **Marks.** `*` marks a primary cell: it enters the row's decision rule.
  `?` marks a low-confidence prediction: its basis is an inference that
  could go either way. Unmarked cells are medium confidence.
- **Detectable difference δ.** Per measure, from S2 (two-sided, α = 0.05,
  power 0.8). Until S2 exists, δ is twice the seed SD that B2 measures on
  DyRCNNx8. For `acc`, δ is 2 points, the threshold of 06 §Reading the
  results, unless S2 sets a larger one.
- **Verdict per cell.**
  - `up` or `down` predicted: supported if Δ exceeds δ in that direction;
    contradicted if it exceeds δ in the other direction; inconclusive
    otherwise.
  - `none` predicted: supported if |Δ| < δ; contradicted otherwise.
    "Supported" then means only that no effect larger than δ exists.
- **What a verdict does.** A contradicted primary cell triggers its row's
  decision rule. A contradicted non-primary cell is recorded in `results.md`
  as a surprise and enters progress.md's ideas register; it changes no
  default by itself. This limits the decisions to 107 primary cells out
  of 369 (estimate: at α = 0.05, testing every cell as an independent
  null would give about 18 false alarms).
- **Who decides.** A rule that changes a default proposes the change; the
  decision goes to `decisions.md` (C8, C10). Where the default came from a
  user ruling, the user rules.

## Measures

All measures use C5's metrics (`onset_latency`, `decay_time`,
`late_response`, `fb_effect`) and the existing `peak_time`, `peak_ratio` and
summed-response analyses. The scalar per measure is the agent's definition
(2026-12-26); 06 names the measures but not the scalars. If C5 or B2 defines
one differently, an amendment aligns this table.

| Code | Measure (06) | Experiment | Read from | Scalar | Up means |
|---|---|---|---|---|---|
| `acc` | top-1 accuracy | `response` | classifier | maximum over time of top-1 accuracy | better |
| `tacc` | accuracy over time | `response` | classifier | time from stimulus onset to half the maximum accuracy above chance | slower |
| `noise` | accuracy vs. noise | `gaussiannoise` (`…ffonly` beside it) | classifier | mean max accuracy over SSNR 0.1–0.9, divided by `acc` at SSNR 1.0 | more robust |
| `tdur` | accuracy vs. duration | `duration` | classifier | shortest duration at which max accuracy reaches half its 40 ms value above chance | needs longer stimuli |
| `pr` | adaptation | `interval` | V1_L23, V2_L23 | peak ratio (second / first), mean over intervals 2–8 ms | less adaptation; cortex < 1 |
| `sum` | sublinear summation | `duration` | V1_L23, V2_L23 | slope k of log summed evoked response vs. log duration, 2–40 ms | less sublinear; cortex k < 1 |
| `ctp` | time to peak vs. contrast | `contrast` | V1_L4 (V1_L23 beside it) | time to peak at contrast 0.1 minus at 1.0 | stronger contrast dependence; cortex > 0 |
| `lat` | onset latency per area | `response` | L4 of each area | mean onset difference between consecutive areas | larger steps |
| `lam` | laminar onset order in V1 | `response` | V1_L4, V1_L56 | onset(V1_L56) − onset(V1_L4); the order L4 ≤ L23 ≤ L56 beside it | more spread |
| `dec` | decay time | `response` | all 12 populations | mean `decay_time` | slower decay |
| `dgr` | decay along the hierarchy | `response` | areas | mean decay of IT's populations minus V1's | steeper gradient |
| `fb` | FB effect | `feedbackeffect` (B3) | V1_L23 | \|`fb_effect`\| on `late_response`; its sign beside it | larger effect |
| `ss` | surround suppression | `sizetuning` (B3), center units | V1_L23 | 1 − response at the largest radius / maximum over radii; `sizetuningffonly` beside it | more suppression |
| `stab` | stability | `stability` | all 12 populations | fraction of populations that fall silent or run away | less stable |

Notes on the scalars:

- **`sum` has a linear reference of exactly 1.** For a linear time-invariant
  system, the integral of the response equals the DC gain times the
  integral of the input, so the summed response grows linearly with
  duration (inference from linear systems theory). k < 1 therefore needs a
  nonlinearity or a learned suppression, not just slow integration.
- **`ctp` is zero for a linear system.** The time to peak of a linear
  system does not depend on input amplitude (inference, same reason).
  Contrast-dependent time to peak needs the rectification, an expansive
  nonlinearity, or recurrence that changes with the response level.
- **Onsets resolve to about one step (2 ms).** Differences in `lat` and
  `lam` below 2 ms are within resolution, whatever δ says.
- **Wave 2 adds `crf`** for H4: the log-log slope of peak evoked response
  against contrast (`contrast`, V1_L23), at low (0.1–0.2) and high
  (0.6–1.0) contrast. 06 does not list it; H4 needs it.

## Baseline expectations

What the baseline itself should show, against the cortex. These are not
rows; they set what the rows can detect.

| Measure | Baseline expectation | Basis |
|---|---|---|
| `pr` | ≥ 1: no adaptation | manuscript §3.10.2: at activity loss 0.0002, the second peak exceeds the first for every recurrence type; adaptation needs `full` recurrence and a high activity loss |
| `sum` | k slightly below 1 | manuscript §3.10.2: the summation effect is "much smaller" than in the data |
| `ctp` | > 0 | manuscript §3.10.2: `local` recurrence, CIRCE's L4 type, gives a contrast-dependent time to peak |
| `lat` | ≈ 3 ms per area, ordered V1 < V2 < V4 < IT | §Cascade estimate |
| `lam` | ≈ 0: L4, L2/3 and L5/6 of V1 respond in the same step | §Cascade estimate; only L4 integrates |
| `dgr` | ≈ 10 ms, from the cascade alone | §Cascade estimate |
| `fb` | small | manuscript §3.6: FB weights stay near their initialization; H2 |
| `stab` | 0 | manuscript §3.10.1: trained DyRCNNx8 stays stable far beyond the training window |

Three consequences follow (inference):

1. **H1's adaptation half cannot be tested at the wave-1 protocol** if the
   baseline shows `pr` ≥ 1. Ablating a recurrence cannot remove an
   adaptation that is absent. See row W1.6 and §Consequences for the plan.
2. **The area order of H5 does not discriminate.** The cascade orders the
   areas in every `taumode`. The step size `lat` does discriminate.
3. **H6 as written is expected to fail in the baseline.** Equal taus and
   equal recurrence types still give a decay gradient of about 10 ms,
   because each area filters the decaying output of the one before. H6 is
   decided on the excess over the cascade (row W1.1, §Hypotheses).

## Cascade estimate

The timing predictions rest on a linear cascade. It has the 12 populations,
CIRCE's per-step order (L4, L2/3, L5/6 per area, FF within the step), Euler
steps at dt = 2 ms and τ = 5 ms where `taumode` says so, unit gains, and no
recurrence, FB or rectification. The stimulus is the `response` step (60 ms
from t = 2 ms). Onset is the time to half the peak, decay the time to 1/e
after offset (C5's definitions). Script: §Appendix; run by the agent on
2026-12-26.

| `taumode` | `lat` per area | V1 onsets L4 / L2/3 / L5/6 | `lam` | mean `dec` | `dgr` | IT_L23 onset |
|---|---|---|---|---|---|---|
| `l4` (baseline) | 3.0 ms | 0.8 / 0.8 / 0.8 ms | 0 | 9.2 ms | 10.4 ms | 9.7 ms |
| `all` | 5.9 ms | 0.8 / 3.7 / 6.7 ms | 5.9 ms | 17.6 ms | 20.0 ms | 21.6 ms |
| `l4l56` | 3.0 ms | 0.8 / 0.8 / 3.7 ms | 2.9 ms | 10.3 ms | 10.3 ms | 9.7 ms |
| `l4` + `lgninf` | 3.0 ms | 0.8 / 0.8 / ≤ 0 ms | ≤ 0 | — | — | — |
| `all` + `lgninf` | 5.9 ms | 0.8 / 3.7 / 3.3 ms | 2.5 ms | — | — | — |

Limits (estimate): trained gains, recurrences and the rectification change
every number. The table predicts directions and orders of magnitude, not
values. Two further estimates from the same script:

- **FB timing.** V2_L56 reaches half its peak at 3.7 ms (`l4`) and 12.7 ms
  (`all`). With `tfb=30`, its FB reaches half strength in V1 at about
  34 ms and 43 ms. The training window ends at 40 ms. So under `all` with
  `tfb=30`, FB barely enters the loss window.
- **Cortical scale.** E1 supplies the cortical latency step and decay values
  (`targets.md` did not exist when this file was written). From memory, the
  V1 → V2 → V4 steps in Schmolesky et al. (1998) are of order 10–20 ms, so
  both model settings are faster than the cortex in model ms. The
  manuscript treats dt = 2 ms as a convention, not a calibrated time
  (manuscript §4).

## Known confound: `ffonly` removes more than FB

CIRCE's `feedforward_only` skips the recurrences and paths 4–6 (SPECS C2).
So `fb` (`feedbackeffect`) and the `ffonly` arm of `ss` measure FB plus all
recurrence, not FB alone (inference from C2's text).

- **Rows that change only FB** (`tfb`, `fbint`) isolate FB by their
  difference to the baseline. Their `fb` predictions are interpretable.
- **Rows that change a recurrence** also change the `ffonly` contrast.
  Their `fb` cells are marked `?`.
- **H3's sign test needs an FB-only ablation.** In `nlmode=path` the FB path
  is rectified, but the recurrences stay signed. A negative `fb` in `path`
  mode can therefore come from the recurrences and does not refute H3.
  §Consequences for the plan names the missing switch.

## Hypotheses and the rows that decide them

| # | Decided by | Supported if | Refuted if |
|---|---|---|---|
| H1 | W1.6, W1.8, W1.12 (+ W5.4 for the adaptation half) | double dissociation: `rcgran=none` lowers `noise` and `ctp` and leaves `pr`, `sum`; `rcsup=none` raises `pr`, `sum` and leaves `noise`, `ctp` | both ablations hit the same measures, or each hits the other's |
| H2 | F2; W1.3, W1.11 here | `fb` ≈ 0 at `tfb=30`, larger at `tfb=4` | `fb` at `tfb=30` already exceeds δ and `tfb=4` adds nothing |
| H3 | W2.1, W2.5 | `ss` drops in `path`; FB-only effect ≥ 0 | `ss` within δ of `pop` |
| H4 | W2.4 | `crf` slope > 1 at low and < 1 at high contrast with `supralin=2`, not with 1 | slopes do not cross 1 |
| H5 | W1.1, W1.11 | `lam` > δ with the order L4 < L2/3 < L5/6, and `lat` larger | `lam` within δ of 0 |
| H6 | W1.1 and the baseline | `dgr` within δ of the cascade value in every wave-1 model (equal taus and types) | `dgr` exceeds the cascade value by > δ without a tau or type difference between areas |

H6 needs rewording, because the cascade makes "decay grows only if tau or
recurrence differs" false by construction. The table above already tests
the reworded form: decay grows beyond the cascade only if tau or
recurrence differs between areas. The orchestrating session edits
progress.md.

## Wave 1 — dynamics and laminar recurrence

### Matrix

| Row | Variant | acc | tacc | noise | tdur | pr | sum | ctp | lat | lam | dec | dgr | fb | ss | stab |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W1.1 | `taumode=all` | none?* | up* | none? | up? | none? | none | none | up* | up* | up* | up* | down? | none? | none |
| W1.2 | `taumode=l4l56` | none | none | none | none | none | none | none | none* | up* | up* | none | down? | none | none |
| W1.3 | `tfb=4` | none* | none | none | none | none? | none? | none | none | none? | up? | none? | up* | up* | none? |
| W1.4 | `rctype=full` | down?* | none | up?* | none | none? | none? | none | none | none | down?* | none | none? | down?* | none?* |
| W1.5 | `rcsup=full` | down?* | none | none | none | none? | none? | none | none | none | none? | none | none? | down?* | none |
| W1.6 | `rcsup=none` | down? | none | none* | none? | up* | up* | none* | none | none | down | none? | down? | down* | none |
| W1.7 | `rcgran=self` | none* | none | none?* | none | none | none | down?* | none? | none | none? | none | none | none | none |
| W1.8 | `rcgran=none` | none? | none? | down* | none? | none* | none* | down* | none? | none | down? | none? | none? | none | none |
| W1.9 | `rcinf=full` | none* | none | none | none | none | none | none | none | none | none?* | none | none?* | none | none |
| W1.10 | `rcinf=none` | none* | none | none?* | none | none | none | none?* | none | none | down* | none? | down?* | none? | none |
| W1.11 | `taumode=all, tfb=4` | none?* | up | none? | up? | none? | none | none | up* | up* | up* | up | up?* | up? | none |
| W1.12 | `rcsup=none, rcgran=none` | down? | none? | down* | none? | up* | up* | down* | none | none | down* | none? | down? | down | none |

### W1.1 `taumode=all`

Every population integrates with τ = 5 ms.

| Measures | Direction | Basis |
|---|---|---|
| `lat`, `lam`, `dec`, `dgr` | up | cascade: 3.0 → 5.9 ms per area; 0 → 5.9 ms; 9.2 → 17.6 ms; 10.4 → 20.0 ms (estimate) |
| `tacc` | up | cascade: IT_L23 onset 9.7 → 21.6 ms (estimate) |
| `tdur` | up? | inference: three integrators per area need a longer stimulus to reach the same level |
| `acc` | none? | manuscript §3.7: τ hardly changes accuracy. Against it (inference): IT reaches half its peak only at ~22 ms of the 40 ms training window, three times the baseline's stage count |
| `sum`, `ctp` | none | §Measures: linear filtering changes neither k nor the time to peak's contrast dependence |
| `pr`, `noise` | none? | no source ties them to τ (inference) |
| `fb` | down? | cascade: FB from V2 enters V1 at ~43 ms, after the training window, so FB trains less (inference) |
| `ss`, `stab` | none, none? | no mechanism (inference) |

Decision rule:

- **H5 (laminar part)** is supported if `lam` exceeds δ and V1 orders
  L4 < L2/3 < L5/6. It is refuted if `lam` stays within δ of 0.
- **H6** is decided on `dgr` minus the cascade's 20.0 ms (row in §Hypotheses).
- **Default (C8).** `all` becomes the default if `lat` and `lam` move toward
  E1's targets and `acc` drops by at most 2 points. If `acc` drops more, C8
  considers a shorter τ per population before rejecting `all`.

### W1.2 `taumode=l4l56`

L4 and L5/6 integrate; L2/3 does not.

| Measures | Direction | Basis |
|---|---|---|
| `lat` | none | cascade: L5/6 is off the FF chain (3.0 → 3.0 ms) |
| `lam`, `dec` | up | cascade: 0 → 2.9 ms; 9.2 → 10.3 ms (estimate) |
| `dgr` | none | cascade: 10.4 → 10.3 ms |
| `fb` | down? | inference: the FB source L5/6 responds later and smoother |
| all others | none | inference: no change to the FF chain or the L2/3 and L4 recurrences |

Decision rule: 01 argues that the laminar evidence does not support L5/6 as
a slow store. `l4l56` becomes the default only if it matches E1's `lam` and
`dec` targets better than `all` by more than δ, with `stab` at 0. A result
where `lam` rises but V1 L5/6 still responds after L2/3 is expected and
changes nothing.

### W1.3 `tfb=4`

FB delay of conduction only (Girard et al. 2001: FF and FB axons between V1
and V2 conduct at ~3.5 m/s).

| Measures | Direction | Basis |
|---|---|---|
| `fb` | up | 06 §Lessons: at `tfb=30`, FB reaches only the last 5 of 20 training steps; at `tfb=4`, most of them. H2 |
| `ss` | up | Nurminen et al. 2018: inactivating V2 FB reduces surround suppression in V1. Angelucci et al. 2002: FB spans the full surround, horizontal connections do not. More trained FB, more suppression (inference) |
| `dec` | up? | inference: a shorter FB loop sustains activity after offset |
| `acc`, `noise`, `tacc`, `tdur`, `ctp`, `lat` | none | manuscript §3.6, §3.10.3: FB changes accuracy and noise robustness little; FF onsets do not depend on FB |
| `pr`, `sum`, `lam`, `dgr`, `stab` | none? | no source (inference) |

Decision rule:

- **Default (C8).** `tfb=4` becomes the default if `fb` rises by more than δ
  and `acc` does not fall by more than 2 points.
- **H2.** If `fb` stays within δ of 0 at both delays, the FB deficit is not
  a matter of timing. F3's interventions then decide the training protocol.
- **Nurminen et al. (2018) reproduced** if `ss` minus its `sizetuningffonly`
  value exceeds δ at `tfb=4` (with the confound of §Known confound).

### W1.4 `rctype=full`

`full` recurrence (kernel 3) in all 12 populations.

| Measures | Direction | Basis |
|---|---|---|
| `acc` | down? | manuscript §3.5: maximum validation accuracy 0.82 for `full`, 0.85 for `localdepthwise`, 0.81 for `local` |
| `noise` | up? | manuscript §3.10.3 (supplement): with low activity loss and `middle` target, `full` is the most noise-robust type; CIRCE's L4 sits at `middle` (06 §A laminar reading; inference) |
| `pr`, `sum` | none? | manuscript §3.10.2: at activity loss 0.0002, no type adapts |
| `ctp` | none | manuscript §3.10.2: both `full` with low activity loss and `local` show it |
| `dec` | down? | manuscript §4: `full` recurrent weights converge to slightly negative values; inhibitory recurrence shortens decay (inference) |
| `ss` | down? | inference: a 3×3 kernel reaches less of the surround than the 5×5 per-channel stage. Angelucci et al. 2002: horizontal connections span the summation field |
| `stab` | none? | manuscript §3.5: `full` shows an onset overshoot in early layers, not instability |
| others | none | no mechanism (inference) |

Decision rule: the laminar types (`bio`) follow the user's rule that each
population's type is chosen by biology (decision 2026-11-12). If
`full` matches `bio` within δ on `acc`, `noise`, `dec` and `ss`, the laminar
assignment has no measurable function at this protocol. That result goes to
the user as a cost question (`full` trains in 1.4 h vs. 3.2 h, 06); it
changes no default by itself. A `stab` above 0 removes `full` from wave 5's
combo.

### W1.5 `rcsup=full`

Non-specific `full` recurrence in L2/3 instead of `localdepthwise`.

| Measures | Direction | Basis |
|---|---|---|
| `acc` | down? | manuscript §3.5: `full` 0.82 vs. `localdepthwise` 0.85 |
| `ss` | down? | as W1.4: smaller spatial reach in L2/3 (inference) |
| `pr`, `sum`, `dec`, `fb` | none? | inference; at this protocol no type adapts (manuscript §3.10.2) |
| others | none | the L4 and L5/6 recurrences are unchanged |

Decision rule: `localdepthwise` stays unless `full` matches it within δ on
`ss` and `acc`. In that case, the like-to-like reading of 05 has no
measurable consequence, and 05's open point records it.

### W1.6 `rcsup=none` (H1, adaptation half)

| Measures | Direction | Basis |
|---|---|---|
| `pr`, `sum` | up | H1: the L2/3 recurrence sits at DyRCNN's `output` position, where the manuscript found adaptation and sublinear summation (§3.10.2; 06 §A laminar reading) |
| `noise`, `ctp` | none | H1: these belong to the L4 position |
| `ss` | down | Angelucci et al. 2002: horizontal connections mediate interactions within the summation field (inference: CIRCE's L2/3 recurrence stands for them, 05) |
| `dec` | down | Zeraati et al. 2023: slow timescales arise from recurrent interactions |
| `acc` | down? | manuscript §3.5: no recurrence 0.82 vs. `localdepthwise` 0.85 |
| `fb` | down? | §Known confound: the `ffonly` arm no longer removes an L2/3 recurrence |
| `tdur`, `dgr` | none? | inference |
| others | none | inference |

Decision rule (H1):

- **Testable only where the baseline adapts.** If the baseline's `pr` is not
  below 1 by more than δ, and its k not below 1 by more than δ, the
  `pr` and `sum` cells are inconclusive, not refuted (§Baseline
  expectations). The half then moves to the normalization regime (W5.4 and
  §Consequences for the plan).
- **Supported** if `pr` and `sum` rise by more than δ while `noise` and `ctp`
  stay within δ, and W1.8 shows the mirror pattern.
- **Refuted** if `rcsup=none` lowers `noise` or `ctp` by more than δ while
  leaving `pr` and `sum`.

### W1.7 `rcgran=self`

A scalar self-connection in L4 instead of `local`.

| Measures | Direction | Basis |
|---|---|---|
| `ctp` | down? | manuscript §3.10.2: among the types, `local` gives a contrast-dependent time to peak and `self` does not. Transfer to one population is an inference |
| `acc` | none | manuscript §3.5: `self` and `local` both 0.81 |
| `noise` | none? | no type comparison at the `middle` position for `self` (inference) |
| `lat`, `dec` | none? | inference |
| `ss` | none | 05: L4C has no long horizontal connections, so the L4 recurrence carries no surround |
| others | none | inference |

Decision rule:

- **Position vs. type.** If `ctp` falls as far as in W1.8, the contrast
  effect comes from the `local` type, not merely from a recurrence at the
  L4 position. That weakens H1's position reading for `ctp`.
- **Default.** If `self` matches `local` within δ on `ctp`, `noise` and
  `acc`, `self` is proposed as the L4 default, because `local` carries a
  large gather/scatter overhead (05, 06). The user rules, because it departs
  from the biological assignment.

### W1.8 `rcgran=none` (H1, noise half)

| Measures | Direction | Basis |
|---|---|---|
| `noise`, `ctp` | down | H1: the L4 recurrence sits at DyRCNN's `middle` position, which gave noise robustness and contrast-dependent time to peak (manuscript §3.10.3, §4; 06 §A laminar reading) |
| `pr`, `sum` | none | H1 |
| `dec` | down? | Zeraati et al. 2023; the L5/6 → L4 loop remains (inference) |
| `acc` | none? | manuscript §3.5: no recurrence 0.82 vs. `local` 0.81 |
| `tacc`, `tdur`, `lat`, `dgr`, `fb` | none? | inference |
| `lam`, `ss`, `stab` | none | inference; 05 for `ss` |

Decision rule (H1): supported if `noise` and `ctp` fall by more than δ while
`pr` and `sum` stay within δ. Refuted if it raises `pr` or `sum` by more than
δ while `noise` and `ctp` stay. A `noise` drop with `ctp` unchanged splits
H1's L4 half; progress.md records it.

### W1.9 `rcinf=full`

| Measures | Direction | Basis |
|---|---|---|
| `acc` | none | manuscript §3.5: accuracy differs little between types |
| `dec`, `fb` | none? | inference: L5/6 stays recurrent, only its type changes |
| others | none | inference |

Decision rule: `localdepthwise` stays unless `full` differs by more than δ
on `dec` or `fb` toward E1's targets.

### W1.10 `rcinf=none`

| Measures | Direction | Basis |
|---|---|---|
| `dec` | down | Zeraati et al. 2023: recurrence lengthens timescales; here in L5/6 |
| `fb` | down? | inference: L5/6 is the FB source, and without recurrence its late activity is weaker. §Known confound |
| `noise`, `ctp` | none? | H1 places these in the L4 recurrence and the L5/6 → L4 loop; the loop stays |
| `acc` | none | manuscript §3.5 |
| `ss`, `dgr` | none? | inference |
| others | none | inference |

Decision rule: if `noise` or `ctp` fall by more than δ, the L5/6 recurrence
is part of H1's loop, and progress.md records it. If no primary cell moves,
the L5/6 recurrence is proposed for removal to save its cost (user rules).

### W1.11 `taumode=all, tfb=4` (2×2 corner)

The agent's dynamics recommendation (01).

| Measures | Direction | Basis |
|---|---|---|
| `lat`, `lam`, `dec`, `dgr`, `tacc` | up | as W1.1 (cascade) |
| `fb` | up? | `tfb=4` lets FB enter the training window under `all` (§Cascade estimate) |
| `ss` | up? | as W1.3 |
| `tdur` | up? | as W1.1 |
| `acc`, `noise`, `pr` | none? | as W1.1 |
| `sum`, `ctp`, `stab` | none | as W1.1 |

Interaction prediction (estimate, from the cascade): `fb`(all, 4) − `fb`(all,
30) exceeds `fb`(l4, 4) − `fb`(l4, 30). Under `all` with `tfb=30`, FB reaches
V1 at ~43 ms, after the 40 ms training window, so its weights should stay
near their initialization (std 0.001, SPECS C2).

Decision rule:

- **Default (C8).** This combo becomes the default if `lat` and `lam` move
  toward E1's targets, `fb` exceeds δ, and `acc` stays within 2 points.
- **Interaction confirmed:** `taumode=all` must not be adopted with
  `tfb=30`. C8 records it.

### W1.12 `rcsup=none, rcgran=none` (2×2 corner)

| Measures | Direction | Basis |
|---|---|---|
| `noise`, `ctp` | down | H1, as W1.8 |
| `pr`, `sum` | up | H1, as W1.6 (same testability condition) |
| `dec` | down | Zeraati et al. 2023 |
| `ss` | down | as W1.6 |
| `acc`, `fb` | down? | as W1.6 |
| others | none or none? | as W1.6 and W1.8 |

Interaction prediction (H1, inference): each measure's Δ is close to the sum
of its Δs in W1.6 and W1.8, because H1 gives the two recurrences separate
functions.

Decision rule: if both single ablations leave a measure within δ but the
double ablation moves it by more than δ, the two recurrences are redundant
for that measure. H1's localization is then refuted for it: the function is
distributed over the column.

## Wave 2 — nonlinearity

Wave 2 runs on the slide's dynamics (`taumode=l4`, `tfb=30`). With
`tfb=30`, FB may barely train (H2). The FB-dependent cells (`fb`, `ss`) are
then weak in every wave-2 row; F2 and F3 decide whether wave 2 needs a
changed protocol first.

### Matrix

| Row | Variant | acc | tacc | noise | tdur | pr | sum | ctp | lat | lam | dec | dgr | fb | ss | stab | crf |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W2.1 | `nlmode=path` | none?* | none | none? | none | up? | up? | none? | none | none | up? | none? | up?* | down* | up?* | none? |
| W2.2 | `nlmode=relay` | none* | none | none | none | none? | none? | none? | none | none | none? | none | none? | up?* | none?* | none? |
| W2.3 | `fbint=add` | none* | none | none? | none | none? | none? | none | none | none | up* | none? | none?* | none?* | none? | none |
| W2.4 | `supralin=2` | none?* | none? | none? | none | none? | down? | up? | none? | none | none? | none? | none? | up* | up* | up/down* |
| W2.5 | `nlmode=path, fbint=add` | none?* | none | none? | none | up? | up? | none? | none | none | up? | none? | up?* | down* | up?* | none? |

For `crf`, `up/down` means: slope above 1 at low contrast, below 1 at high.

### W2.1 `nlmode=path` (H3)

Every path is conv → ReLU; FB keeps its gain, now in [1, 2) (07).

| Measures | Direction | Basis |
|---|---|---|
| `ss` | down | H3; 07: no path can suppress. Suppression by FB and layer 6 is documented (Nurminen et al. 2018; Olsen et al. 2012; Zhang et al. 2014). The recurrences stay signed, so some suppression remains (inference) |
| `fb` | up?, sign ≥ 0 | 07: the gain 1 + tanh(ReLU(·)) can only enhance. §Known confound for the sign |
| `stab` | up? | inference: without suppressive paths, loops between populations only excite; N3 and N4 test it first |
| `dec` | up? | inference: excitatory loops sustain activity after offset |
| `pr`, `sum` | up? | inference: less suppression, less adaptation and normalization |
| `acc` | none? | no source; slide 1/6 was not trained before |
| `ctp`, `noise`, `dgr`, `crf` | none? | inference |
| others | none | inference |

Decision rule:

- **H3 supported** if `ss` falls by more than δ. The sign part needs the
  FB-only ablation (§Known confound): with `ffonly`, a negative `fb` in
  `path` mode does not refute H3.
- **H3 refuted** if `ss` stays within δ of `pop`: then the signed
  recurrences carry suppression on their own.
- **Default.** `pop` stays unless `path` matches it on `ss` and `stab` and
  beats it elsewhere by more than δ. Not expected.

### W2.2 `nlmode=relay`

Paths 4–6 compute ReLU(W⁺ * r) − ReLU(W⁻ * r) (07).

| Measures | Direction | Basis |
|---|---|---|
| `ss` | up? | 07: a relay's net sign can change with input strength. Zhang et al. 2014: top-down input facilitates the center and suppresses the surround through local interneurons. Rubin et al. 2015: suppression grows with input strength |
| `stab` | none? | inference: suppression remains possible |
| `acc` | none | inference: `pop` already has signed paths |
| `pr`, `sum`, `ctp`, `dec`, `fb`, `crf` | none? | inference |
| others | none | inference |

Decision rule: `relay` adds about 60% parameters (07). It replaces `pop`
only if it moves `ss` or `fb` toward E1's targets by more than δ with `acc`
within 2 points. Otherwise signed linear paths are the cheaper equivalent.

### W2.3 `fbint=add`

FB into L1/2/3 adds to the drive instead of scaling it.

| Measures | Direction | Basis |
|---|---|---|
| `dec` | up | inference: after offset the gain has no FF drive left to scale, while additive FB can sustain L2/3 by itself |
| `fb`, `ss` | none? | manuscript §3.6: additive and multiplicative FB differ little in DyRCNNx8 |
| `noise` | none? | manuscript §3.10.3: multiplicative FB only marginally more robust than additive |
| `acc` | none | manuscript §3.6 |
| `pr`, `sum`, `dgr`, `stab` | none? | inference |
| others | none | inference |

Decision rule: `mul` stays unless `add` matches E1's `fb` and `ss` targets
better by more than δ. A `dec` that rises past E1's decay targets counts
for `mul`.

### W2.4 `supralin=2` (H4)

Population nonlinearity with exponent 2 (07; `SupraLinearity`).

| Measures | Direction | Basis |
|---|---|---|
| `crf` | above 1 at low, below 1 at high contrast | H4; Rubin et al. 2015: for weak stimuli, summation is linear or supralinear; for strong, sublinear |
| `ss` | up | Rubin et al. 2015: surround suppression emerges from supralinear units with strong recurrent excitation and feedback inhibition |
| `stab` | up | 07: risk of runaway activity without explicit inhibition |
| `sum` | down? | Rubin et al. 2015: sublinear summation at strong input |
| `ctp` | up? | inference: an expansive nonlinearity raises the effective gain with the response, which speeds strong responses |
| `acc` | none? | inference |
| others | none or none? | inference |

Decision rule:

- **H4 supported** if `crf` crosses 1 as predicted with `supralin=2` and not
  with `supralin=1`, while `stab` stays at 0.
- **H4 refuted** if the slopes do not cross 1 in a stable model.
- **Unstable** (`stab` > 0 in most seeds): explicit divisive normalization
  (I15) replaces `supralin=2`, as 07 and tracks.md say.

### W2.5 `nlmode=path, fbint=add` (slide 1/6 exactly)

| Measures | Direction | Basis |
|---|---|---|
| `ss` | down | as W2.1, and FB is now a non-negative additive drive (07) |
| `fb` | up?, sign ≥ 0 | as W2.1 |
| `stab`, `dec`, `pr`, `sum` | up? | as W2.1 and W2.3 |
| `acc` | none? | inference |
| others | none or none? | as W2.1 |

Decision rule: this row is the reference to the slide. It supports the
baseline if `ss` is lower than in `pop` by more than δ at equal `acc`. If it
matches `pop` on every primary cell, the argument for signed paths (07) has
no measurable consequence in CIRCE, and 07 records it.

## Wave 3 — input routing

Both rows run on the slide's dynamics.

### Matrix

| Row | Variant | acc | tacc | noise | tdur | pr | sum | ctp | lat | lam | dec | dgr | fb | ss | stab |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W3.1 | `sktarget=l23` | none* | none | none | none | none | none | none | none* | none | none | none | none | none | none |
| W3.2 | `lgninf=true` | none | none | none? | none | none | none | none | none | down?* | none | none | none? | none | none |

### W3.1 `sktarget=l23`

| Measures | Direction | Basis |
|---|---|---|
| all | none | manuscript §3.6, §3.7: skip weights stay small and skips change little, and the skip delay has no effect. 02: the skip starts at 1/30 and 1/10 of path 1's scale |

Decision rule: `l4` stays unless `l23` differs by more than δ toward E1's
targets on `acc` or `lat`. A null result is the expected outcome and
confirms that the FF laminar default (02) costs nothing. C10 records the
trained skip-to-path-1 weight ratios against the FLN ratios (I6).

### W3.2 `lgninf=true`

| Measures | Direction | Basis |
|---|---|---|
| `lam` | down? | Self et al. 2013: the V1 response starts at 40 ms in layers 4 and 6 together. Cascade: under `taumode=l4`, V1_L56 then responds in the first stimulus step, at or before L4 (`lam` ≤ 0) |
| `noise`, `fb` | none? | inference: V1 L5/6 sends FB to no lower area |
| others | none | inference |

The `lam` cell is low-confidence for a design reason. Under the slide's
dynamics `lam` is already ≈ 0, so `lgninf` can move it by about one step at
most (cascade). Under `taumode=all` it would move `lam` from 5.9 to 2.5 ms
(estimate).

Decision rule: `lgninf=true` becomes the default if, under the dynamics C8
decides, V1_L56 responds within one step of V1_L4 (Self et al. 2013) with
no cost elsewhere. On the slide's dynamics, a null result is inconclusive,
not a refutation.

## Wave 4 — sizes

### Matrix

| Row | Variant | acc | tacc | noise | tdur | pr | sum | ctp | lat | lam | dec | dgr | fb | ss | stab |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W4.1 | `alpha=0.5` | down?* | none | none | none | none* | none* | none* | none* | none | none* | none* | none | none | none |
| W4.2 | `alpha=0.75` | up?* | none | none | none | none* | none* | none* | none* | none | none* | none* | none | none | none |
| W4.3 | `alpha=1, cbase=16` | none?* | none | none? | none | none* | none* | none* | none* | none | none* | none* | none? | none | none? |

### W4.1–W4.3 `alpha`

| Measures | Direction | Basis |
|---|---|---|
| `acc` | down? (0.5), up? (0.75), none? (α = 1) | inference: α sets the channel growth along the hierarchy (04). At α = 1, V1 L4 has 16 channels instead of 25, and the higher areas are wider |
| dynamics measures | none | inference: α changes widths, not the time structure |

Decision rule:

- **Dynamics must not depend on size.** If any dynamics primary cell (`pr`,
  `sum`, `ctp`, `lat`, `dec`, `dgr`) moves by more than δ, the dynamics
  results of the other waves hold only at α = 0.6. C10 states that caveat.
- **Default.** α changes only if the accuracy gain is worth the GPU hours
  (alpha 0.75: 5.0 h; α = 1: 7.0 h vs. 3.2 h, 06). The user rules, because
  the size follows the training budget (decision 2026-11-12).

## Wave 5 — training protocol

All wave-5 rows keep `rctype=bio` except W5.4.

### Matrix

| Row | Variant | acc | tacc | noise | tdur | pr | sum | ctp | lat | lam | dec | dgr | fb | ss | stab |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W5.1 | `activityloss=1.0` | down* | none? | down* | none? | down?* | down?* | down? | none | none | down? | none? | none? | up? | none* |
| W5.2 | `pattern=1011` | none* | none | none | none | none? | none? | none | none | none | down?* | none | none | none | none |
| W5.3 | `activityloss=1.0, pattern=1011` | down?* | none? | down* | none? | none?* | down? | down? | none | none | down? | none? | none? | up? | none |
| W5.4 | `rctype=full, activityloss=1.0, pattern=1011` | down?* | none? | down* | none? | down* | down* | down* | none | none | down? | none? | none? | up? | none |

### W5.1 `activityloss=1.0`

| Measures | Direction | Basis |
|---|---|---|
| `acc` | down | manuscript §3.3: activity loss weights above ~0.5 cost accuracy |
| `noise` | down | manuscript §3.10.3: higher activity loss reduces noise robustness |
| `pr`, `sum` | down? | manuscript §3.10.2: high activity loss gives adaptation and sublinear summation, shown for `full`; CIRCE keeps `bio` here |
| `ctp` | down? | manuscript §3.10.2: the contrast effect appears for `full` only with low activity loss |
| `dec` | down? | manuscript §3.3: activity loss promotes stronger inhibitory recurrent weights (inference: shorter decay) |
| `ss` | up? | inference from the same inhibitory recurrence |
| `stab` | none | manuscript §3.10.1: stable at every tested weight |
| others | none or none? | inference |

Decision rule: 0.0002 stays the default (manuscript §3.3) unless `pr` and
`sum` move toward Groen et al. (2022) by more than δ with `acc` within 2
points.

### W5.2 `pattern=1011`

| Measures | Direction | Basis |
|---|---|---|
| `dec` | down? | manuscript §3.6: patterns with null input reduce the responses during null periods |
| `acc` | none | manuscript §3.3: 1011 improves accuracy only at high activity loss |
| `pr`, `sum` | none? | inference |
| others | none | inference |

Decision rule: `pattern=1` stays unless `dec` moves toward E1's decay targets
by more than δ with `acc` within 2 points.

### W5.3 `activityloss=1.0, pattern=1011` (laminar types)

| Measures | Direction | Basis |
|---|---|---|
| `noise` | down | as W5.1 |
| `pr` | none? | manuscript §3.10.2: in this regime only `full` adapts; `local` and `localdepthwise` do not |
| `sum`, `ctp`, `dec` | down? | as W5.1 |
| `acc` | down? | as W5.1; 1011 partly offsets the loss (manuscript §3.3) |
| `ss` | up? | as W5.1 |
| others | none or none? | inference |

### W5.4 `rctype=full, activityloss=1.0, pattern=1011` (the manuscript's normalization regime)

| Measures | Direction | Basis |
|---|---|---|
| `pr` | down: below 1 at intervals ≤ 8 ms | manuscript §3.10.2, §4; Groen et al. 2022: the second response is suppressed at short intervals |
| `sum` | down | manuscript §3.10.2, §4 |
| `ctp` | down | manuscript §4: this regime does not reproduce the contrast-dependent time to peak |
| `noise` | down | manuscript §4 |
| `acc` | down? | as W5.3 |
| `dec` | down?, `ss` up? | as W5.1 |
| others | none or none? | inference |

Decision rule for W5.3 and W5.4 together:

- **Transfer of the manuscript's regime.** It transfers to CIRCE if W5.4
  gives `pr` below 1 and `sum` below the baseline's by more than δ. If not,
  the regime depends on DyRCNN's one-population area, and C10 records that
  CIRCE's laminar split changes it.
- **Type vs. regime.** If W5.4 adapts and W5.3 does not, adaptation in
  CIRCE needs `full` recurrence, as in DyRCNNx8. H1's adaptation half can
  then be tested only by ablating L2/3 inside this regime (§Consequences for
  the plan).
- **Default.** No default changes from wave 5 alone: the manuscript chose
  the low activity loss for accuracy, and the user rules on any trade of
  accuracy for normalization.

## Consequences for the plan

These findings came up while writing the predictions. Each needs a change
outside this file; the orchestrating session decides.

1. **H1's adaptation half needs the normalization regime.** At the wave-1
   protocol the baseline should not adapt (§Baseline expectations), so
   `rcsup=none` cannot remove adaptation. Proposed: two wave-5 combos,
   `{rcsup: full, rcgran: full, rcinf: full, activityloss: 1.0, pattern: '1011'}`
   and the same with `rcsup: none` (`config_circe.yaml`, 06).
2. **`ffonly` confounds FB with recurrence.** `fb` and the `ffonly` arm of
   `ss` remove the recurrences and path 4 as well. Proposed: a CIRCE switch
   that disables only paths 5 and 6 (and an `fbonly`-style experiment
   parameter), so `fb_effect` isolates FB (C2/C3, B3, C5).
3. **H6 needs rewording** to "decay grows beyond the cascade only if tau or
   recurrence differs between areas" (progress.md).
4. **H5's area order does not discriminate** between `taumode` values; its
   test is the step size `lat` (progress.md).
5. **`lgninf` is nearly untestable on the slide's dynamics.** Proposed:
   rerun `lgninf=true` under the dynamics C8 decides, beside the laminar
   ablations (C8, I40).
6. **Under `taumode=all`, `tfb=30` keeps FB out of the training window**
   (§Cascade estimate). F2 should probe that cell too.

## Sources

Each entry was checked against its Crossref record (title, first author,
journal, volume, pages) on 2026-12-26. "Abstract" means the claims cited here
are stated in the abstract, read via PubMed on 2026-12-26. "Full text" means
they were read in the full text.

| Reference | Used for | Checked |
|---|---|---|
| Angelucci A, Levitt JB, Walton EJ, Hupé JM, et al. (2002). Circuits for local and global signal integration in primary visual cortex. *J Neurosci* 22:8633–46. [doi:10.1523/JNEUROSCI.22-19-08633.2002](https://doi.org/10.1523/JNEUROSCI.22-19-08633.2002) | horizontal connections span the summation field; FB spans the full surround | record; abstract |
| Girard P, Hupé JM, Bullier J (2001). Feedforward and feedback connections between areas V1 and V2 of the monkey have similar rapid conduction velocities. *J Neurophysiol* 85:1328–31. [doi:10.1152/jn.2001.85.3.1328](https://doi.org/10.1152/jn.2001.85.3.1328) | `tfb=4`: FF and FB conduct at ~3.5 m/s | record; abstract |
| Groen IIA, Piantoni G, Montenegro S, Flinker A, et al. (2022). Temporal dynamics of neural responses in human visual cortex. *J Neurosci* 42:7562–80. [doi:10.1523/JNEUROSCI.1812-21.2022](https://doi.org/10.1523/JNEUROSCI.1812-21.2022) | adaptation at short intervals, latency falls with contrast | record; abstract (the publisher abstract stored in the manuscript's bibliography, `dynamic_vision.bib`) |
| Gutzen R, Lindsay GW (2026). Modeling dynamical vision with biologically plausible recurrent convolutional networks. Preprint, 25 June 2026. `~/01_PROJECTS/Modeling_Dynamical_Vision/manuscript/main.tex`. Earlier version: bioRxiv [doi:10.1101/2025.08.11.669756](https://doi.org/10.1101/2025.08.11.669756) | DyRCNNx8 scans, cited as "manuscript §…": accuracies per type (§3.5), FB and skip (§3.6), τ (§3.7), activity loss and pattern (§3.3), stability (§3.10.1), Groen comparison (§3.10.2), noise (§3.10.3), regimes (§4) | full text of the 2026 version (`main.tex`); Crossref record of the 2025 bioRxiv version (title and authors match) |
| Murray JD, Bernacchia A, Freedman DJ, Romo R, et al. (2014). A hierarchy of intrinsic timescales across primate cortex. *Nat Neurosci* 17:1661–3. [doi:10.1038/nn.3862](https://doi.org/10.1038/nn.3862) | H6 background: timescales of intrinsic fluctuations increase along the hierarchy | record; abstract |
| Nurminen L, Merlin S, Bijanzadeh M, Federer F, Angelucci A (2018). Top-down feedback controls spatial summation and response amplitude in primate visual cortex. *Nat Commun* 9:2281. [doi:10.1038/s41467-018-04500-5](https://doi.org/10.1038/s41467-018-04500-5) | reducing V2 FB reduces surround suppression in V1 | record; abstract |
| Olsen SR, Bortone DS, Adesnik H, Scanziani M (2012). Gain control by layer six in cortical circuits of vision. *Nature* 483:47–52. [doi:10.1038/nature10835](https://doi.org/10.1038/nature10835) | layer 6 controls the gain of upper layers (mouse V1) | record; abstract |
| Rubin DB, Van Hooser SD, Miller KD (2015). The stabilized supralinear network: a unifying circuit motif underlying multi-input integration in sensory cortex. *Neuron* 85:402–17. [doi:10.1016/j.neuron.2014.12.026](https://doi.org/10.1016/j.neuron.2014.12.026) | surround suppression and sublinear summation from supralinear units; linear or supralinear summation for weak input | record; abstract |
| Schmolesky MT, Wang Y, Hanes DP, Thompson KG, et al. (1998). Signal timing across the macaque visual system. *J Neurophysiol* 79:3272–8. [doi:10.1152/jn.1998.79.6.3272](https://doi.org/10.1152/jn.1998.79.6.3272) | V1 first; V2 and V4 progressively later | record; abstract. The latency values (10–20 ms steps) are from memory |
| Self MW, van Kerkoerle T, Supèr H, Roelfsema PR (2013). Distinct roles of the cortical layers of area V1 in figure-ground segregation. *Curr Biol* 23:2121–9. [doi:10.1016/j.cub.2013.09.013](https://doi.org/10.1016/j.cub.2013.09.013) | V1 response starts at 40 ms in layers 4 and 6; FB inputs to layers 1, 2 and 5 later | record; abstract |
| Zeraati R, Shi YL, Steinmetz NA, Gieselmann MA, et al. (2023). Intrinsic timescales in the visual cortex change with selective attention and reflect spatial connectivity. *Nat Commun* 14:1858. [doi:10.1038/s41467-023-37613-7](https://doi.org/10.1038/s41467-023-37613-7) | slow timescales arise from recurrent interactions | record; abstract |
| Zhang S, Xu M, Kamigaki T, Hoang Do JP, et al. (2014). Long-range and local circuits for top-down modulation of visual cortex processing. *Science* 345:660–5. [doi:10.1126/science.1254126](https://doi.org/10.1126/science.1254126) | top-down input: center facilitation (VIP), surround suppression (SOM), mouse | record; abstract |

## Appendix: cascade script

Run with the project's Python; it needs only NumPy.

```python
import numpy as np
dt, tau = 2.0, 5.0
T, t_on, t_off = 200, 2, 62          # ms; `response`: tintro 2, tstim 60
areas = ["V1", "V2", "V4", "IT"]; layers = ["L4", "L23", "L56"]

def run(integrating, lgn=False):
    n = int(T / dt); x = {f"{a}_{l}": 0.0 for a in areas for l in layers}
    rec = {k: [] for k in x}
    for i in range(n):
        s = 1.0 if t_on <= i * dt < t_off else 0.0
        prev = s
        for a in areas:
            for l in layers:
                k = f"{a}_{l}"
                if l == "L4": inp = prev
                elif l == "L23": inp = x[f"{a}_L4"]
                else: inp = x[f"{a}_L23"] + (s if lgn and a == "V1" else 0.0)
                x[k] = x[k] + dt / tau * (-x[k] + inp) if l in integrating else inp
                rec[k].append(x[k])
            prev = x[f"{a}_L23"]
    t = np.arange(n) * dt; out = {}
    for k, r in rec.items():
        r = np.array(r); pk = r.max(); i = np.argmax(r >= pk / 2)
        onset = np.interp(pk / 2, [r[i-1], r[i]], [t[i-1], t[i]]) - t_on
        j0 = np.searchsorted(t, t_off) - 1; v0 = r[j0]
        j = np.argmax(r[j0:] <= v0 / np.e) + j0
        decay = np.interp(v0 / np.e, [r[j], r[j-1]], [t[j], t[j-1]]) - t[j0]
        out[k] = (onset, decay)
    return out

for mode, integ in [("l4", {"L4"}), ("all", {"L4", "L23", "L56"}),
                    ("l4l56", {"L4", "L56"})]:
    o = run(integ)
    on4 = [o[f"{a}_L4"][0] for a in areas]
    dec = {a: np.mean([o[f"{a}_{l}"][1] for l in layers]) for a in areas}
    print(mode, "lat", np.diff(on4).mean().round(1),
          "lam", round(o["V1_L56"][0] - o["V1_L4"][0], 1),
          "dec", round(np.mean(list(dec.values())), 1),
          "dgr", round(dec["IT"] - dec["V1"], 1))
```

## Amendments

Append-only. Each entry: date, row and cell, the change, and its reason.
E1's numbers enter here per measure when `targets.md` exists.

### 2026-12-26 — S2: δ, seeds, verdicts, `ctp`, H5

Source of every number below: [log/S2.md](log/S2.md) unless stated. Seed
SDs come from DyRCNNx8 (B2) and stand in for CIRCE's until wave 1.

**A1 · δ per measure (all rows).** δ is now the smallest difference that
matters, in the measure's unit. It replaces "twice the seed SD" of §How to
read this register. The rule (agent's choice): about a quarter of the
measure's reference scale. The last column is the difference that S2's seed
design (5 seeds per variant, 10 for the baseline) detects with power 0.8.

| Code | δ | Reference scale | Detectable (5 seeds per variant, 10 baseline) |
|---|---|---|---|
| `acc` | 0.02 | 06 §Reading the results; unchanged | 0.016 |
| `tacc` | 1 ms | IT solves objects ~5 model ms after V1 onset (`targets.md` §7) | 2.0 ms |
| `noise` | 0.05 | DyRCNN `rctarget=middle` minus `output`, 0.25 | 0.11 |
| `tdur` | 1 ms | saturation at 4–6 model ms (`targets.md` §7) | 2.0 ms |
| `pr` | 0.1 | 1.0 minus the cortical 0.55 (`targets.md` §6) | 0.011 (V1), 0.020 (V2) |
| `sum` | 0.15 | 1.0 minus the cortical 0.44 (`targets.md` §6) | 0.033 (V1), 0.20 (V2) |
| `ctp` | 0.9 ms | cortical onset delay at contrast 0.1 vs. 1.0, 3.7 model ms (A3) | 0.27 ms (V1) |
| `lat` | 0.5 ms | area step ~2 model ms (`targets.md` §1, from memory there) | 0.63 ms |
| `lam` | 0.5 ms | L2/3 ~2 model ms after L4 (`targets.md` §2) | 0.50 ms (proxy) |
| `dec` | 1 ms | V1 decay 3.5–5 model ms (`targets.md` §3) | 0.98 ms |
| `dgr` | 2.5 ms | the cascade's 10.4 ms | 2.0 ms |
| `fb` | 5% of the late response without FB | cortical \|FB effect\| 15–25% (`targets.md` §4) | not calibrated |
| `ss` | 0.15 | V1 patch suppression index 0.58 (`targets.md` §5) | not calibrated |
| `crf` | 0.25 | the linear slope 1 | not calibrated |
| `stab` | any population silent or running away in at least one seed | — | rule, not a test |

Wave 5's comparisons pair a regime-D baseline with a regime-M variant; their
detectable differences are in log/S2.md. The seeds of the uncalibrated
measures follow from the re-estimate after wave 1 (06 §Seeds per wave).

**A2 · Verdict per cell (replaces §How to read this register, "Verdict per
cell").** The test is Welch's t test on the seed means, variant against
baseline, two-sided, α = 0.05.

- `up` or `down`: supported if p < 0.05 with the predicted sign;
  contradicted if p < 0.05 with the other sign; inconclusive otherwise. A
  supported cell with |Δ| < δ is recorded as "supported, below δ".
- `none`: supported if the 90% CI of Δ lies inside ±δ (two one-sided
  tests); contradicted if p < 0.05 and |Δ| ≥ δ; inconclusive otherwise.
- In the decision rules, "Δ exceeds δ" and "moves by more than δ" mean
  p < 0.05 in that direction; "within δ" means the 90% CI inside ±δ.
- **Reason.** Under the old rule, a cell passed only if the observed Δ
  exceeded the difference detectable at power 0.8. A true effect of exactly
  that size then passes about half the time, not 80% (inference from the
  definition of power). Welch's test keeps α when the arms' SDs differ,
  which the unequal seed counts would otherwise break (log/S2.md §Method).
- **Comparisons between two variants** (W1.7 against W1.8, the
  interactions of W1.11 and W1.12, W5.3 against W5.4) use the same test.
  They have less power: an interaction contrast Δ₁₂ − Δ₆ − Δ₈ has variance
  0.7 σ² against 0.3 σ² for one comparison with the baseline, so its
  detectable difference is about 1.5 times larger (computed).

**A3 · `ctp` is redefined on onset latency (every `ctp` cell).** B2 found
`peak_time` unusable: it is quantized to `dt` (seed SD 0 in every area in
regime M) and sits at the end of the trace in V4 and IT in regime D.

- **New scalar:** onset latency (C5, half of peak) at contrast 0.1 minus at
  contrast 1.0, V1_L4 (V1_L23 beside it). Up means stronger contrast
  dependence. The 06 row reads "onset latency vs. contrast".
- **Target:** 3.7 model ms at k = 10. Computed from `targets.md` §6: onset
  136 ms at 6.25%, 105 ms at 12.5% and 78 ms at 100% contrast;
  log-interpolated 115 ms at 10%; 37 ms difference.
- **The directions stay.** A linear system's half-peak latency does not
  depend on amplitude, because the threshold scales with the peak
  (inference, as §Measures argues for the time to peak). So the `none`
  cells of linear changes stand. The manuscript's basis for the `ctp` cells
  (§3.10.2) concerns the time to peak; its transfer to onset latency is an
  inference. In the cortex both shift with contrast (`targets.md` §6).
- **Baseline expectation:** > 0 but small. DyRCNN's V1 value is 0.36 ms in
  regimes D and M (B2), below one step.
- **Wave 5 caveat.** In regime M the scalar is heavy-tailed for some DyRCNN
  variants (seed SD 23–26 ms for `local` and `none`, against 0.12 ms for
  `full`). The `ctp` cells of W5.1, W5.3 and W5.4 are inconclusive unless
  CIRCE's own seed SD is small. A robust scalar (the slope of onset latency
  against log contrast over all contrasts) may replace it in a later
  amendment, before wave 5 runs.

**A4 · Resolution note (§Measures, "Onsets resolve to about one step").**
The note is replaced. Interpolated half-peak onsets resolve well below one
step: their seed SD is 0.01–0.07 ms in regime M and 0.02–1.4 ms in regime D
(B2). Only an onset within the first step after stimulus onset is not
resolved (B2 §Method). The δ of `lat` and `lam` in A1 applies.

**A5 · H5 rows use B2's latency step (§Baseline expectations `lat`; W1.1,
W1.11; §Hypotheses H5).**

- **Baseline expectation of `lat`:** about 2.4 ms per area, the step that
  DyRCNNx8 shows in regime D, CIRCE's training regime (B2: V2 − V1 2.45 ±
  0.22, V4 − V2 1.84 ± 0.23, IT − V4 3.02 ± 1.00 ms; mean 2.44 ± 0.47).
  The cascade's 3.0 ms stays beside it. The area order held in every seed
  of all 15 DyRCNN `response` models (B2), which confirms consequence 2 of
  §Baseline expectations.
- **W1.1 and W1.11, `lat` up:** the expected size is about twice the
  baseline step, ≈ 4.8 ms (inference: B2's step times the cascade's ratio
  5.9/3.0). The design detects 0.63 ms, so the cell is well powered.
- **H5, latency part:** supported if `lat` rises (A2); refuted if `lat`
  stays within δ = 0.5 ms of the baseline (A2).
- **A consequence for the default rules of W1.1 and W1.11 (inference; no
  rule changes).** At k = 10 the cortical area step is ~2 model ms and the
  L2/3 gap ~2 model ms (`targets.md` §1, §2). The baseline step (2.4–3.0
  ms) already lies near the area target, and `all` doubles it. `all` gives
  `lam` ≈ 5.9 ms (cascade), which overshoots 2 ms by more than the
  baseline's 0 falls short. So "`lat` and `lam` move toward E1's targets"
  may fail for `all`, while `l4l56` (cascade: `lam` 2.9 ms, `lat`
  unchanged) moves toward them. k itself rests on tau (`targets.md` §Model
  time), so C8 should judge `lat`, `lam` and k together.

**A6 · Cells that the seed design leaves underpowered.** `tacc`, `tdur`,
`noise`, `sum` at V2_L23, and the equivalence of `lat` (power 0.52) do not
reach power 0.8 at δ (A1). A cell on these whose effect is smaller than the
detectable difference is expected to be inconclusive, and that outcome
changes no rule. For H1's noise half (W1.8, W1.12), a drop in `noise`
smaller than 0.11 stays inconclusive; DyRCNN's `middle`–`output`
difference was 0.25.
