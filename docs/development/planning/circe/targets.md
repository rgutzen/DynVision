# CIRCE — quantitative targets

Status: E1, 2026-12-26. Feeds S1 (`predictions.md`), C8 (tau anchors) and
C10 (`results.md`). Log entry: [log/E1.md](log/E1.md).

This file gives a number for each measure of
[06 §What is compared](06-variants.md) and of B3. Each number states the
species, the recording method, the stimulus and its value in model ms. Each
claim carries a source or a label, as [README.md](README.md) §Format says.
The sources and their check status are in §Sources. A value marked **data**
was computed in this item from published data; the script and its output are
in the log entry.

## Model time

CIRCE's time is not cortical time. Three facts set the conversion:

- **Step and tau.** CIRCE runs at dt = 2 ms with tau = 5 ms, and trains on 40
  ms (20 steps) per sample (`dynvision/configs/config_circe.yaml`).
- **Engineering time.** The FF paths carry no delay: within one step, the
  signal passes L4, L2/3 and L5/6 of every area in order (architecture.md
  §Execution graph). Latency between populations arises only from the Euler
  steps.
- **No retina or LGN.** The image enters V1 L4 directly. Cortical V1 responds
  40–65 ms after stimulus onset (Self et al. 2013; Schmolesky et al. 1998), and
  most of that delay precedes V1.

**Three conversions follow.** Each table names the one it uses.

1. **Dimensionless measures need none.** Ratios, exponents and suppression
   indices compare directly.
2. **Latencies are relative.** A cortical latency becomes a latency after the
   onset of the reference population: V1 for areas, V1 L4 for layers. The
   model's V1 L4 onset is the zero.
3. **Durations are compressed by a factor k.** A cortical duration t becomes
   t/k model ms. This file uses **k = 10** (estimate, range 9–15). Two anchors
   agree:
   - The DyRCNN manuscript maps the Groen et al. (2022) paradigm onto the model
     with 10 ms pulses for the 134 ms cortical pulses, so k = 13.4 (Gutzen &
     Lindsay 2026, §Temporal dynamics; full text).
   - Human V1 decays to 1/e within 35–50 ms after the response to a stimulus
     ends (§3, data; up to 60 ms after the 500 ms pulses). One Euler stage at
     tau = 5 ms and dt = 2 ms decays to 1/e in 3.9 ms (computed). So k ≈ 9–15.

   *Inference:* k ≈ 10 makes CIRCE's current tau the V1 value. A nominal
   conversion (k = 1) would need cortical taus of 35–300 ms and training
   horizons near 1 s, i.e. ~500 steps instead of 20; the training budget of
   [04](04-population-sizes.md) does not allow that. C8 should replace the
   estimate by a measurement: k = (V1 decay, cortex) / (V1 L2/3 decay, trained
   baseline).

Every table gives the cortical value and the model value at k = 10. The
nominal model value equals the cortical value.

## 1 · Onset latency per area

Measure: `onset_latency` of C5 (half of peak), per area, experiment
`response`. Conversion 2 and 3.

| Area | Cortical onset | Relative to V1 | Model ms (k = 10) | Species, method, stimulus | Source |
|---|---|---|---|---|---|
| V1 | 65 ms (median) | 0 | 0 | macaque, anesthetized; single units; flashed stimuli | Schmolesky et al. 1998, value as reported by Thirunavukkarasu et al. 2026 |
| V2 | ~86 ms (mean) | ~+20 ms | ~2 | as V1 | Schmolesky et al. 1998, value **from memory** |
| V4 | ~104 ms (mean) | ~+39 ms | ~4 | as V1 | Schmolesky et al. 1998, value **from memory** |
| IT | not established here | > V4 | > V4 | — | gap G1 |
| V1 | 70–73 ms (half of peak) | — | — | human; ECoG broadband 50–200 Hz; full-contrast noise patterns, 17–533 ms | Groen et al. 2022, **data** |

- **The order V1 < V2 < V4 is verified.** V1 responds first; V2 and V4 respond
  progressively later and with broader distributions (Schmolesky et al. 1998,
  abstract).
- **Latencies compare only within one study.** Anesthesia, stimulus and
  latency criterion shift absolute values by tens of ms (*inference*: the V1
  values above span 40 ms awake laminar, 65 ms anesthetized single units, 70
  ms human broadband). So the targets are the differences, not the absolute
  values.
- **The differences include conduction.** FF and FB axons between V1 and V2
  conduct at ~3.5 m/s (Girard et al. 2001), ~3–9 ms per stage (01,
  *inference*). In engineering time CIRCE has no conduction, so its
  differences may fall short of the table by up to ~1 model ms per stage
  (*inference*).
- *Inference:* at the baseline (`taumode=l4`), each area adds one Euler stage.
  One stage reaches half of its step response after 2.7 ms (computed), close to
  the ~2 model ms per stage above.

## 2 · Onset latency per V1 layer

Measure: `onset_latency` per V1 population, experiment `response`. CIRCE's
V1 L4 stands for 4C; 4A and 4B count toward L2/3 (decisions.md,
2026-11-12). Conversion 2 and 3.

| Population | Cortical latency after L4(C) | Model ms (k = 10) | Species, method, stimulus | Source |
|---|---|---|---|---|
| V1_L4 | 0 (onset 40 ms after stimulus) | 0 | macaque, awake; laminar MUA and CSD; texture figure-ground | Self et al. 2013 |
| V1_L4 | 0 (spiking ~23 ms, current sinks ~39 ms after stimulus) | 0 | macaque, anesthetized; laminar CSD and MUA; grating in the RF | Bijanzadeh et al. 2018 |
| V1_L4 (4Cβ part) | +20 ms vs. 4Cα | +2 | macaque, anesthetized; units; flashing spots | Nowak et al. 1995 |
| V1_L23 | +23 ms (L2/3 and L1 current sinks) | +2.3 | as Bijanzadeh, CSD | Bijanzadeh et al. 2018 |
| V1_L23 | +30 ms (boundary signal, upper L4 and superficial) | +3 | as Self | Self et al. 2013 |
| V1_L23 (4B part) | 0 (4B as early as 4Cα) | 0 | as Nowak | Nowak et al. 1995 |
| V1_L56 | +14 ms (upper deep) / +61 ms (lower deep), current sinks | +1.4 / +6.1 | as Bijanzadeh, CSD | Bijanzadeh et al. 2018 |
| V1_L56 | 0 (L6 with L4, LGN input) | 0 | as Self | Self et al. 2013 |
| FB recipients (L1, L2, L5) | +60 ms (FB input) | +6 | as Self | Self et al. 2013 |

- **The target order is L4 ≤ L2/3 < FB-recipient input**, as 06 states. The
  numbers give the gaps: ~2 model ms for L2/3, ~6 for FB input.
- **L5/6 has two answers.** Layer 6 receives LGN input and starts with L4
  (Self et al. 2013); current sinks in the lower deep layers start 61 ms later
  (Bijanzadeh et al. 2018). *Inference:* CIRCE's V1 L5/6 receives the image
  only with `lgninf=true`, so only that variant can match an L6 onset at 0.
- **CIRCE's L4 merges a fast and a slow input.** 4Cα and 4B respond first, and
  4Cβ 20 ms later (Nowak et al. 1995). The model's single L4 latency should
  fall between them (*inference*).

## 3 · Decay and intrinsic timescales

Measure: `decay_time` of C5 (1/e after stimulus offset), experiments
`response` and `stability`. It stands for the intrinsic timescale, because the
model has no spontaneous fluctuations (progress.md, I31). Conversion 3.

### Per area

| Area | Cortical value | Model ms (k = 10) | Measure | Species, method, stimulus | Source |
|---|---|---|---|---|---|
| V1 | 35–50 ms (51–61 ms after 500 ms pulses at 50–100% contrast) | 3.5–5 | 1/e decay after offset, measured from offset + 70–80 ms latency | human; ECoG broadband; full-contrast noise, 134–533 ms | Groen et al. 2022, **data** |
| V1, MT (and LGN) | offset latency shorter than onset latency by several to tens of ms | — | response turn-off vs. turn-on | macaque; single units; pseudorandom preferred/antipreferred sequences | Bair et al. 2002 |
| MT | ~77 ms; areas span 50–350 ms | ~8 | spike-count autocorrelation, spontaneous | macaque; single units; fixation foreperiod | Murray et al. 2014 (range: full text; MT value **from memory**) |
| V4 | slow 86 ms (spontaneous), 136 ms (stimulus-driven) | 8.6–13.6 | autocorrelation, two timescales | macaque; laminar arrays pooled over layers; fixation and attention tasks | Zeraati et al. 2023 |
| V4 | fast 8.9 ms (spontaneous), 5.1 ms (stimulus-driven) | 0.5–0.9 | as above | as above | Zeraati et al. 2023 |
| IT | firing persists 200–300 ms after a 16 ms stimulus | ≤ 20–30 | response duration, not a 1/e time: an upper bound | macaque; single units; unmasked faces | Rolls & Tovee 1994 |
| cortex-wide | 10–50 ms, shortest in sensorimotor and early visual cortex | 1–5 | timescale of fast fluctuations | human; intracranial EEG | Gao et al. 2020 |

- **The target is a decay that grows along the hierarchy**: V1 3.5–5, V4
  ~9–14, IT ≤ 20–30 model ms. The methods differ between rows, so the ratio
  IT/V1 ≈ 4–6 is an **estimate**.
- **The V4 fast timescale lies below one model step** (dt = 2 ms at k = 10
  is 20 cortical ms). CIRCE cannot resolve it.
- **The V1 decay is noisy.** The 1/e level lies at 1.4–3.5% signal change,
  near the noise of the electrode average (**data**).

### Per layer

| Layers | Cortical value | Model target | Species, method | Source |
|---|---|---|---|---|
| superficial vs. deep | 1/f slope steepest in superficial layers; modeled by longer time constants there | decay(L2/3) > decay(L5/6); no number | human, macaque, mouse; laminar recordings | Halgren et al. 2021 (preprint) |

The laminar difference has a sign but no number here (gap G2).

## 4 · FB effect

Measure: `late_response` with FB minus without (C5 `fb_effect`), experiment
`feedbackeffect` (B3: 80 ms stimulus, `ffonly` true vs. false), and per
aperture radius in `sizetuning` vs. `sizetuningffonly`. Conversion 1 for
magnitudes, 3 for timing.

| Measure | Cortical value | Model target | Species, method, stimulus | Source |
|---|---|---|---|---|
| Response to an RF-sized grating, FB intact vs. reduced | 43.8 vs. 35.1 spikes/s: FB adds +25% of the response without FB (per-cell mean reduction 32%) | FB effect > 0 at radius ≈ RF | macaque, anesthetized; optogenetic (ArchT) inactivation of V2 FB terminals in V1; drifting gratings of varied diameter | Nurminen et al. 2018 |
| Response to a grating into the proximal surround | 36.4 vs. 43.5 spikes/s: FB removes 16% of the response without FB (per-cell mean +29% after inactivation) | FB effect < 0 at radius into the surround | as above | Nurminen et al. 2018 |
| Response to a grating into the distal surround | 20.9 vs. 19.8 spikes/s, not significant | FB effect ≈ 0 for the largest radius | as above | Nurminen et al. 2018 |
| RF size without V2 FB | +56% (1.27° → 1.83°); every layer, also granular | summation peak shifts to larger radius in `sizetuningffonly` | as above | Nurminen et al. 2018 |
| Large stimuli, FB removed | consistent facilitation: FB effect negative | as Nurminen, surround row | macaque, awake; cooling of V2 and V3; gratings | Nassi et al. 2013 |
| Center vs. surround | FB facilitates center responses and enhances surround suppression; strongest at low salience | sign as Nurminen | macaque; reversible inactivation of MT; V1, V2, V3 units | Hupé et al. 1998 |
| Latency of the FB-borne modulation | 30–40 ms after response onset | 3–4 model ms after V1 onset | macaque, awake; V1 single units; texture figure-ground | Lamme 1995 |
| Latency of FB input to V1 | ~60 ms after the FF onset | ~6 | macaque, awake; laminar CSD | Self et al. 2013 |

- **The sign of the FB effect depends on stimulus size.** FB raises the
  response to an RF-sized stimulus and lowers it for a stimulus that reaches
  the proximal surround (Nurminen et al. 2018). The full-image
  `feedbackeffect` stimulus resembles the large stimuli, so its cortical
  analog is a small or negative effect (*inference*). The size-tuning pair
  tests the sign change directly. This is the measure of H3: per-path ReLU
  (`nlmode=path`) predicts a non-negative FB effect.
- **The magnitude is a lower bound.** The inactivation was partial and reached
  mostly the superficial terminals (Nurminen et al. 2018, full text). |FB
  effect| ≈ 15–25% of the response without FB is the target (*inference* from
  the rows above).
- **The timing fixes `tfb` only together with k.** FB-borne modulation starts
  30–60 ms after the V1 onset (Lamme 1995; Self et al. 2013). At k = 10 that is
  3–6 model ms, which `tfb=4` matches. At k = 1 it is 30–60 ms, which `tfb=30`
  matches. *Inference:* the model's FB latency is `tfb` plus the higher area's
  integration (~2 model ms per stage, §1), so at k = 10 a conduction-only
  `tfb` would be ≤ 1 step. This reframes the argument of
  [01](01-dynamics.md) §Recommendation 5 for C8.

## 5 · Surround suppression per layer

Measure: suppression index SI = (R_peak − R_largest) / R_peak over the
aperture radii of `sizetuning` (B3), center units (`response_resolution:
center`), with and without FB. Conversion 1; timing by conversion 3.

| Population | Cortical SI | Species, method, stimulus | Source |
|---|---|---|---|
| V1, all layers | 0.58 ± 0.17 (median 0.63) for patches; 0.25 ± 0.17 for annuli (far surround) | macaque, anesthetized; single units; drifting gratings, high contrast, circular patches and annuli | Shushruth et al. 2009 |
| V1_L23 (with 4B) | strongest in V1: 4B and above > deep layers | as above | Shushruth et al. 2009; Sceniak et al. 2001 (strongest in 4B, weakest in 6) |
| V1_L4 (4C) | intermediate, largest scatter | as above | Shushruth et al. 2009 |
| V1_L56 | weakest: every L5/6 cell ≤ 0.6; layer 6 lowest | as above | Shushruth et al. 2009; Sceniak et al. 2001 |
| V2, all layers | 0.54 ± 0.23 for patches; 0.25 ± 0.20 for annuli; no laminar difference | as above, V2 | Shushruth et al. 2009 |
| V4 | a surround stimulus suppresses the response by 11.6% (not a size-tuning SI) | macaque, awake; single units; two stimuli, attention away | Sundberg et al. 2009 |
| V1, FB reduced | proximal-surround SI 0.21 → 0.006; distal SI 0.58 unchanged | as Nurminen, §4 | Nurminen et al. 2018 |

Timing of suppression in V1, after the earliest response in the penetration:

| Population | Suppression onset (large grating) | Model ms (k = 10) | Source |
|---|---|---|---|
| V1_L4 (4C) | +4 ms, simultaneous with the response | +0.4 | Bijanzadeh et al. 2018 |
| V1_L23 | +23 ms | +2.3 | Bijanzadeh et al. 2018 |
| V1_L56 | +17 ms (upper deep), +32 ms (lower deep) | +1.7 / +3.2 | Bijanzadeh et al. 2018 |
| V1, tuned vs. untuned | tuned suppression ~25 ms after untuned | +2.5 | Henry et al. 2013 |

- **The target order is SI(V1_L23) > SI(V1_L4) > SI(V1_L56) ≈ ≤ 0.6**, with
  the V1 mean near 0.58. V2 shows no laminar order. Per-layer means are not
  in the text read (gap G3).
- **Suppression can be fast.** Strong suppression arrives ~30 ms before weak
  suppression and sometimes before the RF response (Bair et al. 2003). Far
  suppression is ~1 m/s, faster than horizontal axons; the authors attribute
  it to FB.
- **The largest aperture must reach the surround.** Cortical surrounds extend
  to about 5× the RF (Shushruth et al. 2009). The model SI is comparable to
  the patch SI only for units whose surround the full image covers
  (*inference*).
- **FB should matter for the near surround.** Removing V2 FB abolishes
  proximal suppression but leaves distal suppression (Nurminen et al. 2018).
  *Inference:* in CIRCE, SI with `ffonly` true minus SI with FB is the
  analog; the cortical value is −0.2.

## 6 · Groen et al. (2022)

Measures: peak ratio vs. interval (`interval`), summed response vs. duration
(`duration`), time to peak vs. contrast (`contrast`), sustained level
(`stability`). All values are **data**: computed from the V1 electrode
averages (`groen2022_v1_broadband.npz` in
`Modeling_Dynamical_Vision/groen-et-al_2022`; human; ECoG broadband 50–200 Hz;
512 Hz). The stimulus was a grayscale noise pattern of 16.6° diameter (the data
folder's README; not checked against the paper). The paper finds the same
nonlinear features "in all regions" (abstract).

### Adaptation: peak ratio of the second pulse

Two 134 ms pulses. Peak ratio = peak of the second response (the one-pulse
response subtracted) / peak of the one-pulse response. Conversion: the
interval in units of the pulse duration, which removes k.

| Interval (ms) | 17 | 33 | 67 | 134 | 267 | 533 |
|---|---|---|---|---|---|---|
| Interval / pulse | 0.13 | 0.25 | 0.5 | 1 | 2 | 4 |
| Peak ratio | 0.38 | 0.52 | 0.52 | 0.67 | 0.87 | 1.03 |
| Peak ratio, raw maxima | 0.51 | 0.56 | 0.60 | 0.70 | 0.81 | 1.04 |

Interpolated at the model's intervals (`interval`: 10 ms pulses, log-linear in
the interval ratio):

| Model interval (ms) | 2 | 4 | 6 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|
| Target peak ratio | 0.48 | 0.52 | 0.56 | 0.62 | 0.72 | 0.81 | 0.87 |

### Sublinear summation

One pulse of 17–533 ms. Summed response over 0–1 s, normalized to 533 ms.

| Duration (ms) | 17 | 33 | 67 | 134 | 267 | 533 |
|---|---|---|---|---|---|---|
| Summed response | 0.22 | 0.31 | 0.38 | 0.54 | 0.77 | 1.00 |

- **The summation exponent is 0.44** (scale-free: S ∝ d^0.44 between 17 and
  533 ms, as S(533)/S(17) = 4.6 for a 31× duration). A linear system gives 1.
- **Target for the model's `duration` experiment (2–40 ms):** S(40)/S(2) ≈
  20^0.44 = 3.8, assuming the exponent holds at the model's range
  (*inference*).

### Time to peak vs. contrast

500 ms pulses at 6.25–100% contrast.

| Contrast (%) | 6.25 | 12.5 | 25 | 50 | 100 |
|---|---|---|---|---|---|
| Time to peak (ms) | 207 | 135 | 121 | 104 | 106 |
| Onset, half of peak (ms) | 136 | 105 | 93 | 81 | 78 |
| Peak (% change) | 2.7 | 5.0 | 9.5 | 10.5 | 16.0 |

Interpolated at the model's contrasts (log contrast), with the model value of
the difference to 100% contrast at k = 10:

| Model contrast | 0.1 | 0.2 | 0.3 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|
| Time-to-peak ratio vs. 100% | 1.50 | 1.19 | 1.10 | 1.03 | 0.99 | 0.99 | 1 |
| Delay vs. 100%, model ms | 5.2 | 2.0 | 1.0 | 0.3 | 0 | 0 | 0 |

- **The effect saturates above ~40% contrast** and lies mostly below 25%.
  The 50% value (104 ms) below the 100% value (106 ms) is within the noise.

### Sustained level

- **The response adapts but stays on.** At the end of a 500 ms pulse the
  response is 0.16 (100%) to 0.32 (6.25%) of its peak.
- **Target for `stability`:** the sustained/peak ratio stays between 0.15 and
  0.35 over the 200 ms stimulus (2 s cortical at k = 10, longer than Groen's
  500 ms; *inference* that the level holds).

## 7 · Behavior

| Measure | Cortical or human value | Model target | Species, method, stimulus | Source |
|---|---|---|---|---|
| Top-1 accuracy | none: task competence has no cortical number | ≤ ~2 points below the baseline (06, estimate) | — | 06 §Reading the results |
| Accuracy over time (`response`) | IT solves objects 115 ms (control) and 145 ms (challenge images) after onset | ~5 model ms after V1 onset (115 − 65 ms, k = 10); challenge images +3 | macaque, awake; IT multi-unit arrays; 100 ms images | Kar et al. 2019 |
| Accuracy over time | categorization done within 150 ms (frontal ERP divergence) | as above | human; EEG, go/no-go; 20 ms flashes | Thorpe et al. 1996 |
| Accuracy vs. Gaussian noise (`gaussiannoise`) | 50% accuracy at SSNR ≈ 0.25; 0.85 at 0.5; 0.92 at 0.75 | same SSNR scale | human; 16 categories; 200 ms presentation | Jang et al. 2021 (method: full text; values read from the project's plot of the published data) |
| Accuracy vs. duration (`duration`) | accuracy reaches its asymptote at 40–60 ms SOA | 4–6 model ms | human; animal/non-animal go/no-go with backward mask | Bacon-Macé et al. 2005 |

- **Chance differs.** Jang et al. used 16 categories (chance 0.0625);
  ImageNette has 10. Compare the SSNR at half the way from chance to the
  noise-free accuracy (*inference*).
- **The duration target is a bound.** The cortical stimulus was masked; the
  model's stimulus is followed by null input, which lets processing continue
  (*inference*). The model should saturate at or before 4–6 model ms.

## 8 · Tau anchors for C8

[01](01-dynamics.md) §Open points asks for tau per area, anchored to the V1
value or trained. The anchors, at k = 10:

| Anchor | Cortical value | Model ms (k = 10) | Kind | Source |
|---|---|---|---|---|
| V1 decay after offset | 35–50 ms | 3.5–5 | effective (population + recurrence) | Groen et al. 2022, **data** |
| V4 slow timescale | 86–136 ms | 8.6–13.6 | effective, from recurrent interactions | Zeraati et al. 2023 |
| IT persistence | 200–300 ms | ≤ 20–30 | upper bound, response duration | Rolls & Tovee 1994 |
| Hierarchy span | 50–350 ms, sensory shortest | — | ordering | Murray et al. 2014 |
| Population time constants in a large-scale model | τ_E = 20 ms, τ_I = 10 ms, the same in every area | 2 / 1 | the hierarchy comes from a gradient of excitation, not of tau | Chaudhuri et al. 2015 |
| Membrane, in vivo | input resistance falls by up to 70% under synaptic background, so tau falls with it | — | cellular | Paré et al. 1998 (abstract); tau = RC is an *inference* |
| Fast timescale, V4 | 5–9 ms | 0.5–0.9 | cellular or synaptic scale | Zeraati et al. 2023 |

**Two options are anchored.** Both start from V1 tau = 5 ms, the current
default, which at k = 10 matches V1's decay with one Euler stage.

- **(a) Uniform tau, 5 ms in every area.** The hierarchy of decay times must
  then arise from the loops and recurrences, as in Chaudhuri et al. (2015) and
  Zeraati et al. (2023). This is 01's recommendation 4, and H6 tests it.
- **(b) Tau grows along the hierarchy:** V1 5, V2 ~7, V4 ~10–14, IT ~20 model
  ms (estimate: V2 interpolated, V4 from Zeraati, IT below the Rolls & Tovee
  bound).
  - *Inference:* these values are upper bounds for the population tau. An
    area's effective decay exceeds its tau wherever recurrence sustains
    activity.
  - *Inference, cost:* IT at tau = 20 ms needs ~10 steps to approach steady
    state, half of the 40 ms training window. Option (b) likely needs a longer
    `tsim`.

*Recommendation (inference):* run (a) as the default and decide by H6. If the
trained baseline's decay does not grow from V1 to IT by at least ~2×, test
(b).

## 9 · Gaps

| # | Gap | Where it could be filled |
|---|---|---|
| G1 | IT onset latency in the same study as V1, V2, V4 | E2: datasets with simultaneous V1, V4 and IT arrays (the project's review file names the THINGS ventral stream dataset, Papale et al. 2025; **from memory**, not checked) |
| G2 | Decay or timescale per layer, with numbers | E2 laminar datasets; Halgren et al. 2021 full text |
| G3 | Surround suppression per V1 layer, as means | Shushruth et al. 2009 Fig. 11; Sceniak et al. 2001 full text |
| G4 | V2 and V4 latencies of Schmolesky et al. 1998 | its full text (not reachable from this machine) |
| G5 | Groen et al. 2022 per-area values (V2, V3, LO) for the decay gradient | the full electrode-average file holds all regions; only V1 is extracted locally |
| G6 | k as a measurement | C8, from the trained baseline (§Model time) |

## Sources

Checked on 2026-12-26 against the PubMed record (via Europe PMC) or the
Crossref record: title, authors, journal, year, DOI. The last column states
what was read, as in [references.md](references.md). "Data" means the value
was computed in this item.

| Reference | Used for | Checked |
|---|---|---|
| Bacon-Macé N, Macé MJ, Fabre-Thorpe M, Thorpe SJ (2005). The time course of visual processing: backward masking and natural scene categorisation. *Vision Res* 45:1459–69. [doi:10.1016/j.visres.2005.01.004](https://doi.org/10.1016/j.visres.2005.01.004) | accuracy vs. masked duration | abstract |
| Bair W, Cavanaugh JR, Smith MA, Movshon JA (2002). The timing of response onset and offset in macaque visual neurons. *J Neurosci* 22:3189–205. [doi:10.1523/JNEUROSCI.22-08-03189.2002](https://doi.org/10.1523/JNEUROSCI.22-08-03189.2002) | offset faster than onset | abstract |
| Bair W, Cavanaugh JR, Movshon JA (2003). Time course and time-distance relationships for surround suppression in macaque V1 neurons. *J Neurosci* 23:7690–701. [doi:10.1523/JNEUROSCI.23-20-07690.2003](https://doi.org/10.1523/JNEUROSCI.23-20-07690.2003) | timing of suppression | abstract |
| Bijanzadeh M, Nurminen L, Merlin S, Clark AM, Angelucci A (2018). Distinct laminar processing of local and global context in primate primary visual cortex. *Neuron* 100:259–274.e4. [doi:10.1016/j.neuron.2018.08.020](https://doi.org/10.1016/j.neuron.2018.08.020) | laminar onset and suppression latencies | full text (PMC author manuscript) |
| Chaudhuri R, Knoblauch K, Gariel MA, Kennedy H, Wang XJ (2015). A large-scale circuit mechanism for hierarchical dynamical processing in the primate cortex. *Neuron* 88:419–31. [doi:10.1016/j.neuron.2015.09.008](https://doi.org/10.1016/j.neuron.2015.09.008) | uniform tau, gradient of excitation | full text |
| Gao R, van den Brink RL, Pfeffer T, Voytek B (2020). Neuronal timescales are functionally dynamic and shaped by cortical microarchitecture. *eLife* 9:e61277. [doi:10.7554/eLife.61277](https://doi.org/10.7554/eLife.61277) | human timescales 10–50 ms | full text |
| Girard P, Hupé JM, Bullier J (2001). *J Neurophysiol* 85:1328–31. [doi:10.1152/jn.2001.85.3.1328](https://doi.org/10.1152/jn.2001.85.3.1328) | conduction speed | abstract (references.md) |
| Groen IIA, Piantoni G, Montenegro S, Flinker A, et al. (2022). Temporal dynamics of neural responses in human visual cortex. *J Neurosci* 42:7562–80. [doi:10.1523/JNEUROSCI.1812-21.2022](https://doi.org/10.1523/JNEUROSCI.1812-21.2022) | adaptation, summation, time to peak, V1 decay and onset | abstract; values: data (local V1 extraction of the authors' electrode averages) |
| Gutzen R, Lindsay GW (2026). Preprint; `Modeling_Dynamical_Vision/manuscript/main.tex` | 10 ms model pulses for 134 ms cortical pulses (k) | full text |
| Halgren M, Kang R, Voytek B, Ulbert I, et al. (2021). *bioRxiv*. [doi:10.1101/2021.07.28.454235](https://doi.org/10.1101/2021.07.28.454235) | superficial layers slower | abstract |
| Henry CA, Joshi S, Xing D, Shapley RM, Hawken MJ (2013). Functional characterization of the extraclassical receptive field in macaque V1: contrast, orientation, and temporal dynamics. *J Neurosci* 33:6230–42. [doi:10.1523/JNEUROSCI.4155-12.2013](https://doi.org/10.1523/JNEUROSCI.4155-12.2013) | tuned suppression 25 ms after untuned | abstract |
| Hupé JM, James AC, Payne BR, Lomber SG, Girard P, Bullier J (1998). Cortical feedback improves discrimination between figure and background by V1, V2 and V3 neurons. *Nature* 394:784–7. [doi:10.1038/29537](https://doi.org/10.1038/29537) | sign of FB effects | abstract |
| Jang H, McCormack D, Tong F (2021). Noise-trained deep neural networks effectively predict human vision and its neural responses to challenging images. *PLoS Biol* 19:e3001418. [doi:10.1371/journal.pbio.3001418](https://doi.org/10.1371/journal.pbio.3001418) | human noise threshold | full text (method); values: data (the project's plot `jang-et-al_2021/jang_2021_gaussian_psychometric.png`) |
| Kar K, Kubilius J, Schmidt K, Issa EB, DiCarlo JJ (2019). Evidence that recurrent circuits are critical to the ventral stream's execution of core object recognition behavior. *Nat Neurosci* 22:974–83. [doi:10.1038/s41593-019-0392-5](https://doi.org/10.1038/s41593-019-0392-5) | IT object solution times | full text (PMC author manuscript) |
| Lamme VA (1995). The neurophysiology of figure-ground segregation in primary visual cortex. *J Neurosci* 15:1605–15. [doi:10.1523/JNEUROSCI.15-02-01605.1995](https://doi.org/10.1523/JNEUROSCI.15-02-01605.1995) | latency of FB-borne modulation | abstract |
| Murray JD, Bernacchia A, Freedman DJ, Romo R, et al. (2014). *Nat Neurosci* 17:1661–3. [doi:10.1038/nn.3862](https://doi.org/10.1038/nn.3862) | range 50–350 ms; ordering | full text (range); MT value from memory |
| Nassi JJ, Lomber SG, Born RT (2013). Corticocortical feedback contributes to surround suppression in V1 of the alert primate. *J Neurosci* 33:8504–17. [doi:10.1523/JNEUROSCI.5124-12.2013](https://doi.org/10.1523/JNEUROSCI.5124-12.2013) | FB removal facilitates large stimuli | abstract |
| Nowak LG, Munk MH, Girard P, Bullier J (1995). *Vis Neurosci* 12:371–84. [doi:10.1017/s095252380000804x](https://doi.org/10.1017/s095252380000804x) | 4Cβ 20 ms after 4Cα and 4B | abstract |
| Nurminen L, Merlin S, Bijanzadeh M, Federer F, Angelucci A (2018). *Nat Commun* 9:2281. [doi:10.1038/s41467-018-04500-5](https://doi.org/10.1038/s41467-018-04500-5) | FB effect sizes, SI with and without FB | full text |
| Paré D, Shink E, Gaudreau H, Destexhe A, Lang EJ (1998). Impact of spontaneous synaptic activity on the resting properties of cat neocortical pyramidal neurons in vivo. *J Neurophysiol* 79:1450–60. [doi:10.1152/jn.1998.79.3.1450](https://doi.org/10.1152/jn.1998.79.3.1450) | input resistance in vivo | abstract |
| Rolls ET, Tovee MJ (1994). Processing speed in the cerebral cortex and the neurophysiology of visual masking. *Proc Biol Sci* 257:9–15. [doi:10.1098/rspb.1994.0087](https://doi.org/10.1098/rspb.1994.0087) | IT persistence | abstract |
| Sceniak MP, Hawken MJ, Shapley R (2001). Visual spatial characterization of macaque V1 neurons. *J Neurophysiol* 85:1873–87. [doi:10.1152/jn.2001.85.5.1873](https://doi.org/10.1152/jn.2001.85.5.1873) | SI strongest in 4B, weakest in 6 | abstract |
| Schmolesky MT, Wang Y, Hanes DP, Thompson KG, et al. (1998). *J Neurophysiol* 79:3272–8. [doi:10.1152/jn.1998.79.6.3272](https://doi.org/10.1152/jn.1998.79.6.3272) | area latencies | abstract (order); V1 median via Thirunavukkarasu et al. 2026; V2, V4 values from memory |
| Self MW, van Kerkoerle T, Supèr H, Roelfsema PR (2013). *Curr Biol* 23:2121–9. [doi:10.1016/j.cub.2013.09.013](https://doi.org/10.1016/j.cub.2013.09.013) | laminar onsets, FB latency | abstract |
| Shushruth S, Ichida JM, Levitt JB, Angelucci A (2009). Comparison of spatial summation properties of neurons in macaque V1 and V2. *J Neurophysiol* 102:2069–83. [doi:10.1152/jn.00512.2009](https://doi.org/10.1152/jn.00512.2009) | SI in V1 and V2, laminar pattern | full text |
| Sundberg KA, Mitchell JF, Reynolds JH (2009). Spatial attention modulates center-surround interactions in macaque area V4. *Neuron* 61:952–63. [doi:10.1016/j.neuron.2009.02.023](https://doi.org/10.1016/j.neuron.2009.02.023) | V4 surround suppression | full text |
| Thirunavukkarasu P, Errington SP, Sajad A, Corrigan BW, Schall JD (2026). Laminar architecture of visual and auditory responses in the supplementary eye field of macaques. *Cereb Cortex* 36:bhag064. [doi:10.1093/cercor/bhag064](https://doi.org/10.1093/cercor/bhag064) | V1 median latency of Schmolesky et al. 1998 (Schall co-authored both) | full text |
| Thorpe S, Fize D, Marlot C (1996). Speed of processing in the human visual system. *Nature* 381:520–2. [doi:10.1038/381520a0](https://doi.org/10.1038/381520a0) | 150 ms categorization | abstract |
| Zeraati R, Shi YL, Steinmetz NA, Gieselmann MA, et al. (2023). *Nat Commun* 14:1858. [doi:10.1038/s41467-023-37613-7](https://doi.org/10.1038/s41467-023-37613-7) | V4 fast and slow timescales | full text |
