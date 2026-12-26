# 04 — Population sizes, channels, kernels, strides

Status: decided 2026-11-12. Baseline α = 0.6, c₀ = 25, V1 L4 grid 56, V1 L4 =
4C, sized for one training run under 24 h on one GPU (§Training budget). α is
the scan variant `alpha` ([06](06-variants.md)).

## Question

How many neurons does each area and laminar population have in the macaque?
How do these numbers translate into `in_channels`, `out_channels`,
`kernel_size` and `stride`?

## Cortex: neurons per area and layer

Neurons = surface area × laminar thickness × laminar neuron density, per
hemisphere. Reproduce with
[`scripts/population_estimates.py`](scripts/population_estimates.py).

| Area | Surface [mm²] | Neurons [M] | L2/3 | L4 | L5/6 | Fractions L2/3 : L4 : L5/6 |
|---|---|---|---|---|---|---|
| V1 | 1485 | 271 | 83 | 122 | 66 | 0.31 : 0.45 : 0.24 |
| V2 | 1193 | 166 | 67 | 52 | 47 | 0.41 : 0.31 : 0.28 |
| V4 | 561 | 76 | 38 | 23 | 15 | 0.50 : 0.30 : 0.20 |
| IT (TEO + TE) | 673 | 77 | 30 | 18 | 30 | 0.39 : 0.23 : 0.38 |

```
neurons per area, relative to V1
V1  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇  1.00
V2  ▇▇▇▇▇▇▇▇▇▇▇▇·········  0.61
V4  ▇▇▇▇▇▇···············  0.28
IT  ▇▇▇▇▇▇···············  0.28
```

**Sources.**
- Surface areas: Caret atlas hemisphere, via the multi-area model (Schmidt et
  al. 2018). IT is PITd + PITv + VOT (TEO) plus CITd + CITv + AITd + AITv (TE).
- Laminar neuron densities: NeuN counts from the Barbas lab (Hilgetag et al.
  2016; laminar values via Schmidt et al. 2018).
- Laminar thicknesses: 1–4 studies per area (compiled by Schmidt et al. 2018).
  V1 includes O'Kusky & Colonnier (1982).
- Total thickness: Hilgetag et al. (2016).

**Reliability (estimate).**
- Absolute counts carry at least ±30% uncertainty. Surface areas vary across
  animals: the mean hemisphere is 10,430 mm², with a range of 8,286–14,113
  mm² (Sincich et al. 2003, quoted by Vanni et al. 2020). V1 is ~13% of it,
  i.e. ~1360 mm². Densities come from one lab.
- Ratios between areas and layers are more robust than absolute counts,
  because the method is the same for every area.
- TE has no complete laminar thickness record and uses the TEO profile.
- L1 is excluded as 8% of the thickness, a value taken from V1.

**V1's L4 is special.** V1's L4 comprises 4A, 4B and 4C. Only 4C receives the
main geniculate input. 4B neurons project out of V1 like supragranular neurons
(from memory: to V2 thick stripes and MT). CIRCE's V1 L4 stands for 4C only;
4A and 4B count toward L2/3. 4C is 247.5 of V1's 586 µm of layer 4 (O'Kusky &
Colonnier 1982). With a uniform L4 density, the V1 fractions become
0.57 : 0.19 : 0.24 (`scale_estimates.py`, `v1_l4c`). 4C has the highest
density, so the true 4C share is likely somewhat larger (estimate).

**Excitatory share.** 78% (L2/3), 80% (L4), 82% (L5) and 83% (L6) of neurons
are excitatory (cat V1, Binzegger et al. 2004, as used by Schmidt et al.
2018). The share is nearly constant, so it does not change the ratios.

## From neurons to tensors

A population with $C$ channels on an $H \times W$ grid has $C\,H\,W$ units.
CIRCE preserves the neuron ratios between populations, not their absolute
numbers.

**Spatial grid: one 2× reduction per area, on the L4 → L1/2/3 path.**
- *Cortex:* receptive field diameter grows linearly with eccentricity. The
  slope is 0.21 in V1, 0.46 in V2 and 0.84 in V4 (Freeman & Simoncelli 2011,
  meta-analysis of macaque data). That is ×2.2 from V1 to V2 and ×1.8 from V2
  to V4.
- IT receptive fields are larger still: 2.8° to 26° in TE (Op de Beeck & Vogels
  2000). They are smaller in posterior than in anterior IT (Kobatake & Tanaka
  1994).
- One 2× reduction per area matches V1 → V4. IT could justify more.
- Placing the reduction on path 2, as the slide does, fits the simple → complex
  transition. Simple cells concentrate in L4 and complex cells in the
  superficial layers (from memory: Hubel & Wiesel 1968).
- Consequence: within an area, L4 has twice the grid resolution of L1/2/3 and
  L5/6. Path 4 (L5/6 → L4) upsamples by 2.

**Channels.** Channels are proportional to neurons per grid position, raised
to a compression exponent $\alpha$:

$$C_{a,l} = c_0 \left(\frac{N_{a,l} / (H_{a,l} W_{a,l})}{N_{V1,L4} / (H_{V1,L4} W_{V1,L4})}\right)^{\alpha}$$

- $\alpha = 1$ reproduces the cortical neuron ratios exactly.
- $\alpha < 1$ compresses the growth of channels along the hierarchy. The
  ordering stays the same.
- Neurons per visual-field position rise steeply along the hierarchy: neuron
  counts fall to 0.28 while the grid area falls to 1/64. The exact ratios
  therefore give IT ~60× the channels of V1 L4.

Channels of the baseline (α = 0.6, c₀ = 25, V1 L4 grid 56, V1 L4 = 4C).
Populations with a topographic recurrence get a square channel number.
`LocalLateralConnection` would otherwise extend a non-square count to the next
square by duplicating channels, with a warning; squares avoid the duplication:

| Area | Grid L4 / L2/3, L5/6 | L2/3 | L4 | L5/6 |
|---|---|---|---|---|
| V1 | 56 / 28 | 121 | 25 | 64 |
| V2 | 28 / 14 | 144 | 64 | 121 |
| V4 | 14 / 7 | 256 | 81 | 144 |
| IT | 7 / 4 | 441 | 169 | 441 |

Reproduce with `scale_estimates.py DATA_DIR --alpha 0.6 --c0 25 --v1-grid 56
--detail`. The pool uses `ceil_mode`, so IT's 7 × 7 L4 grid pools to 4 × 4.

For comparison, DyRCNNx4's units per area relative to V1 are
1 : 0.44 : 0.21 : 0.11, against the cortical 1 : 0.61 : 0.28 : 0.28. So
DyRCNNx4's IT is 2.5× too small relative to V1. Its convolutions have ~0.4 M
parameters (estimate).

## Kernel sizes and strides

Grid units are those of the population named in the column "Grid". One grid
step of a population is about one RF spacing at that stage (abstraction).

| Path | Kernel | Stride / resampling | Grid | Cortex basis |
|---|---|---|---|---|
| Image → V1 L4 | 7 | stride 2, then maxpool 2 | input | 224 px ≈ 8° (Brain-Score convention, from memory): 7 px ≈ 0.25°, a parafoveal V1 RF; one V1 L4 grid step = 4 px ≈ 0.14° |
| 1: L1/2/3 (n−1) → L4 (n) | 3 | 1 | target | FF arbors retinotopically restricted; RF growth comes from path 2's pool (inference) |
| 2: L4 → L1/2/3 | 3 | maxpool 2 | L4 | interlaminar relay within the column (Lund et al. 2003); simple → complex pooling |
| 3: L1/2/3 → L5/6 | 1 | 1 | L1/2/3 | L3 → L5 forward projection (Thomson & Bannister 2003), columnar (inference) |
| 4: L5/6 → L4 | 1 | upsample 2 | L5/6 | L6 class I axons arborize in 4C (Wiser & Callaway 1996) |
| 5: FB L5/6 (n+1) → L1/2/3 (n) | 3 | upsample 2 | source | FB covers the full surround and links equal-sized regions of visual field (Angelucci et al. 2002) |
| 6: FB L5/6 (n+1) → L5/6 (n) | 5 | upsample 2 | source | infragranular streams are diffuse (Markov et al. 2014) |
| 7: skip L1/2/3 → L4 two areas up | 3 | 2 | source | spans one extra 2× reduction (see [02](02-skip-connections.md)) |
| L1/2/3 recurrence `localdepthwise` | 5 | 1 | L1/2/3 | see [05](05-missing-pathways.md) §Recurrence per population |
| L4 recurrence `local` | sheet | 1 | L4 | same |
| L5/6 recurrence `localdepthwise` | 5 | 1 | L5/6 | same |

**Feedback footprint, worked out.** A 3×3 kernel on the higher area's grid,
upsampled ×2, covers ~6×6 positions of the lower area. That is about the
higher area's RF, and ~2–3× the lower area's RF. This matches Angelucci et
al. (2002): FB spans the surround field. Stettler et al. (2002) report that V2
→ V1 feedback is an order of magnitude sparser than intrinsic connections and
not orientation specific. So FB starts with small weights and needs no
like-to-like structure.

## Training budget

**Requirement (user, 2026-11-12):** one training run on ImageNette takes less
than 24 h on one GPU.

**Cost model** (`scripts/scale_estimates.py`). The script counts MACs and
stored activations per sample and time step, then converts them with factors
calibrated on DyRCNNx8:
- DyRCNNx8 is measured at 1.00 min per epoch and 48 GB on an A100-80GB, FP32,
  batch 192, 20 steps (`docs/reference/benchmarking.md`).
- Forward hooks on this branch count 2.94 GMAC and 2.67 M conv-output elements
  per sample and step for DyRCNNx8. This gives ~9.3 TMAC/s effective
  throughput and ~4.7 bytes per element.
- Topographic recurrences (`local`, `localdepthwise`) cost far more than
  their MACs. The script adds their measured time and memory per element
  (benchmarking.md: +0.8 / +1.1 min and +17 / +29 GB over `none`).
- ImageNette train split: 9,469 images (counted 2026-12-26 in imagenette2-160); 300 epochs (DynVision
  default); 20 steps.

**Estimates**, V1 L4 grid 56, A100, FP32, batch 192, 300 epochs:

| α | c₀ | GMAC / step | Params [M] | Hours / run | GB |
|---|---|---|---|---|---|
| 0.5 | 25 | 0.31 | 2.7 | 2.4 | 25 |
| **0.6** | **25** | **0.52** | **5.8** | **3.2** | **32** |
| 0.75 | 25 | 1.06 | 16.4 | 5.0 | 46 |
| 1.0 | 16 | 1.90 | 44.3 | 7.0 | 55 |
| 1.0 | 25 | 4.54 | 109.8 | 13.4 | 84 |
| *DyRCNNx8 (measured)* | | *2.94* | *8.5* | *5.0* | *48* |

A V1 L4 grid of 112 costs ~4× more. At α = 0.6 and c₀ = 25 it takes ~12.9 h
and ~129 GB at batch 192. It would need gradient accumulation and leaves no
margin for the estimate's error, so it is out.

**Uncertainty.** The calibration transfers DyRCNNx8's per-MAC and per-element
costs to CIRCE. CIRCE runs ~50 modules per step on small tensors (IT at 4 × 4),
where kernel-launch and Python overhead dominate. The estimate can be off by
a factor of 2–3 (estimate). The baseline leaves a factor of ~7 to the 24 h
limit, and SPECS item C6 measures it before any scan.

## Recommendation (adopted)

1. **Laminar fractions from the table,** per area, with V1 L4 = 4C.
2. **Baseline α = 0.6, c₀ = 25, V1 L4 grid 56.** Its 5.8 M parameters are
   close to DyRCNNx8's 8.5 M, which trains well on ImageNette. More
   parameters would risk overfitting the 9.5 k training images (inference).
3. **α as a scan:** 0.5, 0.6 and 0.75 at c₀ = 25, plus α = 1 at c₀ = 16 as the
   reference with exact cortical ratios. Every run fits the budget.
4. **Kernels and strides as in the table.**
5. **Channels computed by the formula** from config parameters `alpha` and
   `cbase`, not hard-coded. Then the neuron ratios stay documented in code.

## Open points

- Degrees per pixel (224 px ≈ 8°) is an assumption to state in the model
  documentation. It sets the meaning of the V1 kernel.
- IT stays one stage (decision 2026-11-12), although TEO and TE have similar
  neuron counts.
