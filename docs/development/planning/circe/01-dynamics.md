# 01 — Dynamics: integration, time constants, delays

Status: open, to be discussed. The recommendation below is input to that
discussion. Until it is decided, the slide's setting is the default and the
alternatives run as the variants `taumode` and `tfb` ([06](06-variants.md)),
so the discussion can use their results.

## Question

1. Which populations integrate their input over time?
2. Which time constants do they have, per area and per layer?
3. Which delays do the paths carry?

Slide 1/6 draws one Euler step per area, on the L4 → L1/2/3 path.

## Cortex

**Every population integrates.** Each cortical neuron low-pass filters its
synaptic input through its membrane and synaptic time constants. No cortical
population responds instantaneously (from memory: membrane time constants of
pyramidal cells are on the order of 10–30 ms in vitro and shorter in vivo).

**Timescales increase along the hierarchy.** Intrinsic timescales of spiking
fluctuations are short in sensory areas and long in prefrontal areas (Murray et
al. 2014). A large-scale model built on tract-tracing data reproduces this
hierarchy: sensory areas respond briefly, association areas integrate over time
(Chaudhuri et al. 2015). Within V4 columns, activity shows at least two
timescales. The slow one arises from spatially structured recurrent
interactions, and it lengthens with attention (Zeraati et al. 2023).

- *Inference:* an area's effective timescale is a network property, set by its
  recurrent loops as much as by the single-population tau.

**Laminar differences in timescale: weak and mixed evidence.**
- Halgren et al. (2021, preprint) find steeper 1/f slopes in superficial
  layers than in deep layers, in human, macaque and mouse cortex. They model
  this with longer time constants of transmembrane currents in superficial
  layers.
- In frontal cortex, working-memory delay activity is mostly in superficial
  layers. Deep alpha/beta rhythms drive superficial activity (Bastos et al.
  2018).
- *Inference:* neither study supports L5/6 as a population with a long time
  constant that stores the area's state. Both support deep layers as a source
  of control over superficial layers. Layer 6 controls the gain of upper-layer
  responses without changing their tuning (Olsen et al. 2012, mouse V1).

**Laminar order of activation in V1.**

| Phase | Layers | Onset after stimulus | Source |
|---|---|---|---|
| FF response | L4 and L6 | ~40 ms | Self et al. 2013 |
| Boundary signal (horizontal) | upper L4, superficial | ~70 ms | Self et al. 2013 |
| Figure filling-in (FB) | L1, L2, L5 | ~30 ms after the boundary signal | Self et al. 2013 |

- Within L4, 4Cα and 4B respond first, and 4Cβ ~20 ms later (magno- vs.
  parvocellular input; Nowak et al. 1995).
- Gamma waves start in L4 and spread to superficial and deep layers. Alpha
  waves travel the opposite way and mark FB (van Kerkoerle et al. 2014).

**Interareal delays.** V1 responds before all other areas. V2 and V4 respond
progressively later, with broader latency distributions (Schmolesky et al.
1998). FF and FB axons between V1 and V2 conduct at the same speed, about
3.5 m/s (Girard et al. 2001).
- *Inference:* at 1–3 cm axon length, the conduction delay is ~3–9 ms in both
  directions. The late arrival of FB effects in V1 (Self et al. 2013) reflects
  processing in the higher area, not slow axons.

## Options at CIRCE's abstraction

| | A. One Euler step per area (slide) | B. Euler step per population | C. Euler step in L4 and L5/6 |
|---|---|---|---|
| Cortex | L1/2/3 and L5/6 respond instantaneously, which no population does | each population integrates | L5/6 as a slow store, which the laminar evidence does not support |
| State per area | 1 | 3 | 2 |
| Parameters | 1 tau per area | up to 3 taus per area | 2 taus per area |
| Contains the others | no | yes: `tau = dt` turns an Euler step into the identity | no |

## Recommendation

1. **Option B:** an Euler step in every population. Option B reproduces A and
   C by configuration (`tau = dt`), so the choice of dynamics moves from the
   code into the config.
2. **Tau per area, increasing along the hierarchy**, the same for all layers of
   an area by default. The area gradient has direct support (Murray et al.
   2014; Chaudhuri et al. 2015). The laminar gradient does not.
3. **Laminar tau differences as an experiment, not a default.** With
   `train_tau`, CIRCE can learn per-layer taus. The learned taus can then be
   compared with the superficial-slower prediction of Halgren et al. (2021).
4. **Area memory from the loop, not from L5/6 alone.** The loop L4 → L1/2/3 →
   L5/6 → L4 sustains the area's state. This matches the finding that slow
   timescales come from recurrent interactions (Zeraati et al. 2023). L5/6
   keeps its role as the FB source and as a gain controller of L4.
5. **Delays model conduction only.** Processing latency arises from the
   populations' taus and from the number of populations in the path.
   - Interareal FF and FB: a few ms (Girard et al. 2001).
   - Within a column: one step.
   - DyRCNN's `t_feedback = 30 ms` stands for both conduction and processing.
     With explicit populations it double-counts the processing.

## Open points

- Values of tau per area (a range anchored to the V1 value, or trained).
- Whether delays per path are configurable individually or per path type.
- Magno- and parvocellular latency differences in V1 L4 (Nowak et al. 1995) are
  out of scope while CIRCE has one L4 population.
- **Model ms are not cortical ms** (E1, 2026-12-26). `targets.md` §Model time
  estimates a compression k ≈ 10 (range 9–15) from two anchors. At k = 10,
  `tfb=4` matches the cortical FB latency of 30–60 ms, and conduction alone
  is below one step. Recommendation 5 above assumed k = 1. C8 measures k on
  the trained baseline before the taus and delays are decided.
