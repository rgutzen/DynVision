# 07 — Nonlinearities of the cortical column

Status: decided 2026-12-26. It answers review findings 19 and 20 (SPECS.md)
by the user's rule: an architecture question is answered from the biological
analogy, and plausible alternatives are tested against each other in a track
(Track N, [tracks.md](tracks.md)). It extends [03](03-path-nonlinearity.md),
whose baseline stays.

## Question

Slide 1/6 puts Conv2d followed by Nonlin on every path. File 03 chose one
rectification per population and FB into L1/2/3 as a gain, and kept the slide
as the variant `nlmode=path`. The review then asked what `path` mode means:

- **Finding 19:** does FB into L1/2/3 stay a gain in `path` mode, or does it
  add like every other path?
- **Finding 20:** do populations keep their own rectification in `path` mode?

Both follow from a broader question. Which nonlinearities exist in a cortical
column, where do they sit, and which CIRCE element can carry each one?

## Cortex: nonlinearities by site

| Site | Nonlinearity | Form | Evidence |
|---|---|---|---|
| Synapse | short-term depression | saturating in the presynaptic rate, with a memory of recent input | Depression of intracortical synapses is an input-specific gain control; unlike inhibition and adaptation it does not reduce the response to all inputs (Abbott et al. 1997). Thalamocortical depression contributes to rapid adaptation of cortical responses (Chung et al. 2002, rat barrel cortex). Whether a synapse depresses or facilitates depends on the target cell type (Reyes et al. 1998, from memory) |
| Thin dendritic branch | NMDA spike | sigmoidal within a branch, linear across branches | "Nearby inputs on the same branch summed sigmoidally, whereas widely separated inputs or inputs to different branches summed linearly" (Polsky et al. 2004). NMDA spikes in basal dendrites (Schiller et al. 2000, mechanism from memory). Two-layer network model (Poirazi et al. 2003) |
| Apical tuft | Ca²⁺ spike, coincidence detection | multiplicative coupling of distal and somatic input | A distal input that coincides with a somatic action potential triggers a burst (Larkum et al. 1999; Larkum 2013). FB terminates mostly in L1 (Markov et al. 2014) |
| Soma | spike threshold | rectification; expansive at low rates; saturating at high contrast | Spike threshold, contrast saturation and spike-rate rectification account for selectivity that seemed to need lateral inhibition (Priebe & Ferster 2008). The rate grows as a power of the membrane potential, exponent about 2–3 in V1 (from memory: Priebe et al. 2004); noise can explain the power law (Miller & Troyer 2002, claim from memory) |
| Local inhibitory circuit | division and subtraction | divisive gain change, subtractive shift | Soma-targeting PV neurons divide responses; dendrite-targeting SOM neurons subtract (Wilson et al. 2012). Contested: PV effects are "a linear transformation, both additive and multiplicative, with a threshold" (Atallah et al. 2012), and two comment exchanges followed (Nature 2014). Normalization is a canonical computation (Carandini & Heeger 2012) |
| Recurrent circuit | stabilized supralinear network | strength-dependent: summation supralinear for weak input, sublinear for strong; facilitation turning into suppression | Surround suppression and sublinear summation "emerge robustly" from supralinear input/output functions, strong recurrent excitation, feedback inhibition and simple spatial connectivity (Rubin et al. 2015; Ahmadian et al. 2013) |
| Disynaptic path | relay through interneurons | the path's effect is a rectified, signed function of its input | Back projections L5 → L3 and L3 → L4 target only interneurons (Thomson & Bannister 2003). Top-down input from cingulate cortex acts in mouse V1 through local GABAergic circuits: VIP neurons mediate center facilitation, SOM neurons surround suppression (Zhang et al. 2014) |
| Population, over time | spike-frequency adaptation | a response decrease that builds up over hundreds of ms | Sanchez-Vives et al. 2000 (record checked; claim from memory) |

## What the slide's per-path nonlinearity corresponds to

A path in CIRCE is a convolution over all units of the source population.
`conv → ReLU` therefore computes $f\big(\sum_i w_i r_i\big)$: a nonlinearity
**after** the sum over the source units.

- **It is not a synaptic nonlinearity.** Depression acts on each synapse's
  presynaptic rate, before the sum: $\sum_i w_i\, g(r_i)$ (inference from the
  form of depression models).
- **It fits a relay population.** A path that runs through an intermediate
  population with a threshold computes $f(W * r)$. With a positive sign that
  is an excitatory relay. With a negative sign it is disynaptic inhibition
  through interneurons (Thomson & Bannister 2003; Zhang et al. 2014).
- **It fits a dendritic subunit only if each pathway had its own branches.**
  Subunits are branches (Polsky et al. 2004). One pathway's synapses spread
  over many branches (inference, 03). Laminar targeting segregates inputs only
  by compartment: FB reaches the apical tuft and FF and local input reach the
  basal dendrites. The baseline's apical gain already models that segregation.
- **The slide allows only the positive sign.** No path can then suppress its
  target. Suppression by FB and by layer 6 is documented (Nurminen et al.
  2018; Olsen et al. 2012; Zhang et al. 2014). This is the slide design's
  testable deficit.

So the literal slide is partly plausible, as a model in which every path is an
excitatory relay. It stays as the reference to slide 1/6.

## Answers to findings 19 and 20

- **Finding 20: every design keeps one population nonlinearity.** Every
  neuron has a spike threshold, whatever its inputs do upstream. In `path` mode
  with additive integration, a population's inputs are sums of ReLU outputs.
  Its state stays non-negative, so the population ReLU acts as the identity
  there. It matters in `relay` mode and with the supralinear nonlinearity.
- **Finding 19: `fbint` applies in every `nlmode`.** FB acts as a gain
  because of the apical compartment (coincidence detection). That property
  does not depend on whether paths are rectified. In `path` mode with
  `fbint=mul`, the FB term is rectified before the gain, so the gain
  $1+\tanh(h)$ lies in $[1, 2)$: FB can only enhance.
- **Slide 1/6 exactly** is `nlmode=path` with `fbint=add`. It runs as one
  model (a combo in wave 2).

## Plausible designs at CIRCE's abstraction

| Design | Config | Biological reading | Prediction to test | Cost |
|---|---|---|---|---|
| Population threshold, signed paths (baseline) | `nlmode=pop` | the soma's threshold; mixed E/I populations with signed weights stand in for inhibition | any path can suppress | — |
| Per-path ReLU (slide) | `nlmode=path` | every path is an excitatory relay or subunit | weaker surround suppression; the FB effect is never negative; L5/6 → L4 only excites | as baseline |
| Signed relays on the backward paths | `nlmode=relay` | the backward paths reach their targets through interneurons as well as directly | suppression exists but is rectified; a path's net sign can change with input strength (facilitation for weak input, suppression for strong, as in Zhang et al. 2014 and the SSN) | paths 4–6 get a second convolution: about +60% parameters at the baseline size (below) |
| Expansive population nonlinearity | `supralin=2` | the threshold power law of V1 neurons; the SSN's first ingredient | contrast-dependent summation and suppression (Rubin et al. 2015); risk of runaway activity without explicit inhibition | none (`SupraLinearity` exists) |
| Apical gain vs. additive FB | `fbint=mul`, `add` | coincidence detection in the tuft vs. FB as another driver | as in 03 | — |

**`relay` in detail.** In `relay` mode, a backward path computes
$\mathrm{ReLU}(W^+ * r) - \mathrm{ReLU}(W^- * r)$ instead of $W * r$. These are
path 4 (L5/6 → L4), path 5 (FB into L1/2/3) and path 6 (FB into L5/6). For
path 5, this difference is the $h$ of the gain $1+\tanh(h)$. Paths 1–3 and the
skip stay signed and linear.

- *Why only the backward paths:* the back projections are the ones that
  target interneurons only (Thomson & Bannister 2003), and FB acts through
  local inhibitory circuits (Zhang et al. 2014). The forward projections reach
  pyramidal cells and interneurons alike, and signed weights already cover
  that mix.
- *Cost:* from the channel table in architecture.md (weights without biases),
  path 4 has 0.10 M weights, path 5 1.33 M and path 6 2.22 M. Path 6 from IT
  L5/6 (441 channels) to V4 L5/6 (144) with a 5×5 kernel alone has 1.59 M.
  Paths 4–6 hold 3.65 M of the estimated 5.8 M, so `relay` adds about 60%. C3
  counts the exact number.

## Not adopted now

These are registered as ideas in [progress.md](progress.md).

- **Synaptic depression per path, with its own state.** The biological
  evidence is strong. It predicts adaptation to repeated stimuli without any
  recurrence (Abbott et al. 1997; Chung et al. 2002). In DyRCNNx8, only full
  recurrence produced adaptation (06 §Lessons). A depression-only model that
  adapts would split those two mechanisms. It is scheduled after wave 2,
  because it adds a state per path and a new component.
- **Explicit divisive normalization across channels** (Carandini & Heeger
  2012). The SSN design derives normalization from the circuit. An explicit
  one is the alternative if `supralin=2` is unstable.
- **Spike-frequency adaptation per population.** It needs a slow state.
- **Separate excitatory and inhibitory populations** ([05](05-missing-pathways.md)
  (h)). They remain out of scope; `relay` is the cheaper stand-in.
- **Dendritic subunits as channel groups.** CIRCE's grid has no branch
  structure to map them onto.

## Recommendation (adopted)

1. **The baseline stays** `nlmode=pop`, `fbint=mul`, `supralin=1`.
2. **Wave 2 compares** `nlmode` ∈ {pop, path, relay}, `fbint` ∈ {mul, add},
   `supralin` ∈ {1, 2}, plus slide 1/6 exactly (`path` + `add`).
   *Amended 2026-12-27:* `supralin=2` left wave 2. It diverged in every toy
   draw (N3) and trained to chance with runaway units at all 3 seeds (N4).
   With a local inhibitory subpopulation it was stable in the toy (D2), so
   it returns paired with `eimode` or explicit normalization.
3. **CPU pilots prune the designs first** (N3 toy column, N4 pilot training).
   A design that is unstable or cannot be trained leaves wave 2, and
   progress.md records the reason.
4. **The measures that separate the designs:**
   - surround suppression, which needs a new size-tuning experiment (B3);
   - summation as a function of contrast;
   - the sign of the FB effect;
   - accuracy.

## Open points

- Whether forward paths should also get `relay`. It is a later variant.
- The exponent: 2 lies at the lower end of the V1 range (from memory). The
  `SupraLinearity` defaults are n = 1.8 and k = 0.8. C3 fixes n = 2 and
  keeps k.
- Whether the contested PV/SOM dissociation should shape the FB design. SOM
  neurons target dendrites and subtract. That would argue for an additive
  negative FB term next to the gain, which `relay` with `fbint=add` partly
  covers.
