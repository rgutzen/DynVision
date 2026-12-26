# E/I separation: evidence, options, cost and timing

Status: recommendation, 2026-12-26 (SPECS D1, Track D). The user rules in
D4. It reopens [05](05-missing-pathways.md) (h) and extends
[07](07-column-nonlinearities.md) §Not adopted.

**Answer in brief.** A separation is worth testing as a later variant, not
first. Option c (one inhibitory subpopulation per population) is the
candidate. It goes into a wave after wave 2, if the toy test (D2) and the
CPU pilot (D3) pass. C2 needs three cheap hooks now (§Timing), and no change
to its architecture.

## Question

The user asked whether separating excitatory (E) and inhibitory (I)
connections is worthwhile, and when: before C2 is built, or after a wave.
Four sub-questions follow:

1. What does the cortex separate, and which phenomena depend on it?
2. What does training under Dale's principle cost in artificial networks?
3. Which separation fits CIRCE's abstraction, at what cost?
4. Which decisions in C2 and C3 would make a later separation expensive?

## Cortex

### The inhibitory share per layer

- **About 20% of macaque V1 neurons are GABAergic.** "Twenty percent of the
  total number of cortical neurons and 17% of the synapses were GABA(+)"
  (Beaulieu et al. 1992, macaque area 17).
- **In other areas the share is about 25%.** In 8 of 10 monkey areas,
  including areas 18 (V2) and 21 (temporal), GABA cells are 25% of all
  neurons. Area 17 has 50% more GABA cells per column but twice as many
  neurons, so the share is below 20% (Hendry et al. 1987).
- **The share is uneven across layers.** GABA neurons concentrate in layer II
  and in the main thalamorecipient layers (Hendry et al. 1987). In cat V1,
  22% (L2/3), 20% (L4), 18% (L5) and 17% (L6) of neurons are inhibitory
  (Binzegger et al. 2004, via Schmidt et al. 2018; [04](04-population-sizes.md)).
- *Inference:* an I:E channel ratio of 1:4 fits V1, and 1:3 fits V2–IT.
  CIRCE's channel counts come from NeuN counts, which include both classes
  ([04](04-population-sizes.md)).

### Interneuron classes and their targets

- **Three groups cover nearly all cortical interneurons:** PV (about 40%,
  fast-spiking basket and chandelier cells), SOM (about 30%, Martinotti cells
  and L4-targeting cells) and the 5HT3aR group (about 30%). VIP cells are
  about half of the 5HT3aR group (Rudy et al. 2011). *Inference:* the
  proportions come mostly from mouse data; the abstract names no species.
- **Targets by compartment** (from memory, Tremblay et al. 2016): PV basket
  cells inhibit the soma and proximal dendrites. SOM Martinotti cells
  inhibit distal dendrites, with axons that reach L1. VIP cells inhibit
  other interneurons.
- **Targets among interneurons:** PV cells inhibit each other and inhibit
  other classes little. SOM cells avoid each other and inhibit all other
  classes. VIP cells prefer SOM cells. The scheme holds in supragranular and
  infragranular layers (Pfeffer et al. 2013, mouse V1). VIP activation
  suppresses mainly SOM cells and some PV cells (Pi et al. 2013, mouse).
- **Where the GABA synapses sit:** about two thirds on dendritic shafts, one
  quarter on spines, one eighth on somata (Beaulieu et al. 1992, macaque V1).
- **Primates differ in proportions, not in kind.** Homologous interneuron
  types exist in primates, mouse and ferret. Their abundance varies across
  species, less among primates (Krienen et al. 2020). *From memory:* VIP and
  calretinin cells are more numerous in primate cortex than in mouse.
- **Laminar distribution** (from memory): PV cells are densest in L4 and
  mid-layers, SOM cells in L5 and L2/3, VIP cells in L2/3. Not checked
  against a macaque source.

### Are interareal and feedback projections excitatory?

- **Yes, in sign.** V1 → V2 boutons form asymmetric (excitatory) synapses,
  75% on spines. The reciprocal V2 → V1 projection ends in L1, L2/3 and L5
  with asymmetric synapses, mainly on spines (Anderson & Martin 2009,
  macaque). The authors call it "a reciprocal excitatory loop".
- **Long-range GABAergic neurons exist but are a minority.** Non-pyramidal
  projection neurons in monkey reach up to 1.5 cm, mostly from the white
  matter. Most are SOM-positive, none PV-positive (Tomioka & Rockland 2007).
  *From memory:* they are a small fraction of projection neurons.
- **FB targets interneurons less than FF does.** In rat, 10% of FF inputs
  but only 2% of FB inputs reach GABAergic interneurons. The authors infer
  much stronger disynaptic inhibition in the FF pathway (Johnson & Burkhalter
  1996).
- **Yet FB suppresses through local circuits.** Silencing FB weakens surround
  suppression in macaque V1 (Nurminen et al. 2018). In mouse, a top-down
  projection from cingulate cortex acts through VIP (center facilitation) and
  SOM (surround suppression) (Zhang et al. 2014).
- **Interlaminar back projections target interneurons.** L5 → L3 and
  L3 → L4 target only interneurons; forward interlaminar projections target
  both (Thomson & Bannister 2003).
- *Inference:* in CIRCE's terms, paths 1, 5, 6 and 7 are excitatory in sign.
  Path 4 (L5/6 → L4) acts mainly through interneurons. A signed weight on any
  of them stands for excitation plus local disynaptic inhibition.

### Is visual cortex inhibition-stabilized?

- **Definition:** in an inhibition-stabilized network (ISN), recurrent
  excitation alone would be unstable, and feedback inhibition keeps the
  network stable. Its signature is the paradoxical response: driving the
  inhibitory cells lowers their steady-state rate (Tsodyks et al. 1997;
  Ozeki et al. 2009).
- **Cat V1:** during surround suppression, the inhibition a cell receives
  falls; suppression is a withdrawal of excitation. Theory shows that this
  requires an ISN (Ozeki et al. 2009).
- **Mouse V1, S1, M1:** paradoxical suppression of inhibitory firing under
  optogenetic drive of PV cells, even without a stimulus and under light
  anesthesia (Sanzeni et al. 2020).
- **Mouse V1 L2/3, awake:** the E/I ratio falls with contrast and size, and
  suppressing SOM cells raises both E and I in size tuning. The author reads
  this as support for the stabilized supralinear network (Adesnik 2017).
- **Macaque:** optogenetic drive of excitatory V1 neurons facilitated or
  suppressed baseline activity, "consistent with indirect recruitment of
  inhibitory networks", and summed sub-additively with visual input (Nassi
  et al. 2015). This search found no direct paradoxical test in macaque
  (search result, not exhaustive).

### Which phenomena need separate inhibition, and which CIRCE measures

"Needs" means that a model with mixed populations and signed weights cannot
produce the phenomenon at all.

| Phenomenon | Needs separate I? | Basis | Measured by CIRCE? |
|---|---|---|---|
| Surround suppression | **No** for the suppression; **yes** for its ISN signature (inhibition falls during suppression) | SOM cells drive it in mouse (Adesnik et al. 2012); ISN signature (Ozeki et al. 2009; Adesnik 2017); model circuits with suppressive surrounds (Mély et al. 2018) | yes: `sizetuning` (B3), E output only |
| Normalization | **No** | recurrence alone produced normalization-like dynamics in DyRCNNx8 (Gutzen & Lindsay 2026, §4); SSN derives it from an E/I circuit (Rubin et al. 2015) | indirectly: summation over contrast and duration |
| Paradoxical response | **Yes**, by definition | Tsodyks et al. 1997; Sanzeni et al. 2020 | no: CIRCE has no I population to drive |
| Gamma oscillations | **No** in principle; separate I sets the mechanism | PV drive induces gamma (Cardin et al. 2009, mouse S1); SOM cells are needed for context-dependent visual gamma (Veit et al. 2017, mouse); in macaque V1, gamma grows with stimulus size while firing falls (Ray & Maunsell 2011; Jia et al. 2011). *Inference:* a delayed signed recurrence can also oscillate | no: training trials last 40 ms (20 steps of 2 ms); 06 has no spectral measure |
| Adaptation | **No** | intrinsic adaptation and synaptic depression (Sanchez-Vives et al. 2000; Abbott et al. 1997; Chung et al. 2002); DyRCNNx8 adapts with full recurrence (06 §Lessons) | yes: `interval` |
| Negative FB effect | **No** with signed weights; **yes** under Dale's principle | non-negative FB can suppress only through local I (inference from the gain $1+\tanh h$, $h \ge 0$) | yes: `feedbackeffect` (B3) |

- *Inference:* every phenomenon that CIRCE measures can arise without
  separate inhibition. The two that need it, the paradoxical response and
  the E/I ratio during suppression, are not measured.

## ANNs: training under Dale's principle

### Accuracy cost

- **Simple partitioning hurts learning.** Splitting a standard network's
  units into E and I populations with fixed signs "impairs learning"
  (Cornford et al. 2021; Li et al. 2023). Song et al. (2016) trained such
  E/I RNNs on cognitive tasks, with sign-constrained weights.
- **The cost is worse with few I units.** Partitioned E/I RNNs have a
  multimodal, dispersed singular-value spectrum at initialization. It is
  worse "for small networks with fewer I units" (Li et al. 2023).
- **The cause is the spectrum, not the sign.** The spectral properties of
  the recurrent weights at initialization matter more for performance than
  the sign constraints. Normalized SVD entropy predicts performance (Li et
  al. 2023).
- **No numbers here.** The full texts were not reachable (proxy blocked).
  The effect sizes of these papers are not quoted.

### Parametrizations and initializations that avoid the cost

- **Dale's ANNs (DANNs):** I units provide feedforward inhibition. Two
  insights make them learn as well as standard ANNs: an initialization in
  which inhibition centers and standardizes the excitatory activity, and
  Fisher-information corrections to the updates of inhibitory parameters
  (Cornford et al. 2021).
- **Recurrent DANNs** keep a unimodal, clustered singular-value spectrum
  and learn well (Li et al. 2023).
- **Exponentiated gradients:** multiplicative updates cannot change a
  weight's sign. They match gradient descent on standard cognitive tasks and
  give log-normal weights (Cornford et al. 2026).
- **Balanced initialization:** E and I columns with different means change
  the eigenvalue spectrum of random connectivity (Rajan & Abbott 2006).
  Target-based training builds balanced E/I rate and spiking networks
  (Ingrosso & Abbott 2019).
- **Learnable separation:** an RNN with a learnable E/I separation trains
  stably and as well as or better than vanilla RNNs (Wang et al. 2026,
  preprint). Dale's backpropagation with sparse connectivity matches
  unconstrained RNNs (Balwani et al. 2025).
- **Any signed network can be converted.** A constructive transformation
  turns feedforward and recurrent networks with mixed-sign weights into E/I
  networks that approximate their function and dynamics (Parisien et al.
  2008).

### E/I separation in vision models

- **Deep convolutional recurrent networks with E and I cell types,**
  trained on object classification, reproduce E–I differences in
  selectivity and connectivity seen in data (Minni et al. 2019). Supralinear
  units, E/I cell types and excitatory output cells in a CNN: some E–I
  differences emerge, depending on the elements included (Lindsay et al.
  2019).
- **Lateral connections with separated E and I weights** (separated by a
  loss term) raise classification accuracy in a recurrent CNN (Park et al.
  2025, preprint).
- **Deep spiking networks with E and I populations** train without
  normalization layers and reach competitive performance across datasets
  and architectures. They need
  a balancing initialization and decoupled gradient flow through the E–I
  circuit (Liu et al. 2026).
- **Fixed-sign synapses with on/off channel pairs** support
  backpropagation-like learning and outperform comparable vanilla networks
  on Tiny ImageNet (Abel & Ullman 2026, preprint). *Association:* this is
  the `relay` motif of 07, used as a learning circuit.
- **Multilayer E/I networks with dendritic compartments** classify images
  with a biology-compatible learning rule (Galloni et al. 2026).
- **A trained E/I SSN of a V1 hypercolumn** shows divisive normalization,
  inhibition-dominated onset transients and strong gamma oscillations
  (Echeveste et al. 2020). It is not a deep vision model.
- **In DyRCNNx8 without E/I,** recurrent weights converge to slightly
  negative values on average: the network learns an effectively inhibitory
  recurrence. The manuscript names E/I cell-type separation as future work
  (Gutzen & Lindsay 2026, §4).

**Learning:** the feedforward inhibition of a DANN, initialized to center
and standardize, acts like a learned layer normalization (Cornford et al.
2021). Option c below, with that initialization, is a circuit version of
idea I15 (explicit divisive normalization).

## Options at CIRCE's abstraction

**What a mixed population already is.** A signed convolution $W = W^+ -
W^-$, with $W^\pm \ge 0$, equals an excitatory path $W^+$ minus a linear,
instantaneous inhibitory relay $W^-$ (algebra; Parisien et al. 2008 give the
general construction). So separation adds function only where the I units
differ from such a relay:

1. their own rectification (threshold-linear inhibition);
2. their own time constant or delay (transients, oscillations, the
   paradoxical response);
3. a bottleneck: few I channels pooled by many inputs;
4. class-specific targets (disinhibition).

With mixed populations, "excitatory recurrence alone" is undefined. So the
ISN question cannot be posed for options a and b (inference).

### The four options

**a. Mixed populations with signed weights (now).** The baseline: every
population is mixed and every path has signed weights
([03](03-path-nonlinearity.md), [05](05-missing-pathways.md) (h)).

**b. Signed relays on the backward paths (`nlmode=relay`, 07).** Paths 4–6
compute $\mathrm{ReLU}(W^+ * r) - \mathrm{ReLU}(W^- * r)$. This is
per-path, rectified disynaptic inhibition without its own state. As C3
specifies it, $W^+$ and $W^-$ are both signed, with the `ConnectionBase`
init. So `relay` is not Dale-compliant. A Dale-compliant `relay` constrains
both to be non-negative, at no extra parameter cost.

**c. A local inhibitory subpopulation per population.** Each of the 12
populations (now E) gets a partner `{area}_{layer}I`:

- **Channels:** $C_I = \max(4, \mathrm{round}(C_E/4))$, from the 20% share
  (Beaulieu et al. 1992). 516 I channels in total; the smallest is 6 (V1 L4).
- **Local loop:** E → I (k × k, weights ≥ 0) and I → E (k × k, ≥ 0,
  subtracted). The E → E recurrence keeps its type with weights ≥ 0. I is
  rectified and integrates with its own tau.
- **Paths between populations** leave E only and have weights ≥ 0. Paths
  4–6 target E and I: the I target replaces `relay`'s negative branch, and
  it is the only way FB can suppress, because the gain $1+\tanh h$ with
  $h \ge 0$ lies in $[1, 2)$. FF paths into I (feedforward inhibition) are an
  optional extension.
- **Init:** non-negative weights by an `abs` parametrization, and I → E
  initialized so that inhibition cancels the mean excitatory drive (the DANN
  rule).

**d. Interneuron classes (PV, SOM, VIP), FB targeting VIP and SOM.** Each
population gets three I partners, at 40/30/30% of the I share (PV, SOM, and
the 5HT3aR group that contains VIP; Rudy et al. 2011). Local connections
follow Pfeffer et al. (2013): E → PV, SOM, VIP; PV, SOM → E; PV → PV;
SOM → PV, VIP; VIP → SOM. Paths 5 and 6 also target SOM and VIP. In a
model with PV, SOM and VIP and mouse V1 connectivity, stable activity that
matches experiment requires specific architectural and stimulus-tuning
conditions (Litwin-Kumar et al. 2016).

```mermaid
flowchart TD
  FF["FF from E (paths 1–3, 7), w ≥ 0"] --> E
  FB["backward from E (paths 4–6), w ≥ 0"] --> E
  FB --> I
  E["E population"] -->|"w ≥ 0"| I["I population"]
  I -->|"subtracted"| E
  E -->|"w ≥ 0"| E
```

### Cost

Method: each added convolution contributes $C_{in} C_{out} k^2$ weights,
that times its output grid squared in MACs, and $C_{out}$ times its grid
squared in stored elements. Hours and GB follow from the DyRCNNx8
calibration of `scripts/scale_estimates.py` (`budget`), with the channel
table of [architecture.md](architecture.md). The script that ran it,
`ei_cost.py`, sits outside this item's files and is not committed (D1's
log). Baseline: 5.79 M weights, 0.52 GMAC per step, 3.2 h per 300 epochs,
32 GB at batch 192. All figures are estimates.

| Option | Added weights | Added GMAC/step | Added h/run | Added GB at batch 192 |
|---|---|---|---|---|
| a | 0 | 0 | 0 | 0 |
| b `relay` | +3.65 M (+63%) | +0.14 | +0.24 | +1.7 |
| c, loop only, k = 1 / k = 3 | +0.28 M / +2.56 M | +0.02 / +0.18 | +0.03 / +0.30 | +8.6 |
| c, loop and paths 4–6 into I, k = 1 / k = 3 | +1.19 M (+21%) / +3.47 M (+60%) | +0.05 / +0.21 | +0.09 / +0.36 | +9.0 |
| c, plus FF paths into I, k = 1 / k = 3 | +1.72 M / +3.99 M | +0.15 / +0.31 | +0.25 / +0.52 | +12.7 |
| d, local k = 3, FB into SOM and VIP | +2.86 M (+49%) | +0.19 | +0.32 | +18.8 |

- **Compute is not the obstacle.** Time grows by at most 16%, because the
  topographic recurrences dominate the baseline's run time (04 §Training
  budget).
- **Memory matters more.** Option c needs about 41 GB and option d about
  51 GB at batch 192 (estimates). Both fit the 80 GB A100 of the
  calibration, not a 40 GB GPU. C6's gate requires every configuration to
  fit at batch 192 on the cluster's GPU.
- **Option c with k = 1 costs a third of `relay`** in weights, because I
  has a quarter of the channels.

### Code changes, training risk, what each adds

| Option | Code changes | Training risk | What it adds over a |
|---|---|---|---|
| a | none | none new | — |
| b | C3 (`relay` on `ConnectionBase`); Dale variant: `conv_neg` takes the `parametrization` | doubles the FB weights, which already get little gradient (H2) | rectified, input-strength-dependent suppression per path |
| c | `circe.py` only, if C2 has the hooks of §Timing: 12 table entries, a sign helper, init, an `eimode` alias. Shared: the `layer_name` wildcard (`snake_utils.smk`) gains `I?` to plot I populations | medium to high: few I units (6–110 channels) is the regime where partitioned E/I learns worst (Li et al. 2023). FB weights near 0 under a softplus or ReLU parametrization would get near-zero gradient, worsening H2 (inference). Mitigation: `abs` parametrization, DANN init, a spectral check at init | a shared, rectified I pool with its own tau; the paradoxical response; the E/I ratio; Dale-compliant FB suppression |
| d | as c, with 36 populations and 9 local connection types each | high: class populations of 4–44 channels (4 for every class in V1 L4), narrow stability conditions (Litwin-Kumar et al. 2016), about 51 GB at batch 192 | disinhibition; class-specific FB targeting |

**Option d rests on weak primate evidence.** Its premise, FB into VIP and
SOM, comes from a mouse cingulate projection (Zhang et al. 2014). Macaque
V2 → V1 synapses sit mainly on spines (Anderson & Martin 2009). In rat, 98%
of FB inputs reach pyramidal cells (Johnson & Burkhalter 1996).

## Timing

### What in C2 and C3 would make a later separation expensive

1. **A hard-coded `_forward`.** If the per-step loop calls 12 populations by
   name, each I population means editing the loop and re-testing C2's
   delays. D3 may only edit `circe.py`.
2. **An implicit integration order.** C2 says path 5 multiplies and every
   other path adds. It does not say whether an additive term enters before
   or after the gain. An inhibitory term needs a defined place. Fixing the
   order later changes the baseline's numerics.
3. **Initialization that writes to `.weight`.** Under
   `torch.nn.utils.parametrize`, `conv.weight` is computed. An in-place init
   on it is lost without an error (checked: `nn.init.constant_` on a
   parametrized `conv.weight` left `parametrizations.weight.original`
   unchanged).
4. **Sign constraints through the RCC's `parametrization` argument.** It
   does not reach the `localdepthwise` convolutions (`local_conv.conv`,
   `patchy_conv`), which L2/3 and L5/6 use (checked; the attribute chain is
   in `recurrence.py`, `_setup_recurrence`). It reaches `local` and `full`.
   This needs no C2 change: CIRCE applies constraints itself.
5. **C3's `relay` with an unconstrained `conv_neg`.** If `conv_neg` does not
   receive `ConnectionBase`'s `parametrization`, the Dale-compliant `relay`
   needs new code.

**Already cheap, no hook needed:** each RCC has its own history buffer;
`ConnectionBase` accepts a callable `integration_strategy`, so a subtracted
path is `lambda x, h: x - h` (`integration_strategy.py`); Lightning hooks for
weight projection can live in `circe.py`.

### The hooks C2 needs now

All three stay inside C2's `touches` and change no baseline behavior.

1. **A population table.** `_define_architecture` fills an ordered table,
   from population name to its module, its additive inputs, its gain input,
   its Euler step and whether it is recorded. `_forward` iterates the table
   and names no population.
2. **One integration order.** In one method, in the order of DyRCNN's
   operations: RCC output (paths 1–3 and the recurrence), plus the additive
   paths, times the gain of path 5, then the Euler step, then the
   rectification. A later inhibitory term joins the additive paths.
3. **One weight helper and one path factory.** Every weight CIRCE
   initializes goes through a helper that writes to the parametrization's
   original when there is one. Paths 4–7 are built by one method that passes
   an optional `parametrization` to `ConnectionBase`.

For C3, one edit: `relay`'s `conv_neg` receives the same `parametrization`
as `conv`. The exact text for C2 and C3 is in [log/D1.md](log/D1.md).

## Recommendation

1. **Worthwhile: option c, as a later variant.** It is the only option that
   lets CIRCE be tested on the inhibition-stabilized regime (paradoxical
   response, E/I ratio during suppression). It makes FB suppression
   Dale-compliant. In feedforward and recurrent networks, the accuracy cost
   of Dale's principle disappears with the right architecture and
   initialization (Cornford et al. 2021; Li et al. 2023). Nobody has shown
   this for a network like CIRCE (search result).
2. **Not first.** Every measure of 06 can arise without separate inhibition
   (§Cortex, last table). The baseline can express a linear version of
   option c (§Options). Option c adds the training risks of few I units and
   sign constraints, while Track F has not yet shown that FB learns at all.
3. **Not option d in CIRCE.** Its FB premise is from mouse, it needs about
   51 GB at batch 192, and its class populations are tiny. It stays a
   toy-model question (D2).
4. **Option b stays in wave 2** as the cheap stand-in. Its Dale variant
   joins D2's comparison at no cost.
5. **Order:** C2 now, with the three hooks. D2 (toy) after N3, in parallel
   with C2 and C3. D3
   (CPU pilot, `eimode=c`) after C3 and P1. On the cluster, `eimode` joins
   the first wave after wave 2's results (C7b), or wave 2 itself if D2 and
   D3 pass before C7b starts.

### What would change this recommendation

- **D2 shows that option c reproduces surround suppression or
  contrast-dependent summation where `pop` and `relay` fail:** `eimode`
  moves into wave 2.
- **Wave 2 finds no design with surround suppression (B3):** E/I separation
  becomes the next candidate, ahead of waves 3–5.
- **D3 trains option c within 2 points of baseline accuracy (06 §Reading
  the results), with healthy FB gradients:** the risk argument falls, and
  `eimode` joins the next wave that has not started.
- **F2 finds FB gradients far below FF, and sign constraints lower them
  further in D3:** option c waits for Track F's fix.
- **The comparison target becomes cell-type resolved** (for example, narrow-
  and broad-spiking units in an E2 dataset): separation becomes necessary
  for the comparison, and its priority rises.

## Open points

- **Channel budget:** option c keeps the E channels and adds I on top, so
  the baseline stays comparable. The alternative, 80% of today's channels
  for E, matches the neuron counts. D3 decides.
- **I time constant:** fast-spiking PV cells have shorter membrane time
  constants than pyramidal cells (from memory). D2 tests $\tau_I = \tau_E$
  against $\tau_I = dt$.
- **Gamma:** measuring it needs trials of at least about 200 ms for 5 Hz
  resolution (estimate) and a spectral measure that 06 lacks. A test
  experiment such as `stability` (200 ms) could provide it.
- **Weight projection vs. parametrization:** an `abs` parametrization keeps
  gradients alive; clamping after each step lets weights reach zero;
  exponentiated gradients need an optimizer change. D3 picks one.
- **Not verified for macaque:** the laminar distribution of PV, SOM and VIP,
  and a direct ISN test.

## Sources

Checked 2026-12-26 against Crossref, PubMed or arXiv (arXiv DOIs are
DataCite DOIs; their records were checked through the arXiv API and
OpenAlex). Column "Checked" as in [references.md](references.md). Full texts
of the ANN papers were not reachable (HTTP 403 through the proxy). Sources
already in references.md keep their status there.

| Reference | Used for | Checked |
|---|---|---|
| Abbott LF, Varela JA, Sen K, Nelson SB (1997). Synaptic depression and cortical gain control. *Science* 275:221–4. [doi:10.1126/science.275.5297.221](https://doi.org/10.1126/science.275.5297.221) | adaptation without separate I | abstract (references.md) |
| Abel R, Ullman S (2026). Learning in deep networks under Dale's constraint. *arXiv* 2608.06963 (preprint). [doi:10.48550/arXiv.2608.06963](https://doi.org/10.48550/arXiv.2608.06963) | fixed-sign on/off channels, Tiny ImageNet | record (arXiv); abstract |
| Adesnik H (2017). Synaptic mechanisms of feature coding in the visual cortex of awake mice. *Neuron* 95:1147–1159.e4. [doi:10.1016/j.neuron.2017.08.014](https://doi.org/10.1016/j.neuron.2017.08.014) | E/I ratio falls with size; SOM; SSN support | record (PubMed); abstract |
| Adesnik H, Bruns W, Taniguchi H, Huang ZJ, Scanziani M (2012). A neural circuit for spatial summation in visual cortex. *Nature* 490:226–31. [doi:10.1038/nature11526](https://doi.org/10.1038/nature11526) | SOM cells drive surround suppression (mouse) | record (Crossref, PubMed); abstract |
| Anderson JC, Martin KAC (2009). The synaptic connections between cortical areas V1 and V2 in macaque monkey. *J Neurosci* 29:11283–93. [doi:10.1523/JNEUROSCI.5757-08.2009](https://doi.org/10.1523/JNEUROSCI.5757-08.2009) | V1↔V2 synapses excitatory, mainly on spines | record (Crossref, PubMed); abstract |
| Balwani AH, Wang AQ, Najafi F, Choi H (2025). Constructing biologically constrained RNNs via Dale's backpropagation and topologically informed pruning. *Sci Adv* 11:eadw4970. [doi:10.1126/sciadv.adw4970](https://doi.org/10.1126/sciadv.adw4970) | Dale RNNs match unconstrained RNNs | record (Crossref); abstract |
| Beaulieu C, Kisvarday Z, Somogyi P, Cynader M, Cowey A (1992). Quantitative distribution of GABA-immunopositive and -immunonegative neurons and synapses in the monkey striate cortex (area 17). *Cereb Cortex* 2:295–309. [doi:10.1093/cercor/2.4.295](https://doi.org/10.1093/cercor/2.4.295) | 20% GABA neurons in V1; GABA synapse targets | record (Crossref, PubMed); abstract |
| Binzegger T, Douglas RJ, Martin KA (2004). A quantitative map of the circuit of cat primary visual cortex. *J Neurosci* 24:8441–53. [doi:10.1523/JNEUROSCI.1400-04.2004](https://doi.org/10.1523/JNEUROSCI.1400-04.2004) | inhibitory share per layer (cat) | full text of Schmidt et al. (references.md) |
| Cardin JA, Carlén M, Meletis K, Knoblich U, et al. (2009). Driving fast-spiking cells induces gamma rhythm and controls sensory responses. *Nature* 459:663–7. [doi:10.1038/nature08002](https://doi.org/10.1038/nature08002) | PV cells and gamma | record (Crossref, PubMed); abstract |
| Chung S, Li X, Nelson SB (2002). Short-term depression at thalamocortical synapses contributes to rapid adaptation of cortical sensory responses in vivo. *Neuron* 34:437–46. [doi:10.1016/s0896-6273(02)00659-1](https://doi.org/10.1016/s0896-6273(02)00659-1) | adaptation without separate I | abstract (references.md) |
| Cornford J, Kalajdzievski D, Leite M, Lamarquette A, et al. (2021). Learning to live with Dale's principle: ANNs with separate excitatory and inhibitory units. *ICLR 2021*; preprint [doi:10.1101/2020.11.02.364968](https://doi.org/10.1101/2020.11.02.364968) | partitioning impairs learning; DANN init and updates | record (Crossref, bioRxiv; venue via OpenAlex and Semantic Scholar); abstract |
| Cornford JH, Pogodin R, Ghosh A, Sheng K, et al. (2026). Exponentiated gradient learning yields brain-like synaptic distributions. *Neuron*. [doi:10.1016/j.neuron.2026.08.026](https://doi.org/10.1016/j.neuron.2026.08.026) | sign-preserving updates match GD | record (Crossref; volume not yet assigned); abstract |
| Echeveste R, Aitchison L, Hennequin G, Lengyel M (2020). Cortical-like dynamics in recurrent circuits optimized for sampling-based probabilistic inference. *Nat Neurosci* 23:1138–49. [doi:10.1038/s41593-020-0671-1](https://doi.org/10.1038/s41593-020-0671-1) | trained E/I SSN: normalization, transients, gamma | record (Crossref, PubMed); abstract |
| Galloni AR, Peddada A, Chennawar Y, Milstein AD (2026). Cellular and subcellular specialization enables biology-constrained deep learning. *Cell Rep* 45:117159. [doi:10.1016/j.celrep.2026.117159](https://doi.org/10.1016/j.celrep.2026.117159) | E/I networks with dendrites classify images | record (Crossref); abstract |
| Gutzen R, Lindsay GW (2026). Modeling dynamical vision with biologically plausible recurrent convolutional networks. Preprint. `~/01_PROJECTS/Modeling_Dynamical_Vision/manuscript/Modelling-Dynamical-Vision.pdf` | learned net-negative recurrence; E/I as future work | full text (§3.3 and §4 Discussion, read 2026-12-26) |
| Hendry SH, Schwark HD, Jones EG, Yan J (1987). Numbers and proportions of GABA-immunoreactive neurons in different areas of monkey cerebral cortex. *J Neurosci* 7:1503–19. [doi:10.1523/JNEUROSCI.07-05-01503.1987](https://doi.org/10.1523/JNEUROSCI.07-05-01503.1987) | 25% GABA outside V1; laminar concentration | record (Crossref, PubMed); abstract |
| Jia X, Smith MA, Kohn A (2011). Stimulus selectivity and spatial coherence of gamma components of the local field potential. *J Neurosci* 31:9390–403. [doi:10.1523/JNEUROSCI.0645-11.2011](https://doi.org/10.1523/JNEUROSCI.0645-11.2011) | large gratings induce coherent gamma (macaque V1) | record (Crossref); abstract |
| Johnson RR, Burkhalter A (1996). Microcircuitry of forward and feedback connections within rat visual cortex. *J Comp Neurol* 368:383–98. [doi:10.1002/(SICI)1096-9861(19960506)368:3<383::AID-CNE5>3.0.CO;2-1](https://doi.org/10.1002/(SICI)1096-9861(19960506)368:3%3C383::AID-CNE5%3E3.0.CO;2-1) | FF 10%, FB 2% onto interneurons | record (PubMed); abstract |
| Krienen FM, Goldman M, Zhang Q, Del Rosario RCH, et al. (2020). Innovations present in the primate interneuron repertoire. *Nature* 586:262–9. [doi:10.1038/s41586-020-2781-z](https://doi.org/10.1038/s41586-020-2781-z) | homologous types, abundance varies across species | record (Crossref, PubMed); abstract |
| Li P, Cornford J, Ghosh A, Richards B (2023). Learning better with Dale's Law: a spectral perspective. *Adv Neural Inf Process Syst* 36:944–56. [doi:10.52202/075280-0045](https://doi.org/10.52202/075280-0045) | spectrum at init matters more than signs; few I units worst | record (Crossref); abstract |
| Lindsay GW, Moskovitz T, Yang GR, Miller KD (2019). Do biologically-realistic recurrent architectures produce biologically-realistic models? *CCN 2019*. [doi:10.32470/ccn.2019.1175-0](https://doi.org/10.32470/ccn.2019.1175-0) | E/I CNN with supralinear units | record (Crossref); abstract |
| Litwin-Kumar A, Rosenbaum R, Doiron B (2016). Inhibitory stabilization and visual coding in cortical circuits with multiple interneuron subtypes. *J Neurophysiol* 115:1399–409. [doi:10.1152/jn.00732.2015](https://doi.org/10.1152/jn.00732.2015) | PV/SOM/VIP model, stability conditions | record (Crossref, PubMed); abstract |
| Liu P, Ding J, Yu Z (2026). Training deep normalization-free spiking neural networks with lateral inhibition. *ICLR 2026*; *arXiv* 2509.23253. [doi:10.48550/arXiv.2509.23253](https://doi.org/10.48550/arXiv.2509.23253) | deep convolutional E/I SNNs; balancing init | record (arXiv); abstract |
| Mély DA, Linsley D, Serre T (2018). Complementary surrounds explain diverse contextual phenomena across visual modalities. *Psychol Rev* 125:769–84. [doi:10.1037/rev0000109](https://doi.org/10.1037/rev0000109) | circuit model with suppressive surround | record (Crossref, PubMed); abstract |
| Minni S, Ji-An L, Moskovitz T, Lindsay GW, Miller KD (2019). Understanding the functional and structural differences across excitatory and inhibitory neurons. *CCN 2019*. [doi:10.32470/ccn.2019.1265-0](https://doi.org/10.32470/ccn.2019.1265-0) | deep conv recurrent E/I net trained on classification | record (Crossref); abstract |
| Nassi JJ, Avery MC, Cetin AH, Roe AW, Reynolds JH (2015). Optogenetic activation of normalization in alert macaque visual cortex. *Neuron* 86:1504–17. [doi:10.1016/j.neuron.2015.05.040](https://doi.org/10.1016/j.neuron.2015.05.040) | macaque: recruitment of inhibition, sub-additive summation | record (Crossref, PubMed); abstract |
| Nurminen L, Merlin S, Bijanzadeh M, Federer F, Angelucci A (2018). Top-down feedback controls spatial summation and response amplitude in primate visual cortex. *Nat Commun* 9:2281. [doi:10.1038/s41467-018-04500-5](https://doi.org/10.1038/s41467-018-04500-5) | FB and surround suppression | abstract (references.md) |
| Ozeki H, Finn IM, Schaffer ES, Miller KD, Ferster D (2009). Inhibitory stabilization of the cortical network underlies visual surround suppression. *Neuron* 62:578–92. [doi:10.1016/j.neuron.2009.03.028](https://doi.org/10.1016/j.neuron.2009.03.028) | ISN in cat V1 | record (Crossref, PubMed); abstract |
| Parisien C, Anderson CH, Eliasmith C (2008). Solving the problem of negative synaptic weights in cortical models. *Neural Comput* 20:1473–94. [doi:10.1162/neco.2008.07-06-295](https://doi.org/10.1162/neco.2008.07-06-295) | signed networks convertible to E/I | record (Crossref, PubMed); abstract |
| Park JH, Zhang C, Choe Y (2025). Incorporating visual cortical lateral connection properties into CNN: recurrent activation and excitatory-inhibitory separation. *arXiv* 2509.15460 (preprint). [doi:10.48550/arXiv.2509.15460](https://doi.org/10.48550/arXiv.2509.15460) | E/I-separated lateral weights raise accuracy | record (arXiv); abstract |
| Pfeffer CK, Xue M, He M, Huang ZJ, Scanziani M (2013). Inhibition of inhibition in visual cortex: the logic of connections between molecularly distinct interneurons. *Nat Neurosci* 16:1068–76. [doi:10.1038/nn.3446](https://doi.org/10.1038/nn.3446) | PV/SOM/VIP connectivity | record (Crossref, PubMed); abstract |
| Pi HJ, Hangya B, Kvitsiani D, Sanders JI, et al. (2013). Cortical interneurons that specialize in disinhibitory control. *Nature* 503:521–4. [doi:10.1038/nature12676](https://doi.org/10.1038/nature12676) | VIP suppresses SOM and some PV | record (Crossref, PubMed); abstract |
| Rajan K, Abbott LF (2006). Eigenvalue spectra of random matrices for neural networks. *Phys Rev Lett* 97:188104. [doi:10.1103/PhysRevLett.97.188104](https://doi.org/10.1103/PhysRevLett.97.188104) | E/I spectra at init | record (Crossref, PubMed); abstract |
| Ray S, Maunsell JHR (2011). Different origins of gamma rhythm and high-gamma activity in macaque visual cortex. *PLoS Biol* 9:e1000610. [doi:10.1371/journal.pbio.1000610](https://doi.org/10.1371/journal.pbio.1000610) | gamma grows with size, firing falls | record (Crossref); abstract |
| Rudy B, Fishell G, Lee S, Hjerling-Leffler J (2011). Three groups of interneurons account for nearly 100% of neocortical GABAergic neurons. *Dev Neurobiol* 71:45–61. [doi:10.1002/dneu.20853](https://doi.org/10.1002/dneu.20853) | PV, SOM, 5HT3aR shares; VIP half of 5HT3aR | record (Crossref, PubMed); abstract |
| Rubin DB, Van Hooser SD, Miller KD (2015). The stabilized supralinear network. *Neuron* 85:402–17. [doi:10.1016/j.neuron.2014.12.026](https://doi.org/10.1016/j.neuron.2014.12.026) | normalization and suppression from an E/I circuit | abstract (references.md) |
| Sanchez-Vives MV, Nowak LG, McCormick DA (2000). Cellular mechanisms of long-lasting adaptation in visual cortical neurons in vitro. *J Neurosci* 20:4286–99. [doi:10.1523/JNEUROSCI.20-11-04286.2000](https://doi.org/10.1523/JNEUROSCI.20-11-04286.2000) | intrinsic adaptation | record only; claim from memory (references.md) |
| Sanzeni A, Akitake B, Goldbach HC, Leedy CE, et al. (2020). Inhibition stabilization is a widespread property of cortical networks. *eLife* 9:e54875. [doi:10.7554/eLife.54875](https://doi.org/10.7554/eLife.54875) | ISN in mouse V1, S1, M1 | record (Crossref, PubMed); abstract |
| Schmidt M, Bakker R, Hilgetag CC, Diesmann M, van Albada SJ (2018). Multi-scale account of the network structure of macaque visual cortex. *Brain Struct Funct* 223:1409–35. [doi:10.1007/s00429-017-1554-4](https://doi.org/10.1007/s00429-017-1554-4) | source of the per-layer share | data (references.md) |
| Song HF, Yang GR, Wang XJ (2016). Training excitatory-inhibitory recurrent neural networks for cognitive tasks: a simple and flexible framework. *PLoS Comput Biol* 12:e1004792. [doi:10.1371/journal.pcbi.1004792](https://doi.org/10.1371/journal.pcbi.1004792) | E/I RNN training framework | record (Crossref, PubMed); abstract |
| Thomson AM, Bannister AP (2003). Interlaminar connections in the neocortex. *Cereb Cortex* 13:5–14. [doi:10.1093/cercor/13.1.5](https://doi.org/10.1093/cercor/13.1.5) | back projections target interneurons | abstract (references.md) |
| Tomioka R, Rockland KS (2007). Long-distance corticocortical GABAergic neurons in the adult monkey white and gray matter. *J Comp Neurol* 505:526–38. [doi:10.1002/cne.21504](https://doi.org/10.1002/cne.21504) | long-range GABAergic neurons, mostly SOM | record (Crossref, PubMed); abstract |
| Tremblay R, Lee S, Rudy B (2016). GABAergic interneurons in the neocortex: from cellular properties to circuits. *Neuron* 91:260–92. [doi:10.1016/j.neuron.2016.06.033](https://doi.org/10.1016/j.neuron.2016.06.033) | interneuron classes and targets | record (Crossref, PubMed); class targets from memory |
| Tsodyks MV, Skaggs WE, Sejnowski TJ, McNaughton BL (1997). Paradoxical effects of external modulation of inhibitory interneurons. *J Neurosci* 17:4382–8. [doi:10.1523/JNEUROSCI.17-11-04382.1997](https://doi.org/10.1523/JNEUROSCI.17-11-04382.1997) | the paradoxical response | record (Crossref, PubMed); abstract |
| Veit J, Hakim R, Jadi MP, Sejnowski TJ, Adesnik H (2017). Cortical gamma band synchronization through somatostatin interneurons. *Nat Neurosci* 20:951–9. [doi:10.1038/nn.4562](https://doi.org/10.1038/nn.4562) | SOM cells and visual gamma (mouse) | record (Crossref, PubMed); abstract |
| Wang J, Yang C, Zhao Y, Zhang J, Mi L (2026). Leveraging Dale's principle as an inductive bias in recurrent neural networks. *arXiv* 2610.34052 (preprint). [doi:10.48550/arXiv.2610.34052](https://doi.org/10.48550/arXiv.2610.34052) | learnable E/I separation trains stably | record (arXiv); abstract |
| Zhang S, Xu M, Kamigaki T, Hoang Do JP, et al. (2014). Long-range and local circuits for top-down modulation of visual cortex processing. *Science* 345:660–5. [doi:10.1126/science.1254126](https://doi.org/10.1126/science.1254126) | top-down via VIP and SOM (mouse) | abstract (references.md) |

**Claims from memory, not checked against a source:** the compartment
targets of PV and SOM cells, the laminar distribution of the classes, the
larger VIP and calretinin share in primates, the short membrane time
constant of PV cells, and the rarity of long-range GABAergic neurons. Each
is labeled where it appears.
