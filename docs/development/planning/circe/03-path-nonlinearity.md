# 03 — Nonlinearity per path or per population

Status: decided 2026-11-12. Option C is the default. The slide's per-path
rectification is the variant `nlmode=path`, and additive FB into L1/2/3 is the
variant `fbint=add` ([06](06-variants.md)). Extended 2026-12-26 by
[07](07-column-nonlinearities.md): what `path` mode means, and two more
designs, `relay` and `supralin=2`.

## Question

Slide 1/6 puts Conv2d followed by Nonlin on every path, before the inputs to a
population are summed. Where should the nonlinearity sit? Should all inputs
combine in the same way?

## The three forms

Notation: $r_j$ is the rate of source population $j$, $W_j$ its convolution,
and $f$ a rectifying nonlinearity.

| Form | Equation | Origin |
|---|---|---|
| Per path (slide) | $\tau \dot v = -v + \sum_j f(W_j * r_j)$ | slide 1/6 |
| Per population, voltage form | $\tau \dot v = -v + \sum_j W_j * r_j,\quad r = f(v)$ | standard rate model |
| Per population, rate form | $\tau \dot r = -r + f\big(\sum_j W_j * r_j\big)$ | standard rate model |

The two per-population forms are mathematically equivalent (Miller & Fumarola
2012). DyRCNN uses a variant of the voltage form: the area sums its inputs,
takes the Euler step, then applies `nonlin`.

## Cortex

**Some pathways act through inhibition.**
- Back projections from L5 to L3 and from L3 to L4 target only interneurons.
  Forward projections (L4 → L3, L3 → L5) target pyramidal cells and
  interneurons (Thomson & Bannister 2003).
- Layer 6 reduces the gain of upper-layer responses through intracortical
  circuits (Olsen et al. 2012, mouse V1).
- Feedback from V2 increases V1 responses inside the receptive field and
  suppresses responses to the proximal surround. Silencing feedback enlarges
  V1 receptive fields and weakens surround suppression (Nurminen et al. 2018).

*Inference:* CIRCE has no separate inhibitory populations. Its excitatory
paths must therefore be able to have a net suppressive effect. This applies to
L5/6 → L4 and to the FB paths in particular. A rectification at the end of
each path forces every path's contribution to be non-negative, so no path can
suppress its target.

**Inputs differ by dendritic compartment, not only by path.**
- A pyramidal cell's thin dendrites act as independent nonlinear subunits
  whose outputs sum at the soma (Poirazi et al. 2003). This is the
  single-neuron argument for a nonlinearity before summation.
- The subunits are dendritic branches, not anatomical pathways. *Inference:*
  one pathway's synapses spread over many branches, so a subunit does not map
  onto a path.
- Input to the distal apical tuft in L1 couples to the soma through a
  coincidence mechanism. A distal input that coincides with a somatic action
  potential triggers a burst (Larkum et al. 1999; Larkum 2013).
- Inputs divide into drivers, which carry the receptive field, and modulators,
  which change the gain of that transmission (Sherman & Guillery 1998).
- In V1, FB terminates mostly in L1 (Markov et al. 2014). It enhances
  responses to a figure that the FF drive has already marked (Self et al.
  2013). Its effects resemble those of spatial attention (Nurminen et al.
  2018).

*Inference:* FB into L1/2/3 is mostly a modulator of the FF drive. FF and
local inputs on basal dendrites are drivers.

## Options at CIRCE's abstraction

| | A. Per path (slide) | B. Per population | C. Per population + apical gain |
|---|---|---|---|
| Suppressive paths | impossible | possible (signed weights) | possible |
| FB role | additive driver | additive driver | modulator of the FF drive |
| Equation for L1/2/3 | $\sum_j f(W_j * r_j)$ | $\sum_j W_j * r_j$, then $f$ | $\big(\sum_{basal} W_j * r_j\big)\,\big(1+\tanh(W_{FB} * r_{FB})\big)$, then $f$ |
| Existing code | needs a path nonlinearity | `Skip`/`Feedback` as is | `integration_strategy="multiplicative"` already computes $x\,(1+\tanh h)$ |

## Recommendation

**Option C.**

1. **One rectification per population,** applied to its integrated state
   ($r = f(v)$). Paths are convolutions with signed weights, without their own
   nonlinearity. Source rates are non-negative, because each source population
   is rectified.
2. **FB into L1/2/3 as gain**, with the existing multiplicative integration
   ($x\,(1+\tanh h)$, gain between 0 and 2). The gain can enhance and suppress,
   matching Nurminen et al. (2018). This is a direct use of DynVision's
   `feedback_mode="multiplicative"`.
3. **Additive, signed integration** for L5/6 → L4, FB into L5/6, skip, and FF.
4. **Per-path rectification kept as an ablation** (option A). It would show
   whether suppressive paths matter for the model's behavior.

## Open points

- Whether L5/6 → L4 is better modeled as gain as well, in line with the
  gain-control role of layer 6 (Olsen et al. 2012). The default here is
  additive with signed weights. A gain variant is one setting away.
- Choice of $f$: ReLU (DyRCNN default) or a supralinear power law, which
  DyRCNN supports via `supralinearity`.
- Separate excitatory and inhibitory populations (Dale's law) are out of
  scope for now ([05](05-missing-pathways.md)).
