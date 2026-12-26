# 02 — Skip connections: V1 → V4 and V2 → IT

Status: decided 2026-11-12. Option C (target L4) is the default; option A
(target L1/2/3) is the variant `sktarget=l23` ([06](06-variants.md)).

## Question

Which population sends the skip input, and which population receives it? The
area pairs are fixed: V1 → V4 and V2 → IT. On slide 1/6 the skip ends in
L1/2/3. Slide 1/7 draws it leaving the hidden state, which in DyRCNN holds the
area's output.

## Cortex

**The bypass projections exist, and they are weak and foveal.** Retrograde
tracers in foveal and parafoveal V4 and TEO show the following (Nakamura et al.
1993):
- V1 projects directly to V4, from the foveal representation only. The
  projecting neurons sit in both CO blobs and interblobs.
- V1 sends no projection to TEO.
- V2 projects to TEO, but far more sparsely than to V4. 6–19% of the
  TEO-projecting V2 neurons also project to V4.
- The authors propose that the bypass routes carry coarse color and form
  information rapidly to the temporal lobe.

**Bypass weights relative to the main path.** The FLN of a projection is its
fraction of all labeled neurons projecting to the injected area (Markov et al.
2014b, data via Schmidt et al. 2018):

| Projection | FLN | Injections | Main path into the same target | Ratio |
|---|---|---|---|---|
| V1 → V4 | 0.0082, 0.018 | 2 | V2 → V4: 0.35, 0.44 | ~1/30 |
| V2 → TEO | 0.024 | 1 | V4 → TEO: 0.26 | ~1/10 |
| V1 → TEO | absent | 1 | — | — |

The absence of V1 → TEO agrees with Nakamura et al. (1993).

**FF projections leave supragranular layers and end in L4.** This holds for
the occipital FF system (Rockland & Pandya 1979: origin layer IIIc, termination
in and around layer IV). It also holds across the hierarchy (Felleman & Van
Essen 1991; Markov et al. 2014). Markov et al. (2014) state it for
long-distance FF directly: "FF level 1 neurons project to layer 4 and layer 3B
in level 4 and layer 4 of level 7". V1 is level 1 in their scheme.
Infragranular neurons contribute too: "FF neurons targeting V4 were found
throughout layers 5 and 6".

- *Inference:* CO blobs and interblobs are compartments of the supragranular
  layers (from memory). So the V1 neurons that project to V4 sit mainly in
  L2/3.
- *Inference:* a bypass projection is an FF projection that skips a level. It
  should follow the FF laminar rule: it originates mostly supragranular and
  terminates in L4.

## Options at CIRCE's abstraction

| | Source | Target | Cortex fit |
|---|---|---|---|
| A (slide 1/6) | L1/2/3 | L1/2/3 | source fits; target does not follow the FF rule |
| B | L5/6 | L1/2/3 | source is the minority origin; target as in A |
| **C** | **L1/2/3** | **L4** | both fit the FF rule |
| D | L1/2/3 | L4 and L1/2/3 | closest to Markov et al. 2014 (L4 and L3B in mid-level targets); two paths |

## Recommendation

**Option C: L1/2/3 of V1 → L4 of V4, and L1/2/3 of V2 → L4 of IT.**

- It follows the FF laminar rule for origin and termination.
- It makes the skip a second FF input to L4, next to path 1. DyRCNN adds the
  skip at the area input, before the time step, which is the L4 position. So C
  also keeps CIRCE consistent with DyRCNN.
- **Weak initial weight, anchored to FLN.** The bypass carries about 1/30
  (V1 → V4) and 1/10 (V2 → IT) of the main path's projecting neurons (table
  above). The skip should start at these fractions of path 1's weight scale.
  Training may change the weights; the ratio of the trained weights is a
  comparison point against the anatomy.
- **Delay of one interareal step,** not two. The bypass skips a relay, which is
  its proposed function (Nakamura et al. 1993).
- **Not recommended for now:** restricting the V1 source to the central part of
  the image to mimic the foveal origin. Most of a training image falls into
  the central visual field anyway (inference). This can come back as an
  ablation.

Option D is the more faithful variant for V4, but it adds a path whose effect
cannot be told apart from C in early experiments. It is better kept for later.

## Open points

- The laminar origin of the V2 → TEO projection is not stated in the Nakamura
  et al. (1993) abstract. The full text should be checked.
- FLN counts neurons, not synapses or efficacy. Using it as a weight ratio
  assumes comparable synapses per projecting neuron (inference).
