# 05 — Cortical pathways absent from the slide architecture

Status: decided 2026-11-12. Every population gets a recurrence (§Recurrence
per population); (c) is the switch `lgninf`; (d)–(h) are known omissions.

## Question

Which pathways of the cortical circuit does slide 1/6 leave out? Which of them
should CIRCE add, and in what order?

## Candidates

| # | Pathway | Cortex | Priority |
|---|---|---|---|
| a | L2/3 lateral (horizontal) recurrence | dense plexus that runs 6–8 mm parallel to the surface and links like-tuned columns (Gilbert & Wiesel 1989, cat). Spans the summation field (Angelucci et al. 2002). An order of magnitude denser than V2 → V1 feedback (Stettler et al. 2002). Carries the boundary signal at ~70 ms (Self et al. 2013) | **high** |
| b | L4 local recurrence | present but short-range (from memory) | medium |
| c | Input → V1 L5/6 | the V1 response starts at the same time in L4 and L6, the targets of geniculate input (Self et al. 2013) | medium |
| d | FB from L2/3 of area n+1 | the supragranular FB stream (layer 2/3A) is separate from the FF stream and point-to-point. The infragranular FB stream (layer 6) is diffuse (Markov et al. 2014). FB from L2/3A ends in L1 and 2/3A | medium |
| e | FF from L5/6 of area n | "FF neurons targeting V4 were found throughout layers 5 and 6" (Markov et al. 2014) | low |
| f | L5 → L2/3 back projection | L5 pyramidal cells send dense axon arbors to layers 2–4B (Callaway & Wiser 1996). The back projection targets interneurons only (Thomson & Bannister 2003), so its net effect is suppressive | low |
| g | L5 → pulvinar → higher area | transthalamic corticocortical route driven from layer 5 (Sherman 2005) | out of scope |
| h | Separate inhibitory populations | ~20% of neurons in each layer are inhibitory (Binzegger et al. 2004) | out of scope |

## Reasoning per candidate

- **(a) is the largest omission.** Horizontal connections are a defining
  feature of L2/3, and they carry contextual computations such as contour
  integration (Stettler et al. 2002). DynVision already has the components:
  `recurrence_type="local"` or `"localdepthwise"` with a 5×5 footprint on the
  L1/2/3 grid ([04](04-population-sizes.md)). Like-to-like linking suggests
  the depthwise variant (`LocalSeparableConnection`). Its depthwise stage
  (`groups=in_channels`) links each channel only to itself across space; its
  preceding local stage mixes channels. Whether this is close enough to
  like-to-like linking is an inference to test.
- **(b)** is cheap with `recurrence_type="self"`. It gives L4 its own
  integration beyond the tau of [01](01-dynamics.md).
- **(c)** changes the laminar order of activation in V1. Without it, V1 L5/6
  receives input only via L1/2/3 and responds last. With it, L5/6 responds as
  early as L4, which matches Self et al. (2013). Only V1 needs it, because
  extrastriate FF ends in L4 and L3B (Markov et al. 2014).
- **(d)** would make CIRCE's FB a dual stream: precise from L2/3, diffuse from
  L5/6. It is the anatomical refinement of paths 5 and 6. It should wait until
  the single-stream FB is characterized.
- **(e)** and **(f)** are real but minor at this abstraction. They are listed so
  that their absence is a deliberate choice.
- **(g)** needs a thalamic population. It is out of scope for a cortical model,
  but it is the main alternative route for interareal communication.
- **(h)** CIRCE's populations are mixed excitatory-inhibitory. Signed weights
  stand in for inhibition ([03](03-path-nonlinearity.md)).

## Recommendation (adopted 2026-11-12)

1. Every population gets a recurrence, chosen in §Recurrence per population.
   This covers (a) and (b), and adds L5/6.
2. Add **(c)** as the switch `lgninf`, off by default. It is an early
   experiment on laminar timing.
3. Record **(d)–(h)** as known omissions.

## Recurrence per population

The user's rule: each area-layer population has a recurrence type, chosen by
biological inspiration from DynVision's options.

**What DynVision's types do** (read from the code on this branch):

| Type | Operation | Connectivity it stands for |
|---|---|---|
| `self` | one scalar weight shared by all units (`SelfConnection`) | each unit to itself; changes the effective time constant |
| `full` | k × k convolution over all channels | dense, non-specific mixing within a neighborhood |
| `depthpointwise` / `pointdepthwise` | per-channel k × k, then 1 × 1 across channels (or reversed) | factorized dense mixing |
| `local` | channels tiled into a √C × √C sheet per position; one small convolution over that sheet (`LocalLateralConnection`) | short-range connections on a cortical sheet, where neighbors share both position and feature |
| `localdepthwise` | `local`, then a per-channel k × k convolution (`LocalSeparableConnection`) | short-range sheet connections plus long-range links between units of the same feature |

`local` and `localdepthwise` need square channel numbers. Their cost in time
and memory is far above their MACs ([04](04-population-sizes.md) §Training
budget).

**Cortex, per layer.**
- *L2/3:* horizontal axons run 6–8 mm and link columns of similar
  orientation (Gilbert & Wiesel 1989, cat). In macaque V1 they span the
  summation field (Angelucci et al. 2002), and they are an order of magnitude
  denser than V2 → V1 feedback (Stettler et al. 2002).
- *L4:* "millimeters-long horizontal connections are present in all V1
  layers, except mid and lower 4C, but are most prominent in layers 2/3 and 5
  and weaker in 4B-upper4Cα and 6" (Bijanzadeh et al. 2018, full text). 4Cβ
  axon collaterals have a limited lateral spread and stay mostly within their
  ocular dominance column (Katz et al. 1989).
- *L5/6:* L5 projection neurons have long horizontal axons in layer 5B
  (Callaway & Wiser 1996). Projections within L6 "can be long and clustered"
  (Wiser & Callaway 1996). In V1, horizontal connections are as prominent in
  L5 as in L2/3 and weaker in L6 (Bijanzadeh et al. 2018).

**Assignment.**

| Population | Type | Kernel (per-channel stage) | Reason | Variant |
|---|---|---|---|---|
| L2/3 | `localdepthwise` | 5 | dense local plus long-range, like-to-like | `rcsup`: `full` (non-specific), `none` |
| L4 | `local` | sheet only | short-range only; no long horizontal connections in 4C | `rcgran`: `self`, `none` |
| L5/6 | `localdepthwise` | 5 | long-range, clustered (L5B, L6 type IIA) | `rcinf`: `full`, `none` |

- *Inference:* the per-channel stage links each feature map to itself across
  space, which stands for clustered, like-to-like horizontal connections. The
  preceding `local` stage mixes neighboring features. Whether this matches
  orientation-specific linking closely enough is part of what the `rcsup`
  scan tests.
- The `none` variants measure what each recurrence contributes.
- `rctype=full` replaces all three with `full`, the type that reproduced
  adaptation and sublinear summation best in DyRCNNx8 (Gutzen & Lindsay 2026).
  It runs in wave 1 ([06](06-variants.md)).
