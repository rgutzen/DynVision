# CIRCE architecture

Status: agreed baseline, 2026-11-12 (slide 1/6, the wiring and the decisions
in [decisions.md](decisions.md)). Variants of this baseline:
[06-variants.md](06-variants.md).

## Populations and connections

Each area holds three populations: L1/2/3, L4 and L5/6. Each population is a
stack of feature maps and keeps its own activity history. Every population
sums its inputs, integrates them in time where its `taumode` says so, and is
rectified once ([03](03-path-nonlinearity.md)).

| # | Source → target | Path | Integration | Type |
|---|---|---|---|---|
| 1 | L1/2/3 of area n−1 → L4 (V1: image) | conv 3×3 (V1: 7×7 stride 2, pool 2) | additive | FF between areas |
| 2 | L4 → L1/2/3 | conv 3×3, maxpool 2 | additive | FF within the area |
| 3 | L1/2/3 → L5/6 | conv 1×1 | additive | FF within the area |
| 4 | L5/6 → L4 | conv 1×1, upsample to the L4 grid | additive, signed | FB within the area |
| 5 | L5/6 of area n+1 → L1/2/3 | conv 3×3, upsample to the target grid | **gain**: $x\,(1+\tanh h)$ | FB between areas |
| 6 | L5/6 of area n+1 → L5/6 | conv 5×5, upsample to the target grid | additive, signed | FB between areas |
| 7 | L1/2/3 of V1 → L4 of V4; L1/2/3 of V2 → L4 of IT | conv 3×3 stride 2 | additive, weak init | skip |
| 8 | L1/2/3 of IT → classifier | — | — | readout |

Within each population, a recurrence ([05](05-missing-pathways.md)):

| Population | Recurrence |
|---|---|
| L2/3 | `localdepthwise`, per-channel kernel 5 |
| L4 | `local` |
| L5/6 | `localdepthwise`, per-channel kernel 5 |

```mermaid
flowchart LR
  subgraph Ap["area n−1"]
    L23p["L1/2/3"]
    L56p["L5/6"]
  end
  subgraph An["area n"]
    L4n["L4"] -->|2| L23n["L1/2/3"]
    L23n -->|3| L56n["L5/6"]
    L56n -->|4| L4n
  end
  subgraph Am["area n+1"]
    L4m["L4"]
    L56m["L5/6"]
  end
  L23p -->|1| L4n
  L23n -->|1| L4m
  L56m -->|5 gain| L23n
  L56m -->|6| L56n
  L56n -->|5 gain| L23p
  L56n -->|6| L56p
```

The pattern follows the canonical laminar anatomy. FF projections leave
supragranular layers and end in L4. FB projections leave infragranular (and
upper supragranular) layers and end outside L4, in L1 and L6 (Rockland &
Pandya 1979; Felleman & Van Essen 1991; Markov et al. 2014).

## Sizes

Baseline α = 0.6, c₀ = 25, 224 px input, V1 L4 grid 56
([04](04-population-sizes.md)):

| Area | Grid L4 / L2/3, L5/6 | L2/3 | L4 | L5/6 |
|---|---|---|---|---|
| V1 | 56 / 28 | 121 | 25 | 64 |
| V2 | 28 / 14 | 144 | 64 | 121 |
| V4 | 14 / 7 | 256 | 81 | 144 |
| IT | 7 / 4 | 441 | 169 | 441 |

Upsampling goes to the target's grid size, not a factor 2, because IT's L4
grid (7) is odd.

Estimated cost: 3.2 h per 300 epochs on ImageNette, A100, 32 GB at batch 192,
5.8 M parameters.

## Dynamics

To be discussed ([01](01-dynamics.md)). Default until then, as on the slide:
only L4 integrates (`taumode=l4`), and `tfb` stays at DyRCNN's 30 ms.

## Relation to DyRCNN (slide 1/7)

In DyRCNNx4, one population per area receives FF, skip and feedback input. It
stores its output in a `DataBuffer`
(`dynvision/model_components/recurrence.py`). `Skip` and `Feedback` read from
that buffer with a delay. CIRCE splits the area into three populations. L5/6 is
a population with its own transformations, and it is the source of feedback.
Every CIRCE population needs its own history buffer, because every path reads
its source with a delay.

## Mapping onto DynVision components

| CIRCE element | Component | Gap |
|---|---|---|
| Population with history and recurrence | `RecurrentConnectedConv2d` + `DataBuffer` | none |
| Paths 4–7 | `Feedback`, `Skip` (`layer_connections.py`) | conv only if channel counts differ, unless `force_conv=True`; no per-path nonlinearity (needed for `nlmode=path`) |
| FB gain | `integration_strategy="multiplicative"` | none |
| Euler step | `EulerStep` (`dynamics_solver.py`) | none |
| Per-step execution | `TemporalBase._forward` | runs `layer_names` as a chain; CIRCE overrides it |
| Scan categories | `experiment_config.categories` | names `[a-z]+`, values lower case |
| Per-population plots | `layer_name` wildcard | allows only `V1|V2|V4|IT|layer1|layer2` |

## Execution graph

`TemporalBase._forward` (`dynvision/base/temporal.py`) passes each population's
output to the next one in `layer_names`. CIRCE's FF output leaves L1/2/3, not
L5/6, so the graph is not a chain. Decision (2026-11-10): CIRCE overrides
`_forward` with its own per-step loop while the architecture is being
explored. Generalizing `TemporalBase` with an explicit input map follows once
the architecture is settled.

Order within one time step, per area: L4, L1/2/3, L5/6. Paths that run against
this order read the source's history with a delay of at least one step. These
are path 4, the FB paths 5 and 6, and every recurrence.
