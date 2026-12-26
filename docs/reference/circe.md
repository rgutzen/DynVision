# CIRCE Model

CIRCE is a recurrent convolutional model of the macaque ventral stream. It
extends the [DyRCNN family](models.md). It resolves the area hierarchy
V1 → V2 → V4 → IT and, within each area, three laminar populations: L1/2/3
(`L23`), L4 and L5/6 (`L56`). Each population is a stack of feature maps on a
retinotopic grid, with its own activity history and its own recurrence.

The code is `dynvision/models/circe.py` (model) and
`dynvision/models/circe_sizes.py` (channels and grids). This page summarizes
the agreed design. The reasoning, the cited evidence and the decisions are in
the [planning folder](#planning-documents).

## Usage

```python
from dynvision.models import CIRCE

model = CIRCE(
    n_classes=10,
    input_dims=(20, 3, 224, 224),  # (timesteps, channels, height, width); square
    dt=2.0,                        # integration time step (ms)
    tau=5.0,                       # time constant (ms)
)
```

All variant parameters below are constructor arguments with short aliases
(`rctype`, `nlmode`, …). The baseline values apply when you omit them. The
workflow passes the same names through the model identifier
(`dynvision/configs/config_circe.yaml`).

Restrictions:

- The input must be square. `circe_channels` sizes every population by one
  grid number.
- CIRCE has no retina and no input adaption stage. Set `use_retina=False` and
  `input_adaption_weight=0`.
- Population names are `{area}_{layer}`, with area in `V1, V2, V4, IT` and
  layer in `L23, L4, L56`, e.g. `V1_L23`. Responses are recorded under these
  names.
- The classifier reads `IT_L23`.

## Architecture

Per time step, the populations run in the order L4, L1/2/3, L5/6 within each
area, from V1 to IT. A population sums its inputs, integrates them in time
where `taumode` says so, and is rectified once. CIRCE overrides
`TemporalBase._forward` with its own per-step loop, because the feedforward
(FF) output leaves L1/2/3 while the feedback (FB) leaves L5/6, so the graph is
not a chain. Paths that run against the per-step order read the history of
their source with a delay of at least one step: path 4, the FB paths 5 and 6,
and every recurrence.

| # | Source → target | Path | Integration | Type |
|---|---|---|---|---|
| 1 | L1/2/3 of area n−1 → L4 (V1: image) | conv 3×3 (V1: 7×7 stride 2, pool 2) | additive | FF between areas |
| 2 | L4 → L1/2/3 | conv 3×3, maxpool 2 | additive | FF within the area |
| 3 | L1/2/3 → L5/6 | conv 1×1 | additive | FF within the area |
| 4 | L5/6 → L4 | conv 1×1, upsample | additive, signed | FB within the area |
| 5 | L5/6 of area n+1 → L1/2/3 | conv 3×3, upsample | **gain**: $x\,(1+\tanh h)$ | FB between areas |
| 6 | L5/6 of area n+1 → L5/6 | conv 5×5, upsample | additive, signed | FB between areas |
| 7 | L1/2/3 of V1 → L4 of V4; L1/2/3 of V2 → L4 of IT | conv 3×3 stride 2 | additive, weak init | skip |
| 8 | L1/2/3 of IT → classifier | — | — | readout |

Each population has a recurrence of its own:

| Population | Recurrence (`rctype=bio`) |
|---|---|
| L1/2/3 | `localdepthwise`, per-channel kernel 5 |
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

The laminar pattern follows the canonical anatomy: FF projections leave the
supragranular layers and end in L4, and FB projections leave the
infragranular layers and end outside L4 (Rockland & Pandya 1979; Felleman &
Van Essen 1991; Markov et al. 2014). A kernel is as wide as the evidence for
the matching projection allows; the per-path reasons are in
[04](../development/planning/circe/04-population-sizes.md).

## Sizes

Channels follow the neurons per visual-field position of each population,
compressed by an exponent $\alpha$:

$$C_{a,l} = c_0 \left(\frac{N_{a,l} / (H_{a,l} W_{a,l})}{N_{V1,L4} / (H_{V1,L4} W_{V1,L4})}\right)^{\alpha}$$

$N$ is the number of neurons per hemisphere (surface × laminar thickness ×
laminar density; Schmidt et al. 2018, Hilgetag et al. 2016). $c_0$ is the
channel count of V1 L4 (`cbase`). The result is rounded to the nearest
square number (at least 4), because every recurrence is topographic and needs
a square channel count. V1 L4 stands for layer 4C only.

Baseline: $\alpha = 0.6$, $c_0 = 25$, 224 px input, V1 L4 grid 56
(`circe_channels(0.6, 25, 56)`, checked by running it):

| Area | Grid L4 | Grid L1/2/3, L5/6 | L1/2/3 | L4 | L5/6 |
|---|---|---|---|---|---|
| V1 | 56 | 28 | 121 | 25 | 64 |
| V2 | 28 | 14 | 144 | 64 | 121 |
| V4 | 14 | 7 | 256 | 81 | 144 |
| IT | 7 | 4 | 441 | 169 | 441 |

- Each area has one 2× spatial reduction, on path 2 (L4 → L1/2/3). L4 has
  twice the grid resolution of L1/2/3 and L5/6 in the same area.
- The V1 stem (stride 2, then max pool 2) gives the V1 L4 grid:
  `ceil(ceil(dim / 2) / 2)`. Pools use `ceil_mode`, so IT's 7 × 7 L4 grid
  pools to 4 × 4.
- Upsampling goes to the target's grid size, not by a fixed factor, because
  the IT L4 grid (7) is odd.
- Parameters: 5.80 M at the baseline with 10 classes and 224 px input
  (counted on a built model).
- Cost: about 3.2 h per 300 epochs on ImageNette, A100, 32 GB at batch 192
  (estimate, [04](../development/planning/circe/04-population-sizes.md);
  GPU timing is not measured yet).

Neuron counts are estimates with at least ±30% uncertainty in absolute
terms. Ratios between areas and layers are more robust
([04](../development/planning/circe/04-population-sizes.md) §Reliability).

## Degrees per pixel

CIRCE assumes that a 224 px input spans about 8° of visual angle, so one
pixel is about 0.036° (from memory: the convention of Brain-Score; not
checked against its documentation). The assumption fixes what the kernels
mean in visual space. It is the design's, not a property of the data
pipeline.

| Quantity | Value (inference from the assumption) |
|---|---|
| V1 stem kernel, 7 px | about 0.25°, a parafoveal V1 receptive field |
| One V1 L4 grid step, 4 px | about 0.14° |

If you present images at another visual angle, the same weights describe
different receptive fields. Rescale the input or interpret the response
fields accordingly.

## Variants

Choices that are ambiguous but crucial are constructor parameters, and each
one runs as a scan category in `dynvision/configs/config_circe.yaml`. The
baseline value comes first.

| Parameter (alias) | Values | Question | Detail |
|---|---|---|---|
| `skip_target` (`sktarget`) | `l4`, `l23` | where the skips V1 → V4 and V2 → IT enter | [02](../development/planning/circe/02-skip-connections.md) |
| `nonlinearity_mode` (`nlmode`) | `pop`, `path`, `relay` | one ReLU per population, a ReLU on every path, or signed relays on paths 4–6 | [03](../development/planning/circe/03-path-nonlinearity.md), [07](../development/planning/circe/07-column-nonlinearities.md) |
| `feedback_integration` (`fbint`) | `mul`, `add` | path 5 as gain or as additive drive | [07](../development/planning/circe/07-column-nonlinearities.md) |
| `supralinearity` (`supralin`) | `1`, `2` | exponent after each population's ReLU | [07](../development/planning/circe/07-column-nonlinearities.md) |
| `tau_mode` (`taumode`) | `l4`, `all`, `l4l56` | populations with an Euler step | [01](../development/planning/circe/01-dynamics.md) |
| `recurrence_type` (`rctype`) | `bio`, or a DynVision type | per-layer types, or one type in all 12 populations | [05](../development/planning/circe/05-missing-pathways.md) |
| `recurrence_supragranular` (`rcsup`) | `localdepthwise`, `full`, `none` | L1/2/3 recurrence under `bio` | [05](../development/planning/circe/05-missing-pathways.md) |
| `recurrence_granular` (`rcgran`) | `local`, `self`, `none` | L4 recurrence under `bio` | [05](../development/planning/circe/05-missing-pathways.md) |
| `recurrence_infragranular` (`rcinf`) | `localdepthwise`, `full`, `none` | L5/6 recurrence under `bio` | [05](../development/planning/circe/05-missing-pathways.md) |
| `lgn_infragranular` (`lgninf`) | `false`, `true` | also feed the image into V1 L5/6 | [05](../development/planning/circe/05-missing-pathways.md) |
| `alpha` | `0.6`, `0.5`, `0.75` | channel compression | [04](../development/planning/circe/04-population-sizes.md) |
| `cbase` | `25` | channels of V1 L4 before rounding; `alpha=1, cbase=16` gives exact cortical ratios | [04](../development/planning/circe/04-population-sizes.md) |
| `feedback_off` (`fboff`) | `false`, `true` | test-time switch: skip FB paths 5 and 6 between areas, keep recurrences and path 4 | [06](../development/planning/circe/06-variants.md) |

`feedback_off` keeps the FB modules, so a trained state dict loads unchanged.
The flag `ffonly` goes further and also removes the recurrences and path 4.

The scans group into waves: wave 1 dynamics and laminar recurrence, wave 2
column nonlinearities, wave 3 skips and LGN input, wave 4 size, wave 5
training protocol (activity loss and null-input pattern). The table of waves,
seeds and costs is in [06](../development/planning/circe/06-variants.md).

## Running scans

Training and testing of the scans run on the cluster through the rules of
`dynvision/workflow/snake_circe.smk`:

```bash
./snakecharm.sh circe_benchmark --config epochs=3   # timing before any scan
./snakecharm.sh circe_wave --config circe_wave=1    # train, test and plot a wave
./snakecharm.sh circe_train --config circe_wave=1   # training only
./snakecharm.sh circe_test --config circe_wave=1    # training and testing, no plots
```

`snakecharm.sh` is in `dynvision/cluster/`. Every CIRCE model identifier
carries all baseline arguments, so a result path states the full
configuration. Key and value rules follow the workflow's wildcard
constraints: category names match `[a-z]+`, and values are lower case with
digits and dots.

## Planning documents

The design record is in `docs/development/planning/circe/`:

| File | Content |
|---|---|
| `README.md` (not part of the site) | Guiding principle and file index |
| [architecture](../development/planning/circe/architecture.md) | The agreed baseline: populations, paths, recurrences, sizes |
| [decisions](../development/planning/circe/decisions.md) | Decision log with reasons |
| [01 dynamics](../development/planning/circe/01-dynamics.md) | Time constants and delays (open) |
| [02 skip connections](../development/planning/circe/02-skip-connections.md) | Sources and targets of the skips |
| [03 path nonlinearity](../development/planning/circe/03-path-nonlinearity.md) | Nonlinearity per population; FB as gain |
| [04 population sizes](../development/planning/circe/04-population-sizes.md) | Neurons → channels, kernels, strides |
| [05 missing pathways](../development/planning/circe/05-missing-pathways.md) | Pathways absent from the slides; recurrence per population |
| [06 variants](../development/planning/circe/06-variants.md) | Scans, waves, seeds, cost |
| [07 column nonlinearities](../development/planning/circe/07-column-nonlinearities.md) | Designs that wave 2 compares |
| [tracks](../development/planning/circe/tracks.md) | Work tracks and their order |
| [progress](../development/planning/circe/progress.md) | Scientific record |
| [references](../development/planning/circe/references.md) | All cited sources |

## Sources

Check status: *record* = title, authors, journal and year compared with the
Crossref record on 2026-12-26; the cited claim was not read in the source
unless stated.

| Reference | Used for | Checked |
|---|---|---|
| Rockland KS, Pandya DN (1979). Laminar origins and terminations of cortical connections of the occipital lobe in the rhesus monkey. *Brain Res* 179:3–20. [doi:10.1016/0006-8993(79)90485-2](https://doi.org/10.1016/0006-8993(79)90485-2) | laminar FF/FB rule | record |
| Felleman DJ, Van Essen DC (1991). Distributed hierarchical processing in the primate cerebral cortex. *Cereb Cortex* 1:1–47. [doi:10.1093/cercor/1.1.1](https://doi.org/10.1093/cercor/1.1.1) | laminar FF/FB rule | record; the laminar criteria are from memory |
| Markov NT, Vezoli J, Chameau P, Falchier A, et al. (2014). Anatomy of hierarchy: feedforward and feedback pathways in macaque visual cortex. *J Comp Neurol* 522:225–59. [doi:10.1002/cne.23458](https://doi.org/10.1002/cne.23458) | laminar FF/FB rule | record |
| Schmidt M, Bakker R, Hilgetag CC, Diesmann M, van Albada SJ (2018). Multi-scale account of the network structure of macaque visual cortex. *Brain Struct Funct* 223:1409–35. [doi:10.1007/s00429-017-1554-4](https://doi.org/10.1007/s00429-017-1554-4) | surface areas, laminar thickness, neuron counts | record |
| Hilgetag CC, Medalla M, Beul SF, Barbas H (2016). The primate connectome in context: principles of connections of the cortical visual system. *NeuroImage* 134:685–702. [doi:10.1016/j.neuroimage.2016.04.017](https://doi.org/10.1016/j.neuroimage.2016.04.017) | neuron densities | record |
| Brain-Score convention of 8° per image | degrees per pixel | not checked (from memory) |
