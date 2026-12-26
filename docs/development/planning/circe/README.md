# CIRCE planning

CIRCE is a recurrent convolutional model of the macaque ventral stream. It
extends the DyRCNN family. It resolves the area hierarchy V1 → V2 → V4 → IT and,
within each area, three laminar populations: L1/2/3, L4 and L5/6.

Branch: `feature/circe`. Status: design agreed, implementation planned in
[SPECS.md](SPECS.md); the scan rules exist, the model does not yet. The open
work runs in parallel tracks ([tracks.md](tracks.md)), and the scientific
record is [progress.md](progress.md).

## Guiding principle

CIRCE is inspired by the cortex. Every architecture choice answers three
questions, in order:

1. **Cortex:** how does the cortex realize this? The answer cites research.
2. **Abstraction:** what is the faithful version at CIRCE's level of
   abstraction? CIRCE has rate populations on retinotopic feature maps, not
   neurons or cell types.
3. **Practicality:** what do implementation, compute and training stability
   allow? Each deviation from step 2 is named.

## Files

| File | Content | Status |
|---|---|---|
| [architecture.md](architecture.md) | Agreed baseline: populations, paths, recurrences, sizes | agreed 2026-11-12 |
| [decisions.md](decisions.md) | Decision log with reasons | living |
| [tracks.md](tracks.md) | Work tracks M, F, N, S, B, E: goals, order of value, dependencies | plan, 2026-12-26 |
| [progress.md](progress.md) | Scientific record: ideas register, hypotheses, what worked; entries in `log/` | living |
| [SPECS.md](SPECS.md) | Implementation checklist, by track | C4a, N1, S3 done |
| [01-dynamics.md](01-dynamics.md) | Which populations integrate in time; time constants; delays | open, to be discussed; runs as variants |
| [02-skip-connections.md](02-skip-connections.md) | Source and target populations of V1→V4 and V2→IT | decided |
| [03-path-nonlinearity.md](03-path-nonlinearity.md) | Nonlinearity per population; FB as gain | decided |
| [07-column-nonlinearities.md](07-column-nonlinearities.md) | Nonlinearities of the cortical column; the designs wave 2 compares | decided 2026-12-26 |
| [04-population-sizes.md](04-population-sizes.md) | Neurons per area and layer → channels, kernels, strides; training budget | decided |
| [05-missing-pathways.md](05-missing-pathways.md) | Pathways absent from the slides; recurrence per population | decided |
| [06-variants.md](06-variants.md) | Scans of the ambiguous choices; what is compared | plan; waves restructured 2026-12-26 |
| [2026-12-26-fix-decisions.md](2026-12-26-fix-decisions.md) | A fresh model's decisions on the review's FIX rows | applied to SPECS |
| [references.md](references.md) | All cited sources with DOIs | living |
| `dynvision/configs/config_circe.yaml` | Baseline, waves, experiments, plots of the scans | written |
| `dynvision/workflow/snake_circe.smk` | Cluster rules: `circe_benchmark`, `circe_train`, `circe_test`, `circe_wave` | written |
| [scripts/population_estimates.py](scripts/population_estimates.py) | Neurons per area and layer from published data | — |
| [scripts/scale_estimates.py](scripts/scale_estimates.py) | Channels, parameters, training time and memory per size | — |

## Format of a question file

Each question file has the same sections: *Question*, *Cortex* (evidence with
citations), *Options at CIRCE's abstraction*, *Recommendation*, *Open points*.
Each claim carries either a citation or a label: **estimate**, **inference**
(reasoning from cited facts) or **from memory** (not checked against the
source).

## Source of the design

DynVision slide deck, slides `#/1/1`–`#/1/6`:
<https://slides.com/rgutzen/dynvision-slidedeck#/1/1>. Slide `#/1/7` relates
the design to DyRCNN and is not part of the target.
