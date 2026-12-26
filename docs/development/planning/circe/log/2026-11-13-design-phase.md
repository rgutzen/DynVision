# 2026-11-10 to 2026-11-13 — design phase

Written on 2026-12-26 from decisions.md, files 01–06 and SPECS.md, so that
the log starts at the beginning. Nothing here is new.

## Question

What should a recurrent convolutional model of the macaque ventral stream
with laminar populations look like, grounded in cortex and trainable in under
24 h on one GPU?

## Method

- One question file per design question (01–06), each with sections
  *Cortex*, *Options*, *Recommendation* and *Open points*, and each claim
  cited or labeled.
- Neuron counts per area and layer computed from published data
  (`scripts/population_estimates.py`). Costs computed by a model calibrated
  on DyRCNNx8 (`scripts/scale_estimates.py`).
- Scan rules written and dry-run (SPECS C4a). A review of the specs by a
  fresh claude-haiku-5-5 agent (`2026-11-13-goldfish.md`).

## Result

- The architecture: 12 populations, 7 path types, a recurrence per
  population, sizes at α = 0.6 (architecture.md).
- Decided: skip L1/2/3 → L4 (02), one rectification per population with FB
  as gain (03), sizes (04), recurrence per layer (05).
- Left open on purpose, to be decided from the scans: dynamics (01).
- The C4a dry runs found that `{category}=*` figures took DyRCNN's values,
  which would have trained six unwanted CIRCE models. `MODEL_CATEGORIES`
  fixed it.
- The review found 39 gaps in the specs; 37 have a proposed fix and await
  approval.

## Interpretation

None yet: no model exists.

## Consequence

Ideas I1–I27 and I38–I39 of the register come from this phase.

## Checks

- ✓ `test_circe_targets.py` 17 passed; full suite 841 passed (2026-11-13).
- ✓ Dry runs of waves 1–4 exited 0.
