# 2026-12-26 — merge, nonlinearity decision, work tracks

## Question

1. Does `feature/circe` still work after merging `fix/temporal-units`?
2. What does `nlmode=path` mean (review findings 19, 20)? User: decide by the
   biological analogy; test plausible designs against each other.
3. Which next steps are scientifically most fruitful, and how do they split
   into tracks that agents can run in parallel?

## Method

- Fast-forward merge of 11 commits from `fix/temporal-units`, then the full
  test suite and the CIRCE workflow tests.
- Read every planning file and the merged metrics code
  (`dynvision/visualization/plot_dynamics.py`).
- Survey of the nonlinearities in a cortical column. 16 sources checked
  against their Crossref records, and 9 abstracts read via PubMed (sources
  table in 07 and references.md).
- Parameter count of paths 4–6 from the channel table in architecture.md.
- Dry runs of all five restructured waves with a throwaway home.

## Result

- **Merge:** clean. The 11 commits touch none of the files C4a changed. C4a
  and the planning folder were then committed (`1c8faf8`, `58d6085`).
- **The merge serves C5:** `plot_dynamics.py` now computes metrics per
  (category, seed, parameter value) on the evoked response in ms
  (`_trace_metrics`, `_metric_groups`, `subtract_prestimulus_level`). C5 was
  rewritten to add its measures there.
- **Nonlinearity:** the slide's `conv → ReLU` per path corresponds to an
  excitatory relay population, not to a synaptic or dendritic nonlinearity.
  Population thresholds exist in every design. FB gain is a property of the
  compartment, so `fbint` applies in every mode. Plausible designs: `pop`,
  `path`, `relay` (signed relays on the backward paths), `supralin=2` (07).
- **Parameter distribution:** paths 4–6 hold 3.65 M of the 5.8 M estimated
  parameters (path 4 0.10 M, path 5 1.33 M, path 6 2.22 M).
- **FB experiment too short:** `responseffonly` has `tseq` 8 ms and no
  pre-stimulus sample. FB with `tfb=30` cannot appear in it.
- **Autocorrelation timescale undefined:** the model is deterministic, so
  responses do not fluctuate without stimulus variation.
- **Dry runs, restructured waves:**

| Wave | Content | Models | Training runs (3 seeds) | Test jobs |
|---|---|---|---|---|
| 1 | dynamics, laminar recurrence | 13 | 39 | 1,911 |
| 2 | nonlinearity | 6 | 18 | 882 |
| 3 | input routing | 3 | 9 | 441 |
| 4 | sizes | 4 | 12 | 588 |
| 5 | protocol | 5 | 15 | 735 |

## Interpretation

- *Inference:* if FB learns as little in CIRCE as in DyRCNNx8, about 60% of
  CIRCE's parameters stay near their initialization. Track F ranks first for
  this reason.
- *Inference:* the per-path ReLU of the slide removes every suppressive path.
  The size-tuning experiment (B3) is the most direct test of whether that
  matters.

## Consequence

- New file 07, new tracks (tracks.md), this record (progress.md, log/).
- Decisions recorded in decisions.md: the nonlinearity designs, the wave
  restructure, the documentation.
- SPECS.md: C3 gains `relay` and `supralin`; C5 rewritten; C7–C10 rewired;
  new items P1, F1–F3, N3–N4, S1–S2, B2–B3, E1–E2.
- New ideas I28–I42 in the register.

## Checks

- ✓ Full suite without FFCV: 879 passed. 2 snakemake tests failed because the
  sandbox cannot write `~/.cache`; with `XDG_CACHE_HOME` set, all 28 tests of
  that file pass.
- ✓ `test_circe_targets.py`: 21 passed after the restructure, including two
  new tests for the laminar ablations and the slide combo.
- ✓ Dry runs of `circe_wave` 1–5 exit 0, with the counts above.
- ✓ 16 sources found in Crossref with matching titles, authors and journals.
- ✗ No model was built or trained. The nonlinearity predictions are untested.
