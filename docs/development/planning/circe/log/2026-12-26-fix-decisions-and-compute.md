# 2026-12-26 — review fixes decided, compute placement, local pilot data

## Question

1. Are the 30 FIX rows of the 2026-11-13 spec review right? User: "dispatch a
   new model to decide".
2. Where does each piece of work run? User: on this machine when it is cheap
   enough, so it needs no manual step on the cluster; on the cluster when it
   needs more compute, time or resources.

## Method

- A fresh claude-opus-5-5, read-only (`pi-teres -p -nc -ns --no-mcp -t
  read,grep,find,ls`), with a prompt that named the rows, the files and the
  2026-12-26 changes, and nothing of the conversation. Opus because the rows
  need code-grounded design judgment; claude-fable-5-1 is not callable under
  the `teres` profile.
- The session checked 20 of the decider's quotes against the code and ran
  the two checks it could not run (strict docs build, the fetch option of
  `population_estimates.py`).
- ImageNette-160 downloaded from fast.ai into a new directory, its listing
  inspected for links and unsafe paths, then extracted.

## Result

- **Decider:** 17 APPROVE, 13 AMEND, 0 REJECT, no escalation. The full report
  is `2026-12-26-fix-decisions.md`. The amendments that change what gets
  built:
  - paths 1–3 pool through the RCC's `mid_modules`, which run before the
    recurrence (7/8), and `path` mode puts its ReLU there too (21);
  - delays are passed as buffer indices, and the RCC history length must be
    set, or a FB read returns `None` without an error (11);
  - the skip init scales path 1's Kaiming std by f, not `ConnectionBase`'s
    0.001; the original fix would have started the skip 30× weaker than 02
    intends (14);
  - `sktarget=l23` resamples with `upsample_size` instead of a stride-4
    conv, which would leave 7/16 of the source units unread (23).
- **Cross-cutting gaps found by the decider:** no tests exist for
  `layer_connections` (checked: the grep finds none), so C3's "existing tests
  still pass" checked nothing; `relay` had no mechanism at the
  `ConnectionBase` level; CIRCE-specific init must live in
  `_init_parameters`.
- **Quotes:** 20 of 20 checked quotes match the code.
- **Strict docs build:** it failed on one warning, from a directory link
  `log/` that this session had added to progress.md and README.md. Fixed;
  the build passes.
- **Compute placement:** thresholds and the local/cluster lists are in SPECS
  §Shared rules and decisions.md.
- **Data:** `data/raw/imagenette2-160` in the worktree (gitignored): 9,469
  train and 3,925 val images in 10 classes; sha256 `64d0c4859f35…db02fe5`.
  The train count confirms the figure that 04 had cited from memory.

## Interpretation

- *Inference:* three of the amendments (rows 11, 14, 23) fix errors that
  would have passed C2's tests yet changed the model's dynamics or the skip's
  strength silently. A reviewer with a fresh context paid for itself here.

## Consequence

- SPECS items C1–C4, C6 and C11 carry the decided text. C2 is unblocked.
- P1 runs locally with the downloaded data; its `needs: ruling` is removed.
- Open, outside the spec: the license of the multi-area-model tables decides
  whether they may be committed as a test fixture. C1 does not depend on it.

## Checks

- ✓ `dispatch --check`: 24 open items, 0 findings.
- ✓ 20 decider quotes checked against the code; all match.
- ✓ `mkdocs build --strict` exits 0 after the link fix.
- ✓ Dry run of `circe_benchmark` with the throwaway home: exit 0, 3 trainings.
- ✓ Archive listing: 13,420 members, 0 links, 0 absolute or `..` paths.
- ✗ The decider ran no tests (read-only tools); its verdicts are readings of
  the code.
