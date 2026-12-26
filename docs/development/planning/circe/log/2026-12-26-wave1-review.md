# 2026-12-26 — first dispatch batch: results and plan changes

## Question

What did the first nine dispatched items (C1, C5, F1, N3, S1, B3, E1, E2,
D1) find, and what in the plan must change because of it?

## Method

- Nine `pi-teres -p` children in parallel, one per item, in this worktree,
  each limited to its `touches` and forbidden to commit. The orchestrating
  session reviewed each result, re-ran its verify through `familiar
  orchestration verify`, applied black where the CI would, and committed per
  item.
- Children's code claims were re-checked where a decision rests on them:
  D1's two code checks (re-run), N3's init bug (read and executed), B3's
  test-job count (wave-1 dry run).

## Result

| Item | Outcome | Main finding |
|---|---|---|
| C1 | done | sizes in code; matches architecture.md and the scripts |
| C5 | done | onset latency, decay time, late response, `fb_effect` |
| B3 | done after a scope fix | size tuning, center resolution, long FB experiment; its `touches` missed three files (the spec's error) |
| D1 | done | E/I separation: test option c after wave 2, not first; three hooks for C2 |
| N3 | done | `supralin=2` diverges in 20/20 draws; `supralin=1` stable; shared recurrence init bug |
| S1 | done | 26 predictions; `ffonly` confound; H1's adaptation half untestable in wave 1 |
| E1 | done | sourced targets; model ms ≈ cortical ms / 10 |
| F1, E2 | relaunched | cut off by the 5-hour quota limit before writing any file |

- **Quota:** nine Opus/Sonnet children in parallel exhausted the 5-hour
  window in about 1.5 h, and the orchestrating session stopped with them.
  Later batches run at most five children at once (estimate of what the
  window holds; not measured).
- **Recurrence init bug (I47), checked:** `LocalSeparableConnection` has no
  `_init_parameters`; `RecurrentConnectedConv2d._init_parameters` calls it
  inside `try/except Exception: pass` (`recurrence.py:1002–1005`);
  `TemporalBase._init_parameters` reaches only direct children. So the
  `localdepthwise` sheet convolution keeps PyTorch's default init, and the
  `local` type its default bias. The intended init is U(±0.05), bias 0.

## Interpretation

- *Inference:* the init bug also applies to every DyRCNN run with a `local`
  or `localdepthwise` recurrence, including the manuscript's `rctype` scans.
  Trained results need not change much, but they were obtained with a
  different initialization than the code intends. Fixing it in shared code is
  the user's decision.
- *Inference:* N3's divergence of `supralin=2` at initialization agrees with
  the SSN theory: the power law needs inhibition that tracks excitation, and
  CIRCE's mixed populations at initial weights do not provide it. This ties
  Track N to Track D: an E/I split is the SSN's missing ingredient (D2 tests
  it in the toy).
- *Inference:* E1's time compression k ≈ 10 reframes 01's recommendation 5.
  At k = 10, `tfb=4` is the cortical FB latency, not conduction alone.

## Consequence

- Plan changes, recorded in decisions.md: two wave-5 combos (H1), `fboff`
  (C3, C4), CIRCE's own recurrence init (C2), D1's hooks (C2, C3), F2's extra
  case, C8 measures k and reruns `lgninf`.
- Register: H4 refuted in the toy at init; H5 and H6 reworded; I17 deferred;
  new ideas I43–I49.
- Open for the user: the shared-code init fix; two errors E1 found outside
  this repository (the Groen 2022 data README and a docstring in
  `jang_2021.py`), which the sandbox does not let the session edit.

## Checks

- ✓ C1, C5, B3, N3: `familiar orchestration verify` PASS on attempt 1 (B3
  after the scope fix).
- ✓ D1's two code checks reproduce; N3's init bug confirmed by reading and
  executing the code.
- ✓ Wave 1 dry run: 2,535 test jobs; wave 5 dry run: 21 trainings.
- ✓ `test_circe_targets.py`: 26 passed; `dispatch --check`: 0 findings;
  `mkdocs build --strict`: exit 0.
- ✗ F1 and E2 are not done yet.
