"""Toy cortical column: stability and summation of CIRCE's nonlinearity designs.

N3 of SPECS.md (Track N). One area as three rate populations, L4, L2/3 and
L5/6, each with 8 channels on a 16x16 grid. Paths and initial weights follow
C2 (SPECS.md, architecture.md):

    path 1  external source -> L4   conv 3x3, Kaiming normal (ReLU gain), bias 0
    path 2  L4 -> L2/3              conv 3x3, Kaiming normal, bias 0 (no pool here)
    path 3  L2/3 -> L5/6            conv 1x1, Kaiming normal, bias 0
    path 4  L5/6 -> L4              conv 1x1, trunc. normal std 0.001, bias 0; 1 step delay
    path 5  FB source -> L2/3       conv 3x3, trunc. normal std 0.001, bias 0; gain x(1+tanh h)
    recurrences (read the own output 3 steps = 6 ms back):
      L4   `local`           DynVision LocalLateralConnection
      L2/3 `localdepthwise`  DynVision LocalSeparableConnection
      L5/6 `localdepthwise`

The recurrences are DynVision's own modules, built as the
RecurrentConnectedConv2d builds them (max_weight_init 0.001) and initialized
as its `_init_parameters` does (`--init code`). `--init intended` instead
draws every recurrence weight from U(+-0.001) with zero bias.

Per step (2 ms) and population: input I = paths + recurrence (times the FB
gain for L2/3), Euler step x += dt/tau (I - x) with tau = 5 ms where
`taumode` integrates (tau = dt elsewhere), output r = f(x).

Designs: nlmode (pop, path, relay) x supralin (1, 2) x taumode (l4, all,
l4l56), see 07-column-nonlinearities.md and 06-variants.md. In `path` mode
paths 1-5 are rectified; in `relay` mode paths 4 and 5 compute
ReLU(W+ r) - ReLU(W- r). Every design keeps the population nonlinearity:
ReLU (supralin 1) or 0.8 ReLU(x)^2 (supralin 2, DynVision's SupraLinearity).

Input: a fixed non-negative source map u (half-normal, rms 1) times the
strength c, switched on at t = 0 after 40 ms of idle steps; the FB source
m_fb times c arrives at 30 ms (t_feedback). Each weight draw (seed) is shared
by all designs.

Usage:
    python toy_column.py                 # all 18 designs, 20 draws each
    python toy_column.py --smoke         # one design, 2 draws
    python toy_column.py --init intended --draws 20 --json /tmp/out.json
    python toy_column.py --ablate nop4   # zero path 4 (also: norec, noloop)
    python toy_column.py --conn-std 0.1  # scale paths 4 and 5 up from 0.001

Other scripts (D2) import `draw_network`, `simulate`, `run_metrics` and
`DESIGNS` from this module.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[5]
if str(REPO) not in sys.path:  # use this worktree's dynvision, not an installed one
    sys.path.insert(0, str(REPO))

from dynvision.model_components.topographic_recurrence import (  # noqa: E402
    LocalLateralConnection,
    LocalSeparableConnection,
    extend_to_square_channel_number,
    next_square_number,
    is_square_number,
)

# --- Constants (SPECS N3, C2, DyRCNN defaults) --------------------------------
GRID, CH = 16, 8
DT, TAU = 2.0, 5.0  # ms
T_PRE, T_STIM = 40.0, 200.0  # ms of idle steps before onset; stimulus duration
D_REC = 3  # steps; t_recurrence 6 ms (`trc`)
D_P4 = 1  # steps; path 4 delay_index
T_FB = 30.0  # ms; FB source arrives at onset + t_feedback (DyRCNN default)
MAX_WEIGHT_INIT = 0.001  # DyRCNN / RecurrentConnectedConv2d default
CONN_STD = 0.001  # ConnectionBase._init_parameters
SUPRA_K = 0.8  # SupraLinearity default k; C3 fixes n = 2
DIVERGE = 1e6  # SupraLinearity / LocalSeparableConnection stability threshold
# Input strengths: 0 (spontaneous) and 0.1 ... 10 in quarter decades.
STRENGTHS = [0.0] + [round(0.1 * 10 ** (k / 4), 4) for k in range(9)]
WEAK, STRONG = slice(1, 4), slice(7, 10)  # indices into STRENGTHS for slopes
REF = STRENGTHS.index(1.0)
SLOPE_TOL = 0.1  # |slope - 1| <= 0.1 counts as linear (estimate)
POPS = ("L4", "L23", "L56")

NLMODES = ("pop", "path", "relay")
SUPRALINS = (1, 2)
TAUMODES = ("l4", "all", "l4l56")
INTEGRATING = {"l4": {"L4"}, "all": {"L4", "L23", "L56"}, "l4l56": {"L4", "L56"}}


@dataclass(frozen=True)
class Design:
    nlmode: str
    supralin: int
    taumode: str

    @property
    def name(self) -> str:
        return f"{self.nlmode}/s{self.supralin}/{self.taumode}"


DESIGNS = [Design(*d) for d in itertools.product(NLMODES, SUPRALINS, TAUMODES)]


# --- Network ------------------------------------------------------------------
class SquareWrap(nn.Module):
    """Run a topographic recurrence on a non-square channel count.

    DynVision's LocalLateralConnection fails for 8 channels: it sizes the
    plane with int(sqrt(8)) = 2 but maps 9 channels. The module's intent is
    to extend to the next square, run, and trim. This wrapper does exactly
    that with a module built for the square count.
    """

    def __init__(self, module: nn.Module, n_channels: int):
        super().__init__()
        self.module, self.n = module, n_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.module(extend_to_square_channel_number(x, dim=1))[:, : self.n]


def _square(c: int) -> int:
    return c if is_square_number(c) else next_square_number(c)


def _kaiming_conv(k: int) -> nn.Conv2d:
    conv = nn.Conv2d(CH, CH, k, padding=k // 2)
    nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
    nn.init.zeros_(conv.bias)
    return conv


def _connection_conv(k: int, std: float = CONN_STD) -> nn.Conv2d:
    conv = nn.Conv2d(CH, CH, k, padding=k // 2)
    nn.init.trunc_normal_(conv.weight, mean=0.0, std=std)
    nn.init.zeros_(conv.bias)
    return conv


def _recurrence(kind: str, init: str) -> nn.Module:
    sq = _square(CH)
    if kind == "local":
        m = LocalLateralConnection(
            in_channels=sq, dim_y=GRID, dim_x=GRID, kernel_size=3, bias=True,
            max_weight_init=MAX_WEIGHT_INIT, mixed_precision=False,
        )
        # RCC._init_parameters calls this: weight U(+-0.001); bias untouched.
        m._init_parameters()
    else:
        m = LocalSeparableConnection(
            in_channels=sq, dim_y=GRID, dim_x=GRID, kernel_size=5, bias=True,
            max_weight_init=MAX_WEIGHT_INIT, mixed_precision=False,
        )
        # LocalSeparableConnection has no _init_parameters; RCC's call to it
        # raises AttributeError inside a try/except, so the constructor init
        # stays: local plane conv at PyTorch's default, patchy U(+-0.001).
    if init == "intended":
        for p_name, p in m.named_parameters():
            if p_name.endswith("bias"):
                nn.init.zeros_(p)
            else:
                nn.init.uniform_(p, -MAX_WEIGHT_INIT, MAX_WEIGHT_INIT)
    return SquareWrap(m, CH)


class _Zero(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


ABLATIONS = ("none", "nop4", "norec", "noloop")


class Network(nn.Module):
    """One weight draw. Relay convolutions are always drawn, so that every
    design sees the same W for a given seed (paired comparison).

    conn_std: std of paths 4 and 5 (C2: 0.001). ablate: `nop4` zeroes path 4,
    `norec` removes the recurrences, `noloop` does both."""

    def __init__(self, seed: int, init: str = "code", conn_std: float = CONN_STD,
                 ablate: str = "none"):
        super().__init__()
        torch.manual_seed(seed)
        self.p1, self.p2, self.p3 = _kaiming_conv(3), _kaiming_conv(3), _kaiming_conv(1)
        self.p4, self.p4n = _connection_conv(1, conn_std), _connection_conv(1, conn_std)
        self.p5, self.p5n = _connection_conv(3, conn_std), _connection_conv(3, conn_std)
        self.rec = nn.ModuleDict({
            "L4": _recurrence("local", init),
            "L23": _recurrence("localdepthwise", init),
            "L56": _recurrence("localdepthwise", init),
        })
        # Fixed, non-negative source maps (outputs of rectified populations).
        g = torch.Generator().manual_seed(10_000 + seed)
        self.register_buffer("u", torch.randn(1, CH, GRID, GRID, generator=g).abs())
        self.register_buffer("m_fb", torch.randn(1, CH, GRID, GRID, generator=g).abs())
        if ablate in ("nop4", "noloop"):
            for conv in (self.p4, self.p4n):
                nn.init.zeros_(conv.weight)
        if ablate in ("norec", "noloop"):
            for p in POPS:
                self.rec[p] = _Zero()


def draw_network(seed: int, init: str = "code", conn_std: float = CONN_STD,
                 ablate: str = "none") -> Network:
    return Network(seed, init, conn_std, ablate).eval()


def _path(conv, conv_neg, r, nlmode, backward):
    """A path's contribution for a given nlmode (07 §Plausible designs)."""
    if nlmode == "path":
        return F.relu(conv(r))
    if nlmode == "relay" and backward:
        return F.relu(conv(r)) - F.relu(conv_neg(r))
    return conv(r)


def _pop_nonlin(x, supralin):
    r = F.relu(x)
    return r if supralin == 1 else SUPRA_K * r**supralin


@torch.inference_mode()
def simulate(net: Network, design: Design, strengths=STRENGTHS, source=None,
             fb_source=None, t_pre=T_PRE, t_stim=T_STIM, fb=True):
    """Simulate a step input of each strength (batch dimension).

    `source` and `fb_source` default to the network's fixed maps u and m_fb;
    each is scaled by the strength. Returns a dict of arrays:
    mean, max: (steps, batch, 3) population mean and max of the output r;
    t: (steps,) ms relative to onset; final: {pop: (batch, C, H, W)}.
    """
    c = torch.tensor(strengths, dtype=torch.float32).view(-1, 1, 1, 1)
    src = (net.u if source is None else source) * c
    fbs = (net.m_fb if fb_source is None else fb_source) * c
    n_pre, n_stim = int(round(t_pre / DT)), int(round(t_stim / DT))
    n_fb = n_pre + int(round(T_FB / DT))
    B = c.shape[0]
    zeros = torch.zeros(B, CH, GRID, GRID)
    x = {p: zeros.clone() for p in POPS}
    hist = {p: [zeros.clone() for _ in range(D_REC + 1)] for p in POPS}  # hist[p][-1] = r(t-1)
    alpha = {p: (DT / TAU if p in INTEGRATING[design.taumode] else 1.0) for p in POPS}
    nl, s = design.nlmode, design.supralin
    means, maxs = [], []

    def step(p, inp):
        x[p] = x[p] + alpha[p] * (inp - x[p])
        x[p] = torch.nan_to_num(x[p], nan=float("inf")).clamp(-1e30, 1e30)
        return _pop_nonlin(x[p], s)

    for k in range(n_pre + n_stim):
        on = k >= n_pre
        rec = {p: net.rec[p](hist[p][-D_REC]) for p in POPS}  # r(t - D_REC)
        # L4: path 1 + path 4 + recurrence
        i4 = rec["L4"] + _path(net.p4, net.p4n, hist["L56"][-D_P4], nl, True)
        if on:
            a1 = net.p1(src)
            i4 = i4 + (F.relu(a1) if nl == "path" else a1)
        r4 = step("L4", i4)
        # L2/3: path 2 + recurrence, times the FB gain (path 5)
        a2 = net.p2(r4)
        i23 = (F.relu(a2) if nl == "path" else a2) + rec["L23"]
        if fb and k >= n_fb:
            h = _path(net.p5, net.p5n, fbs, nl, True)
            i23 = i23 * (1 + torch.tanh(h))
        r23 = step("L23", i23)
        # L5/6: path 3 + recurrence
        a3 = net.p3(r23)
        i56 = (F.relu(a3) if nl == "path" else a3) + rec["L56"]
        r56 = step("L56", i56)
        for p, r in zip(POPS, (r4, r23, r56)):
            hist[p] = hist[p][1:] + [r]
        stack = torch.stack([r4, r23, r56], 1)  # B, 3, C, H, W
        means.append(stack.mean(dim=(2, 3, 4)))
        maxs.append(stack.abs().amax(dim=(2, 3, 4)))
    t = (np.arange(n_pre + n_stim) - n_pre + 1) * DT  # time at the end of each step
    return {
        "mean": torch.stack(means).numpy().astype(np.float64),
        "max": torch.stack(maxs).numpy().astype(np.float64),
        "t": t,
        "final": {p: hist[p][-1].clone() for p in POPS},
    }


# --- Measures -----------------------------------------------------------------
def _slope(c, r):
    if np.any(~np.isfinite(r)) or np.any(r <= 0):
        return np.nan
    return float(np.polyfit(np.log(c), np.log(r), 1)[0])


def classify(slope: float) -> str:
    if not np.isfinite(slope):
        return "n/a"
    if slope > 1 + SLOPE_TOL:
        return "supra"
    if slope < 1 - SLOPE_TOL:
        return "sub"
    return "linear"


def run_metrics(sim: dict, strengths=STRENGTHS) -> dict:
    """Per-strength flags and per-population step response and summation."""
    mean, mx, t = sim["mean"], sim["max"], sim["t"]
    pre = t <= 0
    last20, prev20 = t > t[-1] - 20, (t > t[-1] - 40) & (t <= t[-1] - 20)
    # Diverged: a non-finite value within the run, or above DIVERGE and still
    # growing over the last 20 ms. Blow-up: finite but above DIVERGE at the end
    # (a large fixed point, e.g. a supralinear cascade without a loop).
    nonfinite = (~np.isfinite(mx)).any(axis=(0, 2))
    end, before = mx[last20].max(axis=0), mx[prev20].max(axis=0)
    growing = ((end > DIVERGE) & (end > 1.01 * before)).any(axis=1)
    diverged = nonfinite | growing
    blowup = ~diverged & (end > DIVERGE).any(axis=1)
    silent = ~diverged & (end <= 1e-12).any(axis=1)
    ss = mean[last20].mean(axis=0)  # batch, pop
    prev = mean[prev20].mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        settled = ~diverged & (np.abs(ss - prev) <= 0.01 * np.abs(ss) + 1e-12).all(axis=1)
    base = mean[pre][-5:].mean(axis=0)  # last 10 ms before onset
    out = {"diverged": diverged, "blowup": blowup, "silent": silent, "settled": settled,
           "baseline": base, "steady": ss, "step": {}, "slope": {}}
    c = np.asarray(strengths)
    for j, p in enumerate(POPS):
        # step response at the reference strength
        b = REF
        if diverged[b]:
            out["step"][p] = None
        else:
            ev = mean[~pre, b, j] - base[b, j]
            tt = t[~pre]
            i_pk = int(np.argmax(ev))
            peak = float(ev[i_pk])
            steady = float(ss[b, j] - base[b, j])
            onset = float(tt[np.argmax(ev >= 0.1 * peak)]) if peak > 0 else np.nan
            t90 = float(tt[np.argmax(ev >= 0.9 * steady)]) if steady > 0 else np.nan
            out["step"][p] = {"onset": onset, "t90": t90, "t_peak": float(tt[i_pk]),
                              "peak": peak, "steady": steady}
        # summation: evoked steady state against strength
        ev_ss = ss[:, j] - ss[0, j]
        ev_ss = np.where(diverged, np.nan, ev_ss)
        out["slope"][p] = {"weak": _slope(c[WEAK], ev_ss[WEAK]),
                           "strong": _slope(c[STRONG], ev_ss[STRONG])}
    return out


# --- Driver -------------------------------------------------------------------
def evaluate(design: Design, draws: int, init: str = "code", conn_std: float = CONN_STD,
             ablate: str = "none") -> dict:
    """Run all draws of one design and aggregate."""
    stim = np.arange(len(STRENGTHS)) > 0
    div, blow, sil, unset, div_ref, spont_div = [], [], [], [], [], []
    steps = {p: [] for p in POPS}
    slopes = {p: {"weak": [], "strong": []} for p in POPS}
    first_div = []
    for seed in range(draws):
        m = run_metrics(simulate(draw_network(seed, init, conn_std, ablate), design))
        div.append(m["diverged"][stim])
        blow.append(m["blowup"][stim])
        sil.append(m["silent"][stim])
        unset.append(~m["settled"][stim] & ~m["diverged"][stim])
        div_ref.append(m["diverged"][REF])
        spont_div.append(m["diverged"][0])
        d_idx = np.flatnonzero(m["diverged"][stim])
        first_div.append(STRENGTHS[1 + d_idx[0]] if d_idx.size else np.inf)
        for p in POPS:
            if m["step"][p] is not None:
                steps[p].append(m["step"][p])
            for rng in ("weak", "strong"):
                slopes[p][rng].append(m["slope"][p][rng])
    div, blow, sil, unset = map(np.array, (div, blow, sil, unset))
    res = {
        "design": design.name, **asdict(design), "draws": draws, "init": init,
        "conn_std": conn_std, "ablate": ablate,
        # fraction of draws that diverge / fall silent at any stimulus strength
        "draws_diverge": float(div.any(axis=1).mean()),
        "draws_silent": float(sil.any(axis=1).mean()),
        "runs_diverge": float(div.mean()),
        "runs_blowup": float(blow.mean()),
        "runs_silent": float(sil.mean()),
        "runs_unsettled": float(unset.mean()),
        "diverge_at_ref": float(np.mean(div_ref)),
        "diverge_spontaneous": float(np.mean(spont_div)),
        "median_first_diverging_strength": float(np.median(first_div)),
        "step": {}, "summation": {},
    }
    for p in POPS:
        if steps[p]:
            res["step"][p] = {k: float(np.nanmedian([s[k] for s in steps[p]]))
                              for k in steps[p][0]}
        res["summation"][p] = {}
        for rng in ("weak", "strong"):
            v = np.array(slopes[p][rng])
            cls = [classify(x) for x in v]
            res["summation"][p][rng] = {
                "median_slope": float(np.nanmedian(v)) if np.isfinite(v).any() else None,
                "n_valid": int(np.isfinite(v).sum()),
                "supra": cls.count("supra"), "linear": cls.count("linear"),
                "sub": cls.count("sub"),
            }
        w = np.array(slopes[p]["weak"])
        s_ = np.array(slopes[p]["strong"])
        # H4 pattern: supralinear for weak and sublinear for strong input
        res["summation"][p]["h4_draws"] = int(np.sum((w > 1 + SLOPE_TOL) & (s_ < 1 - SLOPE_TOL)))
    return res


def _fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _sum_cell(s):
    if s["median_slope"] is None:
        return "–"
    major = max(("supra", "linear", "sub"), key=lambda k: s[k])
    return f"{s['median_slope']:.2f} {major} ({s[major]}/{s['n_valid']})"


def report(results: list[dict]) -> str:
    lines = []
    r0 = results[0]
    lines.append(f"init={r0['init']}, conn_std={r0['conn_std']}, ablate={r0['ablate']}, "
                 f"draws={r0['draws']}, strengths={STRENGTHS[1:]}, reference strength 1.0\n")
    lines.append("## Stability (fractions over draws; a run is one draw at one strength)\n")
    lines.append("Diverge: non-finite, or above 1e6 and growing at 200 ms. Blow-up: finite "
                 "but above 1e6 at 200 ms. Silent: some population all zero at 200 ms.\n")
    lines.append("| design | draws diverge | draws silent | runs diverge | runs blow-up | "
                 "runs silent | runs unsettled | diverge at c=1 | median first diverging c |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        lines.append(
            f"| {r['design']} | {r['draws_diverge']:.2f} | {r['draws_silent']:.2f} | "
            f"{r['runs_diverge']:.2f} | {r['runs_blowup']:.2f} | {r['runs_silent']:.2f} | "
            f"{r['runs_unsettled']:.2f} | "
            f"{r['diverge_at_ref']:.2f} | {_fmt(r['median_first_diverging_strength'], 2)} |")
    lines.append("\n## Step response at c = 1 (medians over non-diverged draws; ms after onset; "
                 "amplitudes are evoked population means)\n")
    lines.append("Onset: 10% of peak. t90: 90% of the steady state. t_peak only where the "
                 "peak exceeds the steady state by 5%.\n")
    lines.append("| design | pop | onset | t90 | t_peak | peak | steady | peak/steady |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in results:
        for p in POPS:
            s = r["step"].get(p)
            if not s:
                lines.append(f"| {r['design']} | {p} | – | – | – | – | – | – |")
                continue
            ratio = s["peak"] / s["steady"] if s["steady"] > 0 else float("nan")
            t_pk = s["t_peak"] if np.isfinite(ratio) and ratio > 1.05 else None
            lines.append(f"| {r['design']} | {p} | {_fmt(s['onset'], 0)} | {_fmt(s['t90'], 0)} | "
                         f"{_fmt(t_pk, 0)} | {s['peak']:.3g} | {s['steady']:.3g} | {_fmt(ratio, 2)} |")
    lines.append("\n## Summation: log-log slope of the evoked steady state against strength\n")
    lines.append(f"Weak = c in {STRENGTHS[WEAK]}, strong = c in {STRENGTHS[STRONG]}. "
                 f"Cell: median slope, majority class (count/valid draws). "
                 f"H4 = draws with weak supra and strong sub.\n")
    lines.append("| design | pop | weak | strong | H4 draws |")
    lines.append("|---|---|---|---|---|")
    for r in results:
        for p in POPS:
            sm = r["summation"][p]
            lines.append(f"| {r['design']} | {p} | {_sum_cell(sm['weak'])} | "
                         f"{_sum_cell(sm['strong'])} | {sm['h4_draws']} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true", help="one design (pop/s1/l4), 2 draws")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--init", choices=("code", "intended"), default="code")
    ap.add_argument("--designs", nargs="*", help="filter, e.g. pop/s2/all")
    ap.add_argument("--conn-std", type=float, default=CONN_STD,
                    help="std of paths 4 and 5 (C2: 0.001)")
    ap.add_argument("--ablate", choices=ABLATIONS, default="none")
    ap.add_argument("--json", type=Path, help="write the results as JSON")
    args = ap.parse_args(argv)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    designs = DESIGNS
    draws = args.draws
    if args.smoke:
        designs, draws = [Design("pop", 1, "l4")], 2
    elif args.designs:
        designs = [d for d in DESIGNS if d.name in set(args.designs)]
    t0 = time.time()
    results = [evaluate(d, draws, args.init, args.conn_std, args.ablate) for d in designs]
    print(report(results))
    print(f"\n{len(designs)} designs x {draws} draws x {len(STRENGTHS)} strengths "
          f"in {time.time() - t0:.0f} s")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1))
    if args.smoke:
        r = results[0]
        assert 0.0 <= r["draws_diverge"] <= 1.0 and "L4" in r["step"], "smoke run incomplete"


if __name__ == "__main__":
    main()
