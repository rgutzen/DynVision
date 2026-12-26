"""Toy column with separate excitatory and inhibitory populations (E/I).

D2 of SPECS.md (Track D). Extends N3's toy column (`toy_column.py`, imported,
not edited) with options c and d of D1 (`ei-separation.md`), and compares
them with `pop` and `relay` at a matched parameter count.

Modes (one area: L4, L2/3, L5/6 on a 16x16 grid; paths 1-5 as in N3):

    pop        mixed populations, signed weights (D1 option a; N3's `pop`)
    relay      paths 4, 5 compute ReLU(W+ r) - ReLU(W- r), signed W (option b)
    relaydale  `relay` with W+, W- >= 0 (D1: the Dale variant of b)
    c          one inhibitory partner I per population (option c)
    clin       `c` with a linear, instantaneous I: a signed recurrence
               W_EE - W_EI W_IE that a mixed population could learn (control)
    d          three inhibitory partners PV, SOM, VIP per population (option d)

In c, clin and d (the E/I modes) every weight is non-negative and inhibitory
inputs are subtracted:

    paths 1-3     |Kaiming draw| rescaled to the rms drive of a Kaiming path
                  for half-normal input (`_dale_scale`)
    paths 4, 5    |trunc. normal(0.001)|; into E and into I (c) or SOM, VIP (d);
                  path 5 is a gain x(1+tanh h) on E_L23 and additive into I
    recurrence    E->E, DynVision's module type as in N3, |U(+-0.001)|, bias 0;
                  `--wee g` rescales it to mean-field gain g
    E -> I        conv 3x3, rms-matched like paths 1-3; same step
    I -> E        conv 3x3, subtracted, 1 step delay; scaled so that the
                  mean-field loop gain g_IE * g_EI equals `--gain` (G)
    d only        PV loop gain 4/7 G, SOM loop gain 3/7 G (shares 40:30,
                  Rudy et al. 2011); PV->PV, SOM->PV, SOM->VIP, VIP->SOM
                  (Pfeffer et al. 2013) at mean-field gain 0.5 each, 1 step delay

Channels: I = max(1, round(E/4)) (20% GABAergic, Beaulieu et al. 1992); in d
PV, SOM, VIP = max(1, round(0.4 I)), max(1, round(0.3 I)), max(1, round(0.3 I)).
Each mode gets the E channel count whose parameter count is closest to that
of `pop` with 8 channels (`match_channels`). I integrates with tau = 5 ms
(`--itau tau`) or not at all (`--itau dt`); I uses the population
nonlinearity of `supralin`, except in clin.

Every mode keeps N3's conventions: dt = 2 ms, the per-step order L4, L2/3,
L5/6, FF paths within a step, path 4 and the I -> E inputs one step late,
recurrences 3 steps late, FB from 30 ms. All recurrences use N3's
`--init intended` (U(+-0.001), bias 0), which C2 adopts.

Measures per weight draw (one draw is shared by all modes of a seed only in
its source maps, because channel counts differ):
    stability     N3's run_metrics over 10 strengths (divergence, silence)
    step, slopes  N3's step response and summation (H4 pattern)
    paradoxical   extra input 0.05 c into I (c, clin) or PV (d) of one
                  population from 100 ms; paradoxical if its steady-state
                  rate falls (Tsodyks et al. 1997); unsettled runs excluded
    oscillation   input plus white noise (sd 0.5), 1 s; Welch spectra of
                  each E population mean, averaged over 16 realizations; a
                  peak is a maximum in 10-200 Hz at least twice the
                  spectrum's minimum between 5 Hz and the peak
    surround      disks of growing radius; per center unit (2x2 pixels, all
                  channels) at c = 1: SI = (max - r_largest)/max and the
                  surround part (r(rho_ff) - r_largest)/max, rho_ff the
                  smallest disk that covers the FF receptive field; the SI
                  of the pooled tuning curve at c = 0.1, 1 and 3.2

Results and their interpretation: log/D2.md.

Usage:
    python toy_column_ei.py --smoke              # c/s2/all, 2 draws
    python toy_column_ei.py --json out.json      # main comparison
    python toy_column_ei.py --scan gain          # loop gain G for c, clin, d
    python toy_column_ei.py --scan wee           # E->E gain at G = 1
    python toy_column_ei.py --scan isn           # E->E gain > 1 with stronger G
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toy_column as tc  # noqa: E402  (also puts this worktree's dynvision first)

from dynvision.model_components.topographic_recurrence import (  # noqa: E402
    LocalLateralConnection,
    LocalSeparableConnection,
)

# --- Constants ----------------------------------------------------------------
GRID, SRC_CH, DT, TAU = tc.GRID, tc.CH, tc.DT, tc.TAU
POPS, STRENGTHS, REF = tc.POPS, tc.STRENGTHS, tc.REF
REF_CH = 8  # `pop` channels whose parameter count the other modes match
GAIN = 1.0  # default E-I loop gain G: keeps the E mean along the cascade (log/D2.md)
D_INH = 1  # steps; I -> E and I -> I delay
TWO_OVER_PI = 2 / math.pi
D_SHARES = {"PV": 4 / 7, "SOM": 3 / 7}  # share of the loop gain (Rudy et al. 2011)
D_II_GAIN = 0.5  # mean-field gain of each I -> I connection in d (estimate)
D_II = (("PV", "PV"), ("SOM", "PV"), ("SOM", "VIP"), ("VIP", "SOM"))  # (source, target)
PARADOX_STRENGTHS = (0.3162, 1.0, 3.1623)
PARADOX_DELTA = 0.05  # extra I input per unit strength (estimate: 4% of the rms drive)
PARADOX_ON = 100.0  # ms after onset
NOISE_SD, T_SPEC, T_SPEC_SKIP = 0.5, 1000.0, 200.0  # oscillation run (ms)
N_NOISE = 16  # noise realizations whose spectra are averaged
PEAK_BAND, PEAK_RATIO = (10.0, 200.0), 2.0  # Hz; ratio for a peak (estimate)
RADII = (0.8, 1.6, 2.2, 2.9, 3.6, 4.5, 6.0, 8.0, 11.0)  # disk radii, grid px
RHO_FF = {"L4": 2.2, "L23": 3.6, "L56": 3.6}  # covers the 3x3 / 5x5 FF field
SURROUND_STRENGTHS = (0.1, 1.0, 3.1623)  # contrast dependence of the pooled SI
SI_THRESHOLD = 0.1  # SI above this counts as suppressed (estimate)

MODES = ("pop", "relay", "relaydale", "clin", "c", "d")
EI_MODES = ("clin", "c", "d")


@dataclass(frozen=True)
class Design:
    mode: str
    supralin: int = 1
    taumode: str = "l4"
    itau: str = "tau"  # I time constant: "tau" (5 ms) or "dt" (no integration)
    gain: float = GAIN  # E-I loop gain G (E/I modes only)
    wee: float | None = None  # E->E mean-field gain; None = init scale

    @property
    def name(self) -> str:
        s = f"{self.mode}/s{self.supralin}/{self.taumode}"
        if self.mode in ("c", "d"):
            s += f"/i{self.itau}"
        if self.mode in EI_MODES:
            s += f"/G{self.gain:g}"
        if self.wee is not None:
            s += f"/wee{self.wee:g}"
        return s


def i_classes(mode: str, ce: int) -> dict[str, int]:
    """Inhibitory populations of one E population and their channels."""
    if mode not in EI_MODES:
        return {}
    ci = max(1, round(ce / 4))
    if mode == "d":
        return {"PV": max(1, round(0.4 * ci)), "SOM": max(1, round(0.3 * ci)),
                "VIP": max(1, round(0.3 * ci))}
    return {"I": ci}


# --- Weights ------------------------------------------------------------------
def _dale_scale(fan_in: int) -> float:
    """Scale s of w = s|z|, z ~ N(0,1), that gives a non-negative path the
    rms drive of a Kaiming path (std sqrt(2/n)) for half-normal input
    (mean^2/second moment = 2/pi): s^2 = 2 / (n [1 + (n-1)(2/pi)^2])."""
    n = fan_in
    return math.sqrt(2 / (n * (1 + (n - 1) * TWO_OVER_PI**2)))


def _mean_gain(conv: nn.Conv2d) -> float:
    """Mean-field gain: expected sum of the weights onto one output unit."""
    return float(conv.weight.detach().sum() / conv.out_channels)


def _conv(cin, cout, k):
    return nn.Conv2d(cin, cout, k, padding=k // 2)


def _kaiming(cin, cout, k):
    conv = _conv(cin, cout, k)
    nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
    nn.init.zeros_(conv.bias)
    return conv


def _connection(cin, cout, k, std=tc.CONN_STD):
    conv = _conv(cin, cout, k)
    nn.init.trunc_normal_(conv.weight, mean=0.0, std=std)
    nn.init.zeros_(conv.bias)
    return conv


@torch.no_grad()
def _make_dale(conv: nn.Conv2d, rms_match: bool) -> nn.Conv2d:
    """Non-negative weights: |w|, rescaled to the rms-matched scale if asked."""
    w = conv.weight.abs()
    if rms_match:  # the Kaiming draw has std sqrt(2/fan_in): w / std = |z|
        fan_in = w[0].numel()
        w = w / math.sqrt(2 / fan_in) * _dale_scale(fan_in)
    conv.weight.copy_(w)
    return conv


@torch.no_grad()
def _scale_to_gain(conv: nn.Conv2d, gain: float) -> nn.Conv2d:
    conv.weight.mul_(gain / max(_mean_gain(conv), 1e-12))
    return conv


def _recurrence(kind: str, n: int) -> nn.Module:
    """N3's `_recurrence` with `--init intended`, for n channels. The random
    calls follow N3's order, so `pop` at 8 channels draws N3's weights."""
    sq = tc._square(n)
    if kind == "local":
        m = LocalLateralConnection(in_channels=sq, dim_y=GRID, dim_x=GRID, kernel_size=3,
                                   bias=True, max_weight_init=tc.MAX_WEIGHT_INIT,
                                   mixed_precision=False)
        m._init_parameters()
    else:
        m = LocalSeparableConnection(in_channels=sq, dim_y=GRID, dim_x=GRID, kernel_size=5,
                                     bias=True, max_weight_init=tc.MAX_WEIGHT_INIT,
                                     mixed_precision=False)
    for p_name, p in m.named_parameters():
        if p_name.endswith("bias"):
            nn.init.zeros_(p)
        else:
            nn.init.uniform_(p, -tc.MAX_WEIGHT_INIT, tc.MAX_WEIGHT_INIT)
    return tc.SquareWrap(m, n)


@torch.no_grad()
def _recurrence_dale(rec: tc.SquareWrap, wee: float | None) -> None:
    """Make an E->E recurrence non-negative; with `wee`, rescale it to that
    mean-field gain (local: plane-conv sum; localdepthwise: product of the
    plane-conv sum and each channel's depthwise sum, sqrt(wee) each)."""
    m = rec.module
    convs = [m.conv] if isinstance(m, LocalLateralConnection) else [m.local_conv.conv,
                                                                    m.patchy_conv]
    for conv in convs:
        conv.weight.abs_()
    if wee is None:
        return
    per = wee ** (1 / len(convs))
    for conv in convs:
        w = conv.weight  # (out, 1, k, k) for both
        w.mul_(per / w.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12))


# --- Network ------------------------------------------------------------------
class EIColumn(nn.Module):
    """One weight draw of one mode with `ce` E channels per population."""

    def __init__(self, seed: int, design: Design, ce: int, conn_std: float = tc.CONN_STD):
        super().__init__()
        mode, self.design, self.ce = design.mode, design, ce
        dale = mode in EI_MODES
        torch.manual_seed(seed)
        # N3's draw order: p1, p2, p3, p4, p4n, p5, p5n, recurrences.
        self.p1, self.p2, self.p3 = _kaiming(SRC_CH, ce, 3), _kaiming(ce, ce, 3), _kaiming(ce, ce, 1)
        self.p4, self.p4n = _connection(ce, ce, 1, conn_std), _connection(ce, ce, 1, conn_std)
        self.p5, self.p5n = _connection(SRC_CH, ce, 3, conn_std), _connection(SRC_CH, ce, 3, conn_std)
        self.rec = nn.ModuleDict({"L4": _recurrence("local", ce),
                                  "L23": _recurrence("localdepthwise", ce),
                                  "L56": _recurrence("localdepthwise", ce)})
        g = torch.Generator().manual_seed(10_000 + seed)
        self.register_buffer("u", torch.randn(1, SRC_CH, GRID, GRID, generator=g).abs())
        self.register_buffer("m_fb", torch.randn(1, SRC_CH, GRID, GRID, generator=g).abs())
        self.used = ["p1", "p2", "p3", "p4", "p5", "rec"]
        if mode in ("relay", "relaydale"):
            self.used += ["p4n", "p5n"]
        if mode == "relaydale":
            for conv in (self.p4, self.p4n, self.p5, self.p5n):
                _make_dale(conv, rms_match=False)
        if mode in ("pop", "relay") and design.wee is not None:
            # reference without inhibition: the same non-negative E->E gain
            for p in POPS:
                _recurrence_dale(self.rec[p], design.wee)
        self.classes = i_classes(mode, ce)
        if not dale:
            return
        for conv in (self.p1, self.p2, self.p3):
            _make_dale(conv, rms_match=True)
        for conv in (self.p4, self.p5):
            _make_dale(conv, rms_match=False)
        for p in POPS:
            _recurrence_dale(self.rec[p], design.wee)
        # Local E/I loop, per population and I class.
        self.ei, self.ie, self.ii = nn.ModuleDict(), nn.ModuleDict(), nn.ModuleDict()
        self.bwd = nn.ModuleDict()  # paths 4 (L4) and 5 (L23) into I classes
        bwd_targets = ("I",) if mode != "d" else ("SOM", "VIP")
        loop_share = {"I": 1.0} if mode != "d" else D_SHARES
        for p in POPS:
            for cls, n in self.classes.items():
                key = f"{p}_{cls}"
                self.ei[key] = _make_dale(_kaiming(ce, n, 3), rms_match=True)
                if cls in loop_share:
                    g_ie = _mean_gain(self.ei[key])
                    conv = _make_dale(_kaiming(n, ce, 3), rms_match=False)
                    self.ie[key] = _scale_to_gain(conv, design.gain * loop_share[cls] / g_ie)
            if mode == "d":
                for src, tgt in D_II:
                    conv = _make_dale(_kaiming(self.classes[src], self.classes[tgt], 3), False)
                    self.ii[f"{p}_{src}_{tgt}"] = _scale_to_gain(conv, D_II_GAIN)
            for cls in bwd_targets:
                if p == "L4":
                    self.bwd[f"L4_{cls}"] = _make_dale(_connection(ce, self.classes[cls], 1,
                                                                   conn_std), False)
                if p == "L23":
                    self.bwd[f"L23_{cls}"] = _make_dale(_connection(SRC_CH, self.classes[cls], 3,
                                                                    conn_std), False)
        self.used += ["ei", "ie", "ii", "bwd"]

    def n_params(self) -> int:
        return sum(p.numel() for name in self.used for p in getattr(self, name).parameters())

    @classmethod
    def from_toy(cls, net: tc.Network, design: Design) -> "EIColumn":
        """Wrap N3's network (8 channels) to check that both simulators agree."""
        col = cls.__new__(cls)
        nn.Module.__init__(col)
        col.design, col.ce, col.classes = design, tc.CH, {}
        for name in ("p1", "p2", "p3", "p4", "p4n", "p5", "p5n", "rec"):
            setattr(col, name, getattr(net, name))
        col.register_buffer("u", net.u)
        col.register_buffer("m_fb", net.m_fb)
        return col


def param_count(mode: str, ce: int) -> int:
    return EIColumn(0, Design(mode), ce).n_params()


def match_channels(mode: str, lo: int = 3, hi: int = 12) -> tuple[int, int]:
    """E channels whose parameter count is closest to `pop` at REF_CH."""
    target = param_count("pop", REF_CH)
    best = min(range(lo, hi + 1), key=lambda c: abs(param_count(mode, c) - target))
    return best, param_count(mode, best)


# --- Simulation ---------------------------------------------------------------
def _nonlin(x, supralin, linear=False):
    if linear:
        return x
    return tc._pop_nonlin(x, supralin)


def _bpath(conv, conv_neg, r, mode):
    """Path 4 or 5 into E: signed, or a relay in the relay modes."""
    if mode in ("relay", "relaydale"):
        return F.relu(conv(r)) - F.relu(conv_neg(r))
    return conv(r)


@torch.inference_mode()
def simulate(net: EIColumn, strengths=STRENGTHS, source=None, fb_source=None,
             t_pre=tc.T_PRE, t_stim=tc.T_STIM, noise_sd=0.0, noise_seed=0,
             i_drive=None, i_drive_on=PARADOX_ON, center=False):
    """Step input of each strength (batch dimension), as N3's `simulate`.

    i_drive: (B, 3) extra input into the driven I class (I, or PV in d) of
    L4, L2/3, L5/6 from `i_drive_on` ms after onset. Returns E means (steps,
    B, 3), maxima of all populations (steps, B, n), I means {name: (steps,
    B)}, t, and with `center` the 2x2 center of each E population (B, C, 2, 2)
    averaged over the last 20 ms.
    """
    d = net.design
    c = torch.tensor(strengths, dtype=torch.float32).view(-1, 1, 1, 1)
    B = c.shape[0]
    src0 = (net.u if source is None else source) * c
    fbs = (net.m_fb if fb_source is None else fb_source) * c
    n_pre, n_stim = int(round(t_pre / DT)), int(round(t_stim / DT))
    n_fb = n_pre + int(round(tc.T_FB / DT))
    n_drive = n_pre + int(round(i_drive_on / DT))
    n_last = n_pre + n_stim - int(round(20 / DT))
    gen = torch.Generator().manual_seed(noise_seed)
    ei = d.mode in EI_MODES
    lin_i = d.mode == "clin"
    driven = "PV" if d.mode == "d" else "I"
    alpha = {p: (DT / TAU if p in tc.INTEGRATING[d.taumode] else 1.0) for p in POPS}
    alpha_i = 1.0 if (lin_i or d.itau == "dt") else DT / TAU
    zE = torch.zeros(B, net.ce, GRID, GRID)
    x = {p: zE.clone() for p in POPS}
    hist = {p: [zE.clone() for _ in range(tc.D_REC + 1)] for p in POPS}
    iname = [f"{p}_{k}" for p in POPS for k in net.classes]
    xi = {k: torch.zeros(B, net.classes[k.split("_")[1]], GRID, GRID) for k in iname}
    ri = {k: v.clone() for k, v in xi.items()}  # r_I(t-1)
    means, maxs, imeans, cacc = [], [], {k: [] for k in iname}, {p: 0.0 for p in POPS}
    if i_drive is not None:
        i_drive = torch.as_tensor(i_drive, dtype=torch.float32).view(B, 3, 1, 1, 1)

    def step_e(p, inp):
        x[p] = x[p] + alpha[p] * (inp - x[p])
        x[p] = torch.nan_to_num(x[p], nan=float("inf")).clamp(-1e30, 1e30)
        return _nonlin(x[p], d.supralin)

    for k in range(n_pre + n_stim):
        on = k >= n_pre
        rec = {p: net.rec[p](hist[p][-tc.D_REC]) for p in POPS}
        inh = {p: 0.0 for p in POPS}
        if ei:
            for key, conv in net.ie.items():
                inh[key.split("_")[0]] = inh[key.split("_")[0]] + conv(ri[key])
        # L4: path 1 + path 4 + recurrence - inhibition
        i4 = rec["L4"] + _bpath(net.p4, net.p4n, hist["L56"][-tc.D_P4], d.mode) - inh["L4"]
        if on:
            src = src0
            if noise_sd > 0:
                src = src0 + noise_sd * torch.randn(src0.shape, generator=gen)
            i4 = i4 + net.p1(src)
        r = {"L4": step_e("L4", i4)}
        # L2/3: (path 2 + recurrence - inhibition) times the FB gain (path 5)
        i23 = net.p2(r["L4"]) + rec["L23"] - inh["L23"]
        fb_on = k >= n_fb
        if fb_on:
            i23 = i23 * (1 + torch.tanh(_bpath(net.p5, net.p5n, fbs, d.mode)))
        r["L23"] = step_e("L23", i23)
        r["L56"] = step_e("L56", net.p3(r["L23"]) + rec["L56"] - inh["L56"])
        # I classes: E of this step, other classes one step late, paths 4, 5
        if ei:
            new_ri = {}
            for j, p in enumerate(POPS):
                for cls in net.classes:
                    key = f"{p}_{cls}"
                    inp = net.ei[key](r[p])
                    for name, conv in net.ii.items():
                        pp, src_c, tgt_c = name.split("_")
                        if pp == p and tgt_c == cls:
                            inp = inp - conv(ri[f"{p}_{src_c}"])
                    if p == "L4" and f"L4_{cls}" in net.bwd:
                        inp = inp + net.bwd[f"L4_{cls}"](hist["L56"][-tc.D_P4])
                    if p == "L23" and f"L23_{cls}" in net.bwd and fb_on:
                        inp = inp + net.bwd[f"L23_{cls}"](fbs)
                    if i_drive is not None and cls == driven and k >= n_drive:
                        inp = inp + i_drive[:, j]
                    xi[key] = xi[key] + alpha_i * (inp - xi[key])
                    xi[key] = torch.nan_to_num(xi[key], nan=float("inf")).clamp(-1e30, 1e30)
                    new_ri[key] = _nonlin(xi[key], d.supralin, linear=lin_i)
                    imeans[key].append(new_ri[key].mean(dim=(1, 2, 3)))
            ri = new_ri
        for p in POPS:
            hist[p] = hist[p][1:] + [r[p]]
            if center and k >= n_last:
                cacc[p] = cacc[p] + r[p][:, :, 7:9, 7:9]
        all_r = [r[p] for p in POPS] + [ri[kk] for kk in iname]
        means.append(torch.stack([r[p].mean(dim=(1, 2, 3)) for p in POPS], 1))
        maxs.append(torch.stack([a.abs().amax(dim=(1, 2, 3)) for a in all_r], 1))
    t = (np.arange(n_pre + n_stim) - n_pre + 1) * DT
    out = {"mean": torch.stack(means).numpy().astype(np.float64),
           "max": torch.stack(maxs).numpy().astype(np.float64), "t": t,
           "imean": {kk: torch.stack(v).numpy().astype(np.float64) for kk, v in imeans.items()}}
    if center:
        n = n_pre + n_stim - n_last
        out["center"] = {p: (cacc[p] / n).numpy().astype(np.float64) for p in POPS}
    return out


# --- Measures -----------------------------------------------------------------
def _diverged(mx):
    return ~np.isfinite(mx).all(axis=(0, 2)) | (mx[-1] > tc.DIVERGE).any(axis=1)


def _settled(trace, t, tol=0.01):
    """(steps, B) -> (B,): last 20 ms within tol of the 20 ms before."""
    last, prev = t > t[-1] - 20, (t > t[-1] - 40) & (t <= t[-1] - 20)
    a, b = trace[last].mean(axis=0), trace[prev].mean(axis=0)
    with np.errstate(invalid="ignore"):
        return np.abs(a - b) <= tol * np.abs(a) + 1e-9


def paradox(net: EIColumn) -> dict:
    """Steady-state change of the driven I class when it gets extra input.

    Returns per population and strength the change of its mean rate divided
    by the extra input (negative = paradoxical), or None if a run diverged.
    """
    if net.design.mode not in EI_MODES:
        return {}
    driven = "PV" if net.design.mode == "d" else "I"
    st, drive = [], []
    for s in PARADOX_STRENGTHS:
        st += [s] * 4
        drive += [[0, 0, 0]] + [[PARADOX_DELTA * s * (i == j) for i in range(3)]
                                for j in range(3)]
    sim = simulate(net, st, i_drive=drive)
    ok = ~_diverged(sim["max"]) & _settled(sim["mean"].sum(axis=2), sim["t"])
    for tr in sim["imean"].values():
        ok &= _settled(tr, sim["t"])
    last = sim["t"] > sim["t"][-1] - 20
    out = {}
    for j, p in enumerate(POPS):
        rate = sim["imean"][f"{p}_{driven}"][last].mean(axis=0)
        e_rate = sim["mean"][last, :, j].mean(axis=0)
        out[p] = []
        for si, s in enumerate(PARADOX_STRENGTHS):
            b, q = 4 * si, 4 * si + 1 + j
            if not (ok[b] and ok[q]):  # diverged or not at a steady state
                out[p].append(None)
                continue
            out[p].append({"dI": float((rate[q] - rate[b]) / (PARADOX_DELTA * s)),
                           "dE": float((e_rate[q] - e_rate[b]) / (PARADOX_DELTA * s)),
                           "rI": float(rate[b])})
    return out


def spectrum_peak(sig: np.ndarray) -> dict:
    """Peak of the Welch spectrum of population-mean traces (time, realization),
    averaged over the realizations (fs 500 Hz, 256 ms segments)."""
    f, s = welch(sig, fs=1000 / DT, nperseg=128, detrend="linear", axis=0)
    s = s.mean(axis=1)
    if not np.all(np.isfinite(s)) or s.max() <= 0:
        return {"peak": False, "f": None, "ratio": None, "alt": False}
    band = (f >= PEAK_BAND[0]) & (f <= PEAK_BAND[1])
    fb, sb = f[band], s[band]
    i = int(np.argmax(sb))
    lower = s[(f >= 5.0) & (f <= fb[i])]
    ratio = float(sb[i] / max(lower.min(), 1e-300))
    above10 = f >= PEAK_BAND[0]
    alt = bool(np.argmax(s[above10]) == above10.sum() - 1 and s[-1] > PEAK_RATIO * sb.max())
    return {"peak": ratio >= PEAK_RATIO, "f": float(fb[i]), "ratio": ratio, "alt": alt}


def oscillation(net: EIColumn) -> dict:
    sim = simulate(net, [1.0] * N_NOISE, t_stim=T_SPEC, noise_sd=NOISE_SD, noise_seed=7)
    if _diverged(sim["max"]).any():
        return {p: None for p in POPS}
    keep = sim["t"] > T_SPEC_SKIP
    return {p: spectrum_peak(sim["mean"][keep, :, j]) for j, p in enumerate(POPS)}


def disk(rho: float) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    c0 = (GRID - 1) / 2
    return (((yy - c0) ** 2 + (xx - c0) ** 2).sqrt() <= rho).float().view(1, 1, GRID, GRID)


def _pooled_si(r: np.ndarray) -> float | None:
    pooled = r.mean(axis=1)
    return None if pooled.max() <= 1e-9 else float((pooled.max() - pooled[-1]) / pooled.max())


def surround(net: EIColumn) -> dict:
    """Size tuning of the center units (source and FB masked by the disk).

    Unit statistics at c = 1; the pooled SI also at SURROUND_STRENGTHS.
    """
    nr, ns = len(RADII), len(SURROUND_STRENGTHS)
    masks = torch.cat([disk(r) for r in RADII] * ns)
    st = [s for s in SURROUND_STRENGTHS for _ in RADII]
    sim = simulate(net, st, source=net.u * masks, fb_source=net.m_fb * masks, center=True)
    div = _diverged(sim["max"]).reshape(ns, nr).any(axis=1)
    ref = SURROUND_STRENGTHS.index(1.0)
    out = {}
    for p in POPS:
        rr = sim["center"][p].reshape(ns, nr, -1)  # strength, radius, unit
        by_c = [None if div[k] else _pooled_si(rr[k]) for k in range(ns)]
        if div[ref]:
            out[p] = None
            continue
        r = rr[ref]
        rmax = r.max(axis=0)
        ok = rmax > 1e-6
        if not ok.any():
            out[p] = {"n": 0}
            continue
        i_ff = RADII.index(RHO_FF[p])
        si = (rmax - r[-1]) / np.where(ok, rmax, 1)
        si_s = (r[i_ff] - r[-1]) / np.where(ok, rmax, 1)
        pooled = r[:, ok].mean(axis=1)
        out[p] = {"n": int(ok.sum()), "si_median": float(np.median(si[ok])),
                  "si_frac": float(np.mean(si[ok] > SI_THRESHOLD)),
                  "sis_median": float(np.median(si_s[ok])),
                  "sis_frac": float(np.mean(si_s[ok] > SI_THRESHOLD)),
                  "pooled_si": float((pooled.max() - pooled[-1]) / max(pooled.max(), 1e-12)),
                  "pooled": pooled.tolist(), "pooled_si_c": by_c}
    return out


def evaluate_draw(args) -> dict:
    """All measures for one design and one weight draw."""
    design, seed, ce, conn_std = args
    torch.set_num_threads(1)
    net = EIColumn(seed, design, ce, conn_std).eval()
    sim = simulate(net)
    m = tc.run_metrics(sim)
    end = sim["max"][sim["t"] > sim["t"][-1] - 20].max(axis=0)  # B, populations
    dead = ~m["diverged"][:, None] & (end <= 1e-12)
    return {"seed": seed, "diverged": m["diverged"].tolist(), "silent": m["silent"].tolist(),
            "silent_e": dead[:, :3].any(axis=1).tolist(),
            "silent_i": dead[:, 3:].any(axis=1).tolist(),
            "blowup": m["blowup"].tolist(), "settled": m["settled"].tolist(),
            "steady": m["steady"].tolist(), "step": m["step"],
            "slope": m["slope"], "paradox": paradox(net), "osc": oscillation(net),
            "surround": surround(net)}


# --- Aggregation --------------------------------------------------------------
def _med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def aggregate(design: Design, ce: int, n_params: int, draws: list[dict]) -> dict:
    stim = slice(1, None)
    div = np.array([d["diverged"][stim] for d in draws])
    sil = np.array([d["silent"][stim] for d in draws])
    sil_e = np.array([d["silent_e"][stim] for d in draws])
    sil_i = np.array([d["silent_i"][stim] for d in draws])
    unset = np.array([np.logical_and(~np.array(d["settled"][stim]),
                                     ~np.array(d["diverged"][stim])) for d in draws])
    res = {"design": design.name, **asdict(design), "ce": ce, "classes": i_classes(design.mode, ce),
           "n_params": n_params, "draws": len(draws),
           "draws_diverge": float(div.any(axis=1).mean()),
           "draws_silent": float(sil.any(axis=1).mean()),
           "draws_silent_e": float(sil_e.any(axis=1).mean()),
           "draws_silent_i": float(sil_i.any(axis=1).mean()),
           "runs_diverge": float(div.mean()), "runs_silent": float(sil.mean()),
           "runs_unsettled": float(unset.mean()),
           "diverge_at_ref": float(np.mean([d["diverged"][REF] for d in draws])),
           "steady_ref": {p: _med([d["steady"][REF][j] - d["steady"][0][j]
                                   for d in draws if not d["diverged"][REF]])
                          for j, p in enumerate(POPS)},
           "step": {}, "summation": {}, "paradox": {}, "osc": {}, "surround": {}}
    for p in POPS:
        steps = [d["step"][p] for d in draws if d["step"][p]]
        if steps:
            res["step"][p] = {k: _med([s[k] for s in steps]) for k in steps[0]}
        w = np.array([d["slope"][p]["weak"] for d in draws], dtype=float)
        s = np.array([d["slope"][p]["strong"] for d in draws], dtype=float)
        res["summation"][p] = {
            "weak": _med(w.tolist()), "strong": _med(s.tolist()),
            "weak_n": int(np.isfinite(w).sum()), "strong_n": int(np.isfinite(s).sum()),
            "h4": int(np.sum((w > 1 + tc.SLOPE_TOL) & (s < 1 - tc.SLOPE_TOL)))}
        if design.mode in EI_MODES:
            res["paradox"][p] = []
            for si, st in enumerate(PARADOX_STRENGTHS):
                v = [d["paradox"][p][si] for d in draws if d["paradox"][p][si] is not None]
                res["paradox"][p].append({
                    "c": st, "n": len(v),
                    "frac": float(np.mean([x["dI"] < -1e-3 for x in v])) if v else None,
                    "dI": _med([x["dI"] for x in v]), "dE": _med([x["dE"] for x in v])})
        o = [d["osc"][p] for d in draws if d["osc"][p] is not None]
        res["osc"][p] = {"n": len(o), "frac": float(np.mean([x["peak"] for x in o])) if o else None,
                         "f": _med([x["f"] for x in o if x["peak"]]),
                         "ratio": _med([x["ratio"] for x in o]),
                         "alt": int(sum(x["alt"] for x in o))}
        sr = [d["surround"][p] for d in draws if d["surround"][p] and d["surround"][p].get("n")]
        res["surround"][p] = {
            "n": len(sr), "si": _med([x["si_median"] for x in sr]),
            "si_frac": _med([x["si_frac"] for x in sr]),
            "sis": _med([x["sis_median"] for x in sr]),
            "sis_frac": _med([x["sis_frac"] for x in sr]),
            "pooled_si": _med([x["pooled_si"] for x in sr]),
            "pooled": (np.median([x["pooled"] for x in sr], axis=0).tolist() if sr else None),
            "pooled_si_c": [_med([x["pooled_si_c"][k] for x in sr])
                            for k in range(len(SURROUND_STRENGTHS))]}
    return res


def run(designs: list[Design], draws: int, workers: int, conn_std: float = tc.CONN_STD) -> list:
    chans = {m: match_channels(m) for m in {d.mode for d in designs}}
    jobs = [(d, s, chans[d.mode][0], conn_std) for d in designs for s in range(draws)]
    if workers > 1:
        with Pool(workers) as pool:
            out = pool.map(evaluate_draw, jobs, chunksize=1)
    else:
        out = [evaluate_draw(j) for j in jobs]
    return [aggregate(d, *chans[d.mode], out[i * draws:(i + 1) * draws])
            for i, d in enumerate(designs)]


# --- Report -------------------------------------------------------------------
def _f(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def report(results: list[dict]) -> str:
    L = [f"draws={results[0]['draws']}; pop at {REF_CH} channels has "
         f"{param_count('pop', REF_CH)} parameters\n"]
    L.append("## Parameters\n\n| mode | E channels | I channels | parameters |\n|---|---|---|---|")
    seen = set()
    for r in results:
        if r["mode"] not in seen:
            seen.add(r["mode"])
            L.append(f"| {r['mode']} | {r['ce']} | {r['classes'] or '–'} | {r['n_params']} |")
    L.append("\n## Stability, steady state at c = 1 (evoked E mean, median)\n")
    L.append("Silent E / I: some E / some I population all zero at 200 ms.\n")
    L.append("| design | draws diverge | draws silent E / I | runs diverge | runs unsettled | "
             "L4 | L23 | L56 |\n|---|---|---|---|---|---|---|---|")
    for r in results:
        s = r["steady_ref"]
        L.append(f"| {r['design']} | {r['draws_diverge']:.2f} | "
                 f"{r['draws_silent_e']:.2f} / {r['draws_silent_i']:.2f} | "
                 f"{r['runs_diverge']:.2f} | {r['runs_unsettled']:.2f} | "
                 f"{_f(s['L4'], 3)} | {_f(s['L23'], 3)} | {_f(s['L56'], 3)} |")
    L.append("\n## Step response at c = 1 (median; ms after onset; peak/steady)\n")
    L.append("| design | L4 onset/t90/ratio | L23 | L56 |\n|---|---|---|---|")
    for r in results:
        cells = []
        for p in POPS:
            s = r["step"].get(p)
            if not s or s["steady"] is None or s["steady"] <= 0:
                cells.append("–")
                continue
            cells.append(f"{_f(s['onset'], 0)}/{_f(s['t90'], 0)}/{s['peak'] / s['steady']:.2f}")
        L.append(f"| {r['design']} | " + " | ".join(cells) + " |")
    L.append("\n## Summation: median log-log slope weak/strong; H4 draws\n")
    L.append("| design | L4 | L23 | L56 |\n|---|---|---|---|")
    for r in results:
        L.append(f"| {r['design']} | " + " | ".join(
            f"{_f(r['summation'][p]['weak'])}/{_f(r['summation'][p]['strong'])}; "
            f"{r['summation'][p]['h4']}" for p in POPS) + " |")
    L.append("\n## Paradoxical response: fraction of draws with dI < 0 at c = "
             f"{PARADOX_STRENGTHS}; median dI/delta; settled draws n\n")
    L.append("| design | L4 | L23 | L56 |\n|---|---|---|---|")
    for r in results:
        if not r["paradox"]:
            continue
        L.append(f"| {r['design']} | " + " | ".join(
            ", ".join(f"{_f(x['frac'])} ({_f(x['dI'])}) n{x['n']}" for x in r["paradox"][p])
            for p in POPS) + " |")
    L.append("\n## Oscillation: fraction of draws with a spectral peak; median f (Hz); "
             "median peak ratio; draws with period-2 alternation\n")
    L.append("| design | L4 | L23 | L56 |\n|---|---|---|---|")
    for r in results:
        L.append(f"| {r['design']} | " + " | ".join(
            f"{_f(r['osc'][p]['frac'])}, {_f(r['osc'][p]['f'], 0)}, "
            f"{_f(r['osc'][p]['ratio'])}, {r['osc'][p]['alt']}" for p in POPS) + " |")
    L.append("\n## Surround suppression at c = 1 (medians over draws): SI, fraction SI>0.1, "
             "surround SI beyond the FF field, pooled-curve SI\n")
    L.append("| design | L4 | L23 | L56 |\n|---|---|---|---|")
    for r in results:
        L.append(f"| {r['design']} | " + " | ".join(
            f"{_f(r['surround'][p]['si'])}, {_f(r['surround'][p]['si_frac'])}, "
            f"{_f(r['surround'][p]['sis'])}, {_f(r['surround'][p]['pooled_si'])}"
            for p in POPS) + " |")
    L.append(f"\n## Pooled SI against strength c = {SURROUND_STRENGTHS} (medians)\n")
    L.append("| design | L4 | L23 | L56 |\n|---|---|---|---|")
    for r in results:
        L.append(f"| {r['design']} | " + " | ".join(
            " / ".join(_f(x) for x in r["surround"][p]["pooled_si_c"]) for p in POPS) + " |")
    return "\n".join(L)


# --- Designs and driver -------------------------------------------------------
def main_designs() -> list[Design]:
    out = []
    for s, tm in itertools.product((1, 2), ("l4", "all")):
        out += [Design(m, s, tm) for m in ("pop", "relay", "relaydale", "clin")]
        out += [Design(m, s, tm, it) for m in ("c", "d") for it in ("tau", "dt")]
    return out


def scan_designs(kind: str) -> list[Design]:
    if kind == "isn":  # E->E gain above 1 with a loop strong enough to hold it
        out = [Design("c", 1, "all", gain=g, wee=w) for g in (1.0, 4.0, 16.0)
               for w in (1.25, 1.5, 1.75)]
        out += [Design("clin", 1, "all", gain=4.0, wee=w) for w in (1.25, 1.5, 1.75)]
        out += [Design("c", 2, "all", gain=g, wee=w) for g in (4.0, 16.0)
                for w in (0.25, 0.5, 1.0)]
        out += [Design("d", 1, "all", gain=g, wee=w) for g in (4.0, 16.0) for w in (1.25, 1.5)]
        return out
    out = []
    for s, m in itertools.product((1, 2), ("clin", "c", "d")):
        if kind == "gain":
            out += [Design(m, s, "all", gain=g) for g in (0.25, 1.0, 4.0, 16.0, 64.0)]
        else:
            out += [Design(m, s, "all", wee=w) for w in (0.0, 0.5, 1.0, 2.0, 4.0)]
    if kind == "wee":
        out += [Design("pop", s, "all", wee=w) for s in (1, 2) for w in (0.0, 0.5, 1.0, 2.0)]
    return out


def check_against_n3(seed: int = 0) -> float:
    """Max abs difference between this simulator and N3's for `pop`/`relay`."""
    worst = 0.0
    for mode in ("pop", "relay"):
        net = tc.draw_network(seed, init="intended")
        a = tc.simulate(net, tc.Design(mode, 1, "l4"))
        b = simulate(EIColumn.from_toy(net, Design(mode, 1, "l4")))
        worst = max(worst, float(np.nanmax(np.abs(a["mean"] - b["mean"]))))
        own = EIColumn(seed, Design(mode), tc.CH)
        same = all(torch.equal(getattr(own, n).weight, getattr(net, n).weight)
                   for n in ("p1", "p2", "p3", "p4", "p5"))
        worst = worst if same else float("inf")
    return worst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke", action="store_true", help="one design (c/s2/all), 2 draws")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--scan", choices=("gain", "wee", "isn"))
    ap.add_argument("--designs", nargs="*", help="filter by design name")
    ap.add_argument("--conn-std", type=float, default=tc.CONN_STD)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)

    t0 = time.time()
    diff = check_against_n3()
    print(f"check: pop and relay against N3's simulator, max |difference| = {diff:.2e}")
    assert diff < 1e-5, "this simulator disagrees with toy_column.simulate"
    if args.smoke:
        designs, draws, workers = [Design("c", 2, "all")], 2, 1
    else:
        designs = scan_designs(args.scan) if args.scan else main_designs()
        if args.designs:
            designs = [d for d in designs if d.name in set(args.designs)]
        draws, workers = args.draws, args.workers
    results = run(designs, draws, workers, args.conn_std)
    print(report(results))
    print(f"\n{len(designs)} designs x {draws} draws in {time.time() - t0:.0f} s")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1))
    if args.smoke:
        r = results[0]
        assert r["paradox"] and r["osc"]["L4"]["n"] >= 0 and "L4" in r["surround"], \
            "smoke run incomplete"


if __name__ == "__main__":
    main()
