"""Parameter, MAC and memory cost of the E/I options of D1 (estimate).

Channels: architecture.md §Sizes (alpha 0.6, c0 25, 224 px, V1 L4 grid 56).
Cost model: scale_estimates.py (MACs and conv-output elements per step,
converted to hours and GB with its DyRCNNx8 calibration).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import scale_estimates as se  # noqa: E402

AREAS = ["V1", "V2", "V4", "IT"]
LAYERS = ["L23", "L4", "L56"]
TABLE = {"V1": (121, 25, 64), "V2": (144, 64, 121), "V4": (256, 81, 144), "IT": (441, 169, 441)}
ch = {(a, l): TABLE[a][i] for a in AREAS for i, l in enumerate(LAYERS)}
sizes = se.grids(56)

base_p = se.params(ch) * 1e6
base_c = se.cost(ch, sizes, 224)
base_h, base_gb = se.budget(base_c, 20, 300, 192)


def path_list():
    """(name, src, tgt, k, out_grid) for paths 1-7 (src None = image)."""
    out = []
    for i, a in enumerate(AREAS):
        g = sizes[a]
        src = None if i == 0 else (AREAS[i - 1], "L23")
        out.append(("p1", src, (a, "L4"), 7 if i == 0 else 3, g["L4"]))
        out.append(("p2", (a, "L4"), (a, "L23"), 3, g["L4"]))
        out.append(("p3", (a, "L23"), (a, "L56"), 1, g["L56"]))
        out.append(("p4", (a, "L56"), (a, "L4"), 1, g["L56"]))
        if i + 1 < len(AREAS):
            b = AREAS[i + 1]
            out.append(("p5", (b, "L56"), (a, "L23"), 3, sizes[b]["L56"]))
            out.append(("p6", (b, "L56"), (a, "L56"), 5, sizes[b]["L56"]))
    for a, b in se.SKIPS:
        out.append(("p7", (a, "L23"), (b, "L4"), 3, sizes[b]["L4"]))
    return out


def conv(cin, cout, k, hw):
    return cin * cout * k * k, cin * cout * k * k * hw * hw, cout * hw * hw


def cin_of(src):
    return 3 if src is None else ch[src]


def extra(c_new):
    """Cost dict compatible with se.budget, for added convs only."""
    return {"macs": c_new[1], "elems": c_new[2], "local": {"local": 0.0, "localdepthwise": 0.0}}


def report(name, p, macs, elems):
    h, gb = se.budget(extra((p, macs, elems)), 20, 300, 192)
    print(f"{name:58s} +{p / 1e6:5.2f} M ({100 * p / base_p:4.0f}%)  "
          f"+{macs / 1e9:5.2f} GMAC ({100 * macs / base_c['macs']:4.0f}%)  "
          f"+{h:4.2f} h  +{gb:4.1f} GB")


print(f"baseline: {base_p / 1e6:.2f} M weights, {base_c['macs'] / 1e9:.2f} GMAC/step, "
      f"{base_h:.1f} h/300 ep, {base_gb:.0f} GB @192")

# (b) relay: second conv on paths 4-6
p = m = e = 0
for n, s, t, k, hw in path_list():
    if n in ("p4", "p5", "p6"):
        a, b, c = conv(cin_of(s), ch[t], k, hw)
        p, m, e = p + a, m + b, e + c
report("b relay (second conv on paths 4-6)", p, m, e)


def ci(c, frac):
    return max(4, round(c * frac))


# (c) inhibitory subpopulation per population, I:E channel ratio 1:4
for k_loop in (3, 1):
    p = m = e = 0
    for key, c in ch.items():
        cI, hw = ci(c, 0.25), sizes[key[0]][key[1]]
        for cin, cout in ((c, cI), (cI, c)):  # E->I, I->E
            a, b, d = conv(cin, cout, k_loop, hw)
            p, m, e = p + a, m + b, e + d
    report(f"c local loop only (E->I, I->E, k={k_loop})", p, m, e)
    pl, ml, el = p, m, e
    p = m = e = 0
    for n, s, t, k, hw in path_list():
        if n in ("p4", "p5", "p6"):
            a, b, d = conv(cin_of(s), ci(ch[t], 0.25), k, hw)
            p, m, e = p + a, m + b, e + d
    report(f"c   + paths 4-6 also into I (k loop {k_loop})", pl + p, ml + m, el + e)
    q = r = f = 0
    for n, s, t, k, hw in path_list():
        if n in ("p1", "p2", "p3", "p7"):
            a, b, d = conv(cin_of(s), ci(ch[t], 0.25), k, hw)
            q, r, f = q + a, r + b, f + d
    report(f"c   + paths 1-3, 7 also into I (FF inhibition) (k loop {k_loop})",
           pl + p + q, ml + m + r, el + e + f)

# (d) PV, SOM, VIP per population: 40/30/30 % of an I share of 1/4 of E
frac = {"PV": 0.10, "SOM": 0.075, "VIP": 0.075}
local = [("E", "PV"), ("E", "SOM"), ("E", "VIP"), ("PV", "E"), ("SOM", "E"),
         ("PV", "PV"), ("SOM", "PV"), ("SOM", "VIP"), ("VIP", "SOM")]
p = m = e = 0
for key, c in ch.items():
    hw = sizes[key[0]][key[1]]
    n = {"E": c, **{k: ci(c, v) for k, v in frac.items()}}
    for s, t in local:
        a, b, d = conv(n[s], n[t], 3, hw)
        p, m, e = p + a, m + b, e + d
for nm, s, t, k, hw in path_list():
    if nm in ("p5", "p6"):  # FB also into SOM and VIP of the target
        for cls in ("SOM", "VIP"):
            a, b, d = conv(cin_of(s), ci(ch[t], frac[cls]), k, hw)
            p, m, e = p + a, m + b, e + d
report("d PV/SOM/VIP, 9 local paths k=3, FB into SOM and VIP", p, m, e)

tot_E = sum(ch.values())
tot_I = sum(ci(c, 0.25) for c in ch.values())
print(f"channels: E {tot_E}, I (c) {tot_I}; smallest I population: "
      f"{min(ci(c, 0.25) for c in ch.values())} channels")
