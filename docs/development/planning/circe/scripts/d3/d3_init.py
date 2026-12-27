"""Init check: per-step max rate and runaway fraction, forward only, 3 seeds."""
import sys, os, json, torch, logging, warnings
sys.path.insert(0, "/home/rg/01_PROJECTS/DynVision-circe")
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
torch.set_num_threads(int(os.environ.get("T", 4)))
import importlib.util
spec = importlib.util.spec_from_file_location("pilot", "/home/rg/01_PROJECTS/DynVision-circe/docs/development/planning/circe/scripts/pilot.py")
pilot = importlib.util.module_from_spec(spec); spec.loader.exec_module(pilot)
import argparse
CONFIGS = {
    "base": {}, "c": {"eimode": "c"}, "s2": {"supralin": 2},
    "s2all": {"supralin": 2, "taumode": "all"},
    "cs2": {"eimode": "c", "supralin": 2},
    "cs2all": {"eimode": "c", "supralin": 2, "taumode": "all"},
}
ds = pilot.make_loader(pilot.REPO / "data/raw/imagenette2-160", "val", 96, 16, 0, 1234).dataset
pick = torch.randperm(len(ds), generator=torch.Generator().manual_seed(1234))[:32]
x = torch.stack([ds[int(i)][0] for i in pick]) * float(os.environ.get('INSCALE', 1))
out = {}
for name in sys.argv[1:] or CONFIGS:
    for seed in (0, 1, 2):
        pilot.seed_everything(seed)
        args = argparse.Namespace(tsim=40.0, size=96)
        m = pilot.build_model(args, dict(CONFIGS[name]))
        m.eval()
        if os.environ.get("VOLT"):
            # Diagnostic: Euler on the pre-nonlinearity state (EulerStep's own state)
            for p in m.populations.values():
                if p.tstep is not None:
                    p.tstep.forward = (lambda x, h=None, f=p.tstep.forward: f(x, None))
        trace = []
        inner = m._forward
        def wrap(x=None, t=None, feedforward_only=False, store_responses=True):
            o, r = inner(x, t=t, feedforward_only=feedforward_only, store_responses=True)
            trace.append({k: v.detach() for k, v in r.items() if k in m.populations and v is not None})
            return o, r
        m._forward = wrap
        with torch.no_grad():
            m.forward(x.unsqueeze(1).expand(-1, m.n_timesteps, -1, -1, -1).contiguous())
        last = trace[-1]
        bad = {k: float((~torch.isfinite(v) | (v.abs() > 1e3)).float().mean()) for k, v in last.items()}
        mx = [max(float(v[torch.isfinite(v)].max()) if torch.isfinite(v).any() else float("inf") for v in s.values()) for s in trace]
        first = next((t for t, s in enumerate(trace) if any(float((~torch.isfinite(v) | (v.abs() > 1e3)).float().mean()) > 0 for v in s.values())), None)
        first_pop = {k: next((t for t, s in enumerate(trace) if float((~torch.isfinite(s[k]) | (s[k].abs() > 1e3)).float().mean()) > 0), None) for k in last}
        print("   first runaway step per population", {k: v for k, v in first_pop.items()}, flush=True)
        silent = {k: float((v == 0).float().mean()) for k, v in last.items()}
        out[f"{name}-s{seed}"] = dict(first_runaway_step=first, first_runaway_pop=first_pop, runaway_last=bad, silent_last=silent, max_per_step=mx,
                                     mean_last={k: float(v[torch.isfinite(v)].mean()) for k, v in last.items()})
        print(name, seed, "first runaway step", first, "max per step", ["%.2g" % v for v in mx[:12]], flush=True)
tag = ("volt-" if os.environ.get("VOLT") else "") + (f"in{os.environ['INSCALE']}-" if os.environ.get("INSCALE") else "") + ("-".join(sys.argv[1:]) or "all")
json.dump(out, open(f"/tmp/circe-D3/init-{tag}.json", "w"), indent=1)
