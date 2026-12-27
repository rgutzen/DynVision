"""D3 diagnostic: does a larger E-I loop gain decorrelate eimode=c at init?

Builds untrained ``eimode=c`` pilot models with ``CIRCE.EI_LOOP_GAIN`` set to
G (class attribute, read by the init), seeds 0-2, and reports for V2_L23 and
IT_L23 the readout measures of ``d3_readout.py`` (pr, pc1, corr, probe) on
the same val subset, plus the mean last-step rate and the largest response
over the trial. No training.

Usage: python d3_gain.py <out.json> [G ...]
"""

import json
import sys

import torch

import d3_readout as R

POPS = ["V1_L23", "V2_L23", "V4_L23", "IT_L23"]


def main(out_path, gains):
    torch.set_num_threads(8)
    args = R.pilot.build_parser().parse_args(["--out", "/tmp/circe-D3/unused.csv"])
    full = R.pilot.make_loader(R.REPO / args.data, "val", args.size, 32, 0, 0)
    subset = torch.utils.data.Subset(
        full.dataset, list(range(0, len(full.dataset), R.STEP))
    )
    loader = torch.utils.data.DataLoader(subset, batch_size=32, shuffle=False)
    cls = R.pilot.CIRCE
    results = {}
    for gain in gains:
        cls.EI_LOOP_GAIN = gain
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            model = R.pilot.build_model(args, {"eimode": "c"})
            peak = {"max": 0.0}
            inner = model._forward

            def wrapped(x=None, t=None, feedforward_only=False, store_responses=True):
                out, responses = inner(
                    x, t=t, feedforward_only=feedforward_only, store_responses=True
                )
                for name in model.populations:
                    h = responses.get(name)
                    if h is not None:
                        peak["max"] = max(peak["max"], float(h.abs().max()))
                return out, responses

            model._forward = wrapped
            feats, y = R.features(model, loader)
            key = f"G{gain:g}-s{seed}"
            results[key] = {p: R.measures(feats[p], y) for p in POPS}
            for p in POPS:
                results[key][p]["rate"] = float(feats[p].mean())
            results[key]["max_response"] = peak["max"]
            print(key, peak["max"], json.dumps(results[key]["IT_L23"]), flush=True)
    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    import logging
    import warnings

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("dynvision").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    main(sys.argv[1], [float(g) for g in sys.argv[2:]] or [1.0, 4.0, 16.0])
