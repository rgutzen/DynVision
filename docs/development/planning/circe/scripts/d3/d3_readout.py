"""D3 diagnostic: how separable and how redundant are the readout features?

For each saved model (and an untrained model per design and seed), runs a
fixed subset of the ImageNette-160 val split (every 8th image of the sorted
folder, so all 10 classes, ~491 images) through the pilot's own trial
(``pilot.forward_loss``) and keeps the response of each listed population at
the last step, averaged over space (what the classifier reads for IT_L23).

Per population and model it reports:
- ``pr``: participation ratio of the image-by-channel covariance,
  (sum lambda)^2 / sum lambda^2, an effective number of feature dimensions;
- ``pc1``: the share of variance along the first principal component;
- ``corr``: mean absolute pairwise correlation between channels;
- ``probe``: 5-fold cross-validated accuracy of a logistic regression on the
  standardized features (chance 0.10).

Usage: python d3_readout.py <out.json>
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path.home() / "01_PROJECTS/DynVision-circe"
spec = importlib.util.spec_from_file_location(
    "pilot", REPO / "docs/development/planning/circe/scripts/pilot.py"
)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)

POPS = ["V1_L23", "V2_L23", "V4_L23", "IT_L23"]
RUNS = {
    "base": Path("/tmp/circe-N4/runs"),
    "c": Path("/tmp/circe-D3/runs"),
}
STEP = 8


def features(model, loader):
    """Space-averaged last-step response per population: (images, channels)."""
    last = {}
    inner = model._forward

    def wrapped(x=None, t=None, feedforward_only=False, store_responses=True):
        out, responses = inner(
            x, t=t, feedforward_only=feedforward_only, store_responses=True
        )
        for p in POPS:
            if responses.get(p) is not None:
                last[p] = responses[p].detach()
        return out, responses

    model._forward = wrapped
    model.eval()
    feats = {p: [] for p in POPS}
    labels = []
    with torch.no_grad():
        for x, y in loader:
            pilot.forward_loss(model, x, y)
            for p in POPS:
                feats[p].append(last[p].mean(dim=(-2, -1)).double().numpy())
            labels.append(y.numpy())
    model._forward = inner
    return {p: np.concatenate(v) for p, v in feats.items()}, np.concatenate(labels)


def measures(f, y):
    f = np.where(np.isfinite(f), f, 0.0)
    cov = np.cov(f, rowvar=False)
    lam = np.clip(np.linalg.eigvalsh(cov), 0, None)
    total = lam.sum()
    std = f.std(axis=0)
    alive = std > 1e-12
    if alive.sum() > 1:
        c = np.corrcoef(f[:, alive], rowvar=False)
        iu = np.triu_indices_from(c, k=1)
        corr = float(np.abs(c[iu]).mean())
    else:
        corr = float("nan")
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    acc = cross_val_score(probe, f[:, alive] if alive.any() else f, y, cv=5).mean()
    return dict(
        pr=float(total**2 / (lam**2).sum()) if total > 0 else float("nan"),
        pc1=float(lam.max() / total) if total > 0 else float("nan"),
        corr=corr,
        probe=float(acc),
        n_alive=int(alive.sum()),
        n_channels=int(f.shape[1]),
    )


def main(out_path):
    torch.set_num_threads(8)
    args = pilot.build_parser().parse_args(["--out", "/tmp/circe-D3/unused.csv"])
    full = pilot.make_loader(REPO / args.data, "val", args.size, 32, 0, 0)
    dataset = full.dataset
    subset = torch.utils.data.Subset(dataset, list(range(0, len(dataset), STEP)))
    loader = torch.utils.data.DataLoader(subset, batch_size=32, shuffle=False)
    results = {}
    for design, folder in RUNS.items():
        for seed in (0, 1, 2):
            stem = folder / f"{design}-s{seed}"
            summary = json.load(open(stem.with_suffix(".json")))
            for state in ("init", "trained"):
                torch.manual_seed(seed)
                model = pilot.build_model(args, summary["model_options"])
                if state == "trained":
                    model.load_state_dict(
                        torch.load(stem.with_suffix(".pt"), map_location="cpu")
                    )
                feats, y = features(model, loader)
                key = f"{design}-s{seed}-{state}"
                results[key] = {p: measures(feats[p], y) for p in POPS}
                print(key, json.dumps(results[key]["IT_L23"]), flush=True)
    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    import logging
    import warnings

    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("dynvision").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")
    main(sys.argv[1])
