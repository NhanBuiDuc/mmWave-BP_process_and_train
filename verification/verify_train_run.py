"""Short real trainings against the stored deployed fits.

    python verification/verify_train_run.py --data <5min> --features data/features --device cuda:6 --member dbp-beat-transformer-wasserstein
    python verification/verify_train_run.py ... --member sbp-map-cnn-distill

Beat network (RBNdm): the legacy retraining on an RTX 3090 was bit-identical to the stored weights, so the checkpoint state and `_fit.csv` of the new
training are compared with `weights/RBNdm_dbp.pt` / `_fit.csv` (max abs difference; 0 expected only if the feature files hold exactly the
legacy tokens, see verify_train_data.py).  Map network: not bit-reproducible on GPU, compared statistically (ensemble-mean difference to the stored fit).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dataset as ds  # noqa: E402
import train  # noqa: E402
from config import RECIPES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--features", default=str(ROOT / "data" / "features"))
    p.add_argument("--device", required=True)
    p.add_argument("--member", default="dbp-beat-transformer-wasserstein")
    p.add_argument("--out", default=str(ROOT / "outputs" / "verify_train"))
    a = p.parse_args()
    store, labels = ds.FeatureStore(a.features), ds.read_labels(a.data)
    recipe = RECIPES[a.member]
    fit = train.train_network(a.member, store, labels, None, train.resolve_device(a.device), log=lambda s: print(s, flush=True))
    train.save_fit(fit, Path(a.out))
    name = recipe.internal_name
    stored = pd.read_csv(ROOT / "weights" / f"{name}_fit.csv")
    new = fit.check_table.copy()
    keys = ["session", "start", "go"]
    stored["go"], new["go"] = stored.go.astype(int), new.go.astype(int)
    m = new.merge(stored, on=keys, suffixes=("_new", "_old"))
    cols = [f"p{i}" for i in range(12)]
    d = np.abs(m[[c + "_new" for c in cols]].to_numpy() - m[[c + "_old" for c in cols]].to_numpy())
    mean_d = np.abs(m[[c + "_new" for c in cols]].mean(1) - m[[c + "_old" for c in cols]].mean(1))
    print(f"{len(m)}/{len(stored)} check rows matched; per-member max abs diff {d.max():.4g} mmHg, mean {d.mean():.4g}; "
          f"ensemble-mean diff: max {mean_d.max():.4g}, mean {mean_d.mean():.4g} mmHg")
    old = torch.load(ROOT / "weights" / f"{name}.pt", map_location="cpu", weights_only=False)
    new_state = fit.checkpoint["state"]
    worst = max(float((new_state[k].float() - old["state"][k].float()).abs().max()) for k in old["state"])
    print(f"state dict: {len(new_state)} tensors (stored {len(old['state'])}), same keys {set(new_state) == set(old['state'])}, max abs weight diff {worst:.4g}")
    print(f"cen new {fit.checkpoint['cen']:.6f} stored {old['cen']:.6f}")
    print("PASS (bit-exact)" if worst == 0 and d.max() == 0 else "not bit-exact (see numbers)")


if __name__ == "__main__":
    main()
