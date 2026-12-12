"""Verify the six map-based networks of `models/` against the legacy `MapModel` (CPU, float32).

For every network:
  * parameter count per member (known: 29,748 x3, 107,402, 80,382, 98,210);
  * the saved weights load into the new class (strict) and the checkpoint stats are returned;
  * outputs on the same input tensors: new `predict_mmhg` (SBP members) / `embed` (DBP members) vs legacy `MapModel.head` / `embed`;
    plus new `forward` vs the legacy `net(x)` (head output in z-score units) for all six, and the 384 / 320 / 384-d embeddings.
Inputs: the legacy-built tensors of `verification/fixtures/<case>/model_inputs.npz` when present (keys `<member>/<tensor>`; see
fixtures/README.md), otherwise synthetic tensors of the exact legacy shape (the network maths does not depend on the data).
Usage:  PYTHONPATH=<legacy dir>:<mmwave_bp dir> python verification/verify_map_models.py [--synthetic]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LEGACY = Path("/home/buiducnhan/Project/mmWave/delivery/mmwave_bp_delivery/legacy")
sys.path[:0] = [str(ROOT), str(LEGACY)]
sys.path.insert(1, str(ROOT / "verification" / "fixtures"))

from models import (DbpLearnedBinSelectorCnn, DbpMultiStreamCnn, DbpSubBinAugmentedCnn, SbpMapCnnDistill,  # noqa: E402
                    SbpPrototypeMap, SbpPrototypeMapDistill)

torch.set_num_threads(4)
MEMBERS = {   # internal name -> (new class, parameters per member, embedding / head kind)
    "XSxikdO_sbp": (SbpMapCnnDistill, 29748, "sbp"),
    "PSxikdO_sbp": (SbpPrototypeMapDistill, 29748, "sbp"),
    "PSxi_sbp": (SbpPrototypeMap, 29748, "sbp"),
    "BSXaDHn_dbp": (DbpMultiStreamCnn, 107402, "dbp"),
    "NXa2n_dbp": (DbpLearnedBinSelectorCnn, 80382, "dbp"),
    "BSXaHA_dbp": (DbpSubBinAugmentedCnn, 98210, "dbp"),
}


def synthetic_input(name, n, shape, rng):
    x = np.clip(rng.standard_normal((n,) + tuple(shape)), -6, 6).astype(np.float32)
    if name == "NXa2n_dbp":                      # whole-region pack: chest fraction / index in the last two cells of channel 12
        x[:, 12, 0, -2] = rng.uniform(7, 12, n)
        x[:, 12, 0, -1] = np.round(rng.uniform(7, 12, n))
    return x


def fixture_inputs(name):
    from load import load_case
    out = []
    for case in ("bao_L20", "bao_L10", "phat_L10"):
        try:
            c = load_case(case, adc=False)
        except Exception:
            continue
        key = f"{name}/z"                       # legacy `MapModel.inputs` output = the network input cube
        if key in c["inputs"]:
            out.append((f"{case}:{key}", np.asarray(c["inputs"][key]).astype(np.float32)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=24)
    args = ap.parse_args()
    from fivemin.final_v8 import MapModel
    rng = np.random.default_rng(0)
    ok = True
    for name, (cls, n_params, kind) in MEMBERS.items():
        path = ROOT / "weights" / f"{name}.pt"
        new, stats = cls.from_checkpoint(path)
        per_member = sum(p.numel() for p in new.parameters()) // new.num_members
        legacy = MapModel(str(path), dev="cpu")
        shape = legacy.S["build_args"][3]
        if legacy.hp.get("lsel"):                # the selector network takes the whole search region (17 rows), not the 5 selected
            shape = (shape[0], int(legacy.hp["_ns"]), shape[2])
        cases = [] if args.synthetic else fixture_inputs(name)
        cases.append(("synthetic", synthetic_input(name, args.n, shape, rng)))
        print(f"== {name}: params/member {per_member} (expected {n_params}) stats {sorted(k for k, v in stats.items() if v is not None)[:6]}...")
        ok &= per_member == n_params
        for label, z in cases:
            vg = torch.as_tensor(np.asarray(legacy.L["vg"]), dtype=torch.long)
            xg = torch.tensor(z[:, None], dtype=torch.float32)[:, vg]                 # (n, G, C, K, F) as legacy
            with torch.no_grad():
                z_legacy = legacy.net(xg)                                              # z-scored head output (eval)
                z_new = new(xg)
            d_fwd = float((z_legacy - z_new).abs().max())
            if kind == "sbp":
                d_out = float(np.abs(legacy.head(z) - new.predict_mmhg(xg)).max())    # mmHg, member-wise (head + prototypes)
                what, ref = "head (mmHg)", legacy.head(z)
            else:
                e_legacy = legacy.embed(z)
                with torch.no_grad():
                    e_new = new.embed(xg).numpy()
                d_out = float(np.abs(e_legacy - e_new).max())
                what, ref = f"embedding {e_new.shape[-1]}-d", e_legacy
            print(f"   {label:40s} {what}: max|diff| {d_out:.3e} (output scale {np.abs(ref).max():.2f});  forward vs legacy net: {d_fwd:.3e}")
            ok &= d_out < 1e-4 and d_fwd < 1e-4
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
