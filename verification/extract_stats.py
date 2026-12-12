"""Build `weights/stats.json`: every constant that inference needs and that the legacy code got from labels or from the `.pt` `loc`.

Run (this script, and only this one, may read the Omron labels, through legacy `fivemin.io.labels`; inference never does):

    PYTHONPATH=<legacy dir> python verification/extract_stats.py            # writes weights/stats.json
    PYTHONPATH=<legacy dir> python verification/extract_stats.py --check    # only re-checks the existing file

Content of stats.json
  centre            {"sbp", "dbp"}: mean Omron label of the 15 training people = the centre `cen` of the product formulas.
                    Checked here against the labels (|difference| < 1e-9) and against the `cen` stored in every checkpoint.
  members[name]     per network: centre, label_mean `ym`, label_std `ys` (2,), output_column, seeds (copied from the checkpoint;
                    the networks also return them from `from_checkpoint`, so this block is a cross-check and a human-readable record)
  map_input[name]   for the 6 map networks: the `MapInputConstants` of `feature_extraction` (crop rule, standardisation mean / SD,
                    extra-stream statistics, selector feature statistics) cut out of the checkpoint `loc`.  Arrays are stored as
                    {"dtype", "shape", "data"}; float32 round-trips exactly through JSON.
  a3                {"10": {...}, "20": {...}, "30": {...}}: members and weights of the A3 map combination (legacy choices_v82.json)
  g1                alpha, per-seed ridge penalty `lam` (12), centre, the 3 blocks and their embedding widths.  The arrays
                    mu / sd / w (12 x 1088) and b (12) stay in weights/G1_ridge.npz (legacy file, unchanged).
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEGACY_CONFIGS = ROOT.parent / "mmwave_bp_delivery" / "configs"

import feature_extraction as FE  # noqa: E402
from models.layers import read_checkpoint  # noqa: E402

MAP_MEMBERS = ("XSxikdO_sbp", "PSxikdO_sbp", "PSxi_sbp", "BSXaDHn_dbp", "NXa2n_dbp", "BSXaHA_dbp")
BEAT_MEMBERS = ("RBSt_Laug_sbp", "RBS20t_sbp", "RBNdm_dbp")
TARGET = {"XSxikdO_sbp": "sbp", "PSxikdO_sbp": "sbp", "PSxi_sbp": "sbp", "RBSt_Laug_sbp": "sbp", "RBS20t_sbp": "sbp",
          "BSXaDHn_dbp": "dbp", "NXa2n_dbp": "dbp", "BSXaHA_dbp": "dbp", "RBNdm_dbp": "dbp"}


def encode(value):
    """numpy array -> {"dtype", "shape", "data"}; other values unchanged (tuples become lists)."""
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape), "data": value.reshape(-1).tolist()}
    if isinstance(value, (tuple, list)):
        return list(value)
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def as_float(x):
    return np.asarray(x.cpu().numpy() if isinstance(x, torch.Tensor) else x, np.float64)


def omron_centres(people):
    """Mean Omron SBP / DBP of the given people (one label per person = mean of the two readings; legacy `fivemin.io.labels`)."""
    from fivemin import io
    table = io.labels()
    table = table[table.complete].groupby("subject")[["sbp", "dbp"]].first()
    return {t: float(table.loc[sorted(people), t].mean()) for t in ("sbp", "dbp")}


def build(weights_dir):
    ckpts = {name: read_checkpoint(weights_dir / f"{name}.pt") for name in MAP_MEMBERS + BEAT_MEMBERS}
    people = sorted(ckpts["RBNdm_dbp"]["people"])
    centre = omron_centres(people)
    members, map_input = {}, {}
    for name, c in ckpts.items():
        assert sorted(c["people"]) == people, name
        assert abs(c["cen"] - centre[TARGET[name]]) < 1e-9, (name, c["cen"], centre[TARGET[name]])
        members[name] = dict(centre=float(c["cen"]), label_mean=as_float(c["loc"]["ym"]).tolist(), label_std=as_float(c["loc"]["ys"]).tolist(),
                             output_column=int(c["col"]), seeds=[int(s) for s in c["seeds"]], target=TARGET[name])
        if name in MAP_MEMBERS:
            consts = FE.MapInputConstants.from_checkpoint_loc(c["loc"])
            map_input[name] = {f.name: encode(getattr(consts, f.name)) for f in dataclasses.fields(consts)}
    ridge = np.load(weights_dir / "G1_ridge.npz", allow_pickle=True)
    assert abs(float(ridge["cen"]) - centre["dbp"]) < 1e-9
    g1 = dict(alpha=float(ridge["alpha"]), lam=ridge["lam"].tolist(), centre=float(ridge["cen"]), blocks=[str(b) for b in ridge["blocks"]],
              dims=[int(d) for d in ridge["dims"]], arrays_file="G1_ridge.npz")
    choices = json.load(open(LEGACY_CONFIGS / "choices_v82.json"))
    a3 = {L: dict(members=choices[f"a3_{L}"]["members"], weights=choices[f"a3_{L}"]["w"], mean_abs_error_in_sample=choices[f"a3_{L}"]["crit"])
          for L in ("10", "20", "30")}
    return dict(version="v8.2", centre=centre, training_people=people, members=members, map_input=map_input, a3=a3, g1=g1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default=str(ROOT / "weights"))
    ap.add_argument("--check", action="store_true", help="only compare the existing stats.json with a fresh extraction")
    a = ap.parse_args()
    wd = Path(a.weights_dir)
    stats = build(wd)
    print("centre from the Omron labels of the 15 training people: SBP %.6f  DBP %.6f (equal to every checkpoint's cen: checked)"
          % (stats["centre"]["sbp"], stats["centre"]["dbp"]))
    out = wd / "stats.json"
    if a.check:
        old = json.load(open(out))
        ok = json.dumps(old, sort_keys=True) == json.dumps(stats, sort_keys=True)
        print("PASS" if ok else "FAIL", "(existing stats.json equals a fresh extraction)")
        return 0 if ok else 1
    with open(out, "w") as f:
        json.dump(stats, f)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
