"""Verify the nested read-out fitting and the held-out prediction path of the leave-one-person-out evaluation (CPU, no GPU training).

May import the legacy code (verification only):  PYTHONPATH=<legacy dir> python verification/verify_lopo.py [--folds bao chengchun ...]

  1. A3 weights of a fold: `train.fit_fold_a3` against the legacy `newn4/autow.inner_meas` + `choose` on identical (synthetic) leave-two-out tables
     (the stored legacy leave-two-out SBP files are not part of the delivery): weights and inner criterion must be equal for 10 / 20 / 30 s.
  2. G1 ridge of a fold: `ensemble.fit_g1_ridge` with the STORED leave-two-out beat predictions (`inner_RBNdmp_dbp.csv`, read through
     `train.beat_pair_predictions`) and the deployed in-sample embeddings of the other 14 people (not the embeddings of the fold's own networks,
     which were never stored): alpha / lambda against the stored per-fold choices (`ridge_n15G1_dbp.csv`).  Indication only (different embeddings).
  3. Held-out path: `train.predict_held_out` with the DEPLOYED weights (`weights/`, trained on all 15 people) on the stored features of Bao
     reproduces the deployed Bao values (L10 108.014 / 74.082, L20 107.872 / 73.389; the 10-s SBP uses 3 SBP map readings instead of 5: ~0.04 mmHg).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LEGACY = ROOT.parent / "mmwave_bp_delivery"
sys.path.insert(0, str(LEGACY / "legacy" / "runs_5min" / "newn4"))
import ensemble  # noqa: E402
import train  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def synthetic_inner(people, rng):
    """Leave-two-out SBP tables of two proxies in the stored format (who, other, go, seed, rseed, start, p, y)."""
    labels = {p: float(rng.integers(95, 150)) for p in people}
    starts = np.arange(0, 300, 10.0)
    tables = []
    for noise in (4.0, 6.0):
        rows = []
        for o in people:
            for i in people:
                if i == o:
                    continue
                n = 3 * 12 * len(starts)
                go, seed, start = np.repeat([0, -1, 1], 12 * len(starts)), np.tile(np.repeat(np.arange(12), len(starts)), 3), np.tile(starts, 36)
                bias = 0.3 * (labels[i] - 112) + rng.normal(0, noise)
                rows.append(pd.DataFrame(dict(who=i, other=o, go=go, seed=seed, rseed=seed, start=start, p=112 + bias + rng.normal(0, 3, n), y=labels[i])))
        tables.append(pd.concat(rows, ignore_index=True))
    return tables, labels


def check_a3():
    print("1. A3 weights of a fold: train.fit_fold_a3 vs legacy newn4/autow.choose on identical leave-two-out tables")
    import autow as legacy
    rng = np.random.default_rng(3)
    people = list(train.ALL_PEOPLE)
    tables, labels = synthetic_inner(people, rng)
    inner = dict(zip(("XSxi_sbp", "PSxi_sbp"), tables))
    for duration in (10, 20, 30):
        legacy_inner = []
        for table in tables:
            tmp = Path("/tmp") / "verify_lopo_inner.csv"
            table.to_csv(tmp, index=False)
            legacy_inner.append(legacy.inner_meas(tmp, duration))
        reference = legacy.choose(legacy_inner, people, labels, 1.1, [0.5, 0.5], 0.0125)
        worst_w, worst_c = 0.0, 0.0
        for outer in ("bao", "samchen", "yingli"):
            w, crit = train.fit_fold_a3(inner, outer, duration)
            worst_w = max(worst_w, float(np.abs(w - reference[outer][0]).max()))
            worst_c = max(worst_c, abs(crit - reference[outer][1]))
        check(f"A3 {duration} s (3 folds)", worst_w < 1e-12 and worst_c < 1e-9, f"max |dw| {worst_w:.1e}, max |d criterion| {worst_c:.1e}")


def check_g1(folds):
    print("2. G1 ridge of a fold with the stored leave-two-out beat predictions + deployed embeddings of the other 14 people")
    inner = pd.read_csv(ROOT / ".." / "mmwave_bp_delivery" / "configs" / "lopo_oof" / "newloss" / "inner_RBNdmp_dbp.csv")
    stored = pd.read_csv(ROOT / ".." / "mmwave_bp_delivery" / "configs" / "lopo_oof" / "newn15" / "ridge_n15G1_dbp.csv")
    block = train.load_embedding_blocks(ROOT / "weights")
    for outer in folds:
        keep = block["subjects"] != outer
        z, subjects = block["z_tr"][keep], block["subjects"][keep]
        people = np.unique(subjects)
        labels = block["labels"][np.isin(np.unique(block["subjects"]), people)]
        beat = train.beat_pair_predictions(inner, outer)
        fit = ensemble.fit_g1_ridge(z, subjects, labels, np.array([beat[p] for p in people]), float(labels.mean()))
        s = stored[stored.who == outer]
        print(f"     {outer}: fitted alpha {fit['alpha']} lambda {sorted(set(fit['lam'].tolist()))}  stored alpha {sorted(set(s.alpha))} lambda {sorted(set(s.lam))}", flush=True)
        check(f"G1 alpha {outer}", fit["alpha"] in set(s.alpha), "(embeddings of the deployed networks, not of the fold's own: indication)")


def check_held_out():
    print("3. predict_held_out with the deployed weights on the stored features of Bao")
    rows = train.predict_held_out(ROOT / "weights", "bao", "/home/buiducnhan/Project/mmWave/5min", (10, 20), "cpu")
    expected = {(10, "sbp"): 108.014, (10, "dbp"): 74.082, (20, "sbp"): 107.872, (20, "dbp"): 73.389}
    for (duration, target), value in expected.items():
        r = next(r for r in rows if r["duration_s"] == duration and r["target"] == target and r["start_s"] == 0.0)
        check(f"Bao {duration} s {target.upper()}", abs(r["q"] - value) < (0.06 if (duration, target) == (10, "sbp") else 0.005), f"{r['q']:.4f} (deployed {value})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=["bao", "samchen", "phuc"])
    ap.add_argument("--skip", nargs="*", default=[], choices=("a3", "g1", "heldout"))
    args = ap.parse_args()
    if "a3" not in args.skip:
        check_a3()
    if "g1" not in args.skip:
        check_g1(args.folds)
    if "heldout" not in args.skip:
        check_held_out()
    print("OVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)} checks)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
