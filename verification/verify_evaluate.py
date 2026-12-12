"""Verify evaluate.py and the read-out fitting functions of ensemble.py (CPU, numpy / scipy only, no legacy import).

  1. the 12 reported LOPO numbers (MAE of the v8.2 products, seeds 0-11 and fresh seeds 12-23) reproduced from the stored product CSVs
     (data/reference_predictions/v8.2_*_L*.csv); the product algebra q = cen + k (sum w p - cen) rebuilt from the member columns;
  2. choose_a3_weights on the stored member LOPO CSVs (data/reference_predictions/member_lopo/) -> the A3 weights of weights/stats.json;
  3. fit_g1_ridge on the stored in-sample embeddings (weights/*_z.npz) and the beat out-of-fold predictions -> weights/G1_ridge.npz
     (alpha, lambda per seed, mu, sd, w, b).  `--skip-fit` skips this (about 1-2 minutes).
Usage:  nice -n 10 python verification/verify_evaluate.py [--skip-fit]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ensemble  # noqa: E402
import evaluate  # noqa: E402

REF = ROOT / "data" / "reference_predictions"
# reported numbers: (target, L, batch) -> MAE
REPORTED = {("sbp", 10, "0-11"): 4.617, ("sbp", 20, "0-11"): 4.356, ("sbp", 30, "0-11"): 4.316,
            ("dbp", 10, "0-11"): 5.145, ("dbp", 20, "0-11"): 4.909, ("dbp", 30, "0-11"): 4.846,
            ("sbp", 10, "12-23"): 4.602, ("sbp", 20, "12-23"): 4.383, ("sbp", 30, "12-23"): 4.352,
            ("dbp", 10, "12-23"): 5.159, ("dbp", 20, "12-23"): 4.922, ("dbp", 30, "12-23"): 4.858}
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fit", action="store_true")
    args = ap.parse_args()

    print("1. reported MAE from the stored product CSVs (rounded to 3 decimals must equal the reported value)")
    scored = {(r["target"], r["duration_s"], r["seed_batch"]): r for r in evaluate.score_product_csvs(sorted(REF.glob("v8.2_*_L*.csv")))}
    for key, expected in REPORTED.items():
        r = scored[key]
        check(f"{key[0].upper()} {key[1]} s seeds {key[2]}", round(r["mae"], 3) == expected,
              f"MAE {r['mae']:.4f} (reported {expected}), ME {r['me']:+.2f}, SD {r['sd']:.2f}, -S {r['mae_without_samchen']:.3f}")
    worst = max(r["rebuild_max_dev"] for r in scored.values())
    check("product rebuilt from member columns equals the stored q", worst < 1e-9, f"(max |dev| {worst:.1e} mmHg)")

    print("2. choose_a3_weights on the stored member LOPO CSVs vs the A3 weights in weights/stats.json")
    stats = json.load(open(ROOT / "weights" / "stats.json"))
    member_dir = REF / "member_lopo"
    cases = {10: (("l30_XSxiQ_sbp.csv", "l30_PSxiQ_sbp.csv"), ensemble.READINGS_SBP_10S),
             20: (("l30_XSxi_sbp.csv", "l30_PSxi_sbp.csv"), ensemble.READINGS_SBP_MAPS_20S_30S),
             30: (("l30_XSxi_sbp.csv", "l30_PSxi_sbp.csv"), ensemble.READINGS_SBP_MAPS_20S_30S)}
    for duration, (files, readings) in cases.items():
        per_member = [evaluate.measurement_predictions(evaluate.read_csv_columns(member_dir / f), duration, readings) for f in files]
        persons, y, cen = per_member[0][0], per_member[0][3], per_member[0][4]
        assert all((m[0] == persons).all() and (m[1] == per_member[0][1]).all() for m in per_member)
        p = np.stack([m[2] for m in per_member], 1)
        w, crit, _ = ensemble.choose_a3_weights(p, y, cen, persons)
        expected = np.array(stats["a3"][str(duration)]["weights"])
        check(f"A3 weights {duration} s", np.abs(w - expected).max() < 1e-12,
              f"fitted {w.tolist()} stored {expected.tolist()}, criterion {crit:.6f} (stored {stats['a3'][str(duration)]['mean_abs_error_in_sample']:.6f})")

    if args.skip_fit:
        print("3. fit_g1_ridge skipped")
    else:
        print("3. fit_g1_ridge on the stored in-sample embeddings vs weights/G1_ridge.npz")
        blocks = [np.load(ROOT / "weights" / f"{b}_z.npz", allow_pickle=True) for b in ensemble.DBP_MAP_MEMBERS]
        z = np.concatenate([b["z_tr"] for b in blocks], -1)
        subjects = blocks[0]["subj_tr"]
        ridge = np.load(ROOT / "weights" / "G1_ridge.npz", allow_pickle=True)
        people = np.unique(subjects)
        assert (people == ridge["people"]).all()
        # beat out-of-fold target of every person from the stored member CSV (legacy `beat_oof`: mean over seeds, readings -1/0/1, windows)
        cols = evaluate.read_csv_columns(member_dir / "l30_RBNdm_dbp.csv")
        keep = np.isin(cols["go"], [-1, 0, 1])
        beat = np.array([cols["p"][keep & (cols["who"] == pp)].mean() for pp in people])
        check("beat out-of-fold per person equals the stored one", np.abs(beat - ridge["bb"]).max() < 1e-9, f"(max dev {np.abs(beat - ridge['bb']).max():.1e})")
        labels = ridge["y"]
        fit = ensemble.fit_g1_ridge(z, subjects, labels, beat, float(ridge["cen"]))
        check("alpha", fit["alpha"] == float(ridge["alpha"]), f"fitted {fit['alpha']} stored {float(ridge['alpha'])}")
        check("lambda per seed", np.array_equal(fit["lam"], ridge["lam"]), f"fitted {fit['lam'].tolist()}")
        for key in ("mu", "sd", "w", "b"):
            d = float(np.abs(fit[key] - ridge[key]).max())
            scale = float(np.abs(ridge[key]).max())
            check(f"ridge {key}", d <= 1e-8 * max(scale, 1.0), f"max |diff| {d:.2e} (max |value| {scale:.2e})")

    print("OVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)} checks)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
