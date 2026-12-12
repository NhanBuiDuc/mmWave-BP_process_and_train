"""Verify the new end-to-end prediction (preprocessing -> feature_extraction -> ensemble) against the legacy deployed v8.2 (`Predictor82`).

The legacy numbers are the ones recorded in `verification/fixtures/<case>/` (produced by `Predictor82` on CPU from the same raw ADC):
raw network outputs per (reading, window, seed), member values and final SBP / DBP.  The new chain is run from the stored raw ADC
(`adc.npz`, identical bytes to `load_measurement`) through exactly the calls of `predict.main`:
    compute_range_grids -> build_readings -> extract_features -> load_ensemble -> run_networks -> combine_products
Cases: Bao 0-20 s, Bao 0-10 s, Phat 0-10 s.  Reference finals: Bao L10 108.014 / 74.082, L20 107.872 / 73.389, Phat L10 126.410 / 81.841.
`--real-session <dir>` additionally runs `predict.main` itself on a recording folder (slow NAS read) and compares the printed SBP / DBP
with the Bao L10 reference.
Usage:  CUDA_VISIBLE_DEVICES= nice -n 10 python verification/verify_predict.py [--cases bao_L10 ...] [--real-session <dir>]
"""
import argparse
import contextlib
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification" / "fixtures"))
import ensemble  # noqa: E402
import feature_extraction  # noqa: E402
import preprocessing  # noqa: E402
from load import load_case  # noqa: E402

REFERENCE = {"bao_L10": (108.014, 74.082), "bao_L20": (107.872, 73.389), "phat_L10": (126.410, 81.841)}
DURATION = {"bao_L10": 10, "bao_L20": 20, "phat_L10": 10}
TOL_RAW, TOL_FINAL = 1e-3, 5e-3          # mmHg (CPU float32; same arithmetic, different batching of the beat chunks / thread order)
results = []


def check(name, diff, tol):
    ok = bool(diff <= tol)
    results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: max abs diff {diff:.3e} (tol {tol:.0e})")


def run_case(case, members):
    duration = DURATION[case]
    c = load_case(case, adc=True)
    out, res = c["outputs"], c["result"]
    t0 = time.time()
    grids = preprocessing.compute_range_grids(c["adc"], threads=4)
    raw_readings, filled_readings = preprocessing.build_readings(grids, c["invalid"])
    features = feature_extraction.extract_features(raw_readings, filled_readings, c["invalid"], duration, device="cpu", num_threads=4)
    raw = ensemble.run_networks(features, duration, members, "cpu")
    result = ensemble.combine_products(raw, duration, members)
    print(f"\n{case}: new chain {time.time() - t0:.0f} s")
    # ---- intermediate: raw network outputs aggregated per network (legacy names in the fixture)
    tag = "RLA18A" if duration == 10 else "R20T18A"
    legacy_raw = {"g1": out["raw/G1"], "dbp_beat": out["raw/RBN16gB"], "sbp_beat": out[f"raw/{tag}"]}
    for name in ensemble.SBP_MAP_MEMBERS[duration]:
        legacy_raw[name] = out[f"raw/{name}"]
    for key, legacy in legacy_raw.items():
        assert raw[key].shape == legacy.shape, (key, raw[key].shape, legacy.shape)
        check(f"raw {key} {tuple(legacy.shape)}", float(np.abs(raw[key] - legacy).max()), TOL_RAW)
    # ---- member values
    legacy_members = {"A3": res["members"]["A3"], "sbp_beat": res["members"][tag], "g1": res["members"]["G1"], "dbp_beat": res["members"]["RBN16gB"]}
    for key, value in legacy_members.items():
        print(f"      member {key:9s} new {result['members'][key]:.5f}  legacy {value:.5f}")
        check(f"member {key}", abs(result["members"][key] - value), TOL_RAW)
    # ---- final
    print(f"      final SBP new {result['sbp']:.4f} legacy {res['sbp']:.4f} reference {REFERENCE[case][0]};  "
          f"DBP new {result['dbp']:.4f} legacy {res['dbp']:.4f} reference {REFERENCE[case][1]}")
    check("final SBP vs legacy", abs(result["sbp"] - res["sbp"]), TOL_FINAL)
    check("final DBP vs legacy", abs(result["dbp"] - res["dbp"]), TOL_FINAL)
    check("final SBP / DBP vs reference values (rounded to 3 decimals)",
          max(abs(round(result["sbp"], 3) - REFERENCE[case][0]), abs(round(result["dbp"], 3) - REFERENCE[case][1])), 1.5e-3)


def run_real(session_dir):
    import predict
    buffer = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buffer):
        result = predict.main(["--session-dir", session_dir, "--start-s", "0", "--duration", "10"])
    print(f"\npredict.main on {session_dir}: {time.time() - t0:.0f} s, printed:\n{buffer.getvalue().rstrip()}")
    check("predict.main SBP vs fixture Bao L10", abs(result["sbp"] - 108.0144), TOL_FINAL)
    check("predict.main DBP vs fixture Bao L10", abs(result["dbp"] - 74.0821), TOL_FINAL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["bao_L10", "bao_L20", "phat_L10"])
    ap.add_argument("--real-session")
    args = ap.parse_args()
    torch.set_num_threads(4)
    members = ensemble.load_ensemble(ROOT / "weights")
    for case in args.cases:
        run_case(case, members)
    if args.real_session:
        run_real(args.real_session)
    print("\nOVERALL:", "PASS" if all(results) else "FAIL", f"({sum(results)}/{len(results)} checks)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
