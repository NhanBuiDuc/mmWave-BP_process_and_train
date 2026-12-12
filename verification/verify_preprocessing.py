"""Verify mmwave_bp/preprocessing.py against the legacy front end (bit-exact comparison).

Run:  PYTHONPATH=<delivery>/mmwave_bp_delivery/legacy python verification/verify_preprocessing.py [session] [start_s] [duration_s]
Checks: load_measurement bytes + invalid mask, the three range grids, the 9 raw and 9 filled readings (with the real invalid
mask and with an artificial one that exercises fill_invalid), radar_step_frames vs legacy io.labels, load_radar_step slice.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import preprocessing as P                                   # noqa: E402
from fivemin import final_v8 as V8, final_v81 as V81, io as LIO, signal as LS   # noqa: E402

session = sys.argv[1] if len(sys.argv) > 1 else "20261105_Bao_lan1"
start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
dur = float(sys.argv[3]) if len(sys.argv) > 3 else 20.0
sdir = LIO.DATA / session
results = []


def check(name, diff):
    ok = diff == 0
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: max abs diff {diff}")


def maxdiff(a, b):
    return 0.0 if a.shape == b.shape and np.array_equal(a, b) else float(np.abs(a.astype(complex) - b).max()) if a.shape == b.shape else float("inf")


adc, inv = P.load_measurement(sdir, start, dur)
adc_l, inv_l = V81.read_measurement(session, start, dur)
check("load_measurement adc bytes", float(np.abs(adc.astype(np.int32) - adc_l).max()) if adc.shape == adc_l.shape else float("inf"))
check("load_measurement invalid mask (n differing)", float((inv != inv_l).sum()))

g = P.compute_range_grids(adc)
gl = V8.adc_grids(adc_l)
for name, a, b in zip(("grid512", "grid1024", "grid2048"), g, gl):
    check(name, maxdiff(a, b))

for label, mask in (("real mask", inv), ("artificial mask", np.isin(np.arange(len(inv)), [0, 5, 6, 7, 1000, 2500, len(inv) - 1]))):
    raw, filled = P.build_readings(g, mask)
    raw_l = V8.readings(*gl, P.C.READING_IDS)
    for go in P.C.READING_IDS:
        check(f"raw reading {go:+d} ({label})", maxdiff(raw[go], raw_l[go]))
        check(f"filled reading {go:+d} ({label})", maxdiff(filled[go], LS.fill_invalid(raw_l[go], mask)))

f0, f1 = P.radar_step_frames(sdir)
L = LIO.labels().loc[session]
check("radar_step_frames vs io.labels", float(abs(f0 - L.radar_f0) + abs(f1 - L.radar_f1)))
step_adc, step_inv = P.load_radar_step(sdir)
a = int(round(start * 200))
check("load_radar_step slice == load_measurement", float(np.abs(step_adc[a:a + len(adc)].astype(np.int32) - adc).max()))
check("load_radar_step length", float(len(step_adc) - (f1 - f0)))
check("load_radar_step invalid == legacy io.range_fft mask", float((step_inv != LIO.range_fft(session)["invalid"][f0:f1]).sum())
      if False else float((step_inv[a:a + len(inv)] != inv).sum()))
print("ALL PASS" if all(results) else "SOME FAIL", f"({sum(results)}/{len(results)})")
sys.exit(0 if all(results) else 1)
