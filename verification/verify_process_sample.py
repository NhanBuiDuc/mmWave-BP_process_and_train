"""Verify process_sample.py on a real session (default: 5min/20261105_Bao_lan1, start 0, duration 10).

    python verification/verify_process_sample.py [--session-dir <folder>] [--out-dir outputs/process_sample_test]

1. every step (1, 2, 3, 4a, 4b, 4c, 4d, 5) runs in its OWN fresh process on the original session folder (timings per step);
2. `--all` runs on a folder that holds only symlinks to adc_data.bin, frame_clock.csv, steps.csv (NO label file) -> proves the
   label file is not needed; the code is also searched for the file name;
3. the two work directories are compared (all arrays must be identical);
4. the step-5 model inputs (and, for information, the steps 1-4 files) are compared with fixtures/bao_L10 (max abs difference, expected 0);
5. `extract_features` run directly on the step-3 readings is compared with the assembled features.npz of step 4d;
6. an over-long request (start beyond the recording) must fail with the clear error message.
Prints PASS / FAIL per check.  Only valid for the fixture case (Bao, start 0, 10 s) in the fixture comparison; other sessions skip it.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE))
sys.path.insert(0, str(HERE / "fixtures"))
from load import load_case                                    # noqa: E402
import feature_extraction as fe                               # noqa: E402
import preprocessing as pre                                   # noqa: E402

DEFAULT_SESSION = "/home/buiducnhan/Project/mmWave/5min/20261105_Bao_lan1"
STEPS = ("1", "2", "3", "4a", "4b", "4c", "4d", "5")
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


def run(args):
    """Run process_sample.py in a fresh process; returns (seconds, return code, output)."""
    t0 = time.time()
    p = subprocess.run([sys.executable, str(PACKAGE / "process_sample.py")] + args, capture_output=True, text=True, cwd=str(PACKAGE))
    return time.time() - t0, p.returncode, p.stdout + p.stderr


def maxdiff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.dtype == bool or b.dtype == bool:
        return float((a != b).sum())
    return float(np.abs(a.astype(np.complex128) - b.astype(np.complex128)).max()) if a.size else 0.0


def compare_dirs(dir_a, dir_b, names):
    worst = 0.0
    for name in names:
        za, zb = np.load(dir_a / f"{name}.npz"), np.load(dir_b / f"{name}.npz")
        assert sorted(za.files) == sorted(zb.files), f"{name}: different keys"
        for key in za.files:
            if za[key].dtype.kind in "US":
                continue
            worst = max(worst, maxdiff(za[key], zb[key]))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", default=DEFAULT_SESSION)
    ap.add_argument("--out-dir", default=str(PACKAGE / "outputs" / "process_sample_test"))
    args = ap.parse_args()
    session = Path(args.session_dir)
    out = Path(args.out_dir)
    dir_steps, dir_all, dir_link = out / "steps_separate", out / "all_no_label_file", out / "session_links_without_labels"
    common = ["--start-s", "0", "--duration", "10"]

    # ---- 1. every step in a fresh process on the original session folder
    timings = {}
    for step in STEPS:
        extra = ["--session-dir", str(session)] + common if step == "1" else []
        seconds, rc, text = run(extra + ["--work-dir", str(dir_steps), "--step", step])
        timings[step] = seconds
        check(f"step {step} runs in a fresh process", rc == 0, f"({seconds:.1f} s)")
        if rc != 0:
            print(text)
            sys.exit(1)
    (out / "steps_separate.log").write_text("\n".join(f"step {s}: {t:.1f} s" for s, t in timings.items()) + "\n")

    # ---- 2. --all on a folder without the label file (symlinks only: no 6 GB copy)
    dir_link.mkdir(parents=True, exist_ok=True)
    for name in ("adc_data.bin", "frame_clock.csv", "steps.csv"):
        link = dir_link / name
        if not link.exists():
            link.symlink_to((session / name).resolve())
    check("link folder has no label file", not (dir_link / "bp_readings.csv").exists())
    seconds, rc, text = run(["--session-dir", str(dir_link)] + common + ["--work-dir", str(dir_all), "--all"])
    (out / "all_no_label_file.log").write_text(text)
    check("--all on a folder without the label file", rc == 0, f"({seconds:.1f} s)")
    if rc != 0:
        print(text)
        sys.exit(1)
    source = (PACKAGE / "process_sample.py").read_text()
    check("process_sample.py never mentions the label file name", "bp_readings.csv" not in source)

    # ---- 3. separate steps == --all
    diff = compare_dirs(dir_steps, dir_all, ["load", "grids", "readings", "maps", "chest_crop", "tokens", "features", "model_inputs"])
    check("separate steps equal --all (all arrays)", diff == 0, f"max abs diff {diff}")

    # ---- 4. fixtures (only for Bao, start 0, 10 s)
    if session.name == "20261105_Bao_lan1":
        case = load_case("bao_L10")
        z = np.load(dir_steps / "load.npz")
        check("step 1 adc vs fixture", maxdiff(z["adc"], case["adc"]) == 0, f"max abs diff {maxdiff(z['adc'], case['adc'])}")
        check("step 1 invalid vs fixture", maxdiff(z["invalid"], case["invalid"]) == 0)
        z = np.load(dir_steps / "grids.npz")
        d = max(maxdiff(z[k], case[k]) for k in ("grid512", "grid1024", "grid2048"))
        check("step 2 grids vs fixture", d == 0, f"max abs diff {d}")
        z = np.load(dir_steps / "readings.npz")
        d = max(max(maxdiff(z[f"raw/{g}"], case["raw_readings"][g]), maxdiff(z[f"filled/{g}"], case["filled_readings"][g]))
                for g in pre.C.READING_IDS)
        check("step 3 readings vs fixture", d == 0, f"max abs diff {d}")
        z = np.load(dir_steps / "features.npz")
        fx = case["features"]
        d_tok, d_map = 0.0, 0.0
        for key in z.files:
            if key in fx and z[key].dtype.kind not in "US":
                if "/m40" in key or key.startswith("sbp/"):
                    d_map = max(d_map, maxdiff(z[key], fx[key]))
                else:
                    d_tok = max(d_tok, maxdiff(z[key], fx[key]))
        print(f"INFO  step 4d features vs fixture: max abs diff {d_tok} (all but m40 / sbp map), m40 and sbp map {d_map} "
              f"(research code agrees to <= 5e-7 / 3e-5, see KNOWN_ISSUES)")
        z = np.load(dir_steps / "model_inputs.npz")
        worst, n_compared = 0.0, 0
        for key in z.files:
            tail = key.split("/")[-1]
            parts = key.split("/")
            if tail in ("z", "idx", "cf") and key in case["inputs"]:
                fixture_key = key
            elif len(parts) == 3 and parts[2] in ("W", "m", "tk", "rr", "T") and parts[1].lstrip("-").isdigit():
                member, go, name = parts
                readings = pre.C.READING_IDS if member == "RBNdm_dbp" else fe.READINGS_5
                ctx = "plain" if member == "RBNdm_dbp" else "tta"
                fixture_key = f"{member}/{ctx}/{readings.index(int(go))}/{name}"
            else:
                continue
            d = maxdiff(z[key], case["inputs"][fixture_key])
            worst, n_compared = max(worst, d), n_compared + 1
            if d != 0:
                print(f"      differs: {key} vs {fixture_key}: {d}")
        check("step 5 model inputs vs fixture bao_L10", n_compared > 0 and worst == 0, f"({n_compared} arrays compared, max abs diff {worst})")
        np.testing.assert_array_equal(z["XSxikdO_sbp/readings"], np.array(fe.READINGS_5))

    # ---- 5. extract_features directly on the step-3 readings
    z = np.load(dir_steps / "readings.npz")
    raw = {g: z[f"raw/{g}"] for g in pre.C.READING_IDS}
    filled = {g: z[f"filled/{g}"] for g in pre.C.READING_IDS}
    direct = fe.extract_features(raw, filled, z["invalid"], 10)
    zf = np.load(dir_steps / "features.npz")
    worst = 0.0
    count = 0
    for group in ("dbp", "grp", "tok10"):
        for go, entry in direct[group].items():
            for name, value in entry.items():
                worst = max(worst, maxdiff(zf[f"{group}/{go}/{name}"], np.asarray(value)))
                count += 1
    for go, value in direct["sbp"].items():
        worst = max(worst, maxdiff(zf[f"sbp/{go}"], value))
        count += 1
    check("assembled features (4a-4d) equal extract_features on the same readings", worst == 0, f"({count} arrays, max abs diff {worst})")

    # ---- 6. too-short sample -> clear error
    _, rc, text = run(["--session-dir", str(session), "--start-s", "100000", "--duration", "10", "--work-dir", str(out / "too_short"), "--step", "1"])
    check("start beyond the recording gives a clear error", rc != 0 and "too short" in text, f"({text.strip().splitlines()[-1][:90]})")

    print(f"\nALL PASS {sum(results)}/{len(results)}" if all(results) else f"\nFAILED {len(results) - sum(results)} of {len(results)}")
    print("timing per step (s): " + ", ".join(f"{s} {t:.1f}" for s, t in timings.items()))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
