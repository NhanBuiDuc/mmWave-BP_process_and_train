"""Verify preprocessing_steps.py (the 23 preprocessing steps and `run_preprocessing`) on the real Bao session.

    python verification/verify_preprocessing_steps.py [--session-dir <folder>] [--work-dir outputs/steps_test] [--skip-training] [--skip-20s]

Checks (PASS / FAIL with the max abs difference; 0 is expected where the code is the same):
 A. MEASUREMENT mode, start 0 s, 10 s: `run_preprocessing` on the session vs `fixtures/bao_L10`: raw frames, grids, every map / stream
    (m40, bsm, xr, xra, hf, xr_rx, xra_rx, sbp_c40), every beat-token array, and the beat-network inputs (steps 20 / 23 vs the stored
    model inputs).  Also: block10 of step 20 == the first rows of the slots of step 23.
 B. MEASUREMENT mode, 20 s: tokens of 20 s and the maps vs `fixtures/bao_L20`.
 C. WHOLE-STEP (training) mode on the first `--max-seconds` (default 30) of the radar step vs the windows of the existing training feature file
    `data/features/<session>.npz` (keys maps/<go>/<name>, tok10/..., tok20/..., start_s/...) and `loops_<session>.npz` (loop10/W).
 D. Running steps SEPARATELY: steps 1 2 3 in one process (saved), steps 5 8 11 in a NEW process from the saved results; they must equal the
    steps 5, 8, 11 of the all-in-one run of check A (saved with `save_results`).  A step run without its input must fail with the message
    naming the step to run first.
The shared disk is slow for the 5-minute file: run in the background with  CUDA_VISIBLE_DEVICES="" nice -n 10 python ...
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
import preprocessing_steps as ps                              # noqa: E402

DEFAULT_SESSION = "/home/buiducnhan/Project/mmWave/5min/20261105_Bao_lan1"
results_ok = []


def check(name, ok, detail=""):
    results_ok.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}", flush=True)


def maxdiff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.dtype == bool or b.dtype == bool:
        return float((a != b).sum())
    return float(np.abs(a.astype(np.complex128) - b.astype(np.complex128)).max()) if a.size else 0.0


def merged_maps(results):
    """{go: {name: array}} from the map steps 05, 06, 08, 09, 13, 14 (readings 0, -1, 1) and 15, 16, 17 (fine readings), picked step by step."""
    out = {}
    for name in ("selection-maps", "bsm-stream", "coherence-streams", "coherence-streams-b", "channel-grouped-streams", "high-frequency-stream",
                 "fine-readings-dbp", "fine-readings-sbp", "fine-readings-grouped"):
        for go, entry in (results.get(name) or {}).get("maps", {}).items():
            out.setdefault(go, {}).update(entry)
    return out


def merged_tokens(results, key):
    out = dict((results.get("beat-tokens") or {}).get(key, {}))
    out.update((results.get("beat-tokens-fine") or {}).get(key, {}))
    return out


def compare_features(results, fixture, label, duration):
    """The step outputs vs the flat feature dict of a fixture (keys dbp/<go>/<name>, grp/..., sbp/<go>, tok10/..., tok20/...)."""
    maps, worst, count, per_group = merged_maps(results), {}, 0, {}
    for go, entry in maps.items():
        for name, value in entry.items():
            if name == "chest":
                continue                                       # not in the fixture feature dict
            key = {"xr_rx": f"grp/{go}/xr_rx", "xra_rx": f"grp/{go}/xra_rx", "sbp_c40": f"sbp/{go}"}.get(name, f"dbp/{go}/{name}")
            if key not in fixture:
                check(f"{label}: fixture has {key}", False)
                continue
            group = "sbp map" if name == "sbp_c40" else name
            per_group[group] = max(per_group.get(group, 0.0), maxdiff(value, fixture[key]))
            count += 1
    for window_s in (10, 20):
        for go, entry in merged_tokens(results, f"tok{window_s}").items():
            for name, value in entry.items():
                key = f"tok{window_s}/{go}/{name}"
                if key not in fixture:
                    check(f"{label}: fixture has {key}", False)
                    continue
                per_group[f"tok{window_s}"] = max(per_group.get(f"tok{window_s}", 0.0), maxdiff(value, fixture[key]))
                count += 1
    for group, diff in per_group.items():
        check(f"{label}: {group} equal to fixture", diff == 0, f"max abs diff {diff}")
    expected = {"m40", "bsm", "xr", "xra", "hf", "xr_rx", "xra_rx", "sbp map", "tok10"} | ({"tok20"} if duration >= 20 else set())
    check(f"{label}: all feature groups present", expected <= set(per_group), f"({count} arrays compared; groups {sorted(per_group)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-dir", default=DEFAULT_SESSION)
    ap.add_argument("--work-dir", default=str(PACKAGE / "outputs" / "steps_test"))
    ap.add_argument("--max-seconds", type=float, default=30.0, help="length of the training-mode slice (check C)")
    ap.add_argument("--skip-training", action="store_true")
    ap.add_argument("--skip-20s", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    session, work = Path(args.session_dir), Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    timings = {}

    # ---------------------------------------------------------------- A. measurement, 10 s, all steps
    print("== A. measurement 0-10 s vs fixtures/bao_L10", flush=True)
    case = load_case("bao_L10")
    t0 = time.time()
    res = ps.run_preprocessing(session, 0, 10, threads=args.threads, progress=False, verbose=False)
    timings["A all steps (10 s)"] = time.time() - t0
    check("A: 22 steps give outputs, steps 7, 12, 19 give None, step 10 not run by default",
          all(res[ps.STEP_NAMES[i - 1]] is None for i in ps.SKIPPED_STEPS) and ps.STEP_NAMES[9] not in res
          and all(res.get(ps.STEP_NAMES[i - 1]) is not None for i in range(1, 24) if i not in ps.SKIPPED_STEPS + ps.NOT_BY_DEFAULT))
    check("A: adc equals fixture", maxdiff(res["load"]["adc"], case["adc"]) == 0)
    check("A: invalid flags equal fixture", maxdiff(res["load"]["invalid"], case["invalid"]) == 0)
    d = {k: maxdiff(res[n][k], case[k]) for n, k in (("range-grids", "grid512"), ("fine-grids-quarter", "grid1024"), ("fine-grids-eighth", "grid2048"))}
    check("A: grids of steps 01 / 03 / 04 equal fixture", max(d.values()) == 0, f"max abs diff {max(d.values())}")
    check("A: grid1024 / grid2048 of 03 / 04 are the arrays of step 01 (no second FFT)",
          res["fine-grids-quarter"]["grid1024"] is res["range-grids"]["grid1024"])
    compare_features(res, case["features"], "A", 10)
    # beat-network inputs: step 23 slots vs the stored model inputs (as verify_process_sample.py)
    worst, count = 0.0, 0
    for member, ctx, readings in (("RBNdm_dbp", "plain", ps.fe.READING_IDS), ("RBSt_Laug_sbp", "tta", ps.fe.READINGS_5)):
        for i, go in enumerate(readings):
            for name, value in res["chest-slots"]["slots10"][go].items():
                worst, count = max(worst, maxdiff(value, case["inputs"][f"{member}/{ctx}/{i}/{name}"])), count + 1
    check("A: step 23 beat-network inputs equal the stored model inputs", worst == 0, f"({count} arrays, max abs diff {worst})")
    nW = len(res["beat-tokens"]["tok10"][0]["T"])
    d = max(maxdiff(res["channel-beat-tokens"]["block10"][go][k], res["chest-slots"]["slots10"][go][k][:nW])
            for go in res["channel-beat-tokens"]["block10"] for k in ("W", "m", "tk", "rr", "T"))
    check("A: step 20 block == slot 0 of step 23", d == 0, f"max abs diff {d}")
    check("A: step 22 blocks of the fine readings present", set(res["fine-beat-tokens-cb"]["block10"]) == set(ps.FINE_READINGS))
    loops = res["loop-beat-tokens"]["loop10_W"]
    check("A: step 21 loop tokens shape / dtype", loops.shape == (1, 24, 4, 33, 2, 64) and loops.dtype == np.float16, f"{loops.shape} {loops.dtype}")
    ps.save_results(res, work / "all_in_one")

    # ---------------------------------------------------------------- B. measurement, 20 s
    if not args.skip_20s:
        print("== B. measurement 0-20 s vs fixtures/bao_L20", flush=True)
        case20 = load_case("bao_L20")
        t0 = time.time()
        res20 = ps.run_preprocessing(session, 0, 20, steps=[1, 3, 4, 5, 6, 8, 9, 11, 13, 14, 15, 16, 17, 18], threads=args.threads,
                                     progress=False, verbose=False)
        timings["B steps for 20 s"] = time.time() - t0
        compare_features(res20, case20["features"], "B", 20)

    # ---------------------------------------------------------------- C. whole-step (training) layout on the first seconds
    if not args.skip_training:
        print(f"== C. training layout, first {args.max_seconds:g} s vs data/features/{session.name}.npz", flush=True)
        stored = np.load(PACKAGE / "data" / "features" / f"{session.name}.npz")
        t0 = time.time()
        train = ps.run_preprocessing(session, max_seconds=args.max_seconds, threads=args.threads, progress=False, verbose=False)
        timings["C all steps (training layout)"] = time.time() - t0
        n_frames = len(train["load"]["invalid"])
        check("C: frames used", n_frames == int(args.max_seconds * 200), f"({n_frames})")
        per_group, count = {}, 0
        for go, entry in merged_maps(train).items():
            mine_starts = None
            for name, value in entry.items():
                m = len(value)
                diff = maxdiff(value, stored[f"maps/{go}/{name}"][:m])
                per_group[name] = max(per_group.get(name, 0.0), diff)
                count += 1
            for step in ("selection-maps", "fine-readings-dbp"):
                if go in (train[step] or {}).get("start_s", {}):
                    s = train[step]["start_s"][go]
                    per_group["start_s"] = max(per_group.get("start_s", 0.0), maxdiff(s, stored[f"start_s/{go}"][:len(s)]))
        for window_s in (10, 20):
            for go, entry in merged_tokens(train, f"tok{window_s}").items():
                for name, value in entry.items():
                    per_group[f"tok{window_s}"] = max(per_group.get(f"tok{window_s}", 0.0), maxdiff(value, stored[f"tok{window_s}/{go}/{name}"][:len(value)]))
                    count += 1
        for group, diff in per_group.items():
            check(f"C: {group} equal to the stored training features", diff == 0 or (group in ("m40", "sbp_c40") and diff < 1e-5),
                  f"max abs diff {diff}")
        loops_file = PACKAGE / "data" / "features" / f"loops_{session.name}.npz"
        if loops_file.exists():
            mine = train["loop-beat-tokens"]["loop10_W"]
            diff = maxdiff(mine, np.load(loops_file)["loop10/W"][:len(mine)])
            check("C: step 21 loop tokens equal loops_<session>.npz", diff == 0, f"({len(mine)} windows, max abs diff {diff})")
        check("C: windows per reading (reading 0 at a 2-s step, others at 10 s)",
              len(train["selection-maps"]["start_s"][0]) == int((args.max_seconds - 10) / 2) + 1
              and len(train["selection-maps"]["start_s"][-1]) == int((args.max_seconds - 10) / 10) + 1,
              f"({len(train['selection-maps']['start_s'][0])} and {len(train['selection-maps']['start_s'][-1])})")

    # ---------------------------------------------------------------- D. steps run separately
    print("== D. steps run separately (new processes) vs the all-in-one run", flush=True)
    script = str(PACKAGE / "preprocessing_steps.py")
    env_args = ["--no-progress", "--quiet", "--threads", str(args.threads)]
    mode = ["--start-s", "0", "--duration", "10"]
    part1, part2 = work / "separate_1_2_3", work / "separate_5_8_11"
    for target in (part1, part2):
        for old in target.glob("*") if target.exists() else []:
            old.unlink()
    t0 = time.time()
    p1 = subprocess.run([sys.executable, script, "--session-dir", str(session), *mode, "--steps", "1", "2", "3", "--out", str(part1), *env_args],
                        capture_output=True, text=True, cwd=str(PACKAGE))
    check("D: steps 1 2 3 run in process 1 and are saved", p1.returncode == 0, f"({time.time() - t0:.0f} s) {p1.stderr[-300:] if p1.returncode else ''}")
    t0 = time.time()
    p2 = subprocess.run([sys.executable, script, "--session-dir", str(session), *mode, "--steps", "5", "8", "11", "--state", str(part1),
                         "--out", str(part2), *env_args], capture_output=True, text=True, cwd=str(PACKAGE))
    check("D: steps 5 8 11 run in a NEW process from the saved results", p2.returncode == 0, f"({time.time() - t0:.0f} s) {p2.stderr[-300:] if p2.returncode else ''}")
    timings["D separate runs"] = time.time() - t0
    if p1.returncode == 0 and p2.returncode == 0:
        first, second, whole = ps.load_results(part1), ps.load_results(part2), ps.load_results(work / "all_in_one")
        d = max(maxdiff(first[n][k], whole[n][k]) for n, k in (("range-grids", "grid512"), ("loop-grids", "grid_loops"), ("fine-grids-quarter", "grid1024")))
        check("D: steps 1 2 3 saved and reloaded equal the all-in-one run", d == 0, f"max abs diff {d}")
        worst, count = 0.0, 0
        for name in ("selection-maps", "coherence-streams", "beat-tokens"):
            flat_a, flat_b = {}, {}
            ps._flatten("", second[name], flat_a)
            ps._flatten("", whole[name], flat_b)
            check(f"D: step {ps.STEP_NAMES.index(name) + 1:02d} {name}: same keys", sorted(flat_a) == sorted(flat_b))
            worst_step = max(maxdiff(flat_a[k], flat_b[k]) for k in flat_a)
            check(f"D: step {ps.STEP_NAMES.index(name) + 1:02d} {name} from saved results equals the all-in-one run", worst_step == 0,
                  f"({len(flat_a)} arrays, max abs diff {worst_step})")
    # a step without its input must say which step to run first
    try:
        ps.run_preprocessing(session, 0, 10, steps=[11], state={"load": {"invalid": case["invalid"]}}, progress=False, verbose=False)
        check("D: step 11 without step 01 raises StepInputError", False)
    except ps.StepInputError as error:
        check("D: step 11 without step 01 raises StepInputError naming step 01", "step 01 (range-grids)" in str(error), f"-> {error}")
    # names are accepted as well as numbers
    sel = ps._selected(["beat-tokens", 5, "8"], ["8"], False)
    check("D: steps / skip accept names and numbers", sel == [5, 11], f"{sel}")

    print("\ntimings (s): " + ", ".join(f"{k} {v:.0f}" for k, v in timings.items()))
    print(f"ALL PASS {sum(results_ok)}/{len(results_ok)}" if all(results_ok) else f"FAILED {len(results_ok) - sum(results_ok)} of {len(results_ok)}")
    sys.exit(0 if all(results_ok) else 1)


if __name__ == "__main__":
    main()
