"""Process ONE radar sample step by step, to see what every stage of the pipeline produces.

    python process_sample.py --list
    python process_sample.py --session-dir <folder> [--start-s 0] [--duration 10|20|30] --work-dir <dir> --step <name|number>
    python process_sample.py --session-dir <folder> --work-dir <dir> --from <step> --to <step>
    python process_sample.py --session-dir <folder> --work-dir <dir> --all

A session folder holds `adc_data.bin`, `frame_clock.csv` and (normally) `steps.csv`.  The blood-pressure label file and all labels are never opened:
nothing here needs a label.  Every step reads the file written by the previous step from `--work-dir`, writes its own `.npz`
and prints shapes, dtypes, timing and a few sanity numbers, so any step can be run alone later (even in a new process).
The measurement start / length chosen in step 1 are stored in every file; later steps read them from there.

Steps (see `--list`):  1 load | 2 range-grids | 3 readings | 4 features = 4a maps, 4b chest-crop, 4c beat-tokens, 4d assemble |
5 model-inputs.  Step 4 alone runs 4a..4d.  The functions are the ones of `preprocessing.py` / `feature_extraction.py`
(nothing is re-implemented).  Step 5 additionally needs the constants in `weights/stats.json` (no checkpoint, no dataset).

Length: the shortest honest measurement is ONE 10-s window (10-s maps, 10-s beat tokens); the 20 s / 30 s measurements add
the 20-s beat tokens.  There is no shorter option because the windows of the algorithm are 10 s long.
`--device cuda` only affects the map computation of step 4a (a GPU other than GPU 0 with enough free memory is chosen, as in predict.py);
CPU float64 is the reference.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

import ensemble
import feature_extraction as fe
import preprocessing as pre
from predict import select_gpu
from utils import add_flags, configure, echo, progress

HERE = Path(__file__).resolve().parent
WEIGHTS_DIR = HERE / "weights"

# Order in which `--all` / ranges run the steps.  "4" is a group = 4a .. 4d.
ALL_STEPS = ("1", "2", "3", "4a", "4b", "4c", "4d", "5")
STEP_NAMES = {"load": "1", "range-grids": "2", "readings": "3", "maps": "4a", "chest-crop": "4b", "beat-tokens": "4c",
              "assemble": "4d", "model-inputs": "5"}
GROUP_4 = ("4a", "4b", "4c", "4d")                 # step "4" / "features"

# One entry per step: (title, file read, file written, what is in it).  n = frames = duration * 200, nW = duration / 10.
STEP_INFO = {
    "1": ("load", "adc_data.bin, frame_clock.csv, steps.csv", "load.npz",
          "adc (n, 24576) int16, invalid (n,) bool"),
    "2": ("range-grids", "load.npz", "grids.npz",
          "grid512 (n, 12, 42), grid1024 (n, 12, 42), grid2048 (n, 12, 84) complex64"),
    "3": ("readings", "grids.npz", "readings.npz",
          "raw/<go>, filled/<go> (n, 12, 18) complex64 for the 9 reading ids go = 0 -1 1 3 -3 4 -4 5 -5"),
    "4a": ("maps", "readings.npz", "maps.npz",
           "maps/<go>/{m40, hf, xr, xra, xr_rx, xra_rx} (nW, 12|3, 18, 40) f32, bsm (nW, 3, 18, 40), chest (nW,), sbp_c40 (nW, 12, 18, 40)"),
    "4b": ("chest-crop", "maps.npz, weights/stats.json", "chest_crop.npz",
           "chest bin / fractional chest per window and the crop bins (K=5 DBP, K=9 SBP) -- diagnostic, step 5 recomputes them"),
    "4c": ("beat-tokens", "readings.npz", "tokens.npz",
           "tok10/<go>/{W (nW, 24, 48, 2, 64) f16, m, tk, rr, T, seg, ci, cf, per, bpl, cbins}, tok20/<go>/... (20 s+), "
           "chest candidates cand10/*, cand20/*"),
    "4d": ("assemble", "maps.npz, tokens.npz", "features.npz",
           "the feature dict of `extract_features` flattened with '/' keys (start, dbp/, grp/, sbp/, tok10/, tok20/)"),
    "5": ("model-inputs", "features.npz, weights/stats.json", "model_inputs.npz",
          "<member>/z (+ idx, cf, readings) of the 2 SBP map nets (R*nW, 14, 9, 40) and the 3 DBP map nets "
          "((9 nW), 53|23|35, 5|17, 40); <beat member>/<go>/{W (4 nW, 24|48, 33, 2, 64) f32, m, tk, rr, T}"),
}


# ====================================================================================================== small helpers
def save_npz(work_dir: Path, name: str, meta: dict, **arrays):
    """Write `<work_dir>/<name>.npz` (via a temporary file) with the measurement meta data added to every file."""
    path = work_dir / f"{name}.npz"
    tmp = work_dir / f"{name}.tmp.npz"
    np.savez(tmp, **arrays, **{key: np.array(value) for key, value in meta.items()})
    tmp.rename(path)
    return path


def open_npz(work_dir: Path, name: str, step_number: str):
    """Previous step's file as a lazy `NpzFile` (arrays are read when indexed); clear error if the step has not been run."""
    path = work_dir / f"{name}.npz"
    if not path.exists():
        raise SystemExit(f"step {step_number} needs {path.name} in {work_dir}: run the previous step first")
    return np.load(path, allow_pickle=False)


def meta_of(z) -> dict:
    """Measurement meta data stored in every step file (session name, start in s, duration in s)."""
    return dict(session=str(z["session"]), start_s=float(z["start_s"]), duration_s=int(z["duration_s"]))


def group_by_reading(z, prefix: str) -> dict:
    """Keys `<prefix>/<go>/<name>` of an npz -> {go (int): {name: array}}."""
    out = {}
    for key in z.files:
        parts = key.split("/")
        if len(parts) == 3 and parts[0] == prefix:
            out.setdefault(int(parts[1]), {})[parts[2]] = z[key]
    return out


def flatten_readings(prefix: str, per_reading: dict) -> dict:
    """{go: array} -> {'<prefix>/<go>': array}."""
    return {f"{prefix}/{go}": value for go, value in per_reading.items()}


def flatten_nested(prefix: str, nested: dict) -> dict:
    """{go: {name: array}} -> {'<prefix>/<go>/<name>': array}."""
    return {f"{prefix}/{go}/{name}": np.asarray(value) for go, entry in nested.items() for name, value in entry.items()}


def describe(label: str, x) -> str:
    """One line: label, shape, dtype, and (for numbers) min / max / mean and the number of NaN / inf values."""
    x = np.asarray(x)
    line = f"    {label:<34} {str(x.shape):<22} {x.dtype}"
    if x.size and x.dtype != bool and np.issubdtype(x.dtype, np.number):
        v = np.abs(x) if np.iscomplexobj(x) else x.astype(np.float64)
        line += f"   {'|x|' if np.iscomplexobj(x) else 'x'} min {np.nanmin(v):.4g} max {np.nanmax(v):.4g} mean {np.nanmean(v):.4g}"
        if not np.isfinite(v).all():
            line += f"   non-finite {int((~np.isfinite(v)).sum())}"
    return line


def report(step: str, seconds: float, path: Path, lines: list):
    title = STEP_INFO[step][0]
    echo(f"== step {step} {title}: {seconds:.2f} s -> {path}")
    for line in lines:
        echo(line)
    echo("")


# ====================================================================================================== steps
def check_measurement_fits(session_dir: Path, start_s: float, duration_s: int):
    """Clear error if the recording is shorter than start + duration (the 5-minute radar step and the size of adc_data.bin)."""
    adc_path = session_dir / "adc_data.bin"
    if not adc_path.exists():
        raise SystemExit(f"{adc_path} not found")
    try:
        first, last = pre.radar_step_frames(session_dir)
    except FileNotFoundError:
        raise SystemExit(f"neither steps.csv (row type 'radar') nor events.csv with a record_start / record_end found in {session_dir}")
    file_frames = os.path.getsize(adc_path) // pre.C.BYTES_PER_FRAME
    available = min(last, file_frames) - first
    needed = int(round(start_s * pre.C.FS)) + int(duration_s * pre.C.FS)
    if needed > available:
        raise SystemExit(f"error: the sample is too short: radar step holds {available / pre.C.FS:.1f} s of data, but start {start_s} s + "
                         f"duration {duration_s} s = {needed / pre.C.FS:.1f} s is needed (shortest possible measurement: 10 s)")


def step_load(args, work_dir):
    t0 = time.time()
    session_dir = Path(args.session_dir)
    check_measurement_fits(session_dir, args.start_s, args.duration)
    adc, invalid = pre.load_measurement(session_dir, args.start_s, args.duration)               # (n, 24576) int16, (n,) bool
    meta = dict(session=session_dir.name, start_s=args.start_s, duration_s=args.duration)
    path = save_npz(work_dir, "load", meta, adc=adc, invalid=invalid)
    all_zero = int((~adc.any(1)).sum())
    report("1", time.time() - t0, path, [
        describe("adc", adc), describe("invalid", invalid),
        f"    session {session_dir.name}, start {args.start_s} s, duration {args.duration} s = {len(adc)} frames at {pre.C.FS} frames/s",
        f"    invalid frames (missing_bytes > 0 in frame_clock.csv): {int(invalid.sum())}; all-zero frames not flagged: {all_zero}",
        f"    int16 range {int(adc.min())} .. {int(adc.max())}"])


def step_range_grids(args, work_dir):
    t0 = time.time()
    z = open_npz(work_dir, "load", "2")
    adc, invalid, meta = z["adc"], z["invalid"], meta_of(z)
    grid512, grid1024, grid2048 = pre.compute_range_grids(adc, threads=args.threads)
    path = save_npz(work_dir, "grids", meta, invalid=invalid, grid512=grid512, grid1024=grid1024, grid2048=grid2048)
    strongest = int(np.abs(grid512).mean((0, 1)).argmax())
    report("2", time.time() - t0, path, [
        describe("grid512", grid512), describe("grid1024", grid1024), describe("grid2048", grid2048),
        f"    strongest range bin of grid512: column {strongest} = 256-grid bin {strongest / 2:.1f} = {strongest / 2 * 4.683:.1f} cm "
        f"(static reflectors dominate)"])


def step_readings(args, work_dir):
    t0 = time.time()
    z = open_npz(work_dir, "grids", "3")
    invalid, meta = z["invalid"], meta_of(z)
    grids = (z["grid512"], z["grid1024"], z["grid2048"])
    raw, filled = pre.build_readings(grids, invalid)
    path = save_npz(work_dir, "readings", meta, invalid=invalid, **flatten_readings("raw", raw), **flatten_readings("filled", filled))
    lines = [describe("raw/0", raw[0]), describe("filled/0", filled[0])]
    lines.append(f"    reading ids: {list(raw)}; each (n, 12, 18) = frames x virtual channels x absolute bins 3..20")
    peak = int(np.abs(raw[0]).mean((0, 1)).argmax())
    lines.append(f"    strongest bin of reading 0: absolute bin {pre.C.FIRST_BIN + peak} ({(pre.C.FIRST_BIN + peak) * 4.683:.1f} cm)")
    lines.append(f"    max |filled - raw| over the 9 readings: {max(float(np.abs(filled[g] - raw[g]).max()) for g in raw):.4g} "
                 f"(0 when no frame is invalid; {int(invalid.sum())} invalid frames)")
    report("3", time.time() - t0, path, lines)


def step_maps(args, work_dir):
    """4a: windows -> multitaper spectra -> 40-cell maps and streams (same call as the first half of `extract_features`)."""
    t0 = time.time()
    z = open_npz(work_dir, "readings", "4a")
    meta = meta_of(z)
    filled = {go: z[f"filled/{go}"] for go in pre.C.READING_IDS}
    n_frames = int(meta["duration_s"] * fe.FRAME_RATE_HZ)
    needs = fe.deployed_needs(meta["duration_s"])
    starts = fe.window_starts(n_frames)                                          # windows of 2000 frames at 10-s steps
    map_readings = sorted(set(needs["dbp"]) | set(needs["grp"]) | set(needs["sbp"]))
    device = "cpu"
    if args.device == "cuda":
        select_gpu()
        device = "cuda"
    maps = fe.compute_window_maps({go: filled[go][:n_frames] for go in map_readings}, {go: starts for go in map_readings},
                                  needs["sbp"], device)
    path = save_npz(work_dir, "maps", meta, start=np.array(starts) / fe.FRAME_RATE_HZ, **flatten_nested("maps", maps))
    lines = [f"    {len(starts)} window(s) of 10 s, starts {[s / fe.FRAME_RATE_HZ for s in starts]} s, device {device}"]
    lines += [describe(f"maps/0/{key}", value) for key, value in maps[0].items()]
    lines.append(f"    readings with an SBP map (sbp_c40): {list(needs['sbp'])}; chest bin of reading 0 per window (DBP map): "
                 f"{maps[0]['chest'].tolist()}")
    report("4a", time.time() - t0, path, lines)


def step_chest_crop(args, work_dir):
    """4b: chest bin and the crop of range bins behind the chest, for the DBP map (m40) and the SBP map (sbp_c40)."""
    t0 = time.time()
    z = open_npz(work_dir, "maps", "4b")
    meta = meta_of(z)
    with open(WEIGHTS_DIR / "stats.json") as f:
        map_input = json.load(f)["map_input"]
    crop_dbp = map_input["BSXaDHn_dbp"]                  # crop_offset 1, crop_length 5
    crop_sbp = map_input["XSxikdO_sbp"]                  # crop_offset 1, crop_length 9
    maps = group_by_reading(z, "maps")
    out, lines = {}, []
    for go, entry in maps.items():
        chest_bin, chest_frac = fe.detect_chest(entry["m40"], fe.WINDOW_BINS)
        crop, _ = fe.select_crop_bins(entry["m40"], fe.WINDOW_BINS, crop_dbp["crop_offset"], crop_dbp["crop_length"])
        out[f"dbp/{go}/chest_bin"], out[f"dbp/{go}/chest_frac"], out[f"dbp/{go}/crop_bins"] = chest_bin, chest_frac, crop
        if "sbp_c40" in entry:
            chest_bin_s, chest_frac_s = fe.detect_chest(entry["sbp_c40"], fe.WINDOW_BINS)
            crop_s, _ = fe.select_crop_bins(entry["sbp_c40"], fe.WINDOW_BINS, crop_sbp["crop_offset"], crop_sbp["crop_length"])
            out[f"sbp/{go}/chest_bin"], out[f"sbp/{go}/chest_frac"], out[f"sbp/{go}/crop_bins"] = chest_bin_s, chest_frac_s, crop_s
    path = save_npz(work_dir, "chest_crop", meta, **out)
    lines.append("    chest = argmax of the 0.1-0.6 Hz (breathing) power over absolute bins 6..16; crop starts one bin behind it, clamped into 4..20")
    lines.append("    reading   DBP chest (bin / frac)   DBP crop (K=5)   SBP chest (bin / frac)   SBP crop (K=9), window 0")
    for go in maps:
        dbp = f"{out[f'dbp/{go}/chest_bin'][0]} / {out[f'dbp/{go}/chest_frac'][0]:.2f}   {out[f'dbp/{go}/crop_bins'][0].tolist()}"
        sbp = (f"{out[f'sbp/{go}/chest_bin'][0]} / {out[f'sbp/{go}/chest_frac'][0]:.2f}   {out[f'sbp/{go}/crop_bins'][0].tolist()}"
               if f"sbp/{go}/chest_bin" in out else "-")
        lines.append(f"    {go:>5}     {dbp}     {sbp}")
    report("4b", time.time() - t0, path, lines)


def step_beat_tokens(args, work_dir):
    """4c: displacement, beat segmentation, beat tokens (10-s windows, plus 20-s windows for duration >= 20) and chest candidates."""
    t0 = time.time()
    z = open_npz(work_dir, "readings", "4c")
    meta = meta_of(z)
    invalid = z["invalid"]
    n_frames = int(meta["duration_s"] * fe.FRAME_RATE_HZ)
    needs = fe.deployed_needs(meta["duration_s"])
    raw = {go: z[f"raw/{go}"][:n_frames] for go in pre.C.READING_IDS}
    arrays, lines = {}, []
    for window_s, key in zip(fe.TOKEN_WINDOW_SECONDS, ("tok10", "tok20")):
        if key not in needs:
            continue
        token_starts = fe.window_starts(n_frames, window_s * fe.FRAME_RATE_HZ, fe.WINDOW_FRAMES)
        tokens = fe.compute_token_windows(raw, invalid[:n_frames], {go: token_starts for go in needs[key]}, window_s, args.threads)
        arrays.update(flatten_nested(key, tokens))
        index, frac, w_breathing, w_cardiac = fe.chest_candidates(tokens[0]["bpl"])
        cand = key.replace("tok", "cand")
        arrays.update({f"{cand}/index": index, f"{cand}/frac": frac, f"{cand}/w_breathing": w_breathing, f"{cand}/w_cardiac": w_cardiac})
        t0_tokens = tokens[0]
        lines.append(f"  {window_s}-s windows ({len(token_starts)}), readings {list(needs[key])}")
        lines.append(describe(f"{key}/0/W", t0_tokens["W"]))
        lines.append(f"    real beats per window (reading 0): {t0_tokens['m'].sum(1).tolist()} of K = {t0_tokens['m'].shape[1]} slots; "
                     f"beat period T {np.round(t0_tokens['T'], 3).tolist()} s = {np.round(60 / t0_tokens['T'], 1).tolist()} /min")
        lines.append(f"    beat chest (index into bins 4..19): {t0_tokens['ci'].tolist()}; chest candidates (index, -1 = none): {index.tolist()}")
    path = save_npz(work_dir, "tokens", meta, **arrays)
    report("4c", time.time() - t0, path, lines)


def step_assemble(args, work_dir):
    """4d: maps (4a) + tokens (4c) -> the feature dict of `extract_features` (same keys and layout), flattened with '/'."""
    t0 = time.time()
    zm = open_npz(work_dir, "maps", "4d")
    zt = open_npz(work_dir, "tokens", "4d")
    meta = meta_of(zm)
    needs = fe.deployed_needs(meta["duration_s"])
    maps = group_by_reading(zm, "maps")
    features = dict(start=zm["start"])
    features["dbp"] = {go: {k: maps[go][k] for k in ("m40", "bsm", "xr", "xra", "hf")} for go in needs["dbp"]}
    features["grp"] = {go: {k: maps[go][k] for k in ("xr_rx", "xra_rx")} for go in needs["grp"]}
    features["sbp"] = {go: maps[go]["sbp_c40"] for go in needs["sbp"]}
    for key in ("tok10", "tok20"):
        if key in needs:
            features[key] = group_by_reading(zt, key)
    arrays = dict(start=features["start"])
    arrays.update(flatten_nested("dbp", features["dbp"]))
    arrays.update(flatten_nested("grp", features["grp"]))
    arrays.update(flatten_readings("sbp", features["sbp"]))
    for key in ("tok10", "tok20"):
        if key in features:
            arrays.update(flatten_nested(key, features[key]))
    for name in ("cand10", "cand20"):                                                       # chest candidates (extra, not in the dict)
        arrays.update({f"{name}/{k}": zt[f"{name}/{k}"] for k in ("index", "frac", "w_breathing", "w_cardiac") if f"{name}/{k}" in zt.files})
    path = save_npz(work_dir, "features", meta, **arrays)
    lines = [f"    keys: start, dbp ({len(features['dbp'])} readings x 5), grp ({len(features['grp'])} x 2), sbp ({len(features['sbp'])}), "
             f"tok10 ({len(features['tok10'])})" + (f", tok20 ({len(features['tok20'])})" if "tok20" in features else ""),
             f"    {len(arrays)} arrays in the file",
             describe("dbp/0/m40", features["dbp"][0]["m40"]), describe("sbp/0", features["sbp"][0]),
             describe("tok10/0/W", features["tok10"][0]["W"])]
    report("4d", time.time() - t0, path, lines)


def read_features(z) -> dict:
    """features.npz -> the nested feature dict used by the input builders (same structure as `extract_features`)."""
    features = dict(start=z["start"], dbp=group_by_reading(z, "dbp"), grp=group_by_reading(z, "grp"), tok10=group_by_reading(z, "tok10"))
    features["sbp"] = {int(key.split("/")[1]): z[key] for key in z.files if key.startswith("sbp/")}
    if any(key.startswith("tok20/") for key in z.files):
        features["tok20"] = group_by_reading(z, "tok20")
    return features


def step_model_inputs(args, work_dir):
    """5: the input cube of every network family, from the features and the stored constants (`weights/stats.json`)."""
    t0 = time.time()
    z = open_npz(work_dir, "features", "5")
    meta = meta_of(z)
    duration = meta["duration_s"]
    features = read_features(z)
    with open(WEIGHTS_DIR / "stats.json") as f:
        map_input = json.load(f)["map_input"]
    constants = {name: ensemble.map_constants_from_json(entry) for name, entry in map_input.items()}
    arrays, lines = {}, []

    def add_cube(name, cube, bins, frac, readings):
        arrays[f"{name}/z"], arrays[f"{name}/idx"], arrays[f"{name}/cf"] = cube, bins, frac
        arrays[f"{name}/readings"] = np.array(readings)
        lines.append(describe(f"{name}/z", cube))

    # ---- SBP map networks (A3 members of this length): chest-anchored crop of the SBP map, rows = reading-major x window
    sbp_readings = ensemble.READINGS_SBP_10S if duration == 10 else ensemble.READINGS_SBP_MAPS_20S_30S
    lines.append(f"  SBP map networks, readings {list(sbp_readings)} x {len(features['start'])} window(s):")
    for name in ensemble.SBP_MAP_MEMBERS[duration]:
        add_cube(name, *fe.sbp_map_input(features, sbp_readings, constants[name]), sbp_readings)
    # ---- DBP map networks: 9 readings
    lines.append(f"  DBP map networks, readings {list(ensemble.READINGS_ALL)} x {len(features['start'])} window(s):")
    for name in ensemble.DBP_MAP_MEMBERS:
        if name == "NXa2n_dbp":
            cube = fe.dbp_selector_input(features, ensemble.READINGS_ALL, constants[name])
        else:
            cube = fe.dbp_multistream_input(features, ensemble.READINGS_ALL, constants[name], name)
        add_cube(name, *cube, ensemble.READINGS_ALL)
    # ---- beat networks: chest-anchored 33-channel block, standard chest + 3 chest candidates (slot-major rows)
    for member, tokens, readings in ((ensemble.DBP_BEAT_MEMBER, features["tok10"], ensemble.READINGS_ALL),
                                     (ensemble.SBP_BEAT_MEMBER[duration], features["tok10"] if duration == 10 else features["tok20"],
                                      ensemble.READINGS_SBP_10S)):
        index, frac, _, _ = fe.chest_candidates(tokens[0]["bpl"])
        for go in readings:
            block = fe.beat_input_with_candidates(tokens[go], index, frac, go)
            for key, value in block.items():
                arrays[f"{member}/{go}/{key}"] = value
        first = fe.beat_input_with_candidates(tokens[readings[0]], index, frac, readings[0])
        lines.append(f"  beat network {member}: readings {list(readings)}; per reading (1 + 3 candidates) x nW rows")
        lines.append(describe(f"{member}/{readings[0]}/W", first["W"]))
        lines.append(f"    real beats per row (reading {readings[0]}): {first['m'].sum(1).tolist()}")
    path = save_npz(work_dir, "model_inputs", meta, **arrays)
    report("5", time.time() - t0, path, lines)


STEP_FUNCTIONS = {"1": step_load, "2": step_range_grids, "3": step_readings, "4a": step_maps, "4b": step_chest_crop,
                  "4c": step_beat_tokens, "4d": step_assemble, "5": step_model_inputs}


# ====================================================================================================== command line
def print_list():
    print("steps (n = frames = duration * 200, nW = duration / 10; --step 4 runs 4a..4d):")
    for step in ALL_STEPS:
        title, reads, writes, content = STEP_INFO[step]
        print(f"  {step:<3} {title:<13} reads  {reads}\n      {'':<13} writes {writes}: {content}")
    print("\nnames accepted by --step / --from / --to: " + ", ".join(f"{k}={v}" for k, v in STEP_NAMES.items()) + ", features=4")


def expand(token: str) -> tuple:
    """Step name or number -> the sub-steps it stands for ('4' / 'features' = 4a..4d)."""
    token = STEP_NAMES.get(token, token)
    if token in ("4", "features"):
        return GROUP_4
    if token not in ALL_STEPS:
        raise SystemExit(f"unknown step '{token}' (see --list)")
    return (token,)


def steps_to_run(args) -> list:
    if args.all:
        return list(ALL_STEPS)
    if args.step:
        return list(expand(args.step))
    first = ALL_STEPS.index(expand(args.from_step or "1")[0])
    last = ALL_STEPS.index(expand(args.to_step or "5")[-1])
    if last < first:
        raise SystemExit("--to is before --from")
    return list(ALL_STEPS[first:last + 1])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Run the processing of ONE radar sample step by step (see --list).")
    ap.add_argument("--list", action="store_true", help="print the steps with what each reads / writes")
    ap.add_argument("--session-dir", help="session folder with adc_data.bin, frame_clock.csv, steps.csv (needed by step 1)")
    ap.add_argument("--start-s", type=float, default=0.0, help="start of the measurement, s after the start of the radar step (step 1)")
    ap.add_argument("--duration", type=int, choices=(10, 20, 30), default=10, help="measurement length in s (step 1); 10 s is the minimum")
    ap.add_argument("--work-dir", help="folder for the step files (created if missing)")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--step", help="one step: name or number (1, 2, 3, 4a, 4b, 4c, 4d, 4 = 4a..4d, 5)")
    which.add_argument("--all", action="store_true", help="run all steps in order")
    which.add_argument("--from", dest="from_step", help="first step of a range (with --to)")
    ap.add_argument("--to", dest="to_step", help="last step of a range (with --from)")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="device of the map computation (step 4a)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (range FFT, beat tokens, torch)")
    add_flags(ap)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure(args.no_progress, args.quiet)
    if args.list:
        print_list()
        return
    if not (args.step or args.all or args.from_step or args.to_step):
        raise SystemExit("give --step, --from / --to or --all (or --list)")
    if not args.work_dir:
        raise SystemExit("--work-dir is required")
    steps = steps_to_run(args)
    if "1" in steps and not args.session_dir:
        raise SystemExit("step 1 needs --session-dir")
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    import torch
    torch.set_num_threads(args.threads)
    bar = progress(steps, desc="steps", unit="step")
    for step in bar:
        bar.set_postfix_str(f"{step} {STEP_INFO[step][0]}")
        STEP_FUNCTIONS[step](args, work_dir)


if __name__ == "__main__":
    main()
