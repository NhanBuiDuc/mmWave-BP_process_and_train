"""Radar preprocessing written as the 23 STEPS of the research pipeline, plus ONE function that runs them in order.

Why this file exists
--------------------
The research code builds its features with 23 cache builders (`configs/fivemin.yaml -> preprocess_steps`).  The deployed system
(`preprocessing.py`, `feature_extraction.py`, `loop_features.py`) folds several of them into one function.  This file gives the 23
steps back as 23 plain functions `step_01_range_grids` ... `step_23_chest_slots`.  Every step

  * takes its own inputs (arrays, not file names) and returns its own outputs (a dict of arrays, or `None` for a skipped step),
  * is a thin call of the existing, verified functions (nothing is re-implemented), and
  * states in its docstring: the maths, INPUTS, OUTPUTS, the functions it calls, the research cache it replaces.

`run_preprocessing(...)` calls the 23 steps in order, passing the outputs to the inputs through the plain dict `results`
(`results["range-grids"]`, `results["beat-tokens"]`, ...).  A few steps can be run alone: `steps=[1, 3]`, `skip=[2]`, and
`state=` (a dict, or a folder written by `save_results`) supplies the results of earlier steps.  If a result is missing, a
`StepInputError` names the step that has to run first.  If you need other input / output formats, rewrite the step bodies: the
signatures and the docstrings say what goes in and what comes out.

Two modes, same code (selected by the arguments only)
-----------------------------------------------------
  (a) a MEASUREMENT (deployment, `process_sample.py`):  start_s and duration_s (10, 20 or 30 s) are given.  Windows are the
      non-overlapping 10-s windows of the measurement; readings / streams as `feature_extraction.deployed_needs(duration_s)`.
  (b) the WHOLE 5-minute radar step (training, `preprocessing.build_training_features`):  duration_s=None.  Window layout of the research
      caches (`feature_extraction.training_window_starts`: reading 0 at a 2-s step, the other readings at a 10-s step).
      `max_seconds` keeps only the first seconds of the step (used for short tests).

Notation: n = frames (200 per second), go = reading id (see below), nW = windows of that reading, 12 = virtual channels, 18 = range bins 3..20.
Reading ids go: 0, -1, +1 (512-point grid, step 01) | +3, -3 (1024-point grid, quarter bin, step 03) | +4, -4, +5, -5 (2048-point grid, eighth bin, step 04).

Window maps share one expensive call.  `feature_extraction.WindowMapComputer` computes m40, hf, xr, xra, xr_rx, xra_rx, sbp_c40, bsm and chest
in ONE pass, whereas the research code has a separate builder for each.  Step 05 (readings 0, -1, +1) and step 15 (fine readings) therefore also return
`all_maps`, the complete result of that pass; the steps 08, 09, 13, 14 (and 16, 17) only pick their keys from it.  Called without `all_maps`
they run the pass themselves (same numbers, but the whole pass is repeated: that is the price of running such a step alone).

Run:
    python preprocessing_steps.py --list
    python preprocessing_steps.py --session-dir <session> --start-s 0 --duration 10 --out out/steps            # all steps
    python preprocessing_steps.py --session-dir <session> --steps 1 2 3 --out out/steps                       # a few steps, saved
    python preprocessing_steps.py --state out/steps --steps 5 8 11 --out out/steps2 --duration 10              # more steps, from the saved ones
    python preprocessing_steps.py --session-dir <session> --max-seconds 30 --out out/train30                  # training layout, first 30 s
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import feature_extraction as fe
import loop_features as lf
import preprocessing as pre
from utils import add_flags, configure, describe, echo, say
from utils import progress as tqdm_progress     # `progress` is also an argument name of run_preprocessing

# ======================================================================================================================
# The 23 steps (names of `configs/fivemin.yaml -> preprocess_steps`, in the order of that file)
# ======================================================================================================================
STEP_NAMES = (
    "range-grids", "loop-grids", "fine-grids-quarter", "fine-grids-eighth", "selection-maps", "bsm-stream", "spa-stream",
    "coherence-streams", "coherence-streams-b", "beat-raw-windows", "beat-tokens", "beat-times", "channel-grouped-streams",
    "high-frequency-stream", "fine-readings-dbp", "fine-readings-sbp", "fine-readings-grouped", "beat-tokens-fine", "token-copy",
    "channel-beat-tokens", "loop-beat-tokens", "fine-beat-tokens-cb", "chest-slots")
SKIPPED_STEPS = (7, 12, 19)                 # nothing is computed: no deployed network reads their output
NOT_BY_DEFAULT = (10,)                      # steps=None does not run step 10: step 11 repeats its work (see step_10 docstring)

COARSE_READINGS = (0, -1, 1)                # read from the 512-point grid
QUARTER_READINGS = (3, -3)                  # read from the 1024-point grid
EIGHTH_READINGS = (4, -4, 5, -5)            # read from the 2048-point grid
FINE_READINGS = QUARTER_READINGS + EIGHTH_READINGS

# One line per step for `--list` and the README: (inputs, outputs).  `results[<name>]` is the dict of outputs.
STEP_TABLE = {
    1: ("adc", "grid512, grid1024, grid2048"),
    2: ("adc", "grid_loops"),
    3: ("adc (or the grids of step 1)", "grid1024"),
    4: ("adc (or the grids of step 1)", "grid2048"),
    5: ("grid512, invalid", "maps{m40, chest, sbp_c40}, start_s, all_maps"),
    6: ("grid512, invalid, m40 (step 5)", "maps{bsm}, start_s"),
    7: ("-", "None (skipped)"),
    8: ("grid512, invalid, [all_maps]", "maps{xr}, start_s"),
    9: ("grid512, invalid, [all_maps]", "maps{xra}, start_s"),
    10: ("grid512, invalid", "raw10, raw20 {ph, env, bpl} (not run by default)"),
    11: ("grid512, invalid", "tok10, tok20 (beat tokens of readings 0, -1, 1)"),
    12: ("-", "None (skipped)"),
    13: ("grid512, invalid, [all_maps]", "maps{xr_rx, xra_rx}, start_s"),
    14: ("grid512, invalid, [all_maps]", "maps{hf}, start_s"),
    15: ("grid1024, grid2048, invalid", "maps{m40, chest, bsm, xr, xra, hf}, start_s, all_maps"),
    16: ("grid1024, grid2048, invalid, [all_maps]", "maps{sbp_c40}, start_s"),
    17: ("grid1024, grid2048, invalid, [all_maps]", "maps{xr_rx, xra_rx}, start_s"),
    18: ("grid1024, grid2048, invalid", "tok10, tok20 (beat tokens of the fine readings)"),
    19: ("-", "None (skipped)"),
    20: ("tokens of step 11", "block10, block20 (chest-anchored 33-channel block)"),
    21: ("grid_loops, invalid, tok10[0]", "loop10_W (single-loop tokens)"),
    22: ("tokens of step 18", "block10, block20"),
    23: ("tokens of steps 11 and 18", "cand10, slots10, cand20, slots20"),
}


class StepInputError(RuntimeError):
    """A step was asked to run but an earlier result it needs is missing (the message names the step to run first)."""


# ======================================================================================================================
# Small shared helpers (window layout of the two modes, readings from grids, picking keys from the map pass)
# ======================================================================================================================
def _n_frames(invalid, duration_s) -> int:
    """Frames used: the whole array (training) or the first duration_s * 200 frames (measurement)."""
    if duration_s is None:
        return len(invalid)
    n = int(duration_s * fe.FRAME_RATE_HZ)
    if len(invalid) < n:
        raise ValueError(f"the data hold {len(invalid)} frames but duration_s = {duration_s} s needs {n}")
    return n


def _map_starts(n_frames, duration_s, go):
    """Start frames of the 10-s map windows of reading `go`: measurement = 0, 10, 20 s; training = 2-s step (reading 0) / 10-s step."""
    if duration_s is None:
        return fe.training_window_starts(n_frames, go)
    return fe.window_starts(n_frames)


def _sbp_readings(duration_s):
    """Readings that get an SBP map: training (0, -1, 1) as `build_training_features`; measurement `deployed_needs` (5 readings at 10 s, else 3)."""
    return fe.READINGS_3 if duration_s is None else fe.deployed_needs(duration_s)["sbp"]


def _token_readings(duration_s, window_s):
    """Readings that get beat tokens of `window_s` seconds: training all 9; measurement `deployed_needs` (20-s tokens only at 5 readings, from 20 s)."""
    if duration_s is None:
        return fe.READING_IDS
    return fe.deployed_needs(duration_s).get("tok10" if window_s == 10 else "tok20", ())


def _token_starts(n_frames, duration_s, window_s, go):
    """Start frames of the token windows: training = `training_window_starts`; measurement = non-overlapping 10-s steps."""
    if duration_s is None:
        return fe.training_window_starts(n_frames, go, window_s)
    return fe.window_starts(n_frames, window_s * fe.FRAME_RATE_HZ, fe.WINDOW_FRAMES)


def _raw_readings(grids, readings, n_frames):
    """{go: (n, 12, 18) complex64} readings, HPF compensated, invalid frames NOT filled (input of the beat tokens). grids = (g512, g1024, g2048), unused entries None."""
    return {go: pre.read_reading(grids, go)[:n_frames] for go in readings}


def _filled_readings(grids, invalid, readings, n_frames):
    """{go: (n, 12, 18) complex64} readings with invalid frames linearly interpolated over the measurement (input of the maps)."""
    return {go: pre.fill_invalid(pre.read_reading(grids, go)[:n_frames], invalid[:n_frames]) for go in readings}


def _map_pass(grids, invalid, duration_s, readings, device):
    """ONE pass of `fe.compute_window_maps` over `readings` (all keys). Returns all_maps {go: {key: (nW, ...)}}."""
    n = _n_frames(invalid, duration_s)
    filled = _filled_readings(grids, invalid, readings, n)
    starts = {go: _map_starts(n, duration_s, go) for go in readings}
    sbp = [go for go in _sbp_readings(duration_s) if go in readings]
    return fe.compute_window_maps(filled, starts, sbp, device)


def _pick_maps(all_maps, invalid, duration_s, readings, names):
    """Output dict of a map step: {"maps": {go: {name: array}}, "start_s": {go: (nW,) seconds}} with only `names` of `all_maps` (no copy)."""
    n = _n_frames(invalid, duration_s)
    maps = {go: {name: all_maps[go][name] for name in names if name in all_maps[go]} for go in readings if go in all_maps}
    start_s = {go: np.array(_map_starts(n, duration_s, go)) / fe.FRAME_RATE_HZ for go in maps}
    return {"maps": maps, "start_s": start_s}


def _token_pass(grids, invalid, duration_s, readings, threads):
    """Beat tokens of `readings` for 10-s and (when the mode has them) 20-s windows: {"tok10": {go: stacked dict}, "tok20": {...}}."""
    n = _n_frames(invalid, duration_s)
    raw = _raw_readings(grids, readings, n)
    out = {}
    for window_s, key in ((10, "tok10"), (20, "tok20")):
        starts = {go: _token_starts(n, duration_s, window_s, go) for go in _token_readings(duration_s, window_s) if go in readings}
        starts = {go: s for go, s in starts.items() if len(s)}
        if starts:
            out[key] = fe.compute_token_windows(raw, invalid[:n], starts, window_s, threads)
    return out


def _anchored_blocks(tokens):
    """{go: stacked tokens} -> {go: block dict (W, m, tk, rr, T, block_start)} with `fe.beat_block_input` (block at the reading's own chest)."""
    out = {}
    for go, entry in tokens.items():
        block, start = fe.beat_block_input(entry)
        block["block_start"] = start
        out[go] = block
    return out


def _first_leaf(value):
    """For the shape log: an array stays itself; a nested dict is shown by its first array (and the number of entries in the label-free line)."""
    while isinstance(value, dict) and value:
        value = next(iter(value.values()))
    return value


def _skipped(number, why):
    say(f"step {number:02d} skipped: not used by the deployed networks")
    return None


# ======================================================================================================================
# Step 00 (not one of the 23): read the raw frames
# ======================================================================================================================
def step_00_load(session_dir, start_s=None, duration_s=None, max_seconds=None):
    """Load the raw ADC frames (the research builders read them from the session folder themselves).

    INPUTS   session_dir: folder with adc_data.bin, frame_clock.csv, steps.csv.
             start_s, duration_s: a measurement [start_s, start_s + duration_s) in seconds after the start of the radar step (mode a),
             or duration_s=None for the whole radar step (mode b); max_seconds (mode b only): keep only the first seconds.
    OUTPUTS  {"adc": (n, 24576) int16 (mode b: read-only memory map), "invalid": (n,) bool  frame lost (missing_bytes > 0)}
    Calls    preprocessing.load_measurement / preprocessing.load_radar_step."""
    if duration_s is None:
        return dict(zip(("adc", "invalid"), pre.load_radar_step(session_dir, max_seconds)))
    return dict(zip(("adc", "invalid"), pre.load_measurement(session_dir, 0.0 if start_s is None else start_s, duration_s)))


# ======================================================================================================================
# Steps 01 - 04: range grids
# ======================================================================================================================
def step_01_range_grids(adc, threads=4, chunk=25):
    """Step 01 range-grids: ADC -> range FFT grids.

    Maths: c = I + jQ of every chirp, DC (mean over the 256 samples) removed, FFT of 512 / 1024 / 2048 points (zero padded), first bins,
    mean over the 4 loops, / 128.  One pass over the data gives all three grids, so this step returns the 1024 / 2048 grids too
    (steps 03 / 04 hand them on instead of repeating the FFT).
    INPUTS   adc: (n, 24576) int16 (array or memory map), 200 frames/s; threads, chunk: parallel FFT chunks (no effect on the result).
    OUTPUTS  grid512  (n, 12, 42) complex64  bin m of the 512-point FFT (256-grid position m / 2)
             grid1024 (n, 12, 42) complex64  bin 2q + 1 of the 1024-point FFT (position (2q + 1) / 4)
             grid2048 (n, 12, 84) complex64  bin 2e + 1 of the 2048-point FFT (position (2e + 1) / 8)
    Calls    preprocessing.compute_range_grids.   Research cache: runs_5min/cache/adc512 (the 512 grid; the others are the grids of steps 03 / 04)."""
    grid512, grid1024, grid2048 = pre.compute_range_grids(adc, threads=threads, chunk=chunk)
    return {"grid512": grid512, "grid1024": grid1024, "grid2048": grid2048}


def step_02_loop_grids(adc, threads=4, chunk=25):
    """Step 02 loop-grids: ADC -> 512-point range grid with the 4 chirp loops kept apart (not averaged).

    Maths: as step 01 for the 512-point grid, without the mean over the loops.  Only used by step 21 (training augmentation).
    INPUTS   adc: (n, 24576) int16.
    OUTPUTS  grid_loops (n, 4 loops, 12, 42) complex64
    Calls    loop_features.compute_loop_range_grids.   Research cache: runs_5min/chan/cache/adc512L."""
    return {"grid_loops": lf.compute_loop_range_grids(adc, threads, chunk)}


def step_03_fine_grids_quarter(adc=None, grids=None, threads=4, chunk=25):
    """Step 03 fine-grids-quarter: ADC -> 1024-point grid (quarter-bin readings +3, -3).

    Maths: as step 01 with a 1024-point FFT, odd bins 2q + 1 (256-grid position (2q + 1) / 4).
    INPUTS   adc (n, 24576) int16, OR grids = the output dict of step 01 (then nothing is computed, the array is handed on).
    OUTPUTS  grid1024 (n, 12, 42) complex64
    RECOMPUTATION: `compute_range_grids` makes the three grids in one pass; given only `adc` this step runs that pass and keeps the
    1024 grid (the same cost as step 01).  Give `grids` to avoid it.
    Calls    preprocessing.compute_range_grids.   Research cache: runs_5min/newn7/cache_q."""
    if grids is not None:
        return {"grid1024": grids["grid1024"]}
    return {"grid1024": step_01_range_grids(adc, threads, chunk)["grid1024"]}


def step_04_fine_grids_eighth(adc=None, grids=None, threads=4, chunk=25):
    """Step 04 fine-grids-eighth: ADC -> 2048-point grid (eighth-bin readings +4, -4, +5, -5).

    Maths: as step 01 with a 2048-point FFT, odd bins 2e + 1 (256-grid position (2e + 1) / 8).
    INPUTS   adc (n, 24576) int16, OR grids = the output dict of step 01 (then the array is handed on).
    OUTPUTS  grid2048 (n, 12, 84) complex64
    RECOMPUTATION: as step 03 (one pass makes all three grids).
    Calls    preprocessing.compute_range_grids.   Research cache: runs_5min/newn7/cache_e."""
    if grids is not None:
        return {"grid2048": grids["grid2048"]}
    return {"grid2048": step_01_range_grids(adc, threads, chunk)["grid2048"]}


# ======================================================================================================================
# Steps 05 - 09, 13, 14: maps and streams of the readings 0, -1, +1
# All map steps return {"maps": {go: {name: (nW, ...) float32}}, "start_s": {go: (nW,) float64 seconds}}.
# ======================================================================================================================
def step_05_selection_maps(grid512, invalid, duration_s=None, device="cpu"):
    """Step 05 selection-maps: DBP map m40, chest bin and SBP map sbp_c40 of the readings 0, -1, +1.

    Maths: s = window mean, zd = z - s.  m40 = log10 of 40 log-frequency cells (0.1-50 Hz) of the multitaper power (4-s segments, DPSS K=3, NW=2)
    of zd.  sbp_c40: same cells for the phase-modulation part Im[zd conj(s)] / |s|, Hadamard over the 4 RX, one 10-s segment, 5 tapers.
    chest = argmax over bins 6..16 of the 0.1-0.6 Hz power of m40.
    INPUTS   grid512 (n, 12, 42) complex64 (step 01), invalid (n,) bool, duration_s (None = training layout), device ("cpu" is the reference).
    OUTPUTS  maps[go]["m40"]     (nW, 12, 18, 40) float32     go in 0, -1, 1
             maps[go]["chest"]   (nW,) int  absolute chest bin
             maps[go]["sbp_c40"] (nW, 12, 18, 40) float32     only for the readings of `_sbp_readings(duration_s)`
             start_s[go]         (nW,) float64 seconds
             all_maps[go]        the complete result of the pass (m40, hf, xr, xra, xr_rx, xra_rx, bsm, chest, sbp_c40): the steps
                                 08, 09, 13, 14 take their keys from it instead of repeating the pass (step 06 needs only m40).
    Calls    feature_extraction.compute_window_maps (-> WindowMapComputer.compute).   Research cache: runs_5min/rsel/cache/maps."""
    all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    out = _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("m40", "chest", "sbp_c40"))
    out["all_maps"] = all_maps
    return out


def step_06_bsm_stream(grid512, invalid, m40, duration_s=None):
    """Step 06 bsm-stream: beat-synchronous morphology stream "bsm" of the readings 0, -1, +1.

    Maths: d_b(t) = power-weighted small-angle phase change over the 12 channels, band-passed 0.7-20 Hz; beat period T0 from the autocorrelation
    of the 0.7-3 Hz band over the bins chest+1 .. chest+9; every bin folded at T0 into 40 phase cells -> (folded waveform / RMS, log10 RMS, periodicity).
    INPUTS   grid512 (n, 12, 42) complex64, invalid (n,) bool, m40 {go: (nW, 12, 18, 40) float32} from step 05 (gives the chest bin).
             No recomputation of the maps: only the bsm of each window is computed.
    OUTPUTS  maps[go]["bsm"] (nW, 3, 18, 40) float32; start_s[go]
    Calls    feature_extraction.beat_synchronous_morphology.   Research cache: runs_5min/feat/cache2."""
    n = _n_frames(invalid, duration_s)
    filled = _filled_readings((grid512, None, None), invalid, COARSE_READINGS, n)
    maps, start_s = {}, {}
    for go in tqdm_progress(COARSE_READINGS, desc="bsm readings", unit="reading", leave=False):
        starts = _map_starts(n, duration_s, go)
        windows = [filled[go][a:a + fe.WINDOW_FRAMES].astype(np.complex128) for a in starts]
        maps[go] = {"bsm": np.stack([fe.beat_synchronous_morphology(w, m40[go][i]) for i, w in enumerate(windows)])}
        start_s[go] = np.array(starts) / fe.FRAME_RATE_HZ
    return {"maps": maps, "start_s": start_s}


def step_07_spa_stream(*_unused):
    """Step 07 spa-stream: NOT COMPUTED (returns None).

    Research: `feat/build_feat.py` writes the "spa" feature maps (runs_5min/feat/cache).  The only reader is the research driver of the NXa2n
    network family (through N8_FC).  The deployed `dbp-learned-bin-selector-cnn` (NXa2n_dbp) reads the streams ("bsm", "xr", "xra"); no deployed
    network reads "spa", so v8.2 needs nothing from this step (feature_extraction.py header: "dropped").
    INPUTS   none.   OUTPUTS  None."""
    return _skipped(7, "spa")


def step_08_coherence_streams(grid512=None, invalid=None, all_maps=None, duration_s=None, device="cpu"):
    """Step 08 coherence-streams: stream "xr" (cardiac coherency of every bin with the chest bin) of the readings 0, -1, +1.

    Maths: pm = Im[zd conj(s)] / |s| (phase modulation); X = multitaper FFT of pm (4-s segments, DPSS K=3); gamma_b = sum_c conj(X_chest) X_b /
    sqrt(sum |X_chest|^2 sum |X_b|^2) in 40 positive-frequency cells; stored as Re, Im, |gamma|^2.  (The research builder also writes csp, psd, ...:
    no deployed network reads them.)
    INPUTS   invalid (n,) bool; all_maps from step 05 (preferred), OR grid512 (n, 12, 42) complex64 (then the whole map pass is repeated).
    OUTPUTS  maps[go]["xr"] (nW, 3, 18, 40) float32; start_s[go]
    Calls    feature_extraction.compute_window_maps (only when all_maps is None).   Research cache: runs_5min/newsp/cache."""
    if all_maps is None:
        all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("xr",))


def step_09_coherence_streams_b(grid512=None, invalid=None, all_maps=None, duration_s=None, device="cpu"):
    """Step 09 coherence-streams-b: stream "xra" (coherency of adjacent bins b, b + 1) of the readings 0, -1, +1.

    Maths: as step 08 with gamma_b = coherency of the pair (b, b + 1); the last bin is set to 1.  (xrt, xrc of the research builder: not deployed.)
    INPUTS / OUTPUTS as step 08 with maps[go]["xra"] (nW, 3, 18, 40) float32.
    Calls    feature_extraction.compute_window_maps (only when all_maps is None).   Research cache: runs_5min/newsp/cache_b."""
    if all_maps is None:
        all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("xra",))


# ======================================================================================================================
# Steps 10 - 12: beat windows, beat tokens, beat times
# ======================================================================================================================
def step_10_beat_raw_windows(grid512, invalid, duration_s=None):
    """Step 10 beat-raw-windows: displacement, envelope and band powers of the 10-s and 20-s windows of the readings 0, -1, +1.

    Maths: filled window -> Taubin circle centre per (channel, bin) -> unwrapped phase x lambda / (4 pi) (mm) -> mean over the 4 RX of each TX ->
    ph (0.5-45 Hz band, decimated to 100 Hz), env (|Hilbert| of the 10-50 Hz band, 8 Hz low-pass, 100 Hz); bpl = log10 band powers (4 bands).
    INPUTS   grid512, invalid, duration_s.
    OUTPUTS  raw10 / raw20 [go] = {"ph": (nW, 3, 18, T/2) float32 mm, "env": same, "bpl": (nW, 3, 18, 4) float32, "start_s": (nW,)}   (T = frames of the window)
    RECOMPUTATION: `feature_extraction.compute_beat_tokens` (step 11) computes ph, env, bpl internally and does not accept them, so step 11 repeats this
    work.  Therefore `run_preprocessing` does NOT run step 10 unless it is asked for (`steps=[10]` or `steps=None` with `include_raw_windows=True`).
    Calls    feature_extraction.displacement_and_envelope, feature_extraction.band_powers.   Research cache: runs_5min/rselb/cache/raw10, raw20."""
    n = _n_frames(invalid, duration_s)
    raw = _raw_readings((grid512, None, None), COARSE_READINGS, n)
    out = {}
    for window_s in (10, 20):
        frames = window_s * fe.FRAME_RATE_HZ
        per_reading = {}
        for go in [g for g in _token_readings(duration_s, window_s) if g in COARSE_READINGS]:
            starts = _token_starts(n, duration_s, window_s, go)
            if not starts:
                continue
            ph, env, bpl = [], [], []
            for a in tqdm_progress(starts, desc=f"raw windows {window_s} s, reading {go}", unit="window", leave=False):
                window, bad = raw[go][a:a + frames], invalid[a:a + frames]
                p, e = fe.displacement_and_envelope(window, bad)
                ph.append(p), env.append(e), bpl.append(fe.band_powers(window, bad))
            per_reading[go] = {"ph": np.stack(ph), "env": np.stack(env), "bpl": np.stack(bpl), "start_s": np.array(starts) / fe.FRAME_RATE_HZ}
        if per_reading:
            out[f"raw{window_s}"] = per_reading
    return out


def step_11_beat_tokens(grid512, invalid, duration_s=None, threads=4):
    """Step 11 beat-tokens: chest-anchored beat tokens (all 3 TX) of the readings 0, -1, +1, for 10-s and 20-s windows.

    Maths: per window: ph, env, bpl (see step 10); beat chest = argmax of the TX-mean breathing power over bins 4..19; beat times and period T
    by the "P" segmentation; each beat cut and resampled to 64 samples in 2 bands (displacement, SCG envelope) over the 48 channels (3 TX x 16 bins).
    INPUTS   grid512 (n, 12, 42) complex64, invalid (n,) bool, duration_s (None = training layout), threads.
    OUTPUTS  tok10[go], tok20[go] (tok20 only for duration_s >= 20 or in training), each a dict stacked over nW windows:
             W (nW, K, 48, 2, 64) float16 (K = 24 for 10 s, 48 for 20 s), m / tk / rr (nW, K), T / ci / cf (nW,), seg (nW, 3), per (nW, 3, 16, 2),
             bpl (nW, 3, 16, 4), cbins (nW, 5), start (nW,) seconds.
    Calls    feature_extraction.compute_token_windows (-> compute_beat_tokens).   Research cache: runs_5min/rselb/cache/tokrb3_10_P.npz, tokrb3_20_P.npz."""
    return _token_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, threads)


def step_12_beat_times(*_unused):
    """Step 12 beat-times: NOT COMPUTED (returns None).

    Research: `newn9/build_t.py` writes the beat-time / period maps "tmx" and "tmt" (runs_5min/newn9/cache_t) from the chest, the coherence streams
    and the tokens.  Their readers are research experiments of the N9 family (and step 13 of the research chain, which only needs the cache files to
    exist); no deployed v8.2 network reads tmx / tmt (feature_extraction.py header: "dropped").  The beat times that the beat networks use are the
    `tk` / `rr` / `T` of step 11.
    INPUTS   none.   OUTPUTS  None."""
    return _skipped(12, "beat-times")


def step_13_channel_grouped_streams(grid512=None, invalid=None, all_maps=None, duration_s=None, device="cpu"):
    """Step 13 channel-grouped-streams: xr and xra with the channel sums restricted to the 4 RX groups (option "rx") of the readings 0, -1, +1.

    Maths: as steps 08 / 09, but the sums over the 12 channels run over the 3 TX of each RX (group g = channels g, g + 4, g + 8), so 4 groups x (Re, Im, |.|^2).
    (The research builder also groups by tx and ch: not deployed.)
    INPUTS   invalid, all_maps from step 05 (preferred) OR grid512 (then the map pass is repeated).
    OUTPUTS  maps[go]["xr_rx"], maps[go]["xra_rx"] (nW, 12, 18, 40) float32; start_s[go]
    Calls    feature_extraction.compute_window_maps (only when all_maps is None).   Research cache: runs_5min/newn11/cache_g."""
    if all_maps is None:
        all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("xr_rx", "xra_rx"))


def step_14_high_frequency_stream(grid512=None, invalid=None, all_maps=None, duration_s=None, device="cpu"):
    """Step 14 high-frequency-stream: stream "hf" (the DBP power map over 50-100 Hz) of the readings 0, -1, +1.

    Maths: the multitaper power of zd (step 05) in 40 log cells over 50-100 Hz.  (The common-motion maps pcr, xrp, ... of the research builder are not deployed.)
    INPUTS   invalid, all_maps from step 05 (preferred) OR grid512.
    OUTPUTS  maps[go]["hf"] (nW, 12, 18, 40) float32; start_s[go]
    Calls    feature_extraction.compute_window_maps (only when all_maps is None).   Research cache: scratch/n7/cache_a."""
    if all_maps is None:
        all_maps = _map_pass((grid512, None, None), invalid, duration_s, COARSE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, COARSE_READINGS, ("hf",))


# ======================================================================================================================
# Steps 15 - 17: maps and streams of the fine readings (+-1/4, +-1/8, +-3/8 bin): the same functions as steps 05 - 14 with other reading ids
# ======================================================================================================================
def step_15_fine_readings_dbp(grid1024, grid2048, invalid, duration_s=None, device="cpu"):
    """Step 15 fine-readings-dbp: DBP maps and streams of the fine readings +3, -3 (1024 grid) and +4, -4, +5, -5 (2048 grid).

    Maths: as steps 05, 06, 08, 09, 14 (m40, chest, bsm, xr, xra, hf) with the readings read at the sub-bin offsets 1/4, 1/8, 3/8.
    INPUTS   grid1024 (n, 12, 42) complex64 (step 03), grid2048 (n, 12, 84) complex64 (step 04), invalid (n,) bool, duration_s, device.
    OUTPUTS  maps[go]{m40, chest, bsm, xr, xra, hf} (nW, ...) as in steps 05-14, go in FINE_READINGS; start_s[go];
             all_maps[go]: the complete pass of the fine readings (adds xr_rx, xra_rx and sbp_c40 where the mode needs it) for steps 16 and 17.
    Calls    feature_extraction.compute_window_maps.   Research caches: scratch/n7/cache_qm, cache_qm8 (the raw beat windows rawq10 / rawe10 are the
    intermediates of step 18 and are not stored)."""
    all_maps = _map_pass((None, grid1024, grid2048), invalid, duration_s, FINE_READINGS, device)
    out = _pick_maps(all_maps, invalid, duration_s, FINE_READINGS, ("m40", "chest", "bsm", "xr", "xra", "hf"))
    out["all_maps"] = all_maps
    return out


def step_16_fine_readings_sbp(grid1024=None, grid2048=None, invalid=None, all_maps=None, duration_s=None, device="cpu"):
    """Step 16 fine-readings-sbp: SBP map sbp_c40 at the fine readings that the mode uses.

    Maths: as sbp_c40 of step 05 at the fine readings.  Which readings: measurement of 10 s = +3, -3 (the deployed 5 SBP readings are 0, -1, 1, 3, -3);
    measurement of 20 / 30 s and the training layout (`build_training_features`: SBP maps at 0, -1, 1 only) = none, then the outputs are empty dicts.
    INPUTS   invalid, all_maps from step 15 (preferred) OR grid1024 + grid2048 (then the fine map pass is repeated).
    OUTPUTS  maps[go]["sbp_c40"] (nW, 12, 18, 40) float32; start_s[go]
    Calls    feature_extraction.compute_window_maps (only when all_maps is None).
    Research caches: scratch/n7/cache_qs, cache_qs8, runs_5min/newn7/cache_qt (the 20-s raw windows and cache_raw30q belong to the 20/30-s fine variants
    that v8.2 does not use)."""
    if all_maps is None:
        all_maps = _map_pass((None, grid1024, grid2048), invalid, duration_s, FINE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, FINE_READINGS, ("sbp_c40",))


def step_17_fine_readings_grouped(grid1024=None, grid2048=None, invalid=None, all_maps=None, duration_s=None, device="cpu"):
    """Step 17 fine-readings-grouped: xr_rx and xra_rx (per-RX grouped streams, step 13) at the fine readings.

    INPUTS   invalid, all_maps from step 15 (preferred) OR grid1024 + grid2048.
    OUTPUTS  maps[go]["xr_rx"], maps[go]["xra_rx"] (nW, 12, 18, 40) float32; start_s[go]
    Calls    feature_extraction.compute_window_maps (only when all_maps is None).   Research cache: runs_5min/newn7/cache_qg."""
    if all_maps is None:
        all_maps = _map_pass((None, grid1024, grid2048), invalid, duration_s, FINE_READINGS, device)
    return _pick_maps(all_maps, invalid, duration_s, FINE_READINGS, ("xr_rx", "xra_rx"))


def step_18_beat_tokens_fine(grid1024, grid2048, invalid, duration_s=None, threads=4):
    """Step 18 beat-tokens-fine: beat tokens (step 11) of the fine readings.

    INPUTS   grid1024, grid2048, invalid, duration_s, threads.
    OUTPUTS  tok10[go] for the 6 fine readings and tok20[go] (measurement >= 20 s: readings 3, -3; training: all fine readings): stacked token
             dicts as in step 11.
    Calls    feature_extraction.compute_token_windows.   Research caches: scratch/n7/tokq_part, toke_part."""
    return _token_pass((None, grid1024, grid2048), invalid, duration_s, FINE_READINGS, threads)


def step_19_token_copy(*_unused):
    """Step 19 token-copy: NOT COMPUTED (returns None).

    Research: a file link, scratch/cache/tokrb3_10_P.npz -> runs_5min/rselb/cache/tokrb3_10_P.npz (the same file under a second name, so that the
    later research steps find it).  There is no data to compute: in this code the tokens of step 11 are passed directly to steps 20, 21, 22, 23.
    INPUTS   none.   OUTPUTS  None."""
    return _skipped(19, "token-copy")


# ======================================================================================================================
# Steps 20 - 23: network inputs of the beat networks and the training augmentation
# ======================================================================================================================
def step_20_channel_beat_tokens(tokens):
    """Step 20 channel-beat-tokens: the chest-anchored block of 11 bins x 3 TX = 33 channels, the input of the beat networks.

    Maths: block start = clip(chest - 1, 0, 16 - 11) (index into the search bins 4..19); channels TX-major (TX1 bins, TX3 bins, TX2 bins); float32.
    INPUTS   tokens: the output dict of step 11 ({"tok10": {go: ...}, "tok20": {go: ...}}).
    OUTPUTS  block10[go], block20[go] = {"W": (nW, K, 33, 2, 64) float32, "m", "tk", "rr": (nW, K), "T": (nW,) float64, "block_start": (nW,) int}
    Calls    feature_extraction.beat_block_input.   Research cache: runs_5min/chanb/cache/cb10_* ("cb10_W_T3")."""
    return {f"block{key[3:]}": _anchored_blocks(value) for key, value in tokens.items()}


def step_21_loop_beat_tokens(grid_loops, invalid, tokens10_reading0, threads=4):
    """Step 21 loop-beat-tokens: single-loop beat tokens, the "L12" training augmentation of the 10-s beat network (laug).

    Maths: the same beats (times, period, chest block of the loop-mean tokens) cut from the displacement / envelope computed from ONE chirp loop
    instead of the loop mean, for each of the 4 loops.
    INPUTS   grid_loops (n, 4, 12, 42) complex64 (step 02), invalid (n,) bool, tokens10_reading0: results["beat-tokens"]["tok10"][0] (step 11),
             threads.  The windows are those of the tokens (`start`), so the result matches the mode of step 11.
    OUTPUTS  loop10_W (nW, 24, 4, 33, 2, 64) float16
    Calls    loop_features.build_loop_tokens.   Research cache: runs_5min/chanb/cache cbL10_* ("W_L12")."""
    n = len(invalid)
    loops = lf.build_loop_tokens(grid_loops[:n], invalid, tokens10_reading0, 10, threads)
    return {"loop10_W": loops}


def step_22_fine_beat_tokens_cb(tokens_fine):
    """Step 22 fine-beat-tokens-cb: the anchored 33-channel block (step 20) of the fine-reading tokens.

    INPUTS   tokens_fine: the output dict of step 18.
    OUTPUTS  block10[go], block20[go] as in step 20, go in the fine readings.
    Calls    feature_extraction.beat_block_input.   Research cache: scratch/n7/cbq/cb10_q3.npz (the research tool tok2cb.py)."""
    return {f"block{key[3:]}": _anchored_blocks(value) for key, value in tokens_fine.items()}


def step_23_chest_slots(tokens, tokens_fine=None):
    """Step 23 chest-slots: chest candidates and the "slot" rows of the chest test-time augmentation of the beat networks.

    Maths: candidates = up to 3 local maxima of the TX-mean breathing power (>= 2 bins apart) of reading 0, with the fractional bin; for each
    reading and each candidate the 33-channel block is anchored at the candidate (shifted by the reading's offset); slot 0 = the reading's own chest.
    INPUTS   tokens: output of step 11 (reading 0 is required: the candidates come from its `bpl`); tokens_fine: output of step 18 or None.
             Training layout: the other readings have fewer windows than reading 0; they use the candidates of the reading-0 windows with the same `start`.
    OUTPUTS  cand10 / cand20 = {"index": (nW, 3) int (-1 = none), "frac": (nW, 3), "w_breathing": (nW, 3), "w_cardiac": (nW, 3)}
             slots10[go] / slots20[go] = {"W": (4 nW, K, 33, 2, 64) float32, "m", "tk", "rr": (4 nW, K), "T": (4 nW,)}   rows are slot-major (slot, window)
    Calls    feature_extraction.chest_candidates, feature_extraction.beat_input_with_candidates.   Research cache: runs_5min/newn12/cache18 (cb10_slots.npz)."""
    out = {}
    for key in tokens:
        merged = dict(tokens[key])
        if tokens_fine is not None and key in tokens_fine:
            merged.update(tokens_fine[key])
        index, frac, w_breathing, w_cardiac = fe.chest_candidates(merged[0]["bpl"])
        suffix = key[3:]
        out[f"cand{suffix}"] = {"index": index, "frac": frac, "w_breathing": w_breathing, "w_cardiac": w_cardiac}
        # A reading whose windows are a subset of those of reading 0 (training layout: 10-s step vs 2-s step) uses the candidate rows of the same start time.
        starts0 = list(merged[0]["start"])
        rows = {go: [starts0.index(a) for a in merged[go]["start"]] for go in merged}
        out[f"slots{suffix}"] = {go: fe.beat_input_with_candidates(merged[go], index[rows[go]], frac[rows[go]], go) for go in merged}
    return out


# ======================================================================================================================
# Saving and loading results (one .npz per step; nested dict keys joined with "/"; the same array stored once)
# ======================================================================================================================
def _flatten(prefix, value, out):
    """Nested dict -> {"a/b/c": array}; scalars become 0-d arrays. Dict keys (reading ids) are written with str()."""
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}/{key}" if prefix else str(key), item, out)
    else:
        out[prefix] = value


def _key(part):
    """"-3" -> -3 (reading ids come back as int), other names unchanged."""
    return int(part) if part.lstrip("-").isdigit() else part


def save_results(results, folder, include_adc=False):
    """Write `results` to `folder`: `NN_<step name>.npz` per step (skipped steps are not written), `meta.json`.

    The raw ADC (`results["load"]["adc"]`) is not written unless include_adc (it is re-read from the session).  An array that appears in two steps
    (the grids of step 01 handed on by 03 / 04, the pass `all_maps` of step 05 picked by 06 ... 14) is stored once; the second place holds a reference."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    first_place = {}                                        # id(array) -> (array, "<step>/<key>")
    for name, output in results.items():
        if name == "meta":
            (folder / "meta.json").write_text(json.dumps(output))
            continue
        if output is None:
            continue
        flat = {}
        _flatten("", output, flat)
        if name == "load" and not include_adc:
            flat.pop("adc", None)
        stored = {}
        for key, array in flat.items():
            big = isinstance(array, np.ndarray) and array.size > 1000
            if big and id(array) in first_place:
                stored[key] = np.array("@alias:" + first_place[id(array)][1])
                continue
            if big:
                first_place[id(array)] = (array, f"{name}/{key}")
            stored[key] = np.asarray(array)
        number = STEP_NAMES.index(name) + 1 if name in STEP_NAMES else 0
        np.savez(folder / f"{number:02d}_{name}.npz", **stored)


def load_results(folder, names=None):
    """Read what `save_results` wrote: {step name: nested dict of arrays} (+ "meta"). names: only these steps (references to other steps are followed)."""
    folder = Path(folder)
    flats = {}
    for path in sorted(folder.glob("[0-9][0-9]_*.npz")):
        name = path.stem[3:]
        with np.load(path, allow_pickle=False) as z:
            flats[name] = {key: z[key] for key in z.files}
    for flat in flats.values():                              # follow the references
        for key, value in flat.items():
            if value.dtype.kind == "U":
                step, _, source_key = str(value)[len("@alias:"):].partition("/")
                flat[key] = flats[step][source_key]
    results = {}
    for name, flat in flats.items():
        if names is not None and name not in names:
            continue
        nested = {}
        for key, array in flat.items():
            parts = [_key(p) for p in key.split("/")]
            node = nested
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = array
        results[name] = nested
    if (folder / "meta.json").exists():
        results["meta"] = json.loads((folder / "meta.json").read_text())
    return results


# ======================================================================================================================
# The aggregate function
# ======================================================================================================================
def _selected(steps, skip, include_raw_windows):
    """Step numbers to run (sorted): steps = None -> all 23 (except 10 unless include_raw_windows); names or numbers accepted."""
    def number(item):
        if isinstance(item, (int, np.integer)):
            if not 1 <= item <= 23:
                raise ValueError(f"step number {item} is not in 1..23")
            return int(item)
        text = str(item)
        if text.isdigit():
            return number(int(text))
        if text not in STEP_NAMES:
            raise ValueError(f"unknown step '{text}'; the names are {', '.join(STEP_NAMES)}")
        return STEP_NAMES.index(text) + 1

    wanted = [n for n in range(1, 24) if include_raw_windows or n not in NOT_BY_DEFAULT] if steps is None else [number(s) for s in steps]
    return sorted(set(wanted) - {number(s) for s in skip})


def _same_mode(meta, start_s, duration_s, max_seconds):
    """The saved results must come from the same measurement as the current call."""
    now = {"start_s": start_s, "duration_s": duration_s, "max_seconds": max_seconds}
    for key, value in now.items():
        if key in meta and meta[key] != value:
            raise StepInputError(f"the saved results were made with {key} = {meta[key]}, this call has {key} = {value}")


def run_preprocessing(session_dir, start_s=None, duration_s=None, steps=None, skip=(), state=None, progress=True, verbose=True,
                      max_seconds=None, threads=4, device="cpu", include_raw_windows=False):
    """Run the 23 preprocessing steps in order and return `results`, a dict keyed by the step names ("range-grids", ..., "chest-slots").

    session_dir   folder with adc_data.bin, frame_clock.csv, steps.csv (no label file is read). May be None when `state` holds "load" and no
                  step needs the raw ADC.
    start_s, duration_s   mode (a), a measurement: duration_s in (10, 20, 30), start_s seconds after the start of the radar step (default 0).
                  mode (b): duration_s=None = the whole 5-minute radar step with the training window layout (start_s must be None).
    steps         None = all steps (without step 10, see `NOT_BY_DEFAULT`), or a list of step numbers / names, e.g. [1, 3] or ["beat-tokens"].
    skip          steps to leave out. A skipped / unselected step is simply absent from `results`.
    state         earlier results: a dict (as returned by this function) or a folder written by `save_results`; they are copied into
                  `results` and used as inputs; a needed result that is missing raises `StepInputError` naming the step to run first.
    progress, verbose     tqdm bars / shape and timing lines (utils.PROGRESS, utils.VERBOSE).
    max_seconds   mode (b): only the first seconds of the radar step.   threads: CPU threads of the FFT and beat tokens.   device: "cpu" or "cuda".
    The raw frames are loaded automatically (as `results["load"] = {"adc", "invalid"}`, step 00) when a selected step needs them."""
    configure(not progress, not verbose)
    if duration_s is None and start_s is not None:
        raise ValueError("start_s needs duration_s; for the whole radar step (training) use start_s=None, duration_s=None")
    if duration_s is not None and duration_s not in (10, 20, 30):
        raise ValueError("duration_s must be 10, 20 or 30 (the deployed measurement lengths) or None (whole radar step)")
    if duration_s is not None and start_s is None:
        start_s = 0.0
    wanted = _selected(steps, skip, include_raw_windows)

    results = {}
    if isinstance(state, (str, Path)):
        state = load_results(state)
    if state:
        results.update(state)
    if "meta" in results:
        _same_mode(results["meta"], start_s, duration_s, max_seconds)
    results["meta"] = {"session": None if session_dir is None else Path(session_dir).name,
                       "start_s": start_s, "duration_s": duration_s, "max_seconds": max_seconds}

    def need(for_step, from_step, key=None):
        """results[<name of from_step>][key]; a clear error if that step has not run (and was not given in `state`)."""
        name = "load" if from_step == 0 else STEP_NAMES[from_step - 1]
        value = results.get(name)
        if value is None or (key is not None and key not in value):
            run_first = "step 00 (load)" if from_step == 0 else f"step {from_step:02d} ({name})"
            raise StepInputError(f"step {for_step:02d} ({STEP_NAMES[for_step - 1]}) needs '{key or name}' from {run_first}: "
                                 f"run it first (steps=[{from_step}, {for_step}]) or pass it in state=")
        return value if key is None else value[key]

    def loaded(need_adc):
        """results["load"], read from the session (step 00) when it is missing (or lacks the adc and `need_adc`)."""
        have = results.get("load")
        if have is None or (need_adc and "adc" not in have):
            if session_dir is None:
                raise StepInputError("the raw frames are needed: give session_dir (or state with 'load')")
            results["load"] = step_00_load(session_dir, start_s, duration_s, max_seconds)
        return results["load"]

    bar = tqdm_progress(total=len(wanted), desc="preprocessing steps", unit="step")

    def finish(number, output, tic):
        results[STEP_NAMES[number - 1]] = output
        if output is not None:                         # a skipped step already printed its "skipped" line
            say(f"step {number:02d} {STEP_NAMES[number - 1]}: {time.time() - tic:.1f} s")
            for key, value in output.items():
                describe(f"  step {number:02d} outputs[{key}]", _first_leaf(value))
        bar.update(1)
        bar.set_postfix_str(f"{number:02d} {STEP_NAMES[number - 1]}")

    # ---------------------------------------------------------------- step 01 range-grids: adc -> grid512, grid1024, grid2048
    if 1 in wanted:
        tic = time.time()
        finish(1, step_01_range_grids(loaded(True)["adc"], threads), tic)

    # ---------------------------------------------------------------- step 02 loop-grids: adc -> grid_loops (4 loops kept)
    if 2 in wanted:
        tic = time.time()
        finish(2, step_02_loop_grids(loaded(True)["adc"], threads), tic)

    # ---------------------------------------------------------------- step 03 fine-grids-quarter: grid1024 (from step 01 when available)
    if 3 in wanted:
        tic = time.time()
        grids = results.get("range-grids")
        if grids is not None:
            finish(3, step_03_fine_grids_quarter(grids=grids), tic)
        else:
            finish(3, step_03_fine_grids_quarter(adc=loaded(True)["adc"], threads=threads), tic)

    # ---------------------------------------------------------------- step 04 fine-grids-eighth: grid2048 (from step 01 when available)
    if 4 in wanted:
        tic = time.time()
        grids = results.get("range-grids")
        if grids is not None:
            finish(4, step_04_fine_grids_eighth(grids=grids), tic)
        else:
            finish(4, step_04_fine_grids_eighth(adc=loaded(True)["adc"], threads=threads), tic)

    # ---------------------------------------------------------------- step 05 selection-maps: m40, chest, sbp_c40 (+ all_maps for 06-14)
    if 5 in wanted:
        tic = time.time()
        finish(5, step_05_selection_maps(need(5, 1, "grid512"), loaded(False)["invalid"], duration_s, device), tic)

    # all_maps of the readings 0, -1, 1: from step 05 (this call or state), used by the steps 08, 09, 13, 14
    coarse_maps = (results.get("selection-maps") or {}).get("all_maps")

    # ---------------------------------------------------------------- step 06 bsm-stream: bsm from the filled readings and m40
    if 6 in wanted:
        tic = time.time()
        m40 = {go: maps["m40"] for go, maps in need(6, 5, "maps").items()}
        finish(6, step_06_bsm_stream(need(6, 1, "grid512"), loaded(False)["invalid"], m40, duration_s), tic)

    # ---------------------------------------------------------------- step 07 spa-stream: skipped (no deployed network reads it)
    if 7 in wanted:
        finish(7, step_07_spa_stream(), time.time())

    # ---------------------------------------------------------------- step 08 coherence-streams: xr
    if 8 in wanted:
        tic = time.time()
        grid512 = None if coarse_maps is not None else need(8, 1, "grid512")
        finish(8, step_08_coherence_streams(grid512, loaded(False)["invalid"], coarse_maps, duration_s, device), tic)

    # ---------------------------------------------------------------- step 09 coherence-streams-b: xra
    if 9 in wanted:
        tic = time.time()
        grid512 = None if coarse_maps is not None else need(9, 1, "grid512")
        finish(9, step_09_coherence_streams_b(grid512, loaded(False)["invalid"], coarse_maps, duration_s, device), tic)

    # ---------------------------------------------------------------- step 10 beat-raw-windows: ph, env, bpl (diagnostic; step 11 repeats it)
    if 10 in wanted:
        tic = time.time()
        finish(10, step_10_beat_raw_windows(need(10, 1, "grid512"), loaded(False)["invalid"], duration_s), tic)

    # ---------------------------------------------------------------- step 11 beat-tokens: tok10, tok20 of the readings 0, -1, 1
    if 11 in wanted:
        tic = time.time()
        finish(11, step_11_beat_tokens(need(11, 1, "grid512"), loaded(False)["invalid"], duration_s, threads), tic)

    # ---------------------------------------------------------------- step 12 beat-times: skipped
    if 12 in wanted:
        finish(12, step_12_beat_times(), time.time())

    # ---------------------------------------------------------------- step 13 channel-grouped-streams: xr_rx, xra_rx
    if 13 in wanted:
        tic = time.time()
        grid512 = None if coarse_maps is not None else need(13, 1, "grid512")
        finish(13, step_13_channel_grouped_streams(grid512, loaded(False)["invalid"], coarse_maps, duration_s, device), tic)

    # ---------------------------------------------------------------- step 14 high-frequency-stream: hf
    if 14 in wanted:
        tic = time.time()
        grid512 = None if coarse_maps is not None else need(14, 1, "grid512")
        finish(14, step_14_high_frequency_stream(grid512, loaded(False)["invalid"], coarse_maps, duration_s, device), tic)

    # ---------------------------------------------------------------- step 15 fine-readings-dbp: m40, chest, bsm, xr, xra, hf at the fine readings
    if 15 in wanted:
        tic = time.time()
        finish(15, step_15_fine_readings_dbp(need(15, 3, "grid1024"), need(15, 4, "grid2048"), loaded(False)["invalid"], duration_s, device), tic)

    # all_maps of the fine readings: from step 15, used by the steps 16, 17
    fine_maps = (results.get("fine-readings-dbp") or {}).get("all_maps")

    # ---------------------------------------------------------------- step 16 fine-readings-sbp: sbp_c40 at the fine readings
    if 16 in wanted:
        tic = time.time()
        grid1024, grid2048 = (None, None) if fine_maps is not None else (need(16, 3, "grid1024"), need(16, 4, "grid2048"))
        finish(16, step_16_fine_readings_sbp(grid1024, grid2048, loaded(False)["invalid"], fine_maps, duration_s, device), tic)

    # ---------------------------------------------------------------- step 17 fine-readings-grouped: xr_rx, xra_rx at the fine readings
    if 17 in wanted:
        tic = time.time()
        grid1024, grid2048 = (None, None) if fine_maps is not None else (need(17, 3, "grid1024"), need(17, 4, "grid2048"))
        finish(17, step_17_fine_readings_grouped(grid1024, grid2048, loaded(False)["invalid"], fine_maps, duration_s, device), tic)

    # ---------------------------------------------------------------- step 18 beat-tokens-fine: tok10, tok20 of the fine readings
    if 18 in wanted:
        tic = time.time()
        finish(18, step_18_beat_tokens_fine(need(18, 3, "grid1024"), need(18, 4, "grid2048"), loaded(False)["invalid"], duration_s, threads), tic)

    # ---------------------------------------------------------------- step 19 token-copy: skipped (a file link in the research code)
    if 19 in wanted:
        finish(19, step_19_token_copy(), time.time())

    # ---------------------------------------------------------------- step 20 channel-beat-tokens: anchored 33-channel blocks of the tokens of step 11
    if 20 in wanted:
        tic = time.time()
        finish(20, step_20_channel_beat_tokens(need(20, 11)), tic)

    # ---------------------------------------------------------------- step 21 loop-beat-tokens: single-loop tokens (training augmentation)
    if 21 in wanted:
        tic = time.time()
        tokens10 = need(21, 11, "tok10")
        if 0 not in tokens10:
            raise StepInputError("step 21 needs the tokens of reading 0 (tok10[0]) from step 11")
        finish(21, step_21_loop_beat_tokens(need(21, 2, "grid_loops"), loaded(False)["invalid"], tokens10[0], threads), tic)

    # ---------------------------------------------------------------- step 22 fine-beat-tokens-cb: anchored blocks of the fine tokens of step 18
    if 22 in wanted:
        tic = time.time()
        finish(22, step_22_fine_beat_tokens_cb(need(22, 18)), tic)

    # ---------------------------------------------------------------- step 23 chest-slots: chest candidates and the slot rows (steps 11 + 18)
    if 23 in wanted:
        tic = time.time()
        finish(23, step_23_chest_slots(need(23, 11), results.get("beat-tokens-fine")), tic)

    bar.close()
    return results


# ======================================================================================================================
# Command line
# ======================================================================================================================
def print_list():
    print("the 23 steps (inputs -> outputs; [x] = optional input that avoids a recomputation):")
    for number, name in enumerate(STEP_NAMES, 1):
        inputs, outputs = STEP_TABLE[number]
        note = "  SKIPPED: not used by the deployed networks" if number in SKIPPED_STEPS else ("  (not run by default)" if number in NOT_BY_DEFAULT else "")
        print(f"  {number:2d}  {name:<24} {inputs:<40} -> {outputs}{note}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the preprocessing as 23 steps (see --list).")
    parser.add_argument("--list", action="store_true", help="print the 23 steps")
    parser.add_argument("--session-dir", help="session folder (adc_data.bin, frame_clock.csv, steps.csv)")
    parser.add_argument("--start-s", type=float, default=None, help="measurement start in s (with --duration)")
    parser.add_argument("--duration", type=int, default=None, choices=(10, 20, 30),
                        help="measurement length in s; omit it for the whole radar step (training layout)")
    parser.add_argument("--max-seconds", type=float, default=None, help="training layout: only the first seconds of the radar step")
    parser.add_argument("--steps", nargs="*", default=None, help="step numbers or names (default: all)")
    parser.add_argument("--skip", nargs="*", default=(), help="steps to leave out")
    parser.add_argument("--state", help="folder with results of earlier steps (written by --out)")
    parser.add_argument("--out", help="folder to save the results of this run (save_results)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    add_flags(parser)
    args = parser.parse_args(argv)
    if args.list:
        print_list()
        return
    import torch
    torch.set_num_threads(args.threads)
    results = run_preprocessing(args.session_dir, args.start_s, args.duration, args.steps, args.skip, args.state,
                                progress=not args.no_progress, verbose=not args.quiet, max_seconds=args.max_seconds,
                                threads=args.threads, device=args.device)
    if args.out:
        save_results(results, args.out)
        echo(f"saved {sum(1 for v in results.values() if v is not None) - 1} step results to {args.out}")


if __name__ == "__main__":
    main()
