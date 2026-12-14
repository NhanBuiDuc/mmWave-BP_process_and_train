"""Loop-resolved beat tokens: the training augmentation `laug` of the 10-s beat network `sbp-beat-transformer-10s` (RBSt_Laug_sbp).

Why: a radar frame holds 4 chirp loops per TX slot.  The normal pipeline (`preprocessing.py`) averages the 4 loops in the range FFT.  The
10-s SBP beat network is trained with probability 0.5 on a "single-loop" version of each draw: the SAME beats (same beat times, same period, same
chest block) cut from the displacement / envelope signals computed from ONE randomly chosen loop instead of the loop mean (`laug`, models/beat_blocks.py
`loop_augmentation`).  This file produces those single-loop tokens.

Pipeline for one session (reading 0 = the standard range grid, 10-s windows at a 2-s step, as the training windows):

    adc (n, 24576) int16 --compute_loop_range_grids-->  grid (n, 4 loops, 12 channels, 42 bins) complex64   512-point FFT, loops NOT averaged
    grid --read_reading (HPF compensation, bins 3..20)--> loop reading (n, 12, 18) per loop
    window (2000 frames) of loop l --displacement_and_envelope (feature_extraction, invalid frames filled, Taubin centre, unwrapped phase,
            mean over the 4 RX of each TX, band-pass, SCG envelope)--> ph, env (3 TX, 18 bins, 1000 samples at 100 Hz)
    block = the 11 bins of the window's loop-mean token block (start = clip(chest - 1, 0, 5) inside the 16-bin search region, +1 for the window)
    beat_waves(ph[:, block], env[:, block], beat times, period, K) --> (K, 33, 2, 64)   channels TX-major (3 TX x 11 bins)

The beat times, the period T, the beat mask and the chest bin are NOT recomputed: they come from the loop-mean tokens of the same window
(`tok10/0/{tk, m, T, ci}` of the feature file), exactly as the research cache builder did.  Output per session (`loops_<session>.npz`):
    loop10/W   (N, K = 24, 4 loops, 33, 2, 64) float16   N = 146 windows (reading 0, 2-s step; same order as `tok10/0`)
Run by `process.py` (after the feature files exist): `process_recordings` below.

Position in the data flow: raw ADC -> single-loop tokens (this file, training augmentation only) -> `dataset.py` (BeatTrainingSet).  Called by `process.py`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from core import feature_extraction as fe
from core import preprocessing as pre
from core.utils import echo, progress, stage

C = pre.Constants
BLOCK_BINS = fe.BLOCK_BINS
SEARCH_OFFSET = fe.SEARCH_OFFSET_IN_WINDOW          # 1: the search region S (bins 4..19) starts one bin after the first window bin (3)


def compute_loop_range_grids(adc, threads: int = 4, chunk: int = 25) -> np.ndarray:
    """adc (n, 24576) int16 -> (n, 4 loops, 12 channels, 42 bins) complex64: ADC DC removed per chirp, 512-point FFT, / 128, first 42 bins.

    Same decoding as `preprocessing.compute_range_grids` (I0 Q0 I1 Q1 ... order), but the 4 loops are kept instead of averaged."""
    n = len(adc)
    out = np.empty((n, C.N_LOOPS, C.N_CHANNELS, 42), np.complex64)

    def run(bounds):
        a, b = bounds
        x = np.asarray(adc[a:b], dtype=np.float32).reshape(b - a, -1)
        c = (x[:, 0::2] + 1j * x[:, 1::2]).reshape(b - a, C.N_LOOPS, C.N_TX, C.N_RX, C.N_SAMPLES)       # (n, loop, tx, rx, sample)
        c = c - c.mean(-1, keepdims=True)
        spectrum = np.fft.fft(c, n=512, axis=-1)[..., :42] / C.FFT_SCALE                                 # (n, loop, tx, rx, 42)
        out[a:b] = spectrum.reshape(b - a, C.N_LOOPS, C.N_CHANNELS, 42)

    jobs = [(a, min(n, a + chunk)) for a in range(0, n, chunk)]
    with stage("loop range grids", f"{n} frames, {len(jobs)} chunks, 4 loops kept", adc=adc) as st:
        with ThreadPoolExecutor(threads) as pool:
            list(progress(pool.map(run, jobs), total=len(jobs), desc="loop range FFT", unit="chunk", leave=False))
        st.out(grid_loops=out)
    return out


def loop_readings(grid_loops: np.ndarray, reading_id: int = 0) -> list:
    """One reading (n, 12, 18) per loop from the loop grid (n, 4, 12, 42): HPF compensated, absolute bins 3..20 (invalid frames NOT filled)."""
    return [pre.read_reading((np.ascontiguousarray(grid_loops[:, loop]), None, None), reading_id) for loop in range(grid_loops.shape[1])]


def loop_tokens_of_window(loop_windows, invalid, beat_times, period, block_start, n_slots) -> np.ndarray:
    """Single-loop tokens of ONE window.

    loop_windows: list of 4 arrays (2000, 12, 18) complex (one per loop); invalid (2000,) bool; beat_times (n_real,) seconds, period T (s);
    block_start: start of the 11-bin block inside the 16-bin search region (0..5).  Returns (K, 4, 33, 2, 64) float16."""
    block = SEARCH_OFFSET + block_start + np.arange(BLOCK_BINS)                        # indices into the 18 window bins
    per_loop = []
    for window in loop_windows:
        ph, env = fe.displacement_and_envelope(window, invalid)                        # (3, 18, 1000) each
        waves, _, _, _, _ = fe.beat_waves(ph[:, block], env[:, block], beat_times, period, n_slots)   # (K, 33, 2, 64)
        per_loop.append(waves)
    return np.stack(per_loop, 1).astype(np.float16)                                    # (K, 4, 33, 2, 64)


def build_loop_tokens(grid_loops, invalid, tokens: dict, window_s: int = 10, threads: int = 4) -> np.ndarray:
    """Loop tokens (N, K, 4, 33, 2, 64) float16 for the windows of `tokens` (the stacked loop-mean token dict of reading 0: `start`, `tk`, `m`, `T`, `ci`)."""
    readings = loop_readings(grid_loops, 0)
    frames = window_s * fe.FRAME_RATE_HZ
    n_slots = fe.BEAT_SLOTS[window_s]

    def one(i):
        a = int(round(tokens["start"][i] * fe.FRAME_RATE_HZ))
        real = tokens["m"][i]
        beat_times = tokens["tk"][i][real] * window_s                                  # float32 seconds, as stored
        start = int(np.clip(int(tokens["ci"][i]) - 1, 0, fe.N_SEARCH_BINS - BLOCK_BINS))
        return loop_tokens_of_window([r[a:a + frames] for r in readings], invalid[a:a + frames], beat_times, float(tokens["T"][i]), start, n_slots)

    n_windows = len(tokens["start"])
    with stage("loop tokens", f"{n_windows} windows of {window_s} s", grid_loops=grid_loops, invalid=invalid) as st:
        with ThreadPoolExecutor(threads) as pool:
            result = np.stack(list(progress(pool.map(one, range(n_windows)), total=n_windows, desc="loop tokens", unit="window", leave=False)))
        st.out(loop10=result)
    return result


def process_recordings(recordings, features, threads=8, max_seconds=None, log=echo):
    """Loop tokens `<features>/loops_<recording>.npz` for every recording that has a feature file `<features>/<recording>.npz`.

    Existing loop files are skipped.  Recordings without a feature file (skipped / incomplete in `preprocessing.process_recordings`) are skipped.
    max_seconds: only the first seconds of every step (the `demo: true` size)."""
    features = Path(features)
    by_name = {r.name: r for r in recordings}
    names = [n for n in sorted(by_name) if (features / f"{n}.npz").exists()]
    bar = progress(names, desc="sessions", unit="session")
    for name in bar:
        bar.set_postfix_str(name)
        target = features / f"loops_{name}.npz"
        if target.exists():
            log(f"{name}: exists, skipped")
            continue
        file = np.load(features / f"{name}.npz")
        tokens = {k: file[f"tok10/0/{k}"] for k in ("start", "tk", "m", "T", "ci")}
        adc, invalid = pre.load_radar_step(by_name[name].folder, max_seconds, by_name[name].radar_index)
        grid = compute_loop_range_grids(adc, threads)
        loops = build_loop_tokens(grid, invalid, tokens, 10, threads)
        np.savez(str(target) + ".tmp.npz", **{"loop10/W": loops})
        Path(str(target) + ".tmp.npz").rename(target)
        log(f"{name}: loop tokens {loops.shape} {loops.dtype}")
