"""Radar preprocessing: raw ADC bytes -> the nine range-profile "readings" (deployed v8.2 front end).

Hardware / recording (TI IWR6843AOP + DCA1000): 200 frames/s, 3 TX x 4 RX, per frame 12 chirps in the order
(loop 0: TX1 TX3 TX2, loop 1: TX1 TX3 TX2, ...) = 4 loops x 3 TX slots, 256 ADC samples per chirp and RX.
Range bin of the 256-point FFT = 4.683 cm (3.2 GHz sweep). The 12 "virtual channels" are ordered TX slot x 4 + RX.

Pipeline and shapes (n = number of frames, G = 12 virtual channels)

    adc_data.bin --load_measurement / load_radar_step-->  adc      (n, 24576) int16   raw interleaved samples
                                                          invalid  (n,)       bool    frame lost / truncated
    adc --compute_range_grids-->  grid512   (n, 12, 42) complex64  bins 0..41 of the 512-point FFT
                                                                   (position k / 2 in 256-grid bins)
                                  grid1024  (n, 12, 42) complex64  odd bins 1,3,..,83 of the 1024-point FFT
                                                                   (position (2q + 1) / 4)
                                  grid2048  (n, 12, 84) complex64  odd bins 1,3,..,167 of the 2048-point FFT
                                                                   (position (2e + 1) / 8)
    grids, invalid --build_readings--> raw_readings    {reading id: (n, 12, 18) complex64}  not interpolated
                                       filled_readings {reading id: (n, 12, 18) complex64}  invalid frames
                                                                                           linearly interpolated
    Range axis of a reading: absolute 256-grid bins 3..20 (14 cm .. 94 cm), each read at the sub-bin
    offset of the reading. Values are in ADC units (/128 FFT scaling), not calibrated.

Reading ids (offset in 256-grid bins of the position at which every bin is read, see READING_OFFSET_BINS):
    0 -> 0, -1 -> -1/2, +1 -> +1/2 (512 grid), +3 -> +1/4, -3 -> -1/4 (1024 grid),
    +4 -> +1/8, -4 -> -1/8, +5 -> +3/8, -5 -> -3/8 (2048 grid).

Not ported (deployed path never reaches it): the optional GPU DFT grid path, the rf200.npz / io cache of 16-bin range FFTs,
the 16-sub-bin and 1/16-bin readings, the trial recordings, the label based fallback of the radar-step start
(end of Omron 1 + 5 s) -- every session has steps.csv.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import settings
from utils import add_flags, configure, describe, echo, progress, say, stage, summary


# ====================================================================================================== constants
class Constants:
    FS = 200                                    # frames per second
    N_SAMPLES = 256                             # ADC samples per chirp
    N_RX = 4
    N_TX = 3                                    # TX slots, chirp order TX1, TX3, TX2
    N_LOOPS = 4                                 # chirp loops per frame
    N_CHANNELS = N_TX * N_RX                    # 12 virtual channels
    SAMPLES_PER_FRAME = N_SAMPLES * N_RX * N_TX * N_LOOPS * 2        # int16 values (I and Q) = 24576
    BYTES_PER_FRAME = SAMPLES_PER_FRAME * 2                          # 49152
    FFT_SCALE = 128.0                           # range FFT divided by this
    # IF high-pass gain (dB) of the radar at the 256-grid bins 0..15; compensation is 10^(-gain/20), the gain is linearly
    # interpolated at the (fractional) bin position of a sample and clamped to the last value beyond bin 15.
    HPF_GAIN_DB = np.array([-30.0, -30.0, -24.5646, -18.2599, -14.1774, -11.3245, -9.2381, -7.6629, -6.4448, -5.4844,
                            -4.7149, -4.0901, -3.5767, -3.1503, -2.793, -2.491])
    # Reading id -> offset (in 256-grid bins) of the position at which each reading is sampled.
    READING_IDS = (0, -1, 1, 3, -3, 4, -4, 5, -5)
    READING_OFFSET_BINS = {0: 0.0, -1: -0.5, 1: 0.5, 3: 0.25, -3: -0.25, 4: 0.125, -4: -0.125, 5: 0.375, -5: -0.375}
    FIRST_BIN = 3                               # readings cover absolute bins 3..20
    N_BINS = 18
    GRID_SIZES = (512, 1024, 2048)              # FFT lengths (zero padding 2x, 4x, 8x)
    GRID_KEEP = (42, 84, 168)                   # leading FFT bins computed per grid


C = Constants


class IncompleteRecordingError(Exception):
    """`adc_data.bin` holds fewer frames than the radar step needs (for example an interrupted copy of the recording)."""


# ====================================================================================================== reading files
def radar_step_frames(session_dir, index: int = 0) -> tuple[int, int]:
    """[first, last) frame index of radar step `index` of a session (0 = the first / only one: the 5-minute step of a 5min session;
    9points sessions have 9 radar steps).

    steps.csv row of type "radar" (columns frame_start, frame_end); older sessions: events.csv record_start / record_end."""
    session_dir = Path(session_dir)
    steps_path = session_dir / "steps.csv"
    if steps_path.exists():
        steps = pd.read_csv(steps_path)
        radar = steps[steps.type == "radar"]
        if len(radar):
            return int(radar.frame_start.iloc[index]), int(radar.frame_end.iloc[index])
    events = pd.read_csv(session_dir / "events.csv")
    starts, ends = events[events.type == "record_start"], events[events.type == "record_end"]
    if len(starts) and len(ends):
        return int(starts.frame.iloc[0]), int(ends.frame.iloc[-1])
    raise FileNotFoundError(f"no radar step found in {session_dir}")


def _invalid_flags(session_dir: Path, first_frame: int, n_frames: int) -> np.ndarray:
    """Bool (n_frames,): frames [first_frame, first_frame + n_frames) listed in frame_clock.csv with missing_bytes > 0."""
    clock = pd.read_csv(session_dir / "frame_clock.csv")
    lost = clock.frame[clock.missing_bytes > 0].to_numpy() - first_frame
    invalid = np.zeros(n_frames, bool)
    invalid[lost[(lost >= 0) & (lost < n_frames)]] = True
    return invalid


def load_measurement(session_dir, start_s: float, duration_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Raw frames of one measurement [start_s, start_s + duration_s) of a session.

    start_s is relative to the start of the 5-minute radar step. Reads the bytes with one sequential file read.
    Returns adc (n, 24576) int16 (read-only) and invalid (n,) bool, n = int(duration_s * 200)."""
    session_dir = Path(session_dir)
    first = radar_step_frames(session_dir)[0] + int(round(start_s * C.FS))
    n = int(duration_s * C.FS)
    with open(session_dir / "adc_data.bin", "rb") as f:
        f.seek(first * C.BYTES_PER_FRAME)
        buffer = f.read(n * C.BYTES_PER_FRAME)
    assert len(buffer) == n * C.BYTES_PER_FRAME, "measurement extends beyond the recording"
    adc = np.frombuffer(buffer, dtype=np.int16).reshape(n, C.SAMPLES_PER_FRAME)
    invalid = _invalid_flags(session_dir, first, n)
    say(f"[load_measurement] {session_dir.name}: start {start_s:g} s, {duration_s:g} s = {n} frames at {C.FS} Hz -> "
        f"{summary(adc=adc, invalid=invalid)}, {int(invalid.sum())} invalid frames")
    return adc, invalid


def load_radar_step(session_dir, max_seconds=None, radar_index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The 5-minute radar step of a session (training data): adc (n, 24576) int16 as a read-only memory map (nothing is
    loaded until used; compute_range_grids reads it in chunks) and invalid (n,) bool. Frame 0 = first frame of the step.
    max_seconds: keep only the first `max_seconds` of the step (None = all; used by `--demo`)."""
    session_dir = Path(session_dir)
    first, last = radar_step_frames(session_dir, radar_index)
    if max_seconds is not None:
        last = min(last, first + int(max_seconds * C.FS))
    raw = np.memmap(session_dir / "adc_data.bin", dtype=np.int16, mode="r")
    n_total = raw.size // C.SAMPLES_PER_FRAME
    if last > n_total:                       # never use a cut-off recording silently
        raise IncompleteRecordingError(f"{session_dir.name}: adc_data.bin holds {n_total} frames but radar step {radar_index} ends at "
                                       f"frame {last} (file is {n_total / last:.0%} of what steps.csv expects; incomplete copy?)")
    adc = raw[: n_total * C.SAMPLES_PER_FRAME].reshape(n_total, C.SAMPLES_PER_FRAME)[first:last]
    invalid = _invalid_flags(session_dir, first, last - first)
    say(f"[load_radar_step] {session_dir.name}: {last - first} frames = {(last - first) / C.FS:.0f} s at {C.FS} Hz (memory map) -> "
        f"{summary(adc=adc, invalid=invalid)}, {int(invalid.sum())} invalid frames")
    return adc, invalid


# ====================================================================================================== range FFT
def _range_grids_chunk(adc, a: int, b: int):
    """Range FFTs of frames [a, b) at 512 / 1024 / 2048 points; returns three complex64 arrays (b - a, 12, bins)."""
    n = b - a
    x = np.asarray(adc[a:b], dtype=np.float32).reshape(n, -1)
    # Interleaved samples I0 Q0 I1 Q1 ... (decoding kept as in the trained system, see KNOWN_ISSUES.md).
    c = (x[:, 0::2] + 1j * x[:, 1::2]).reshape(n, C.N_LOOPS, C.N_TX, C.N_RX, C.N_SAMPLES)   # (n, loop, tx, rx, sample)
    c = c - c.mean(-1, keepdims=True)                              # DC removal per chirp and RX
    out = []
    for size, keep in zip(C.GRID_SIZES, C.GRID_KEEP):
        # zero-padded FFT, no window, first `keep` bins, mean over the 4 loops, scale -> (n, tx, rx, keep)
        spectrum = np.fft.fft(c, n=size, axis=-1)[..., :keep].mean(1) / C.FFT_SCALE
        out.append(spectrum.reshape(n, C.N_CHANNELS, keep))
    g512, g1024, g2048 = out
    return g512, g1024[..., 1::2], g2048[..., 1::2]               # odd bins of the finer grids (half-/quarter-bin positions)


def compute_range_grids(adc, threads: int = 4, chunk: int = 25):
    """adc (n, 24576) int16 (array or memmap) -> (grid512 (n, 12, 42), grid1024 (n, 12, 42), grid2048 (n, 12, 84)) complex64.

    grid512[:, :, m]  = range FFT bin m of the 512-point transform  (256-grid position m / 2)
    grid1024[:, :, q] = bin 2q + 1 of the 1024-point transform      (256-grid position (2q + 1) / 4)
    grid2048[:, :, e] = bin 2e + 1 of the 2048-point transform      (256-grid position (2e + 1) / 8)
    Frames are independent; chunks of `chunk` frames run on a thread pool (numpy's FFT releases the GIL). The result does not
    depend on chunk / threads."""
    n = len(adc)
    grids = (np.empty((n, C.N_CHANNELS, 42), np.complex64), np.empty((n, C.N_CHANNELS, 42), np.complex64),
             np.empty((n, C.N_CHANNELS, 84), np.complex64))

    def run(bounds):
        a, b = bounds
        for dest, part in zip(grids, _range_grids_chunk(adc, a, b)):
            dest[a:b] = part

    jobs = [(a, min(n, a + chunk)) for a in range(0, n, chunk)]
    with stage("range grids", f"{n} frames, {len(jobs)} chunks of {chunk} frames, {threads} threads", adc=adc) as st:
        if threads > 1:
            with ThreadPoolExecutor(threads) as pool:
                list(progress(pool.map(run, jobs), total=len(jobs), desc="range FFT", unit="chunk", leave=False))
        else:
            for job in progress(jobs, desc="range FFT", unit="chunk", leave=False):
                run(job)
        st.out(grid512=grids[0], grid1024=grids[1], grid2048=grids[2])
    return grids


# ====================================================================================================== readings
def _hpf_compensation(positions: np.ndarray) -> np.ndarray:
    """float32 amplitude factor 10^(-gain/20) at fractional 256-grid bin positions (gain interpolated linearly)."""
    gain_db = np.interp(positions, np.arange(16), C.HPF_GAIN_DB)
    return (10 ** (-gain_db / 20)).astype(np.float32)


def _reading_columns(reading_id: int) -> tuple[int, np.ndarray]:
    """Which grid (0: 512, 1: 1024, 2: 2048) and which grid columns (21 positions k + offset, k = 0..20) hold a reading.

    The position k - 1/2 etc. at k = 0 would be negative: the first grid column is used instead (edge rule of the legacy code).
    Only bins 3..20 are used later, so the edge never reaches the output."""
    k = np.arange(21)
    if reading_id == 0:
        return 0, 2 * k                                           # 512 grid: position m / 2 -> m = 2k
    if reading_id == 1:
        return 0, 2 * k + 1
    if reading_id == -1:
        return 0, np.concatenate([[0], 2 * k[1:] - 1])
    if reading_id == 3:
        return 1, 2 * k                                           # 1024 grid: position (2q + 1) / 4 = k + 1/4 -> q = 2k
    if reading_id == -3:
        return 1, np.concatenate([[0], 2 * k[1:] - 1])            # k - 1/4 -> q = 2k - 1
    eighth_offset = {4: 1, -4: -1, 5: 3, -5: -3}[reading_id]       # 2048 grid: (2e + 1) / 8 = k + offset / 8
    e = {1: 4 * k, -1: 4 * k - 1, 3: 4 * k + 1, -3: 4 * k - 2}[eighth_offset]
    return 2, np.clip(e, 0, 83)


_GRID_POSITION_SCALE = (2.0, 4.0, 8.0)                            # column index -> 256-grid position: (2 * col + shift) / scale


def _grid_positions(grid_index: int, columns: np.ndarray) -> np.ndarray:
    """256-grid bin position of grid columns: 512 grid col / 2, 1024 grid (2 col + 1) / 4, 2048 grid (2 col + 1) / 8."""
    if grid_index == 0:
        return columns / 2
    return (2 * columns + 1) / _GRID_POSITION_SCALE[grid_index]


def read_reading(grids, reading_id: int) -> np.ndarray:
    """One reading (n, 12, 18) complex64, IF high-pass compensated, invalid frames NOT interpolated."""
    grid_index, columns = _reading_columns(reading_id)
    columns = columns[C.FIRST_BIN:C.FIRST_BIN + C.N_BINS]
    gain = _hpf_compensation(_grid_positions(grid_index, columns))   # (18,)
    return grids[grid_index][:, :, columns].astype(np.complex64) * gain


def fill_invalid(x: np.ndarray, invalid: np.ndarray) -> np.ndarray:
    """Linear interpolation over invalid frames (axis 0), real and imaginary part separately, per (channel, bin)."""
    if not invalid.any():
        return x
    x = x.copy()
    t = np.arange(len(x))
    good = ~invalid
    flat = x.reshape(len(x), -1)                                   # view of the copy, (n, 12 * 18)
    for j in range(flat.shape[1]):
        flat[invalid, j] = (np.interp(t[invalid], t[good], flat[good, j].real)
                            + 1j * np.interp(t[invalid], t[good], flat[good, j].imag))
    return flat.reshape(x.shape)


def build_readings(grids, invalid, reading_ids=C.READING_IDS):
    """(grid512, grid1024, grid2048), invalid (n,) bool -> (raw_readings, filled_readings).

    Both are dicts {reading id: (n, 12, 18) complex64}. raw: HPF compensation only (used by the beat tokens, which interpolate
    inside their own window); filled: invalid frames linearly interpolated over the whole measurement (used by the maps)."""
    invalid = np.asarray(invalid, bool)
    with stage("readings", f"{len(reading_ids)} readings, {int(invalid.sum())} invalid frames to fill", grid512=grids[0], invalid=invalid) as st:
        raw = {}
        for rid in progress(reading_ids, desc="readings", unit="reading", leave=False):
            raw[rid] = read_reading(grids, rid)
        filled = {}
        for rid in progress(reading_ids, desc="fill invalid", unit="reading", leave=False):
            filled[rid] = fill_invalid(raw[rid], invalid)
        st.out(raw_readings=raw, filled_readings=filled)
    return raw, filled


# ====================================================================================================== training feature files
def build_training_features(session_dir, readings=C.READING_IDS, sbp_readings=(0, -1, 1), device="cpu", threads=4, log=print,
                            max_seconds=None, chunk=25, radar_index=0):
    """All window features of the 5-minute radar step of one session, as used for TRAINING (flat dict of arrays).

    Windows: reading 0 at a 2-s step (146 windows of 10 s), every other reading at a 10-s step (29 windows) -- the window layout of the
    research training caches (`feature_extraction.training_window_starts`). Beat tokens are built for 10-s and 20-s windows.
    Keys (go = reading id, nW = number of windows of that reading):
      start_s/<go>              (nW,)  window start in seconds from the start of the radar step
      maps/<go>/<name>          name in m40, hf, bsm, xr, xra, xr_rx, xra_rx, chest (DBP front end) and, for go in `sbp_readings`, sbp_c40
      tok10/<go>/<name>, tok20/<go>/<name>   stacked beat tokens (see `feature_extraction.compute_beat_tokens`)
      n_frames (), invalid_frames ()         length of the step and number of invalid frames
    max_seconds: use only the first seconds of the step (None = whole step); chunk: frames per range-FFT batch.
    """
    import time

    import feature_extraction as fe

    t0 = time.time()
    say(f"[training features] session {Path(session_dir).name}: stages 1 load, 2 range grids, 3 readings, 4 maps, 5 tokens 10 s, 6 tokens 20 s")
    adc, invalid = load_radar_step(session_dir, max_seconds, radar_index)
    n_frames = len(adc)
    grids = compute_range_grids(adc, threads=threads, chunk=chunk)
    raw, filled = build_readings(grids, invalid, readings)
    del grids
    log(f"  readings built ({time.time() - t0:.0f} s, {n_frames} frames, {int(invalid.sum())} invalid)")
    out = {"n_frames": np.array(n_frames), "invalid_frames": np.array(int(invalid.sum()))}
    starts = {go: fe.training_window_starts(n_frames, go) for go in readings}
    maps = fe.compute_window_maps(filled, starts, [go for go in sbp_readings if go in readings], device)
    for go in readings:
        out[f"start_s/{go}"] = np.array(starts[go]) / fe.FRAME_RATE_HZ
        for name, value in maps[go].items():
            out[f"maps/{go}/{name}"] = value
    log(f"  maps done ({time.time() - t0:.0f} s)")
    del filled, maps
    for window_s in progress((10, 20), desc="token windows (s)", unit="length", leave=False):
        token_starts = {go: fe.training_window_starts(n_frames, go, window_s) for go in readings}
        tokens = fe.compute_token_windows(raw, invalid, token_starts, window_s, threads)
        for go in readings:
            for name, value in tokens[go].items():
                out[f"tok{window_s}/{go}/{name}"] = value
        log(f"  {window_s}-s tokens done ({time.time() - t0:.0f} s)")
    describe(f"feature file of {Path(session_dir).name} ({len(out)} arrays)", out)
    return out


def build_trial_features(recording_dir, device="cpu", threads=4, log=print):
    """Unlabelled trial recording (the whole `adc_data.bin` is the radar step): reading-0 maps / streams at a 2-s step, keys as in
    `build_training_features` (`start_s/0`, `maps/0/<name>`).  Used as the unlabelled pool of the DBP mean teacher."""
    import feature_extraction as fe

    recording_dir = Path(recording_dir)
    raw = np.memmap(recording_dir / "adc_data.bin", dtype=np.int16, mode="r")
    n_frames = raw.size // C.SAMPLES_PER_FRAME
    adc = raw[: n_frames * C.SAMPLES_PER_FRAME].reshape(n_frames, C.SAMPLES_PER_FRAME)
    clock = pd.read_csv(recording_dir / "frame_clock.csv")
    invalid = np.zeros(n_frames, bool)
    if "missing_bytes" in clock:
        lost = clock.frame[clock.missing_bytes > 0].to_numpy()
        invalid[lost[lost < n_frames]] = True
    say(f"[trial features] {recording_dir.name}: {n_frames} frames = {n_frames / C.FS:.0f} s at {C.FS} Hz, adc {summary(adc=adc)}")
    raw_readings, filled = build_readings(compute_range_grids(adc, threads=threads), invalid, (0,))
    starts = {0: fe.training_window_starts(n_frames, 0)}
    maps = fe.compute_window_maps(filled, starts, (), device)
    log(f"  {n_frames} frames, {len(starts[0])} windows")
    out = {"start_s/0": np.array(starts[0]) / fe.FRAME_RATE_HZ}
    out.update({f"maps/0/{k}": v for k, v in maps[0].items()})
    return out


def main(argv=None):
    """`python preprocessing.py --data DIR --out DIR [--sessions Bao Phat ...] [--readings 0 -1 1 ...] [--device cpu]`

    Builds one training feature file `<out>/<session>.npz` per session (see `build_training_features`); `dataset.py` reads them.
    --data is the folder of the session folders (`<date>_<name>_lan<n>/adc_data.bin`, `steps.csv`, `frame_clock.csv`, `bp_readings.csv`);
    --sessions selects sessions by (part of) the folder name, default all folders that hold an `adc_data.bin`."""
    import argparse
    import time

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--data", default=None, help="folder with the session folders (default: data.roots of config.yaml, all of them)")
    parser.add_argument("--out", default=None, help="folder for the training feature files (default: paths.features of config.yaml)")
    parser.add_argument("--sessions", nargs="*", default=None)
    parser.add_argument("--readings", nargs="*", type=int, default=list(C.READING_IDS))
    parser.add_argument("--device", default="cpu", help="torch device of the map computation (float64 on CPU is the reference)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=None, help="use only the first seconds of each step (default: whole step)")
    parser.add_argument("--chunk", type=int, default=25, help="frames per range-FFT batch")
    parser.add_argument("--demo", action="store_true", help="same pipeline on the first config.DEMO seconds of config.DEMO sessions, "
                        "in config.DEMO batches (sizes only; overrides --sessions / --max-seconds / --chunk)")
    parser.add_argument("--trial-data", default=None, help="folder with the unlabelled trial recordings (writes trial_<name>.npz; "
                        "default: data.trial_data of config.yaml; given on the command line without --sessions: trials only)")
    add_flags(parser)
    args = parser.parse_args(argv)
    configure(args.no_progress, args.quiet)
    if args.demo:
        from config import DEMO
        args.sessions, args.max_seconds = list(DEMO["sessions"]), DEMO["seconds"]
        args.chunk = int(np.ceil(DEMO["seconds"] * C.FS / DEMO["range_batches"]))
    out = Path(args.out) if args.out else settings.path_of("features")
    out.mkdir(parents=True, exist_ok=True)
    recs = settings.recordings(None if args.data is None else [args.data])          # 5min: one per session, 9points: one per radar step
    if args.sessions:
        recs = [r for r in recs if any(part in r.name for part in args.sessions)]
    say(f"[preprocessing] {len(recs)} recordings -> {out}")
    trial_data = args.trial_data or settings.load()["data"].get("trial_data")
    if trial_data:
        for folder in progress(sorted(Path(trial_data).iterdir()), desc="trial recordings", unit="recording"):
            target = out / f"trial_{folder.name}.npz"
            if not (folder / "adc_data.bin").exists() or (target.exists() and not args.overwrite):
                continue
            echo(f"trial {folder.name}")
            np.savez(str(target) + ".tmp.npz", **build_trial_features(folder, args.device, args.threads, log=echo))
            Path(str(target) + ".tmp.npz").rename(target)
        if args.trial_data and not args.sessions:
            return
    skipped = []
    bar = progress(recs, desc="recordings", unit="recording")
    for rec in bar:
        name = rec.name
        bar.set_postfix_str(name)
        target = out / f"{name}.npz"
        if target.exists() and not args.overwrite:
            echo(f"{name}: exists, skipped")
            continue
        t0 = time.time()
        echo(name)
        try:
            features = build_training_features(rec.folder, tuple(args.readings), device=args.device, threads=args.threads,
                                               log=echo, max_seconds=args.max_seconds, chunk=args.chunk, radar_index=rec.radar_index)
        except IncompleteRecordingError as error:        # skip the recording, keep going, report at the end
            echo(f"WARNING {name}: SKIPPED, {error}")
            skipped.append(name)
            continue
        np.savez(str(target) + ".tmp.npz", **features)
        Path(str(target) + ".tmp.npz").rename(target)
        echo(f"{name}: saved {target} ({time.time() - t0:.0f} s)")
    if skipped:
        echo(f"WARNING {len(skipped)} recording(s) skipped because their adc_data.bin is incomplete: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
