"""Feature extraction of the deployed radar blood-pressure system (v8.2): range readings -> window features -> network input cubes.

Input  = the nine range readings produced by `preprocessing.build_readings` (not computed here):
         raw_readings[go]    complex64 (n_frames, 12, 18)  reading `go`, invalid frames NOT filled   (used by the beat tokens)
         filled_readings[go] complex64 (n_frames, 12, 18)  same, invalid frames linearly interpolated (used by the maps and streams)
         invalid             bool (n_frames,)
         go in READING_IDS = (0, -1, 1, 3, -3, 4, -4, 5, -5): the offset of the range grid in bins (see READING_OFFSET_BINS)
         axes: frames at 200 frames/s; 12 virtual channels (channel = TX slot * 4 + RX, TX slot order TX1, TX3, TX2);
         18 absolute range bins 3..20 (bin = 4.683 cm).
Output = (1) `extract_features`: a dict of per-window features (same content as the legacy `FastFrontEnd82.features`),
         (2) the input cube of every network family (`sbp_map_input`, `dbp_multistream_input`, `dbp_selector_input`, and
             `beat_block_input` / `beat_input_with_candidates` for the beat Transformers).
The networks themselves are NOT here. The beat half of the pipeline is in `py`.

Stages (in the order of the code below)
---------------------------------------
  1  windows              10-s windows (2000 frames) of every reading                       `window_starts`, `training_window_starts`
  2  multitaper spectra   DBP front end (complex dynamic part, 4-s segments, DPSS K=3 NW=2) and SBP front end (phase-modulation part,
                          Hadamard over the 4 RX, one 10-s segment, DPSS K=5 NW=3), 40 log-frequency cells over 0.1-50 Hz:
                          m40, hf (DBP map and high-frequency map), sbp_c40 (SBP map)       `WindowMapComputer`
  3  chest bin            argmax of the 0.1-0.6 Hz power with a parabolic sub-bin position  `detect_chest`
  4  DBP streams          bsm (beat-synchronous morphology), xr / xra (cross-range and adjacent-bin coherency) and their per-RX
                          grouping xr_rx / xra_rx                                           `WindowMapComputer`, `beat_synchronous_morphology`
  5  beat pipeline        displacement, seg3 "P" segmentation, beat tokens, chest candidates   `py`
  6  crop and standardise crop behind the chest, position channels, far limit, standardisation, learned-selector input,
                          stream stacking = the input cube of every network                  `*_input` functions

Which research preprocessing step (the 23 cache builders of `configs/fivemin.yaml -> preprocess_steps`) is replaced by what
-------------------------------------------------------------------------------------------------------------------------
   1 range-grids, 3 fine-grids-quarter, 4 fine-grids-eighth   -> `preprocessing.compute_range_grids` / `build_readings` (not this file)
   2 loop-grids                                              -> NOT implemented: only feeds step 21 (training augmentation)
   5 selection-maps (m40, SBP map)                           -> stage 2 `WindowMapComputer.compute` keys m40, sbp_c40
   6 bsm-stream                                              -> stage 4 `beat_synchronous_morphology` (key bsm)
   7 spa-stream (spa)                                        -> dropped: no deployed network reads `spa`
   8 coherence-streams (xr; also csp, psd, ... of window_n1)   -> stage 4 key xr (only xr is deployed)
   9 coherence-streams-b (xra; also xrt, xrc)                -> stage 4 key xra (only xra is deployed)
  10 beat-raw-windows (ph, env, bp = raw10 / raw20)          -> `displacement_and_envelope` + `band_powers` (no cache)
  11 beat-tokens (tokrb3_{10,20}_P)                          -> `compute_beat_tokens` (window_s = 10 or 20)
  12 beat-times (tmx, tmt)                                   -> dropped: tmx / tmt are not read by any deployed network
  13 channel-grouped-streams (xr_<opt>, xra_<opt>)           -> stage 4 keys xr_rx / xra_rx (only the deployed option "rx")
  14 high-frequency-stream (hf, common-motion maps)          -> stage 2 key hf (the common-motion maps pcr / xrp / ... are dropped)
  15, 16, 17, 18, 22  fine-reading variants of 5, 8-9, 13, 11, 20  -> the SAME functions with reading ids 3, -3, 4, -4, 5, -5
  19 token-copy                                              -> nothing (a file copy)
  20 channel-beat-tokens (cb10_W_T3 anchored block)          -> `beat_block_input`
  21 loop-beat-tokens (cbL10, "L12" training augmentation)   -> NOT implemented (training-only augmentation of RBSt_Laug)
  23 chest-slots (cb10_slots)                                -> `chest_candidates` + `beat_input_with_candidates`

Window steps of the research cache builders (for TRAINING data of a whole 5-minute radar step)
-----------------------------------------------------------------------------------------------
  maps / streams (rsel/build_maps.py, feat/build_bsm.py, newsp/build_n1*.py, newn7/build_a.py, newn11/build_g.py, newn7/build_q*.py):
      10-s windows; reading 0 at a 2-s step (starts 0, 2, 4, ... s), every other reading at a 10-s step (0, 10, 20, ...).
      The filled reading covers the whole 5-minute step (invalid frames interpolated over the step).
  beat raw windows / tokens (rselb/build_rb.py, build_tokrb.py, newn7/build_tokq.py, build_toke.py): window of `win` = 10 or 20 s,
      reading 0 at a 2-s step, other readings at a 10-s step (NOT win); invalid frames filled inside each window.
      build_tokrb.py also adds two "seat-shift" rows per reading-0 window starting at a multiple of 10 s: the same window read one whole
      bin closer / farther (go +-2, token bins shifted by one: `window[:, :, off:off+16]` with off 2 / 0 instead of 1) - research rows
      for the seat-shift study, not part of the deployed feature extraction (`compute_beat_tokens` accepts them through
      the `window` array only if the caller shifts the bins).
  `training_window_starts` returns these starts; `compute_window_maps` and `compute_token_windows` take explicit start lists, so the
  same stage functions serve the deployed measurement (10-s steps) and the training cache (2-s / 10-s steps).
Deployed measurement (`extract_features`): windows start at 0, 10, ... s (non-overlapping), nW = L / 10; 10-s tokens on the same
windows; 20-s tokens (L >= 20) on windows of 4000 frames at 10-s steps (1 window for L = 20, 2 for L = 30).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from scipy import signal as sps

from utils import describe, progress, stage


# ======================================================================================================================
# Constants
# ======================================================================================================================
FRAME_RATE_HZ = 200
WINDOW_S = 10
WINDOW_FRAMES = WINDOW_S * FRAME_RATE_HZ             # 2000
N_CHANNELS = 12                                      # virtual channels = 3 TX slots x 4 RX
N_BINS = 18                                          # absolute range bins 3..20 in every window
WINDOW_BINS = np.arange(3, 21)                       # absolute bin numbers of the 18 rows (legacy final_v8.WB)
N_CELLS = 40                                         # log frequency cells

READING_IDS = (0, -1, 1, 3, -3, 4, -4, 5, -5)        # legacy final_v8.GS9
READINGS_5 = (0, -1, 1, 3, -3)                       # legacy G5: SBP at 10 s, SBP beat member (TTA)
READINGS_3 = (0, -1, 1)                              # legacy G3: SBP maps at 20 s / 30 s

CELL_EDGES_HZ = np.geomspace(0.1, 50.0, N_CELLS + 1)                 # legacy maps.CELLS
HF_CELL_EDGES_HZ = np.geomspace(50.0, 100.0 + 1e-6, N_CELLS + 1)     # high-frequency cells 50-100 Hz (Nyquist = 100 Hz)
CELL_CENTRES_HZ = np.sqrt(CELL_EDGES_HZ[:-1] * CELL_EDGES_HZ[1:])    # geometric centres, used to define the bands below

CHEST_GATE_BINS = (6, 16)                            # the chest must lie in absolute bins 6..16 (0.28-0.75 m)
SEARCH_REGION_BINS = (4, 20)                         # crop is clamped into absolute bins 4..20 ("far limit" = bin 20)

BREATHING_BAND_HZ = (0.1, 0.6)
MAP_BAND_EDGES_HZ = [(0.1, 0.6), (0.8, 3.0), (3.0, 10.0), (10.0, 50.0)]   # band powers of the selector features

DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP = 800, 400       # 4-s segments, 2-s hop -> 4 segments in a 10-s window
DBP_TAPERS = sps.windows.dpss(800, 2.0, 3)           # (3, 800) DPSS tapers, NW = 2
SBP_TAPERS = sps.windows.dpss(2000, 3.0, 5)          # (5, 2000) DPSS tapers, NW = 3

# 4 x 4 Hadamard matrix (/ 2) over the 4 RX of one TX, rows (1,1,1,1), (1,-1,1,-1), (1,1,-1,-1), (1,-1,-1,1)
HADAMARD_RX = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], np.float32) / 2

# beat-synchronous morphology (bsm): 40 phase cells, band-passes of the displacement-like signal at 200 Hz
N_PHASE_CELLS = 40
_SOS_BSM_BAND = sps.butter(4, [0.7, 20.0], "bp", fs=FRAME_RATE_HZ, output="sos")
_SOS_BSM_HEART = sps.butter(4, [0.7, 3.0], "bp", fs=FRAME_RATE_HZ, output="sos")

# channel grouping of xr / xra deployed in v8.2 (option "rx"): the 3 TX of each RX, group g = channels {g, g + 4, g + 8}
RX_GROUPS = [np.array([r, r + 4, r + 8]) for r in range(4)]
RX_GROUP_MATRIX = np.stack([np.isin(np.arange(N_CHANNELS), g).astype(np.float64) for g in RX_GROUPS])   # (4, 12)

# extra DBP streams of each map member, in channel order of the member's input (legacy final_v8.STREAMS, option "rx")
DBP_STREAMS = {"BSXaDHn_dbp": ("bsm", "xr_rx", "xra_rx", "hf"), "NXa2n_dbp": ("bsm", "xr", "xra"), "BSXaHA_dbp": ("bsm", "xr", "xra", "hf")}

# deployed token / map window lengths
TOKEN_WINDOW_SECONDS = (10, 20)


# ======================================================================================================================
# Part B constants: beat pipeline
# ======================================================================================================================
DISPLACEMENT_RATE_HZ = 100.0             # sampling rate of `ph` and `env` (200 Hz decimated by 2)
N_RX = 4                                 # receive antennas per TX slot
N_TX = 3                                 # TX slots (all used by the beat pipeline)
WAVELENGTH_MM = 4.8198                   # radar wavelength (62.2 GHz centre), `signal.LAM_MM`
MM_PER_RAD = WAVELENGTH_MM / (4 * np.pi) # one radian of two-way phase = lambda / (4 pi) mm of displacement

FIRST_BIN = 3                            # the windows hold the absolute bins 3..20 (18 bins)
SEARCH_FIRST_BIN, SEARCH_LAST_BIN = 4, 19                        # S = 4..19 (legacy beatsel_rb S0, S1)
N_SEARCH_BINS = SEARCH_LAST_BIN - SEARCH_FIRST_BIN + 1           # 16 (legacy NS_BIN)
SEARCH_OFFSET_IN_WINDOW = SEARCH_FIRST_BIN - FIRST_BIN           # 1: S starts one bin after the first window bin (legacy `off`)
BLOCK_BINS = 11                          # bins per token block (legacy NBLK)
N_BEAT_SAMPLES = 64                      # samples per beat token
BEAT_SLOTS = {10: 24, 20: 48, 30: 72}    # token slots K per window length in seconds (legacy final_v8._KD)

# the four spectral bands (Hz) of the band-power vector `bpl`
BAND_EDGES_HZ = [(0.1, 0.6), (0.8, 3.0), (3.0, 10.0), (10.0, 50.0)]
BREATHING_BAND, CARDIAC_BAND = 0, 1      # indices into BAND_EDGES_HZ

# zero-phase Butterworth band-passes (second-order sections); `fs` is the rate of the signal they are applied to
_SOS_DISPLACEMENT = sps.butter(3, [0.5, 45.0], "bp", fs=FRAME_RATE_HZ, output="sos")   # 200 Hz displacement -> ph
_SOS_ENV_BAND = sps.butter(4, [10.0, 50.0], "bp", fs=FRAME_RATE_HZ, output="sos")      # 200 Hz, valve-vibration band
_SOS_ENV_LOWPASS = sps.butter(3, 8.0, "lp", fs=FRAME_RATE_HZ, output="sos")            # 200 Hz, envelope smoothing
_SOS_PERIOD_ENV = sps.butter(2, [0.6, 5.0], "bp", fs=DISPLACEMENT_RATE_HZ, output="sos")   # 100 Hz, "scg" view
_SOS_PERIOD_CARD = sps.butter(3, [0.9, 3.0], "bp", fs=DISPLACEMENT_RATE_HZ, output="sos")  # 100 Hz, "card" view
_SOS_PERIOD_HARMONIC = sps.butter(2, [0.9, 8.0], "bp", fs=DISPLACEMENT_RATE_HZ, output="sos")  # 100 Hz, period rule "ch" curve
_SOS_TOKEN_DISP = sps.butter(3, [0.7, 20.0], "bp", fs=DISPLACEMENT_RATE_HZ, output="sos")  # 100 Hz, token band 0
_SOS_TOKEN_ENV = sps.butter(2, [0.7, 8.0], "bp", fs=DISPLACEMENT_RATE_HZ, output="sos")    # 100 Hz, token band 1

# beat period search: autocorrelation lag range 0.4 s .. 1.333 s (45 .. 150 beats/min), in samples of 100 Hz
LAG_RANGE = (int(0.4 * DISPLACEMENT_RATE_HZ), int(1.333 * DISPLACEMENT_RATE_HZ) + 1)

# reading id -> offset of the reading in range bins (legacy final_v8.DEL); positive = farther from the radar
READING_OFFSET_BINS = {0: 0.0, -1: -0.5, 1: 0.5, 3: 0.25, -3: -0.25, 4: 0.125, -4: -0.125, 5: 0.375, -5: -0.375}

# chest candidates (legacy ccand_n12.KMAX, MIND)
MAX_CANDIDATES, MIN_CANDIDATE_SEPARATION = 3, 2



# ======================================================================================================================
# Stage 1: windows
# ======================================================================================================================
def window_starts(n_frames, window_frames=WINDOW_FRAMES, step_frames=WINDOW_FRAMES):
    """Start frames of the windows of a measurement: 0, step, 2 step, ... while the window fits. Deployed: step = window (10 s)."""
    return list(range(0, n_frames - window_frames + 1, step_frames))


def training_window_starts(n_frames, reading, window_s=WINDOW_S):
    """Window starts of the research training caches for a whole 5-minute radar step: reading 0 at a 2-s step, every other reading at
    a 10-s step (the window length is `window_s`, 10 or 20 s, but the step stays 10 s for the other readings)."""
    step_s = 2 if reading == 0 else 10
    return window_starts(n_frames, window_s * FRAME_RATE_HZ, step_s * FRAME_RATE_HZ)


# ======================================================================================================================
# Frequency-cell matrices (legacy feat_maps.cellmat, newsp_maps._cellmat_pos)
# ======================================================================================================================
def cell_matrix(freqs, edges):
    """(n_cells, n_freqs) averaging matrix over |f|: cell i = mean of the FFT bins with |f| in [edge_i, edge_{i+1}) (positive and
    negative frequencies folded). A cell without any bin takes the bin nearest to its centre."""
    fa = np.abs(freqs)
    matrix = np.zeros((len(edges) - 1, len(freqs)))
    for i in range(len(edges) - 1):
        member = (fa >= edges[i]) & (fa < edges[i + 1])
        if not member.any():
            member = np.zeros_like(fa, bool)
            member[np.argmin(np.abs(fa - 0.5 * (edges[i] + edges[i + 1])))] = True
        matrix[i] = member / member.sum()
    return matrix


def positive_cell_matrix(freqs, edges):
    """As `cell_matrix` but averaging only the POSITIVE frequency bins (keeps the sign of the cross-spectral phase)."""
    matrix = np.zeros((len(edges) - 1, len(freqs)))
    positive = freqs > 0
    for i in range(len(edges) - 1):
        member = positive & (freqs >= edges[i]) & (freqs < edges[i + 1])
        if not member.any():
            d = np.where(positive, np.abs(freqs - 0.5 * (edges[i] + edges[i + 1])), np.inf)
            member = np.zeros_like(positive)
            member[np.argmin(d)] = True
        matrix[i] = member / member.sum()
    return matrix


_FREQ_DBP = np.fft.fftfreq(DBP_SEGMENT_FRAMES, 1 / FRAME_RATE_HZ)      # (800,) 0.25 Hz resolution
_FREQ_SBP = np.fft.fftfreq(WINDOW_FRAMES, 1 / FRAME_RATE_HZ)           # (2000,) 0.1 Hz resolution
CELLS_DBP = cell_matrix(_FREQ_DBP, CELL_EDGES_HZ)                      # (40, 800) m40
CELLS_DBP_POSITIVE = positive_cell_matrix(_FREQ_DBP, CELL_EDGES_HZ)    # (40, 800) coherencies
CELLS_HF = cell_matrix(_FREQ_DBP, HF_CELL_EDGES_HZ)                    # (40, 800) hf
CELLS_SBP = cell_matrix(_FREQ_SBP, CELL_EDGES_HZ)                      # (40, 2000) sbp_c40


# ======================================================================================================================
# Stage 3: chest bin (legacy rsel.chest) -- works on any (n, 12, R, 40) log10 map
# ======================================================================================================================
def _band_cells(low_hz, high_hz):
    """Boolean mask over the 40 cells whose centre frequency lies in [low_hz, high_hz]."""
    return (CELL_CENTRES_HZ >= low_hz) & (CELL_CENTRES_HZ <= high_hz)


def band_log_power(maps, band_hz):
    """log10 of the channel-mean, cell-mean LINEAR power of a band. maps (n, 12, R, 40) log10 power -> (n, R) float64."""
    return np.log10(np.mean(10.0 ** maps[..., _band_cells(*band_hz)].astype(np.float64), axis=(1, 3)) + 1e-30)


def detect_chest(maps, bins, gate=CHEST_GATE_BINS):
    """Chest bin of every window from its own map.

    maps: (n, 12, R, 40) log10 power map (m40 for the DBP members, sbp_c40 for the SBP members); bins: (R,) absolute bin numbers.
    r(b) = log10 of the mean linear power of the breathing cells (0.1-0.6 Hz) over channels; chest = argmax of r over the gate
    6 <= b <= 16; fractional position = chest + d with d = 0.5 (r[-1] - r[+1]) / (r[-1] - 2 r[0] + r[+1]) clipped to +-0.5.
    Returns (chest_bin (n,) int absolute bin, chest_frac (n,) float64 fractional absolute bin)."""
    bins = np.asarray(bins)
    r = band_log_power(maps, BREATHING_BAND_HZ)
    allowed = (bins >= gate[0]) & (bins <= gate[1])
    j = np.argmax(np.where(allowed[None], r, -np.inf), 1)
    centre = bins[j].astype(float)
    rows = np.arange(len(j))
    left = r[rows, np.clip(j - 1, 0, len(bins) - 1)]
    peak = r[rows, j]
    right = r[rows, np.clip(j + 1, 0, len(bins) - 1)]
    den = left - 2 * peak + right
    ok = np.abs(den) > 1e-9
    d = np.where(ok, 0.5 * (left - right) / np.where(ok, den, 1.0), 0.0)
    return bins[j].astype(int), centre + np.clip(d, -0.5, 0.5)


# ======================================================================================================================
# Stage 4 (numpy part): beat-synchronous morphology bsm (legacy feat_maps.window_bsm)
# ======================================================================================================================
def beat_synchronous_morphology(window, m40):
    """Beat-synchronous morphology stream of one window.

    window: (2000, 12, 18) complex128 FILLED reading window; m40: (12, 18, 40) float32 DBP map of the same window.
    Returns (3, 18, 40) float32:
      d_b(t) = Im[sum_c (z_c - s_c) conj(s_c)] / sum_c |s_c|^2 (s = window mean, power-weighted small-angle phase change over the 12
      channels), band-passed 0.7-20 Hz. The beat period T0 = lag of the maximum (0.33-1.5 s, parabolic) of the mean normalised
      autocorrelation of the 0.7-3 Hz band of d_b over the bins chest+1 .. chest+9. Every bin is folded at T0 into 40 phase cells
      (mean of d_b per cell, mean removed) and circularly shifted so that the first harmonic of the reference (mean of the
      RMS-normalised folded waveforms of those bins) has phase 0.
      channel 0 = folded waveform / its RMS; channel 1 = log10 RMS (constant over phase); channel 2 = periodicity = variance of the
      folded waveform / variance of d_b clipped to 0..1 (constant over phase)."""
    s = window.mean(0, keepdims=True)
    d = np.imag(((window - s) * np.conj(s)).sum(1)) / ((np.abs(s) ** 2).sum(1) + 1e-30)         # (2000, 18)
    d = sps.sosfiltfilt(_SOS_BSM_BAND, d, axis=0)
    chest_bin = int(detect_chest(m40[None], WINDOW_BINS)[0][0])
    jb = np.clip(np.arange(chest_bin + 1, chest_bin + 10) - WINDOW_BINS[0], 0, len(WINDOW_BINS) - 1)
    h = sps.sosfiltfilt(_SOS_BSM_HEART, d[:, jb], axis=0)
    h = h - h.mean(0)
    n = len(h)
    spectrum = np.fft.rfft(h, 2 * n, axis=0)
    acf = np.fft.irfft(np.abs(spectrum) ** 2, axis=0)[:n]
    acf = (acf / (acf[:1] + 1e-30)).mean(1)
    lo, hi = int(0.33 * FRAME_RATE_HZ), int(1.5 * FRAME_RATE_HZ)
    k = lo + int(np.argmax(acf[lo:hi + 1]))
    if lo < k < hi:
        a, b0, c = acf[k - 1], acf[k], acf[k + 1]
        den = a - 2 * b0 + c
        k = k + (0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0)
    period = k / FRAME_RATE_HZ
    t = np.arange(n) / FRAME_RATE_HZ
    phase_cell = np.floor(((t % period) / period) * N_PHASE_CELLS).astype(int).clip(0, N_PHASE_CELLS - 1)
    count = np.bincount(phase_cell, minlength=N_PHASE_CELLS).astype(float)
    folded = np.stack([np.bincount(phase_cell, weights=d[:, j], minlength=N_PHASE_CELLS) for j in range(d.shape[1])], 1) \
        / np.maximum(count, 1)[:, None]
    folded = folded - folded.mean(0, keepdims=True)                                            # (40, 18)
    rms = np.sqrt((folded ** 2).mean(0)) + 1e-12
    reference = (folded[:, jb] / rms[jb]).mean(1)
    shift = int(np.round(-np.angle(np.fft.fft(reference)[1]) / (2 * np.pi) * N_PHASE_CELLS)) % N_PHASE_CELLS
    folded = np.roll(folded, shift, axis=0)
    periodicity = (folded ** 2).mean(0) / (d.var(0) + 1e-30)
    out = np.stack([(folded / rms).T, np.repeat(np.log10(rms)[:, None], N_PHASE_CELLS, 1),
                    np.repeat(np.clip(periodicity, 0, 1)[:, None], N_PHASE_CELLS, 1)])
    return out.astype(np.float32)


# ======================================================================================================================
# Stages 2 and 4 (torch part): multitaper spectra, 40 cells, coherency streams (legacy final_v81.FastFrontEnd.windows)
# ======================================================================================================================
class WindowMapComputer:
    """Batched float64 torch implementation of the window maps and streams (legacy `final_v81.FastFrontEnd.windows`).

    Everything is computed in float64 / complex128 on `device` (CPU by default; the numbers on a GPU agree to about 1e-17) and the
    outputs are cast to float32. Many (reading, window) pairs are processed at once."""

    def __init__(self, device="cpu"):
        self.device = str(device)

        def tensor(a):
            return torch.as_tensor(np.asarray(a), dtype=torch.float64, device=self.device)

        self.dbp_tapers = [tensor(w) for w in DBP_TAPERS]
        self.sbp_tapers = [tensor(w) for w in SBP_TAPERS]
        self.cells_dbp = tensor(CELLS_DBP)
        self.cells_dbp_positive = tensor(CELLS_DBP_POSITIVE)
        self.cells_hf = tensor(CELLS_HF)
        self.cells_sbp = tensor(CELLS_SBP)
        self.hadamard = tensor(HADAMARD_RX)
        self.rx_group_matrix = tensor(RX_GROUP_MATRIX)

    # ---- multitaper spectrum -------------------------------------------------------------------------------------
    def _segment_spectra(self, x, segment_frames, hop, tapers):
        """x (B, T, ...) real or complex -> (B, K * n_seg, segment_frames, ...) tapered FFTs of the mean-removed segments.
        Taper-major order (all segments of taper 0, then taper 1, ...). Scaled by 1 / sqrt(fs * sum w^2) so that |X|^2 is a PSD."""
        starts = range(0, x.shape[1] - segment_frames + 1, hop)
        out = []
        for w in tapers:
            scale = 1.0 / torch.sqrt(FRAME_RATE_HZ * (w ** 2).sum())
            w_view = w.view(1, -1, *([1] * (x.ndim - 2)))
            for a in starts:
                seg = x[:, a:a + segment_frames]
                seg = seg - seg.mean(1, keepdim=True)
                out.append(torch.fft.fft(seg * w_view, dim=1) * scale)
        return torch.stack(out, 1)

    @staticmethod
    def _re_im_abs2(gamma):
        """(B, G, nb, 40) complex -> (B, 3 G, nb, 40) float32: Re, Im, |.|^2 of every group, group-major."""
        r = torch.stack([gamma.real, gamma.imag, gamma.abs() ** 2], 2)
        return r.reshape(gamma.shape[0], -1, *gamma.shape[-2:]).to(torch.float32).cpu().numpy()

    # ---- one batch -----------------------------------------------------------------------------------------------
    def compute(self, windows, sbp_mask=None):
        """windows: (B, 2000, 12, nb) complex128 numpy, FILLED readings (nb = 18 absolute bins 3..20).
        sbp_mask: (B,) bool, windows for which the SBP map is computed (NaN elsewhere); None = none.

        Returns a dict of numpy arrays with leading axis B (float32 unless stated):
          m40    (B, 12, nb, 40)  DBP map: log10(cell mean of the multitaper PSD of the complex dynamic part + 1e-12)
          hf     (B, 12, nb, 40)  same PSD in 40 log cells over 50-100 Hz
          xr     (B, 3, nb, 40)   Re, Im, |gamma|^2 of the coherency of every bin with the chest bin (channel-summed)
          xra    (B, 3, nb, 40)   same for the pair (b, b + 1); the last bin is set to 1
          xr_rx, xra_rx (B, 12, nb, 40)  as xr / xra with the channel sums restricted to the 4 RX groups (group-major Re, Im, |.|^2)
          sbp_c40 (B, 12, nb, 40) SBP map (only if sbp_mask is given)
          bsm    (B, 3, nb, 40)   beat-synchronous morphology (numpy, `beat_synchronous_morphology`)
          chest  (B,) int         chest bin (absolute) detected on m40 (reference bin of xr)

        Maths. s = window mean (static phasor), zd = z - s (dynamic part), pm = Im[zd conj(s)] / |s| (phase-modulation part).
        DBP front end: P(f) = mean over 12 taper-segments of |FFT(taper * (zd_seg - mean))|^2 / (fs sum w^2); m40 = log10(M40 P).
        Coherency with the chest bin j (positive-frequency cells M+): gamma_b = (M+ sum_c conj(X^c_j) X^c_b) /
        sqrt((M+ sum_c |X^c_j|^2) (M+ sum_c |X^c_b|^2)) with X = FFT of pm; grouped versions sum over the channels of each group
        in numerator and denominator."""
        B = len(windows)
        z = torch.as_tensor(windows, device=self.device).to(torch.complex128)                  # (B, 2000, 12, nb)
        s = z.mean(1, keepdim=True)                                                             # (B, 1, 12, nb)
        zd = z - s
        spectra = self._segment_spectra(zd, DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP, self.dbp_tapers)   # (B, 12, 800, 12, nb)
        power = (spectra.abs() ** 2).mean(1)                                                    # (B, 800, 12, nb)
        del spectra
        m40 = torch.log10(torch.einsum("cf,nfib->nibc", self.cells_dbp, power) + 1e-12).to(torch.float32).cpu().numpy()
        out = dict(m40=m40, hf=torch.log10(torch.einsum("cf,nfib->nibc", self.cells_hf, power) + 1e-12)
                   .to(torch.float32).cpu().numpy())
        chest_bin, _ = detect_chest(m40, WINDOW_BINS)
        chest_col = torch.as_tensor(chest_bin - int(WINDOW_BINS[0]), device=self.device)       # (B,) column of the chest bin
        pm = (zd * torch.conj(s) / (s.abs() + 1e-12)).imag                                      # (B, 2000, 12, nb) real
        xp = self._segment_spectra(pm, DBP_SEGMENT_FRAMES, DBP_SEGMENT_HOP, self.dbp_tapers)   # (B, 12, 800, 12, nb)
        auto = (xp.abs() ** 2).mean(1)                                                          # (B, 800, 12, nb)
        xp_chest = xp[torch.arange(B, device=self.device), :, :, :, chest_col]                  # (B, 12, 800, 12) reference bin
        cross = (torch.conj(xp_chest)[..., None] * xp).mean(1)                                  # (B, 800, 12, nb)
        cross_adjacent = (torch.conj(xp[..., :-1]) * xp[..., 1:]).mean(1)                       # (B, 800, 12, nb - 1)
        del xp, xp_chest
        rows = torch.arange(B, device=self.device)
        # xr / xra: cell means of the channel-summed spectra
        cross_cell = torch.einsum("cf,nfib->ncb", self.cells_dbp_positive.to(cross.dtype), cross)
        auto_cell = torch.einsum("cf,nfib->ncb", self.cells_dbp_positive, auto)
        gamma = cross_cell / torch.sqrt(auto_cell[rows, :, chest_col][:, :, None] * auto_cell + 1e-30)     # (B, 40, nb)
        out["xr"] = self._re_im_abs2(gamma.transpose(1, 2)[:, None])
        cross_adj_cell = torch.einsum("cf,nfib->ncb", self.cells_dbp_positive.to(cross_adjacent.dtype), cross_adjacent)
        gamma_adj = cross_adj_cell / torch.sqrt(auto_cell[:, :, :-1] * auto_cell[:, :, 1:] + 1e-30)
        gamma_adj = torch.cat([gamma_adj, torch.ones_like(gamma_adj[:, :, :1])], 2)
        out["xra"] = self._re_im_abs2(gamma_adj.transpose(1, 2)[:, None])
        # grouped streams (per-RX groups): channel sums restricted to each group
        auto_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive, auto)             # (B, 40, 12, nb)
        cross_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive.to(cross.dtype), cross)
        cross_adj_cell_ch = torch.einsum("cf,nfib->ncib", self.cells_dbp_positive.to(cross_adjacent.dtype), cross_adjacent)
        m = self.rx_group_matrix
        auto_g = torch.einsum("gc,nlcb->nglb", m, auto_cell_ch)                                 # (B, 4, 40, nb)
        gamma_g = torch.einsum("gc,nlcb->nglb", m.to(cross_cell_ch.dtype), cross_cell_ch) \
            / torch.sqrt(auto_g[rows, :, :, chest_col][..., None] * auto_g + 1e-30)
        out["xr_rx"] = self._re_im_abs2(gamma_g.transpose(2, 3))
        gamma_adj_g = torch.einsum("gc,nlcb->nglb", m.to(cross_adj_cell_ch.dtype), cross_adj_cell_ch) \
            / torch.sqrt(auto_g[..., :-1] * auto_g[..., 1:] + 1e-30)
        gamma_adj_g = torch.cat([gamma_adj_g, torch.ones_like(gamma_adj_g[..., :1])], 3)
        out["xra_rx"] = self._re_im_abs2(gamma_adj_g.transpose(2, 3))
        # SBP map: Hadamard over the 4 RX of each TX, ONE 10-s segment, 5 DPSS tapers
        if sbp_mask is not None and np.any(sbp_mask):
            chosen = torch.as_tensor(np.nonzero(sbp_mask)[0], device=self.device)
            p = pm[chosen]                                                                      # (b, 2000, 12, nb)
            nb = p.shape[-1]
            p = torch.einsum("kr,xntrb->xntkb", self.hadamard, p.reshape(len(chosen), p.shape[1], 3, 4, nb)).reshape(p.shape)
            sbp_power = (self._segment_spectra(p, WINDOW_FRAMES, WINDOW_FRAMES, self.sbp_tapers).abs() ** 2).mean(1)   # (b, 2000, 12, nb)
            sbp = np.full((B, N_CHANNELS, nb, N_CELLS), np.nan, np.float32)
            sbp[np.nonzero(sbp_mask)[0]] = torch.log10(torch.einsum("cf,nfib->nibc", self.cells_sbp, sbp_power) + 1e-12) \
                .to(torch.float32).cpu().numpy()
            out["sbp_c40"] = sbp
        out["bsm"] = np.stack([beat_synchronous_morphology(windows[i], m40[i]) for i in range(B)])
        out["chest"] = chest_bin
        return out


# ======================================================================================================================
# Window-level drivers (usable for a deployed measurement AND for whole 5-minute-step training windows)
# ======================================================================================================================
def compute_window_maps(filled_readings, starts, sbp_readings=(), device="cpu", batch_size=9):
    """Maps and streams of explicit (reading, start) windows.

    filled_readings: {go: complex (n_frames, 12, 18)} FILLED readings; starts: {go: list of start frames}; windows are 2000 frames.
    sbp_readings: readings for which sbp_c40 is computed. Returns {go: {key: array (n_windows_of_go, ...)}} with the keys of
    `WindowMapComputer.compute` (m40, hf, xr, xra, xr_rx, xra_rx, bsm, chest, and sbp_c40 for sbp_readings).
    Pairs are processed in the order sorted by reading id then start, `batch_size` windows per torch batch (legacy: 9)."""
    computer = WindowMapComputer(device)
    pairs = [(go, a) for go in sorted(starts) for a in starts[go]]
    sbp_set = set(sbp_readings)
    results = {}
    with stage("window maps", f"{len(pairs)} windows of {WINDOW_S} s, {len(starts)} readings, device {device}",
               reading=next(iter(filled_readings.values()))) as st:
        for i in progress(range(0, len(pairs), batch_size), desc="window maps", unit="batch", leave=False):
            chunk = pairs[i:i + batch_size]
            z = np.stack([filled_readings[go][a:a + WINDOW_FRAMES].astype(np.complex128) for go, a in chunk])
            out = computer.compute(z, np.array([go in sbp_set for go, _ in chunk]))
            for k, (go, a) in enumerate(chunk):
                results[(go, a)] = {key: v[k] for key, v in out.items() if key != "sbp_c40" or go in sbp_set}
        maps = {go: {key: np.stack([results[(go, a)][key] for a in starts[go]]) for key in results[(go, starts[go][0])]}
                for go in starts if len(starts[go])}
        first_go = next(iter(maps), None)
        st.out(**({} if first_go is None else {f"m40[{first_go}]": maps[first_go]["m40"]}))
    return maps


def compute_token_windows(raw_readings, invalid, starts, window_s, num_threads=4):
    """Beat tokens of explicit (reading, start) windows of `window_s` seconds (10 or 20).

    raw_readings: {go: complex (n_frames, 12, 18)} UNFILLED; invalid (n_frames,) bool; starts: {go: list of start frames}.
    Returns {go: stacked token dict (leading axis = windows, see compute_beat_tokens) + "start" (n,) seconds}.
    The windows are independent (no shared state), so they run on a thread pool; the result does not depend on `num_threads`."""
    frames = window_s * FRAME_RATE_HZ
    jobs = [(go, a) for go in starts for a in starts[go]]

    def one(job):
        go, a = job
        return compute_beat_tokens(raw_readings[go][a:a + frames], invalid[a:a + frames], window_s)

    with stage(f"beat tokens {window_s} s", f"{len(jobs)} windows of {frames} frames", invalid=invalid) as st:
        if num_threads > 1:
            with ThreadPoolExecutor(num_threads) as pool:
                tokens = list(progress(pool.map(one, jobs), total=len(jobs), desc=f"beat tokens {window_s} s", unit="window", leave=False))
        else:
            tokens = [one(j) for j in progress(jobs, desc=f"beat tokens {window_s} s", unit="window", leave=False)]
        out = {}
        for go in starts:
            mine = [t for j, t in zip(jobs, tokens) if j[0] == go]
            d = stack_token_windows(mine)
            d["start"] = np.array(starts[go]) / FRAME_RATE_HZ
            out[go] = d
        first_go = next(iter(out), None)
        if first_go is not None:
            st.out(**{f"W[{first_go}]": out[first_go]["W"], "m": out[first_go]["m"]})
    return out


# ======================================================================================================================
# The deployed feature extraction of one measurement (legacy final_v82.FastFrontEnd82.features)
# ======================================================================================================================
def deployed_needs(duration_s):
    """Readings needed per feature for a measurement of `duration_s` (10, 20 or 30 s) in the deployed v8.2:
    dbp = maps / streams of the DBP members (all 9 readings), grp = per-RX grouped streams (9), sbp = SBP map (5 readings at 10 s,
    3 at 20 / 30 s), tok10 = 10-s beat tokens (9), tok20 = 20-s beat tokens at 5 readings (only for duration >= 20 s)."""
    needs = dict(dbp=READING_IDS, grp=READING_IDS, sbp=READINGS_5 if duration_s == 10 else READINGS_3, tok10=READING_IDS)
    if duration_s >= 20:
        needs["tok20"] = READINGS_5
    return needs


def extract_features(raw_readings, filled_readings, invalid, duration_s, needs=None, device="cpu", batch_size=9, num_threads=4):
    """All per-window features of ONE measurement (deployed v8.2). Same content, keys, shapes and dtypes as the legacy
    `FastFrontEnd82.features` (except the range grids, which `preprocessing` returns, and the timing dict).

    raw_readings / filled_readings: {go: complex64 (n_frames >= duration_s * 200, 12, 18)}; invalid: bool (n_frames,);
    duration_s: 10, 20 or 30. Only the first duration_s * 200 frames are used. nW = duration_s / 10 windows of 10 s
    (starts 0, 10, ... s). Returns a dict:
      "start"          (nW,) float64 seconds
      "dbp"[go]        for the readings in needs["dbp"]: dict m40 (nW, 12, 18, 40), bsm (nW, 3, 18, 40), xr (nW, 3, 18, 40),
                       xra (nW, 3, 18, 40), hf (nW, 12, 18, 40)               float32
      "grp"[go]        for needs["grp"]: xr_rx (nW, 12, 18, 40), xra_rx (nW, 12, 18, 40)   float32
      "sbp"[go]        for needs["sbp"]: sbp_c40 map (nW, 12, 18, 40) float32
      "tok10"[go]      for needs["tok10"]: 10-s beat tokens, stacked over the nW windows (see compute_beat_tokens):
                       W (nW, 24, 48, 2, 64) f16, m / tk / rr (nW, 24), T / ci / cf (nW,), seg (nW, 3), per (nW, 3, 16, 2),
                       bpl (nW, 3, 16, 4), cbins (nW, 5), start (nW,) s
      "tok20"[go]      (only if duration_s >= 20) 20-s tokens at 4000-frame windows with a 10-s step (1 window at 20 s, 2 at 30 s):
                       as tok10 with K = 48
    Maps / streams use the FILLED readings (invalid frames interpolated over the measurement); beat tokens use the UNFILLED readings
    and fill inside each window."""
    needs = deployed_needs(duration_s) if needs is None else needs
    n_frames = int(duration_s * FRAME_RATE_HZ)
    invalid = np.asarray(invalid, bool)[:n_frames]
    assert len(invalid) == n_frames, "the measurement is shorter than duration_s"
    for readings in (raw_readings, filled_readings):
        for go, r in readings.items():
            assert len(r) >= n_frames, f"reading {go} is shorter than duration_s"
    raw = {go: r[:n_frames] for go, r in raw_readings.items()}
    filled = {go: r[:n_frames] for go, r in filled_readings.items()}
    starts = window_starts(n_frames)
    out = dict(start=np.array(starts) / FRAME_RATE_HZ)
    map_readings = sorted(set(needs.get("dbp", ())) | set(needs.get("grp", ())) | set(needs.get("sbp", ())))
    maps = compute_window_maps(filled, {go: starts for go in map_readings}, needs.get("sbp", ()), device, batch_size)
    out["dbp"] = {go: {k: maps[go][k] for k in ("m40", "bsm", "xr", "xra", "hf")} for go in needs.get("dbp", ())}
    out["grp"] = {go: {k: maps[go][k] for k in ("xr_rx", "xra_rx")} for go in needs.get("grp", ())}
    out["sbp"] = {go: maps[go]["sbp_c40"] for go in needs.get("sbp", ())}
    for window_s, key in zip(TOKEN_WINDOW_SECONDS, ("tok10", "tok20")):
        if key in needs:
            token_starts = window_starts(n_frames, window_s * FRAME_RATE_HZ, WINDOW_FRAMES)
            out[key] = compute_token_windows(raw, invalid, {go: token_starts for go in needs[key]}, window_s, num_threads)
    for key in ("dbp", "grp", "tok10"):                                         # shape log of the DBP streams and the beat tokens
        if out.get(key):
            describe(f"features['{key}'][{next(iter(out[key]))}]", next(iter(out[key].values())))
    return out


# ======================================================================================================================
# Stage 6: crop behind the chest, position channels, standardisation, network input cubes
# (legacy rsel.select / gather / posch and final_v8.MapModel.inputs / _pack, zoo_n1sele._selfeat)
# ======================================================================================================================
@dataclass
class MapInputConstants:
    """Constants of one map network's input pipeline, as stored in its checkpoint (`state["loc"]`).

    All arrays are float32 as stored. `from_checkpoint_loc(loc)` fills the object from the checkpoint's `loc` dict (plain dict access).
      bins                (18,)   absolute bin of every map row (3..20)
      crop_offset, crop_length    crop = bins chest + offset .. chest + offset + length - 1 ("chest:1:9" SBP, "chest:1:5" DBP)
      search_region       (4, 20) the crop is clamped into these absolute bins (the far limit is bin 20)
      n_position_channels 2       absolute (b - 14) / 5 and chest-relative (b - chest_frac) / 5, in bins
      window_standardised True for the DBP members (`astd`): standardise per (channel, ABSOLUTE bin, cell) BEFORE the crop;
                          False for the SBP members (`pstd`): after the crop with statistics pooled over the bins
      pooled_mean, pooled_std   (1, 12, 1, 40)  SBP standardisation (stats[0][1:3])
      window_mean, window_std   (1, 12, 18, 40) DBP standardisation (`muw_`, `sdw_`)
      n_extra, extra_mean, extra_std  number of extra stream channels and their (1, n_extra, 1, 40) statistics (`mu2`, `sd2`)
      learned_selector    True for NXa2n (`lsel`): the whole search region is passed, the network picks the bins
      selector_rows       (17,)   rows of the 18 (bins 4..20) of the learned-selector region (`jS_`)
      selector_band_mean/std (8,), selector_channel_mean/std (3,)  standardisation of the selector features (`fbm_`, `fbs_`, `fcm_`, `fcs_`)"""
    bins: np.ndarray
    crop_offset: int
    crop_length: int
    search_region: tuple
    n_position_channels: int
    window_standardised: bool
    pooled_mean: np.ndarray = None
    pooled_std: np.ndarray = None
    window_mean: np.ndarray = None
    window_std: np.ndarray = None
    n_extra: int = 0
    extra_mean: np.ndarray = None
    extra_std: np.ndarray = None
    learned_selector: bool = False
    selector_rows: np.ndarray = None
    selector_band_mean: np.ndarray = None
    selector_band_std: np.ndarray = None
    selector_channel_mean: np.ndarray = None
    selector_channel_std: np.ndarray = None

    @classmethod
    def from_checkpoint_loc(cls, loc):
        """Build from the `loc` dict of a map checkpoint (keys BINS, specs, S_, npos, stats, hp, NX2, mu2, sd2, muw_, sdw_, jS_, fbm_ ...)."""
        kind, offset, length = loc["specs"][0].split(":")
        assert kind == "chest", "only the chest-anchored crop is deployed"
        kcm = loc.get("kcm")
        assert kcm is None or not np.any(kcm), "channel masking (kcm) is not used by any deployed member"
        hp = loc["hp"]
        stats = loc["stats"][0]
        n_extra = int(loc.get("NX2", 0) or 0)
        selector = bool(hp.get("lsel"))
        astd = bool(hp.get("astd"))
        return cls(
            bins=np.asarray(loc["BINS"]), crop_offset=int(offset), crop_length=int(length), search_region=tuple(loc["S_"]),
            n_position_channels=int(loc["npos"]), window_standardised=astd,
            pooled_mean=None if astd else stats[1], pooled_std=None if astd else stats[2],
            window_mean=loc["muw_"] if astd else None, window_std=loc["sdw_"] if astd else None,
            n_extra=n_extra, extra_mean=loc["mu2"] if n_extra else None, extra_std=loc["sd2"] if n_extra else None,
            learned_selector=selector, selector_rows=np.asarray(loc["jS_"]) if selector else None,
            selector_band_mean=loc["fbm_"] if selector else None, selector_band_std=loc["fbs_"] if selector else None,
            selector_channel_mean=loc["fcm_"] if selector else None, selector_channel_std=loc["fcs_"] if selector else None)


def select_crop_bins(maps, bins, crop_offset, crop_length, search_region=SEARCH_REGION_BINS):
    """Crop behind the chest (legacy `rsel.select`, spec "chest:o:K").

    maps: (n, 12, 18, 40) map the chest is detected on. The crop starts at clip(chest + o, S0, S1 - K + 1) and has K contiguous bins
    (clamped into the search region = the far limit). Returns (bins (n, K) int absolute bins, chest_frac (n,) float64)."""
    chest_bin, chest_frac = detect_chest(maps, bins)
    start = np.clip(chest_bin + crop_offset, search_region[0], search_region[1] - crop_length + 1)
    selected = start[:, None] + np.arange(crop_length)[None]
    assert selected.min() >= bins[0] and selected.max() <= bins[-1]
    return selected.astype(int), chest_frac


def gather_bins(x, bins, selected):
    """Rows of the selected absolute bins: x (n, C, 18, 40), selected (n, K) -> (n, C, K, 40) (legacy `rsel.gather`)."""
    j = selected - int(np.asarray(bins)[0])
    return np.take_along_axis(x, j[:, None, :, None], axis=2)


def position_channels(selected, chest_frac, n_cells=N_CELLS):
    """Two distance channels constant over frequency: absolute (b - 14) / 5 and chest-relative (b - chest_frac) / 5 (bins of 4.683 cm).
    selected (n, K), chest_frac (n,) -> (n, 2, K, 40) float32 (legacy `rsel.posch`)."""
    a = (selected - 14.0) / 5.0
    r = (selected - chest_frac[:, None]) / 5.0
    p = np.stack([a, r], 1).astype(np.float32)
    return np.repeat(p[..., None], n_cells, axis=-1)


def selector_features(maps, rows):
    """Label-free per-bin features of the learned selector (legacy `zoo_n1sele._selfeat`).

    maps: (n, 12, 18, 40) raw log10 map (m40); rows: indices of the 17 bins 4..20. Returns
      band (n, 17, 8) float32: log band powers 0.1-0.6 / 0.8-3 / 3-10 / 10-50 Hz (channel-mean linear power), cardiac SNR (mean log
          0.8-3 minus 10-50 Hz over channels), respiratory SNR (0.1-0.6 minus 10-50), cardiac spectral peakiness (max minus mean over
          the 0.8-3 Hz cells of the channel-mean log power), mean log power
      channel (n, 12, 17, 3) float32: per channel cardiac SNR, respiratory SNR, mean log power."""
    m_breath, m_cardiac, m_high = [_band_cells(lo, hi) for lo, hi in ((0.1, 0.6), (0.8, 3.0), (10.0, 50.0))]
    x = maps[:, :, rows].astype(np.float32)
    bp = np.stack([np.log10(np.mean(10.0 ** x[..., _band_cells(lo, hi)].astype(np.float64), axis=(1, 3)) + 1e-30)
                   for lo, hi in MAP_BAND_EDGES_HZ], -1)
    lr, lk, lh = x[..., m_breath].mean(-1), x[..., m_cardiac].mean(-1), x[..., m_high].mean(-1)         # (n, 12, 17)
    channel_mean = x.mean(1)
    peakiness = channel_mean[..., m_cardiac].max(-1) - channel_mean[..., m_cardiac].mean(-1)
    band = np.concatenate([bp, (lk - lh).mean(1)[..., None], (lr - lh).mean(1)[..., None], peakiness[..., None],
                           x.mean((1, 3))[..., None]], -1)
    channel = np.stack([lk - lh, lr - lh, x.mean(-1)], -1)
    return band.astype(np.float32), channel.astype(np.float32)


def _standardise(x, mean, std):
    """clip((x - mean) / std, -6, 6) as float32 (all network inputs use this)."""
    return np.clip((x - mean) / std, -6, 6).astype(np.float32)


def map_member_input(maps, extra, c):
    """Input cube of one map network (legacy `MapModel.inputs`).

    maps: (n, 12, 18, 40) float32 selection map (sbp_c40 of the SBP members, m40 of the DBP members) of n windows (rows are
    reading-major then window); extra: (n, C2, 18, 40) float32 extra streams or None; c: `MapInputConstants`.
    Chest, crop and standardisation as in the module docstring. Returns (cube, selected_bins (n, K), chest_frac (n,)) with
      cube (n, C, K, 40) float32 for the cropped members: C = 12 + 2 position (+ C2 extra) -> SBP (n, 14, 9, 40),
           BSXaDHn (n, 53, 5, 40), BSXaHA (n, 35, 5, 40)
      cube (n, 23, 17, 40) for the learned-selector member (NXa2n): see `selector_input`."""
    selected, chest_frac = select_crop_bins(maps, c.bins, c.crop_offset, c.crop_length, c.search_region)
    if c.learned_selector:
        return selector_input(maps, extra, c, chest_frac), selected, chest_frac
    if c.window_standardised:
        z = gather_bins(_standardise(np.array(maps, copy=True), c.window_mean, c.window_std), c.bins, selected)
    else:
        z = _standardise(gather_bins(maps, c.bins, selected).copy(), c.pooled_mean, c.pooled_std)
    if c.n_position_channels:
        z = np.concatenate([z, position_channels(selected, chest_frac, z.shape[-1])], 1)
    if c.n_extra:
        z = np.concatenate([z, _standardise(gather_bins(extra, c.bins, selected), c.extra_mean, c.extra_std)], 1)
    return z, selected, chest_frac


def selector_input(maps, extra, c, chest_frac):
    """Input of the learned-selector DBP network (legacy `MapModel._pack`): the WHOLE search region (17 bins, 4..20), (n, 23, 17, 40).

    Channels 0-11 standardised m40 of the region; channel 12 per bin: the 8 standardised band features in cells 0-7, chest_frac in
    cell 38 and the integer chest bin in cell 39; channel 13 per bin: 12 channels x 3 standardised per-channel features in cells 0-35;
    channels 14-22 the 9 standardised extra streams (bsm, xr, xra). The network picks 5 bins inside its forward pass."""
    rows = c.selector_rows
    band, channel = selector_features(maps, rows)
    region = _standardise(np.array(maps, copy=True), c.window_mean, c.window_std)[:, :, rows]            # (n, 12, 17, 40)
    n, _, n_rows, n_cells = region.shape
    packed = np.zeros((n, 2, n_rows, n_cells), np.float32)
    packed[:, 0, :, :band.shape[-1]] = (band - c.selector_band_mean) / c.selector_band_std
    chest_bin, chest_frac_check = detect_chest(maps, c.bins)
    packed[:, 0, :, n_cells - 2], packed[:, 0, :, n_cells - 1] = chest_frac_check[:, None], chest_bin[:, None]
    packed[:, 1, :, :36] = ((channel - c.selector_channel_mean) / c.selector_channel_std).transpose(0, 2, 1, 3).reshape(n, n_rows, 36)
    assert np.allclose(chest_frac_check, chest_frac), "chest mismatch"
    if c.n_extra:
        return np.concatenate([region, packed, _standardise(extra[:, :, rows], c.extra_mean, c.extra_std)], 1)
    return np.concatenate([region, packed], 1)


def stack_readings(per_reading, readings, key=None):
    """Concatenate one feature of several readings along the window axis, reading-major: (len(readings) * nW, ...).
    per_reading[go] is an array, or a dict if `key` is given. The result reshapes to (len(readings), nW, ...)."""
    return np.concatenate([per_reading[go] if key is None else per_reading[go][key] for go in readings])


def dbp_extra_streams(features, readings, stream_names):
    """Extra streams of a DBP member stacked over readings and windows: (len(readings) * nW, C2, 18, 40) float32.
    stream_names e.g. DBP_STREAMS["BSXaDHn_dbp"]; names with an underscore (xr_rx, xra_rx) come from features["grp"], the others
    (bsm, xr, xra, hf) from features["dbp"] (legacy `Predictor._x2`)."""
    parts = [np.concatenate([(features["grp"][go] if "_" in name else features["dbp"][go])[name] for name in stream_names], 1)
             for go in readings]
    return np.concatenate(parts).astype(np.float32)


# ---- named input builders of the three map families ------------------------------------------------------------------
def sbp_map_input(features, readings, constants):
    """Input of the SBP map networks (SbpMapCnnDistill, SbpPrototypeMapDistill, SbpPrototypeMap).

    readings: G5 at 10 s, G3 at 20 / 30 s. The chest is detected on the SBP map itself. Returns (cube (len(readings) * nW, 14, 9, 40),
    selected bins (. , 9), chest_frac (.,)); reading-major, reshape to (len(readings), nW, ...)."""
    maps = stack_readings(features["sbp"], readings)
    return map_member_input(maps, None, constants)


def dbp_multistream_input(features, readings, constants, member):
    """Input of the cropped DBP networks `member` in ("BSXaDHn_dbp", "BSXaHA_dbp") (DbpMultiStreamCnn, DbpSubBinAugmentedCnn):
    m40 map crop (K = 5) + 2 position channels + extra streams; (9 nW, 53 or 35, 5, 40)."""
    maps = stack_readings(features["dbp"], readings, "m40").astype(np.float32)
    return map_member_input(maps, dbp_extra_streams(features, readings, DBP_STREAMS[member]), constants)


def dbp_selector_input(features, readings, constants):
    """Input of the learned-bin-selector network NXa2n_dbp (DbpLearnedBinSelectorCnn): (9 nW, 23, 17, 40). The returned bins /
    chest_frac are the PRIOR crop (diagnostic); the network selects its own 5 bins."""
    maps = stack_readings(features["dbp"], readings, "m40").astype(np.float32)
    return map_member_input(maps, dbp_extra_streams(features, readings, DBP_STREAMS["NXa2n_dbp"]), constants)


# ======================================================================================================================
# PART B: BEAT PIPELINE (stage 5): displacement, beat segmentation, beat tokens, chest candidates
# Units: one window of one reading = complex (n_frames, 12, 18) at 200 frames/s; displacement in mm at 100 samples/s; times in s;
# S = search region = absolute bins 4..19 (16 bins), 'index into S' = absolute bin - 4; TX axis = TX slot (0, 1, 2) = (TX1, TX3, TX2),
# all three TX are used (legacy beatsel_rb.TOKTX = [0, 1, 2] set at run time).
# ======================================================================================================================
def fill_invalid_frames(x, invalid):
    """Linear interpolation over the invalid frames (axis 0), real and imaginary part separately (legacy `signal.fill_invalid`).

    x: (n_frames, ...) complex; invalid: (n_frames,) bool. Returns x itself when nothing is invalid, otherwise a filled copy.
    An invalid frame at the start / end of the array takes the nearest valid value (np.interp clamps)."""
    if not invalid.any():
        return x
    x = x.copy()
    t = np.arange(len(x))
    good = ~invalid
    flat = x.reshape(len(x), -1)
    for j in range(flat.shape[1]):
        flat[invalid, j] = np.interp(t[invalid], t[good], flat[good, j].real) + 1j * np.interp(t[invalid], t[good], flat[good, j].imag)
    return flat.reshape(x.shape)


def taubin_circle_centres(z):
    """Taubin algebraic circle fit of the I/Q arc, vectorised over columns (legacy `wb_features.taubin_batch`).

    z: (n, m) complex samples of m channels. Returns (m,) complex circle centres. The centre is the static (clutter) phasor;
    subtracting it makes the phase follow the moving reflector only.
    Maths: with u, v = centred x, y and zz = u^2 + v^2, the fit minimises |A (zz-zm)/(2 sqrt(zm)) + B u + C v|^2 over unit
    vectors (A, B, C); the minimiser is the smallest right-singular vector of the (n, 3) design matrix."""
    x, y = z.real.astype(np.float64), z.imag.astype(np.float64)
    xm, ym = x.mean(0), y.mean(0)
    u, v = x - xm, y - ym
    zz = u * u + v * v
    zm = zz.mean(0)
    z0 = (zz - zm) / (2 * np.sqrt(zm) + 1e-12)
    design = np.stack([z0, u, v], -1).transpose(1, 0, 2)           # (m, n, 3)
    _, _, vt = np.linalg.svd(design, full_matrices=False)
    a = vt[:, -1]                                                   # (m, 3)
    a0 = a[:, 0] / (2 * np.sqrt(zm) + 1e-12)
    return (-a[:, 1] / (2 * a0) + xm) + 1j * (-a[:, 2] / (2 * a0) + ym)


def _autocorrelation(x):
    """Normalised autocorrelation along the last axis (FFT, zero-padded to 2n): (rows, n) -> (rows, n), value 1 at lag 0."""
    x = x - x.mean(-1, keepdims=True)
    n = x.shape[-1]
    spectrum = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(spectrum * np.conj(spectrum), 2 * n)[:, :n]
    return r / (r[:, :1] + 1e-12)


def _parabolic_offset(left, centre, right, floor):
    """Sub-sample peak offset of the parabola through three points (0 when it is degenerate)."""
    den = left - 2 * centre + right
    return 0.5 * (left - right) / den if abs(den) > floor else 0.0


# ======================================================================================================================
# Stage B1: displacement and SCG envelope (legacy wb_features3.window)
# ======================================================================================================================
def displacement_and_envelope(window, invalid):
    """Displacement `ph` and envelope `env` of one window.

    window: (n_frames, 12, nb) complex, 200 frames/s, UNFILLED reading. invalid: (n_frames,) bool.
    Returns ph, env: each (3 TX, nb, n_frames / 2) float32 at 100 samples/s. `ph` in mm.
    Steps: fill invalid frames; Taubin centre per (channel, bin) fitted on every 4th frame; unwrapped phase of (z - centre) times
    lambda / (4 pi); mean over the 4 RX of each TX; mean removed; ph = zero-phase 0.5-45 Hz band then FIR decimation by 2;
    env = |Hilbert| of the 10-50 Hz band of the 200-Hz displacement, 8 Hz low-pass, every 2nd sample."""
    n = len(window)
    z = fill_invalid_frames(window, invalid).astype(np.complex128)
    nb = z.shape[2]
    flat = z.reshape(n, -1)                                         # (n, 12 * nb)
    centre = taubin_circle_centres(flat[::4])
    phase = np.unwrap(np.angle(flat - centre[None]), axis=0) * MM_PER_RAD
    ph = phase.reshape(n, N_TX, N_RX, nb).mean(2)                   # (n, 3, nb): mean of the 4 RX per TX
    ph -= ph.mean(0)
    env = np.abs(sps.hilbert(sps.sosfiltfilt(_SOS_ENV_BAND, ph, axis=0), axis=0))
    env = sps.sosfiltfilt(_SOS_ENV_LOWPASS, env, axis=0)[::2]

    def band_and_decimate(x):
        return sps.decimate(sps.sosfiltfilt(_SOS_DISPLACEMENT, x, axis=0), 2, ftype="fir", axis=0)

    return [np.moveaxis(a, 0, -1).astype(np.float32) for a in (band_and_decimate(ph), env)]


# ======================================================================================================================
# Stage B2: band powers (legacy final_v8._bandpow)
# ======================================================================================================================
def band_powers(window, invalid):
    """log10 band powers of the dynamic complex profile, per (TX, bin).

    window: (n_frames, 12, nb) complex UNFILLED; invalid (n_frames,) bool. Returns `bpl` (3, nb, 4) float32 (bands BAND_EDGES_HZ).
    P(f) = |FFT(z - mean_t z)|^2 / n over the whole window (complex64 arithmetic as the legacy code); mean over the FFT bins of
    each band; the 4 RX of each TX averaged in linear power; log10(. + 1e-20)."""
    z = fill_invalid_frames(window, invalid).astype(np.complex64)
    n = len(z)
    power = np.abs(np.fft.fft(z - z.mean(0), axis=0)) ** 2 / n
    freq = np.abs(np.fft.fftfreq(n, 1 / FRAME_RATE_HZ))
    out = np.stack([power[(freq >= lo) & (freq <= hi)].mean(0) for lo, hi in BAND_EDGES_HZ], -1)   # (12, nb, 4)
    out = out.reshape(N_TX, N_RX, out.shape[1], 4).mean(1)                                          # (3, nb, 4)
    return np.log10(out + 1e-20).astype(np.float32)


# ======================================================================================================================
# Stage B3: beat chest (legacy beatsel_rb.chest)
# ======================================================================================================================
def beat_chest(bpl_search):
    """Chest bin of a window from its band powers.

    bpl_search: (3, 16, 4) band powers over S. r(b) = log10 of the TX-mean LINEAR breathing-band (0.1-0.6 Hz) power; chest = argmax.
    Returns (index into S: int, fractional absolute bin: float); the fractional position uses the parabola through
    r(j-1), r(j), r(j+1) (clipped to +-0.5) and is only refined when the peak is not at the edge of S."""
    r = np.log10(np.mean(10.0 ** bpl_search[..., BREATHING_BAND].astype(np.float64), 0))        # (16,)
    j = int(np.argmax(r))
    offset = 0.0
    if 0 < j < len(r) - 1:
        den = r[j - 1] - 2 * r[j] + r[j + 1]
        offset = float(np.clip(0.5 * (r[j - 1] - r[j + 1]) / den, -0.5, 0.5)) if abs(den) > 1e-9 else 0.0
    return j, SEARCH_FIRST_BIN + j + offset


# ======================================================================================================================
# Stage B4: segmentation "seg3 P" (legacy beatsel_rb.seg_candidates('P') / seg3g)
# ======================================================================================================================
def segmentation_candidate_bins(bpl_search, threshold_log10=1.0):
    """Bins of S used for the period / beat search ("P" rule): bins whose TX-mean linear cardiac-band (0.8-3 Hz) power is within
    `threshold_log10` (1.0 = 10 dB) of the strongest bin. bpl_search (3, 16, 4) -> int array of indices into S (about 3 bins)."""
    q = np.log10(np.mean(10.0 ** bpl_search[..., CARDIAC_BAND].astype(np.float64), 0))
    return np.flatnonzero(q >= q.max() - threshold_log10)


def _top_mean_curve(x, n_top):
    """Mean autocorrelation curve of the `n_top` most periodic rows of x (periodicity = max autocorrelation in LAG_RANGE)."""
    r = _autocorrelation(x)
    q = r[:, LAG_RANGE[0]:LAG_RANGE[1]].max(1)
    return r[np.argsort(q)[::-1][:n_top]].mean(0)


def _pick_period(curve, subharmonic_guard):
    """Period (s) = lag of the autocorrelation maximum in LAG_RANGE with parabolic refinement; halved if the curve at half the lag
    is at least `subharmonic_guard` times the peak and the half lag is inside the range. Returns (T seconds, peak value)."""
    i = LAG_RANGE[0] + int(np.argmax(curve[LAG_RANGE[0]:LAG_RANGE[1]]))
    if 0 < i < len(curve) - 1:
        di = _parabolic_offset(curve[i - 1], curve[i], curve[i + 1], 1e-12)
    else:
        di = 0.0
    period = (i + float(np.clip(di, -0.5, 0.5))) / DISPLACEMENT_RATE_HZ
    half = int(round(i / 2))
    if half >= LAG_RANGE[0] and curve[half] >= subharmonic_guard * curve[i]:
        period = period / 2
    return period, float(curve[i])


def segment_beats(ph, env, candidate_bins, n_top=5):
    """Beat period and beat times of a window ("seg3" with the candidate channels of rule P).

    ph, env: (3, 16, n) float32 over S at 100 Hz; candidate_bins: indices into S. Returns (beat_times (n_beats,) float64 seconds,
    info dict with T, q, view, scg_q, card_q, n, cbins).
    1. Views on the candidate channels (TX x bins): "scg" = 0.6-5 Hz band of env, "card" = 0.9-3 Hz band of ph.
    2. Period T: mean autocorrelation of the 10 most periodic channels of the 0.9-8 Hz band of env (`ch`) and of the "card" view
       (`cc`); T = peak lag of `ch` (sub-harmonic guard 0.5); if 60/T < 100 /min the pick is repeated on 0.85 ch + 0.15 cc.
    3. View = "scg" if its top-5 quality is at least that of "card". Reference = mean of the z-scored 5 most periodic channels of
       that view ("card" channels are sign-aligned to the first).
    4. Comb: the phase in [0, T) (step 0.01 s) maximising the mean reference value at phase + k T; each comb point is moved to the
       local reference maximum within +-0.2 T. These are the beat times."""
    n = ph.shape[-1]
    cb = candidate_bins
    views = {"scg": sps.sosfiltfilt(_SOS_PERIOD_ENV, env[:, cb].reshape(-1, n), axis=-1),
             "card": sps.sosfiltfilt(_SOS_PERIOD_CARD, ph[:, cb].reshape(-1, n), axis=-1)}
    info, best = {}, {}
    for name, x in views.items():
        r = _autocorrelation(x)
        q = r[:, LAG_RANGE[0]:LAG_RANGE[1]].max(1)
        idx = np.argsort(q)[::-1][:n_top]
        best[name] = idx
        info[name + "_q"] = float(r[idx].mean(0)[LAG_RANGE[0]:LAG_RANGE[1]].max())
    env_harmonic = sps.sosfiltfilt(_SOS_PERIOD_HARMONIC, env[:, cb].reshape(-1, n), axis=-1)
    curve_env, curve_card = _top_mean_curve(env_harmonic, 10), _top_mean_curve(views["card"], 10)
    period, peak = _pick_period(curve_env, 0.5)
    if 60.0 / period < 100.0:
        period, peak = _pick_period(0.85 * curve_env + 0.15 * curve_card, 0.5)
    info.update(T=period, q=peak, view="scg" if info["scg_q"] >= info["card_q"] else "card")
    x = views[info["view"]][best[info["view"]]]
    if info["view"] == "card":
        sign = np.sign((x * x[:1]).sum(1))
        sign[sign == 0] = 1
        x = x * sign[:, None]
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-12)
    reference = x.mean(0)
    t = np.arange(n) / DISPLACEMENT_RATE_HZ
    best_phase, best_value = 0.0, -np.inf
    for phase in np.arange(0, period, 0.01):
        points = np.arange(phase, t[-1], period)
        value = np.interp(points, t, reference).mean()
        if value > best_value:
            best_phase, best_value = phase, value
    points = np.arange(best_phase, t[-1], period)
    half_width = int(0.2 * period * DISPLACEMENT_RATE_HZ)
    beat_times = []
    for p in points:
        c = int(round(p * DISPLACEMENT_RATE_HZ))
        a, b = max(0, c - half_width), min(n, c + half_width + 1)
        beat_times.append((a + int(np.argmax(reference[a:b]))) / DISPLACEMENT_RATE_HZ)
    beat_times = np.unique(np.array(beat_times))
    info["n"] = len(beat_times)
    info["cbins"] = [int(cb[i % len(cb)]) for i in best[info["view"]]]     # bins (index into S) of the 5 channels that drove the period
    return beat_times, info


def periodicity(ph, env, period):
    """Normalised autocorrelation at the beat lag per (TX, bin): of the 0.9-3 Hz displacement and the 0.6-5 Hz envelope.
    ph, env (3, 16, n); period T in s. Returns (3, 16, 2) float32 (diagnostic output `per`)."""
    n = ph.shape[-1]
    lag = int(round(period * DISPLACEMENT_RATE_HZ))
    card = sps.sosfiltfilt(_SOS_PERIOD_CARD, ph.reshape(-1, n), axis=-1)
    scg = sps.sosfiltfilt(_SOS_PERIOD_ENV, env.reshape(-1, n), axis=-1)
    rc, re_ = _autocorrelation(card)[:, lag], _autocorrelation(scg)[:, lag]
    return np.stack([rc, re_], -1).reshape(N_TX, -1, 2).astype(np.float32)


# ======================================================================================================================
# Stage B5: beat tokens (legacy beatsel_rb.beat_waves)
# ======================================================================================================================
def beat_waves(ph, env, beat_times, period, n_slots):
    """One token per beat.

    ph, env (3, 16, n) at 100 Hz over S. Channels = 3 TX x 16 bins = 48 (TX-major). Band 0 = 0.7-20 Hz band of ph, band 1 =
    0.7-8 Hz band of env, each channel divided by its window SD. Beat k: samples at [t_k - 0.3 T, t_k + 0.7 T) resampled to 64
    points by linear interpolation; beats whose interval leaves the window are dropped.
    Returns W (K, 48, 2, 64) float32, mask (K,) bool, beat_time (K,) float32 (s), rr (K,) float32 = (t_k - t_{k-1}) / T
    (1 for the first beat), n_complete_beats. K = n_slots (unused slots are zero / False); if no complete beat exists slot 0 is
    marked real and holds zeros."""
    n = ph.shape[-1]
    disp = sps.sosfiltfilt(_SOS_TOKEN_DISP, ph.reshape(-1, n), axis=-1)
    disp = disp / (disp.std(1) + 1e-9)[:, None]
    scg = sps.sosfiltfilt(_SOS_TOKEN_ENV, env.reshape(-1, n), axis=-1)
    scg = scg / (scg.std(1) + 1e-9)[:, None]
    both = np.stack([disp, scg], 1)                                            # (48, 2, n)
    t_end = (n - 1) / DISPLACEMENT_RATE_HZ
    segments = [(t_ - 0.3 * period, t_ + 0.7 * period, (t_ - beat_times[j - 1]) / period if j > 0 else 1.0, t_)
                for j, t_ in enumerate(beat_times)]
    segments = [g for g in segments if g[0] >= 0 and g[1] <= t_end]
    waves = np.zeros((n_slots, both.shape[0], 2, N_BEAT_SAMPLES), np.float32)
    mask = np.zeros(n_slots, bool)
    beat_time = np.zeros(n_slots, np.float32)
    rr = np.ones(n_slots, np.float32)
    for j, (a, b, r_, t_) in enumerate(segments[:n_slots]):
        grid = np.linspace(a, b, N_BEAT_SAMPLES, endpoint=False) * DISPLACEMENT_RATE_HZ
        i0 = np.clip(np.floor(grid).astype(int), 0, n - 2)
        f = (grid - i0).astype(np.float32)
        waves[j] = both[..., i0] * (1 - f) + both[..., i0 + 1] * f
        mask[j], beat_time[j], rr[j] = True, t_, r_
    if not mask.any():
        mask[0] = True
    return waves, mask, beat_time, rr, len(segments)


# ======================================================================================================================
# Stage B6: all beat tokens of one window (legacy final_v8.window_tokens)
# ======================================================================================================================
def compute_beat_tokens(window, invalid, window_s):
    """Beat tokens of ONE window of ONE reading (the deployed `final_v8.window_tokens`).

    window: (window_s * 200, 12, 18) complex64 UNFILLED reading over the absolute bins 3..20; invalid (n_frames,) bool;
    window_s in (10, 20, 30) selects the number of token slots K (24 / 48 / 72). Returns a dict:
        W      (K, 48, 2, 64) float16   token waves over S (TX-major: channel = tx * 16 + (bin - 4)); float16 as the training caches
        m      (K,) bool                real token slots
        tk     (K,) float32             beat time / window_s (0..1)
        rr     (K,) float32             (t_k - t_{k-1}) / T
        T      float                    beat period (s)
        seg    [T, q, n_complete_beats] list (stacked to float64 (3,))
        ci     int                      beat chest, index into S;   cf  float: fractional absolute bin
        per    (3, 16, 2) float32       periodicity (diagnostic)
        bpl    (3, 16, 4) float32       band powers over S (input of the chest candidates)
        cbins  list of 5 ints           bins (index into S) that drove the period, padded with -1"""
    ph, env = displacement_and_envelope(window, invalid)
    bpl = band_powers(window, invalid)
    s = slice(SEARCH_OFFSET_IN_WINDOW, SEARCH_OFFSET_IN_WINDOW + N_SEARCH_BINS)
    ph, env, bpl = ph[:, s], env[:, s], bpl[:, s]
    chest_index, chest_frac = beat_chest(bpl)
    beat_times, info = segment_beats(ph, env, segmentation_candidate_bins(bpl))
    period = info["T"]
    waves, mask, beat_time, rr, n_beats = beat_waves(ph, env, beat_times, period, BEAT_SLOTS[window_s])
    per = periodicity(ph, env, period)
    return dict(W=waves.astype(np.float16), m=mask, tk=beat_time / window_s, rr=rr, T=period, seg=[period, info["q"], n_beats],
                ci=chest_index, cf=chest_frac, per=per, bpl=bpl, cbins=(info["cbins"] + [-1] * 5)[:5])


def stack_token_windows(token_windows):
    """List of `compute_beat_tokens` dicts (consecutive windows of one reading) -> dict of arrays with a leading window axis."""
    return {k: np.stack([np.asarray(w[k]) for w in token_windows]) for k in token_windows[0]}


# ======================================================================================================================
# Stage B7: chest-anchored token block = network input (legacy final_v8.beat_block)
# ======================================================================================================================
def beat_block_input(tokens, chest_index=None):
    """Anchored 11-bin x 3-TX block of the tokens of one reading, the input of the beat networks.

    tokens: stacked token dict of one reading (`stack_token_windows`): W (N, K, 48, 2, 64) f16, m, tk, rr (N, K), T (N,), ci (N,).
    chest_index: optional (N,) override of the chest (index into S), default tokens["ci"] (used for the TTA candidates).
    The block starts at clip(chest - 1, 0, 16 - 11) (index into S) and has 11 bins; channels are TX-major (TX1 bins, TX3 bins,
    TX2 bins) = 33. Returns (inputs dict, block_start (N,) index into S) with
        W (N, K, 33, 2, 64) float32, m (N, K) bool, tk (N, K) f32, rr (N, K) f32, T (N,) float64."""
    ci = np.asarray(tokens["ci"] if chest_index is None else chest_index).astype(int)
    start = np.clip(ci - 1, 0, N_SEARCH_BINS - BLOCK_BINS)
    j = start[:, None] + np.arange(BLOCK_BINS)[None]                                     # (N, 11)
    channels = np.concatenate([t * N_SEARCH_BINS + j for t in range(N_TX)], 1)           # (N, 33)
    waves = np.take_along_axis(np.asarray(tokens["W"]), channels[:, None, :, None, None], axis=2).astype(np.float32)
    inputs = dict(W=waves, m=np.asarray(tokens["m"]), tk=np.asarray(tokens["tk"]), rr=np.asarray(tokens["rr"]), T=np.asarray(tokens["T"]))
    return inputs, start


# ======================================================================================================================
# Stage B8: chest candidates for test-time augmentation (legacy ccand_n12.beat_candidates)
# ======================================================================================================================
def _parabola_offset_clipped(r, j):
    """Parabolic sub-bin offset of a peak at index j of r, clipped to +-0.5 (neighbours clamped at the array ends)."""
    jm, jp = max(j - 1, 0), min(j + 1, len(r) - 1)
    a, b0, c = r[jm], r[j], r[jp]
    den = a - 2 * b0 + c
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if abs(den) > 1e-9 else 0.0


def _candidates_of_window(r, rc, first):
    """Candidates of one window. r, rc (16,) log10 TX-mean linear breathing / cardiac power; first = argmax r (the beat chest).
    Further candidates = local maxima of r (>= both neighbours), ranked by r, at least 2 bins from every chosen candidate, at most
    3 in total. Returns (indices, weights wbr, weights wbc); wbr_j = 10^r_j / sum 10^r (breathing power, the weights used),
    wbc_j proportional to 10^(r_j + rc_j) (indication only)."""
    n = len(r)
    local_max = [i for i in range(n) if (i == 0 or r[i] >= r[i - 1]) and (i == n - 1 or r[i] >= r[i + 1])]
    local_max = sorted(local_max, key=lambda i: -r[i])
    chosen = [first]
    for i in local_max:
        if len(chosen) >= MAX_CANDIDATES:
            break
        if all(abs(i - s) >= MIN_CANDIDATE_SEPARATION for s in chosen):
            chosen.append(i)
    lw = np.array([r[i] for i in chosen])
    lc = np.array([r[i] + rc[i] for i in chosen])
    wbr = 10.0 ** (lw - lw.max())
    wbc = 10.0 ** (lc - lc.max())
    return chosen, wbr / wbr.sum(), wbc / wbc.sum()


def chest_candidates(bpl):
    """Chest candidates of the windows of the STANDARD reading (go 0).

    bpl: (n_windows, 3, 16, 4) band powers over S (tokens["bpl"] of reading 0). Returns
        index  (n, 3) int      candidate bins as index into S, -1 = no candidate (candidate 0 = the beat chest)
        frac   (n, 3) float    fractional absolute bins (parabolic, 0 offset at the edge of S), NaN where missing
        w_breathing (n, 3)     weights wbr (sum 1 per window, 0 where missing)
        w_cardiac   (n, 3)     weights wbc (indication only)"""
    r = np.log10(np.mean(10.0 ** bpl[..., BREATHING_BAND].astype(np.float64), 1))       # (n, 16)
    rc = np.log10(np.mean(10.0 ** bpl[..., CARDIAC_BAND].astype(np.float64), 1))
    n = len(bpl)
    index = np.full((n, MAX_CANDIDATES), -1, int)
    offset = np.zeros((n, MAX_CANDIDATES))
    w_breathing = np.zeros((n, MAX_CANDIDATES))
    w_cardiac = np.zeros((n, MAX_CANDIDATES))
    for k in progress(range(n), desc="chest candidates", unit="window", leave=False):
        first = int(np.argmax(r[k]))
        chosen, wbr, wbc = _candidates_of_window(r[k], rc[k], first)
        m = len(chosen)
        index[k, :m] = chosen
        offset[k, :m] = [_parabola_offset_clipped(r[k], j) if 0 < j < r.shape[1] - 1 else 0.0 for j in chosen]
        w_breathing[k, :m], w_cardiac[k, :m] = wbr, wbc
    frac = np.where(index >= 0, SEARCH_FIRST_BIN + np.clip(index, 0, None) + offset, np.nan)
    return index, frac, w_breathing, w_cardiac


def candidate_chest_index(candidate_index, candidate_frac, own_chest_index, reading):
    """Chest index (into S) to anchor the token block of `reading` on candidate j: the candidate's fractional bin (measured on
    reading 0) shifted by the reading's own offset, rounded and clipped; the reading's own chest where the candidate is missing.

    candidate_index, candidate_frac: (n, 3) from `chest_candidates`; own_chest_index: (n,) tokens["ci"] of the reading.
    Returns (n, 3) int."""
    has = candidate_index >= 0
    shifted = np.round(candidate_frac - READING_OFFSET_BINS[reading]) - SEARCH_FIRST_BIN
    return np.where(has, np.clip(shifted, 0, N_SEARCH_BINS - 1), np.asarray(own_chest_index)[:, None]).astype(int)


def beat_input_with_candidates(tokens, candidate_index, candidate_frac, reading):
    """Beat-network input of one reading for the chest-candidate test-time augmentation.

    tokens: stacked tokens of the reading; candidate_index / candidate_frac from `chest_candidates(tokens_of_reading_0["bpl"])`.
    The block is built once at the reading's own chest (slot 0, diagnostics) and once per candidate j = 0..2 (slots 1..3), and the
    slots are concatenated along the window axis: every array has leading size (1 + 3) * n_windows (slot-major). The network output
    must be reshaped to (4, n_windows, ...). Returns the input dict (see `beat_block_input`)."""
    first, _ = beat_block_input(tokens)
    parts = [first]
    anchors = candidate_chest_index(candidate_index, candidate_frac, tokens["ci"], reading)
    for j in range(candidate_index.shape[1]):
        parts.append(beat_block_input(tokens, anchors[:, j])[0])
    return {k: np.concatenate([p[k] for p in parts]) for k in first}
