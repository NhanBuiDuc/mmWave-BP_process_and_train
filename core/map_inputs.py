"""Model inputs of the map networks: crop behind the chest, position channels, standardisation, input cubes (stage 6 of the feature pipeline).

Where it sits in the data flow:  features (`feature_extraction.py`: maps, streams, chest bin) -> MODEL INPUTS (this file) -> map networks (`models/`).
Called by `dataset.py` (training windows: `MapInputConstants` are FITTED on the training windows and stored in the checkpoint) and `ensemble.py`
(inference: the constants are read back from the checkpoint / `stats.json`).  The beat networks' inputs are `feature_extraction.beat_block_input`.

Main objects:  `MapInputConstants` (everything a network input needs besides the windows themselves),  `sbp_map_input`, `dbp_multistream_input`,
`dbp_selector_input` -> (cube (n, channels, range bins, 40 cells) float32, selected bins, chest fraction).
EXTENSION POINT (a new input stream / crop rule): add the stream to `recipes.DBP_STREAMS` / `TRAIN_INPUT`, build it in `feature_extraction.WindowMapComputer`
(re-run `process.py` with `overwrite: true`) and stack it in `map_member_input`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.feature_extraction import MAP_BAND_EDGES_HZ, N_CELLS, SEARCH_REGION_BINS, band_cells, detect_chest
from core.recipes import DBP_STREAMS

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
    m_breath, m_cardiac, m_high = [band_cells(lo, hi) for lo, hi in ((0.1, 0.6), (0.8, 3.0), (10.0, 50.0))]
    x = maps[:, :, rows].astype(np.float32)
    bp = np.stack([np.log10(np.mean(10.0 ** x[..., band_cells(lo, hi)].astype(np.float64), axis=(1, 3)) + 1e-30)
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


