"""Training data of the radar blood-pressure networks: labels, window tables, feature arrays, normalisation, LDS weights, splits.

Pipeline (what `train.py` consumes)
  session folders (`bp_readings.csv`)  --read_labels-->        one label per person: the MEAN of the two Omron readings (sbp, dbp)
  `process.py` (preprocessing.py)       --FeatureStore-->       one `<session>.npz` of window features per session (maps, streams, beat tokens)
  features + labels                     --build_*_windows-->    arrays of training windows (one row per 10-s / 20-s window)
  windows                               --BeatTrainingSet / MapTrainingSet-->  standardised tensors on the device + z-scored labels + LDS weights
  a minibatch                           --dataset[index]-->     tensors for a (B, G) block of window indices (B windows for each of G members)

Conventions
  * One label per person (the radar window inherits the label of its session); all windows of a person share it.
  * Subject-level splits only: `train_subjects(all, holdout)` removes the held-out person(s) (leave-one-person-out); `holdout=None` is the
    final fit on all 15 people.
  * Windows of the training set: reading 0 at a 2-s step (146 windows of 10 s per person = 2190 rows; 20-s windows: 141 per person = 2115).
    Test / check windows: 10-s step, readings 0 and +-1 (SBP networks) or all nine readings (DBP map networks).
  * Labels are z-scored with the mean / SD of the TRAINING windows (float32, as the legacy trainers): z = (y - mean) / (SD + 1e-6).
  * LDS weights: label-distribution smoothing (sigma 5 mmHg) computed from the ONE label per training person; weight of a window =
    density(label)^(-1/2), normalised to mean 1 per target.

A minibatch is not a conventional `(B,)` batch: the 12 members of a network never share data, so every step needs `B` windows PER MEMBER, a
`(B, G)` index array.  `MemberBatchSampler` draws it (numpy generator seeded as the legacy trainers), the datasets gather it
(`dataset[index_array]`), and `torch.utils.data.DataLoader(dataset, batch_size=None, sampler=MemberBatchSampler(...))` yields the batches.

Position in the data flow: feature files (`process.py`) + Omron labels -> MODEL INPUTS for training (this file) -> `training.py`.
Called by: `training.py`, `lopo.py`, `train_runs.py`, `evaluation.py` (labels, feature store, window tables).
Data roots: `read_labels` reads the Omron readings of every recording found by `settings.recordings()` (5min and 9points sessions).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from core import feature_extraction as fe
from core import map_inputs, settings
from core.recipes import CHECK_STEP_S, DBP_CHECK_READINGS, NUM_MEMBERS, SBP_CHECK_READINGS, STEP_S, Recipe
from core.utils import progress, say

FRAME_RATE_HZ = fe.FRAME_RATE_HZ
# STEP_S (2 s, training windows of reading 0) and CHECK_STEP_S (10 s, check / test windows): recipes.py section 0
# check readings (SBP_CHECK_READINGS, DBP_CHECK_READINGS): recipes.py


# ====================================================================================================================== labels
# EXTENSION POINT (new data root / recording type): the recordings come from `settings.recordings()`; the label rule per recording type (one radar step ->
# first / last Omron reading of the session, several radar steps -> the two readings around the step) is `read_labels` below; the person comes from
# `_subject_of` (`session.json`, else the folder name `<date>_<Person>_lan<k>`).
SUBJECT_ALIASES = {"phuocthien": "phuoc_thien"}          # spelling of the same person in different session.json files


def _subject_of(folder: Path) -> str:
    subject_file = folder / "session.json"
    subject = (json.loads(subject_file.read_text())["subject"].strip().lower() if subject_file.exists()
               else folder.name.split("_", 1)[1].rsplit("_lan", 1)[0].lower())
    return SUBJECT_ALIASES.get(subject, subject)


def _omron_around(folder: Path, radar_index: int):
    """The Omron readings (rows of bp_readings.csv) taken right before and right after radar step `radar_index` of `steps.csv`."""
    steps = pd.read_csv(folder / "steps.csv")
    readings = pd.read_csv(folder / "bp_readings.csv").dropna(subset=["sbp", "dbp"])
    radar_step = int(steps[steps.type == "radar"].step.iloc[radar_index])
    cuff = steps[steps.type == "cuff"].step
    rows = []
    for step in (cuff[cuff < radar_step].max(), cuff[cuff > radar_step].min()):
        found = readings[readings.step == step]
        if not len(found):
            raise ValueError(f"{folder.name}: no Omron reading for cuff step {step} around radar step {radar_step}")
        rows.append(found.iloc[-1])
    return rows


def read_labels(data_dir=None) -> pd.DataFrame:
    """One row per recording of `data_dir` (default: all `data.roots` of config.yaml); index = recording name (`settings.recordings`).

    Columns: subject (person id, lower case), sbp1 / dbp1 (Omron before the radar), sbp2 / dbp2 (Omron after), sbp / dbp = mean of the two.
    Session with one radar step (5min): the two readings are the first and the last row (by end time) of `bp_readings.csv` that have both
    values (failed cuff attempts have none).  Session with several radar steps (9points): the two Omron readings around that radar step.
    The label is only a supervised target; no other metadata is read.
    """
    rows = []
    for rec in settings.recordings(None if data_dir is None else [data_dir]):
        if rec.n_radar == 1:
            readings = pd.read_csv(rec.folder / "bp_readings.csv").sort_values("t_end_s").dropna(subset=["sbp", "dbp"])
            first, last = readings.iloc[0], readings.iloc[-1]
        else:
            first, last = _omron_around(rec.folder, rec.radar_index)
        rows.append(dict(session=rec.name, subject=_subject_of(rec.folder), sbp1=first.sbp, dbp1=first.dbp, sbp2=last.sbp, dbp2=last.dbp,
                         sbp=(first.sbp + last.sbp) / 2, dbp=(first.dbp + last.dbp) / 2))
    return pd.DataFrame(rows).set_index("session")


def split_recordings(recordings, test_people):
    """The train / test split rule: a recording belongs to the TEST set when the subject of its session is one of `test_people`, otherwise to the
    TRAIN set (so every recording of a train person from every data root is a training recording: e.g. the 9points recordings of `ha`).
    recordings: `settings.recordings()` (all roots).  -> (names of the train recordings, names of the test recordings)."""
    test_people = set(test_people)
    train, test = [], []
    for rec in recordings:
        (test if _subject_of(rec.folder) in test_people else train).append(rec.name)
    return train, test


def train_subjects(all_subjects, holdout=None) -> list:
    """Subjects of the training split: everybody except the held-out person(s) (`holdout` = None, a name or a list of names)."""
    held = set([] if holdout is None else ([holdout] if isinstance(holdout, str) else holdout))
    return [s for s in all_subjects if s not in held]


def label_density_weights(labels: np.ndarray, person_codes: np.ndarray, sigma: float, single_precision: bool = False) -> np.ndarray:
    """LDS weights (N, 2), mean 1 per column.  labels (N, 2) mmHg (float32 as used for training), person_codes (N,) integer person id.

    density_t(i) = sum over training PEOPLE p of exp(-(y_i,t - y_p,t)^2 / (2 sigma^2));  w = density^(-1/2);  w / mean(w)."""
    people = np.unique(person_codes)
    person_labels = np.array([labels[person_codes == p][0] for p in people], np.float64)           # (P, 2) one label per person
    weights = np.ones(labels.shape, labels.dtype if single_precision else np.float64)     # map trainers keep the weights in float32
    for t in range(labels.shape[1]):
        density = np.exp(-(labels[:, t:t + 1] - person_labels[None, :, t]) ** 2 / (2 * float(sigma) ** 2)).sum(1)
        weights[:, t] = density ** -0.5
    return weights / weights.mean(0, keepdims=True)


def zscore_labels(labels: np.ndarray, float64_statistics: bool = False):
    """(labels - mean) / (SD + 1e-6) in float32; returns z (N, 2), mean (2,), SD (2,) (float32, the values stored in the checkpoint).
    The legacy map trainers took mean / SD of the float32 label array (float32 accumulation), the legacy beat trainers of a float64 array;
    `float64_statistics` selects the beat version (the two SDs differ by ~3.5e-5 mmHg, which changes a retraining)."""
    if float64_statistics:
        mean, std = labels.mean(0, dtype=np.float64).astype(np.float32), (labels.astype(np.float64).std(0) + 1e-6).astype(np.float32)
    else:
        mean, std = labels.mean(0), labels.std(0) + 1e-6
    return ((labels - mean) / std).astype(np.float32), mean, std


# ====================================================================================================================== feature files
class FeatureStore:
    """Training feature files written by `preprocessing.py` (`<dir>/<session>.npz`; keys documented in `preprocessing.build_training_features`)."""

    def __init__(self, directory, trial_directory=None):
        self.directory = Path(directory)
        self.trial_directory = self.directory if trial_directory is None else Path(trial_directory)    # unlabelled `trial_*.npz` (mean-teacher pool)
        self._open = {}
        self.cache_blocks = False       # True: keep the beat blocks of every session in memory (many trainings in one process, see train_pair_batch)
        self.block_cache = {}

    def sessions(self) -> list:
        return sorted(p.stem for p in self.directory.glob("*.npz") if not p.stem.startswith(("trial_", "loops_")) and ".tmp" not in p.name)

    def trial_sessions(self) -> list:
        return sorted(p.stem for p in self.trial_directory.glob("trial_*.npz") if ".tmp" not in p.name)

    def path(self, session) -> Path:
        """Feature file of a session (trial recordings: in `trial_directory`)."""
        return (self.trial_directory if session.startswith("trial_") else self.directory) / f"{session}.npz"

    def file(self, session):
        if session not in self._open:
            self._open[session] = np.load(self.path(session))
        return self._open[session]

    def get(self, session, key):
        return self.file(session)[key]

    def has_loop_tokens(self, sessions) -> bool:
        """True if `loop_features.py` has produced `loops_<session>.npz` for every session."""
        return all((self.directory / f"loops_{s}.npz").exists() for s in sessions)

    def loop_tokens(self, session) -> np.ndarray:
        """(146, K, 4, 33, 2, 64) float16 single-loop tokens of the reading-0 windows (2-s step), see loop_features.py."""
        return np.load(self.directory / f"loops_{session}.npz")["loop10/W"]

    def starts(self, session, reading) -> np.ndarray:
        """Window starts (s) of a reading in the feature file."""
        return self.get(session, f"start_s/{reading}")

    def windows_at_step(self, session, reading, step_s):
        """Row indices (into the arrays of `reading`) of the windows whose start is a multiple of `step_s`, and their starts."""
        starts = self.starts(session, reading)
        rows = np.nonzero(np.isclose(starts % step_s, 0))[0]
        return rows, starts[rows]


def open_store() -> FeatureStore:
    """The feature store of the current config (`paths.features`, `data.trial_data`)."""
    return FeatureStore(settings.FEATURES_DIR, settings.TRIAL_DIR)


def store_features(store: FeatureStore, session: str) -> dict:
    """Features of the 10-s windows (start = multiple of 10 s) of a whole recording (5-minute step: nW = 30 windows, 240-s 9points step: 24), in the layout
    of `feature_extraction.extract_features`, read from the training feature files (tok20: one window less, at a 10-s step).  `ensemble.run_network` runs
    a network on it and `evaluation.py` forms the measurements of 10 / 20 / 30 s from the windows (measurement m of length L uses the 10-s windows
    m L/10 ... and the 20-s token windows starting at the same times).  Readings: DBP maps / tokens 9, SBP maps those stored (0, -1, +1), 20-s tokens 5
    (`feature_extraction.deployed_needs`)."""
    def rows(key_starts):
        return np.nonzero(np.isclose(store.get(session, key_starts) % CHECK_STEP_S, 0))[0]

    out = {}
    first = rows("start_s/0")
    out["start"] = store.get(session, "start_s/0")[first]
    out["dbp"], out["grp"], out["sbp"] = {}, {}, {}
    for go in fe.READING_IDS:
        r = rows(f"start_s/{go}")
        out["dbp"][go] = {k: store.get(session, f"maps/{go}/{k}")[r] for k in ("m40", "bsm", "xr", "xra", "hf")}
        out["grp"][go] = {k: store.get(session, f"maps/{go}/{k}")[r] for k in ("xr_rx", "xra_rx")}
        if f"maps/{go}/sbp_c40" in store.file(session).files:                   # the feature files hold sbp_c40 for readings 0, -1, +1 only
            out["sbp"][go] = store.get(session, f"maps/{go}/sbp_c40")[r]
    for window_s, key, readings in ((10, "tok10", fe.READING_IDS), (20, "tok20", fe.READINGS_5)):
        out[key] = {}
        for go in readings:
            r = rows(f"tok{window_s}/{go}/start")
            out[key][go] = {k: store.get(session, f"tok{window_s}/{go}/{k}")[r]
                            for k in ("W", "m", "tk", "rr", "T", "ci", "cf", "seg", "per", "bpl", "cbins", "start")}
    return out


# ====================================================================================================================== window tables
@dataclass
class WindowTable:
    """Metadata of a set of windows: session, subject, start (s), reading (go) and the two labels (mean Omron readings)."""
    frame: pd.DataFrame

    def __len__(self):
        return len(self.frame)

    @property
    def labels(self) -> np.ndarray:
        """(N, 2) float32 (sbp, dbp) in mmHg."""
        return np.ascontiguousarray(self.frame[["sbp", "dbp"]].to_numpy(np.float32))      # C-contiguous: same summation order as the legacy arrays

    @property
    def person_codes(self) -> np.ndarray:
        """Integer person id in order of first appearance (pandas factorize), as the research trainers numbered them."""
        return pd.factorize(self.frame.subject)[0]


def describe_table(name: str, table: WindowTable, window_seconds=None):
    """One shape line plus label statistics of a window table: rows, sessions, people, rows per person, SBP / DBP mean, SD, range (mmHg)."""
    frame = table.frame
    per_person = frame.groupby("subject", sort=False).size()
    unit = "" if window_seconds is None else f" of {window_seconds} s"
    say(f"[{name}] {len(frame)} rows{unit}, {frame.base_session.nunique()} sessions, {len(per_person)} people, rows per person "
        f"min {per_person.min()} / median {int(per_person.median())} / max {per_person.max()}; "
        f"SBP {frame.sbp.mean():.1f} +- {frame.sbp.std(ddof=0):.1f} [{frame.sbp.min():.1f}, {frame.sbp.max():.1f}], "
        f"DBP {frame.dbp.mean():.1f} +- {frame.dbp.std(ddof=0):.1f} [{frame.dbp.min():.1f}, {frame.dbp.max():.1f}] mmHg")


def _table(session, subject, label, starts, reading, tag=None):
    name = session if tag is None else f"{session}|{tag}"
    return pd.DataFrame(dict(session=name, base_session=session, subject=subject, start=np.asarray(starts, float), go=reading,
                             sbp=label.sbp, dbp=label.dbp))


# ====================================================================================================================== batch sampler
class MemberBatchSampler(Sampler):
    """Yields (batch_size, num_members) integer index arrays: every member draws its own uniformly random windows (with replacement).

    Seeded as the legacy trainers: `numpy.random.default_rng(seed0 * 104729 + num_members)`.  The generator is exposed (`.generator`) because
    the training loop draws further random numbers from the same stream (mix-up partners, mean-teacher windows, BatchNorm refresh), in the
    legacy order.  Iterating is lazy, so the order of the draws is the order of the training loop."""

    def __init__(self, num_windows, batch_size, num_steps, seed0=0, num_members=NUM_MEMBERS):
        self.num_windows, self.batch_size, self.num_steps, self.num_members = num_windows, batch_size, num_steps, num_members
        self.generator = np.random.default_rng(int(seed0) * 104729 + num_members)

    def __len__(self):
        return self.num_steps

    def draw(self, high=None, size=None):
        """One draw from the shared stream: indices in [0, high) of shape (batch_size, num_members) by default."""
        return self.generator.integers(0, self.num_windows if high is None else high, size=size or (self.batch_size, self.num_members))

    def __iter__(self):
        for _ in range(self.num_steps):
            yield self.draw()


# ====================================================================================================================== beat tokens
@dataclass
class BeatWindows:
    """Beat-token windows of a set of rows (arrays over N windows; K beat slots, 33 channels = 3 TX x 11 bins, 2 bands, 64 samples)."""
    table: WindowTable
    waveforms: np.ndarray       # (N, K, 33, 2, 64) float32  chest-anchored block (values of the float16 token cache)
    mask: np.ndarray            # (N, K) bool   real beats
    beat_time: np.ndarray       # (N, K) float32  beat time / window length
    rr: np.ndarray              # (N, K) float32  RR_k / T
    period: np.ndarray          # (N,) float64  heart period T (s)
    chest: np.ndarray           # (N,) int  chest bin inside the 16-bin search region
    loop_waveforms: np.ndarray | None = None   # (N, K, 4, 33, 2, 64) single-loop versions of the same beats (loop augmentation) or None


def _block_from_tokens(tokens: dict) -> tuple:
    inputs, _ = fe.beat_block_input(tokens)
    return inputs


def build_beat_windows(store: FeatureStore, labels: pd.DataFrame, sessions, window_seconds: int, readings=(0,), step_s=STEP_S,
                       loops=False) -> BeatWindows:
    """Beat windows of `readings` for the given sessions (order of `sessions`, then reading, then start).

    Reading 0 uses every window of the feature file (2-s step) when `step_s` = 2; other readings (and `step_s` = 10) use the windows whose
    start is a multiple of `step_s`.  The block (11 bins x 3 TX) is anchored at the chest bin of every window
    (`feature_extraction.beat_block_input`).  loops=True (10-s windows, reading 0 at the 2-s step only): also load the single-loop tokens of
    `loop_features.py` into `loop_waveforms`."""
    assert not loops or (window_seconds == 10 and readings == (0,) and step_s == STEP_S)
    parts, tables, loop_parts = [], [], []
    for session in progress(sessions, desc=f"beat windows {window_seconds} s", unit="session", leave=False):
        for reading in readings:
            key = (session, window_seconds, reading, step_s)
            if store.cache_blocks and key in store.block_cache and not loops:                    # leave-two-out jobs rebuild the same sessions
                block, chest_index, table = store.block_cache[key]
            else:
                all_starts = store.get(session, f"tok{window_seconds}/{reading}/start")         # starts (s) of the token windows
                step = step_s if reading == 0 else CHECK_STEP_S
                rows = np.nonzero(np.isclose(all_starts % step, 0))[0]
                starts = all_starts[rows]
                tokens = {k: store.get(session, f"tok{window_seconds}/{reading}/{k}")[rows] for k in ("W", "m", "tk", "rr", "T", "ci")}
                block, chest_index = _block_from_tokens(tokens), tokens["ci"]
                table = _table(session, labels.loc[session].subject, labels.loc[session], starts, reading)
                if store.cache_blocks and not loops:
                    store.block_cache[key] = (block, chest_index, table)
                if loops:
                    loop_parts.append(store.loop_tokens(session)[rows])
            parts.append((block, chest_index))
            tables.append(table)
    cat = lambda key: np.concatenate([p[0][key] for p in parts])                                      # noqa: E731
    table = WindowTable(pd.concat(tables, ignore_index=True))
    describe_table("beat windows", table, window_seconds)
    waveforms, mask = cat("W"), cat("m")
    say(f"[beat windows] tokens W {waveforms.shape} {waveforms.dtype}, mask {mask.shape} {mask.dtype}")
    return BeatWindows(table, waveforms, mask, cat("tk"), cat("rr"), cat("T"), np.concatenate([p[1] for p in parts]).astype(int),
                       np.concatenate(loop_parts) if loops else None)


@dataclass
class BeatStatistics:
    """Normalisation constants of a beat network (stored in the checkpoint, see models.beat_blocks.BeatStatistics)."""
    token_mean: np.ndarray      # (33, 2, 64) float64
    token_std: np.ndarray       # (33, 2, 64) float64 (+ 1e-6)
    scalar_mean: np.ndarray     # (2,)  mean of (RR/T, T) over the real training beats
    scalar_std: np.ndarray      # (2,)
    label_mean: np.ndarray      # (2,) float32
    label_std: np.ndarray       # (2,) float32


class BeatTrainingSet(Dataset):
    """Training windows of a beat network, standardised and resident on `device`.

    Per-sample construction (all steps explicit):
      waveform   z = clip((w - mean_cbs) / SD_cbs, -6, 6), zero on padded beats; mean / SD per (channel, band, sample) over the REAL
                 training beats (float64 statistics of the float32 waveforms); stored in float16 on the device (as the legacy trainer)
      scalars    ((RR/T, T) - mean) / SD per real beat, zero on padded beats
      beat time  beat time / window length
      label      z-scored (float32) with the training mean / SD, and its LDS weight
    `dataset[index]` with `index` a (B, G) integer array returns the gathered tensors, shapes (B, G, ...)."""

    def __init__(self, windows: BeatWindows, lds_sigma: float, device):
        table = windows.table
        self.device = device
        raw_labels = table.labels
        self.labels_z, label_mean, label_std = zscore_labels(raw_labels, float64_statistics=True)
        mask = windows.mask
        count = mask.sum()
        real = windows.waveforms[mask]                                                    # (n real beats, 33, 2, 64)
        token_mean, token_std = real.mean(0, dtype=np.float64), real.std(0, dtype=np.float64) + 1e-6
        del real
        scalars = np.stack([windows.rr, np.broadcast_to(windows.period[:, None], windows.rr.shape)], -1)      # (N, K, 2)
        scalar_mean = (scalars * mask[..., None]).sum((0, 1)) / count
        scalar_std = np.sqrt((((scalars - scalar_mean) ** 2) * mask[..., None]).sum((0, 1)) / count) + 1e-6
        self.statistics = BeatStatistics(token_mean, token_std, scalar_mean, scalar_std, label_mean, label_std)
        mean32, std32 = token_mean.astype(np.float32), token_std.astype(np.float32)
        standardised = np.empty(windows.waveforms.shape, np.float16)
        for first in range(0, len(mask), 256):                                           # chunks keep the float32 copy small
            chunk = slice(first, first + 256)
            standardised[chunk] = np.clip((windows.waveforms[chunk] - mean32) / std32, -6, 6) * mask[chunk, :, None, None, None]
        self.waveforms = torch.tensor(standardised, device=device)                       # (N, K, 33, 2, 64) float16
        del standardised
        self.mask = torch.tensor(mask, device=device)
        self.beat_time = torch.tensor(windows.beat_time, dtype=torch.float32, device=device)
        self.scalars = torch.tensor(((scalars - scalar_mean) / scalar_std) * mask[..., None], dtype=torch.float32, device=device)
        self.person_codes = table.person_codes
        self.person = torch.tensor(self.person_codes, dtype=torch.long, device=device)
        self.targets = torch.tensor(self.labels_z, dtype=torch.float32, device=device)                 # (N, 2)
        lds = label_density_weights(raw_labels, self.person_codes, lds_sigma) if lds_sigma else np.ones(raw_labels.shape)
        self.lds = torch.tensor(lds, dtype=torch.float32, device=device)                               # (N, 2)
        self.loop_waveforms = None
        if windows.loop_waveforms is not None:
            lw = windows.loop_waveforms
            std_loops = np.empty(lw.shape, np.float16)
            for first in range(0, len(mask), 128):
                chunk = slice(first, first + 128)
                std_loops[chunk] = np.clip((lw[chunk] - mean32) / std32, -6, 6) * mask[chunk, :, None, None, None, None]
            self.loop_waveforms = torch.tensor(std_loops, device=device)                               # (N, K, 4, 33, 2, 64)
        self.num_windows = len(mask)

    def __len__(self):
        return self.num_windows

    def __getitem__(self, index):
        i = torch.as_tensor(np.asarray(index), device=self.device)                                      # (B, G)
        item = dict(index=i, waveforms=self.waveforms[i], mask=self.mask[i], beat_time=self.beat_time[i], scalars=self.scalars[i],
                    target=self.targets[i], lds=self.lds[i], person=self.person[i])
        if self.loop_waveforms is not None:
            item["loop_waveforms"] = self.loop_waveforms[i]
        return item


def centre_label(labels: pd.DataFrame, subjects, target: str) -> float:
    """`cen`: mean over the training PEOPLE of each person's mean label (centre of the member shrinkage at inference)."""
    return float(labels[labels.subject.isin(subjects)].groupby("subject")[target].mean().mean())


# ====================================================================================================================== map networks
@dataclass
class MapWindows:
    """Windows of a map network: selection map and extra streams over the 18 range bins (3..20) x 40 frequency cells."""
    table: WindowTable
    maps: np.ndarray            # (N, 12, 18, 40) float32: sbp_c40 (SBP networks) or m40 (DBP networks)
    extra: np.ndarray | None    # (N, C2, 18, 40) float32 extra streams concatenated in the order of the recipe, or None


def _map_arrays(store, session, reading, rows, recipe: Recipe):
    key = "sbp_c40" if recipe.family == "sbp_map" else "m40"
    maps = store.get(session, f"maps/{reading}/{key}")[rows].astype(np.float32)
    if not recipe.extra_streams:
        return maps, None
    extra = np.concatenate([store.get(session, f"maps/{reading}/{name}")[rows] for name in recipe.extra_streams], 1).astype(np.float32)
    return maps, extra


def build_map_windows(store: FeatureStore, labels: pd.DataFrame, sessions, recipe: Recipe, readings=(0,), step_s=STEP_S,
                      tag_readings=False, window_filter=None) -> MapWindows:
    """Map windows of `readings` for `sessions` (order: session, reading, start).

    tag_readings: name the sessions `<session>|<reading>` (test / check rows and augmentation rows; the trainers use the session name to find
    the next window of the same recording).  window_filter: optional function (starts) -> bool mask."""
    maps, extras, tables = [], [], []
    for session in progress(sessions, desc="map windows", unit="session", leave=False):
        for reading in readings:
            rows, starts = store.windows_at_step(session, reading, step_s if reading == 0 else CHECK_STEP_S)
            if window_filter is not None:
                keep = window_filter(starts)
                rows, starts = rows[keep], starts[keep]
            m, x = _map_arrays(store, session, reading, rows, recipe)
            maps.append(m)
            extras.append(x)
            tables.append(_table(session, labels.loc[session].subject, labels.loc[session], starts, reading, reading if tag_readings else None))
    table = WindowTable(pd.concat(tables, ignore_index=True))
    result = MapWindows(table, np.concatenate(maps), None if extras[0] is None else np.concatenate(extras))
    describe_table(f"map windows, readings {tuple(readings)}", table, 10)
    say(f"[map windows] maps {result.maps.shape} {result.maps.dtype}, extra streams "
        f"{None if result.extra is None else (tuple(result.extra.shape), str(result.extra.dtype))}")
    return result


def build_training_map_windows(store, labels, sessions, recipe: Recipe) -> MapWindows:
    """Training rows of a map network: reading 0 at the 2-s step; BSXaHA additionally the 8 sub-bin readings at the 10-s step (session
    names `<session>|<reading>`), appended after the standard rows (same labels)."""
    standard = build_map_windows(store, labels, sessions, recipe)
    if not recipe.sub_bin_readings:
        return standard
    augmented = build_map_windows(store, labels, sessions, recipe, readings=recipe.sub_bin_readings, step_s=CHECK_STEP_S, tag_readings=True)
    return MapWindows(WindowTable(pd.concat([standard.table.frame, augmented.table.frame], ignore_index=True)),
                      np.concatenate([standard.maps, augmented.maps]),
                      None if standard.extra is None else np.concatenate([standard.extra, augmented.extra]))


def build_check_map_windows(store, labels, sessions, recipe: Recipe) -> MapWindows:
    """In-sample check rows (`_fit.csv`): 10-s step windows at the readings of the network family, sessions named `<session>|<reading>`."""
    readings = SBP_CHECK_READINGS if recipe.family == "sbp_map" else DBP_CHECK_READINGS
    return build_map_windows(store, labels, sessions, recipe, readings=readings, step_s=CHECK_STEP_S, tag_readings=True)


def build_unlabelled_pool(store: FeatureStore, recipe: Recipe, exclude_subjects=()) -> MapWindows | None:
    """Unlabelled windows (reading 0, 2-s step) of the trial recordings (`trial_<name>.npz` files that lie in the feature folder; `process.py` does not build them), for
    the mean teacher of the DBP networks.  Recordings of the excluded people (same first name) are skipped.  None if there are none."""
    parts = []
    for name in store.trial_sessions():
        person = name.split("_")[1].lower()
        person = {"thien": "phuoc_thien"}.get(person, person)
        if person in exclude_subjects:
            continue
        starts = store.get(name, "start_s/0")
        key = "m40"
        maps = store.get(name, f"maps/0/{key}").astype(np.float32)
        extra = None
        if recipe.extra_streams:
            extra = np.concatenate([store.get(name, f"maps/0/{s}") for s in recipe.extra_streams], 1).astype(np.float32)
        parts.append((name, starts, maps, extra))
    if not parts:
        return None
    frame = pd.concat([pd.DataFrame(dict(session=n, start=s)) for n, s, _, _ in parts], ignore_index=True)
    return MapWindows(WindowTable(frame), np.concatenate([p[2] for p in parts]),
                      None if parts[0][3] is None else np.concatenate([p[3] for p in parts]))


# ---- constants of the map input (statistics of the TRAINING windows) -----------------------------------------------------------
def fit_map_input_constants(maps: np.ndarray, extra, recipe: Recipe, bins=fe.WINDOW_BINS) -> map_inputs.MapInputConstants:
    """Normalisation constants of a map network from its training windows (the quantities stored in the checkpoint `loc`).

    The crop (chest + offset ... + offset + length - 1 bins, clamped into the search region) is chosen per window from the selection map.
    SBP (pooled): mean / SD over (windows, crop bins) of the cropped map, per (channel, cell)            -> (1, 12, 1, 40)
    DBP (window-standardised): mean / SD over windows per (channel, ABSOLUTE bin, cell) of the whole map  -> (1, 12, 18, 40)
    extra streams: mean / SD over (windows, crop bins) per (stream channel, cell)                         -> (1, C2, 1, 40)
    learned selector: mean / SD of the label-free selector features over the training windows."""
    selected, _ = map_inputs.select_crop_bins(maps, bins, recipe.crop_offset, recipe.crop_length, fe.SEARCH_REGION_BINS)
    fields = dict(bins=np.asarray(bins), crop_offset=recipe.crop_offset, crop_length=recipe.crop_length,
                  search_region=fe.SEARCH_REGION_BINS, n_position_channels=2, window_standardised=recipe.window_standardised)
    if recipe.window_standardised:
        fields.update(window_mean=maps.mean(0, keepdims=True), window_std=maps.std(0, keepdims=True) + 1e-6)
    else:
        crop = map_inputs.gather_bins(maps, bins, selected)                                         # (N, 12, K, 40)
        fields.update(pooled_mean=crop.mean((0, 2), keepdims=True), pooled_std=crop.std((0, 2), keepdims=True) + 1e-6)
    if extra is not None:
        extra_crop = map_inputs.gather_bins(extra, bins, selected)                                  # (N, C2, K, 40)
        fields.update(n_extra=extra.shape[1], extra_mean=extra_crop.mean((0, 2), keepdims=True),
                      extra_std=extra_crop.std((0, 2), keepdims=True) + 1e-6)
    if recipe.learned_selector:
        rows = np.arange(fe.SEARCH_REGION_BINS[0], fe.SEARCH_REGION_BINS[1] + 1) - int(bins[0])         # 17 rows = bins 4..20
        band, channel = map_inputs.selector_features(maps, rows)
        fields.update(learned_selector=True, selector_rows=rows, selector_band_mean=band.mean((0, 1)),
                      selector_band_std=band.std((0, 1)) + 1e-6, selector_channel_mean=channel.mean((0, 1, 2)),
                      selector_channel_std=channel.std((0, 1, 2)) + 1e-6)
    return map_inputs.MapInputConstants(**fields)


def map_input_cube(windows: MapWindows, constants: map_inputs.MapInputConstants):
    """Network input of map windows: (N, C, R, 40) float32 plus the chest fraction (N,) and the selected bins (N, K).

    SBP (N, 14, 9, 40); DBP cropped (N, 14 + C2, 5, 40); learned selector (N, 23, 17, 40) (whole search region)."""
    cube, selected, chest_fraction = map_inputs.map_member_input(windows.maps, windows.extra, constants)
    return cube, chest_fraction, selected


def map_constants_to_loc(constants: map_inputs.MapInputConstants, recipe: Recipe) -> dict:
    """Checkpoint `loc` entries read back by `MapInputConstants.from_checkpoint_loc` and the model classes (legacy trainer variable names)."""
    c = constants
    loc = dict(BINS=c.bins, S_=tuple(c.search_region), specs=[f"chest:{c.crop_offset}:{c.crop_length}"], npos=c.n_position_channels,
               hp=recipe.legacy_hp(), NX2=c.n_extra, kcm=None)
    mu, sd = (None if c.window_standardised else c.pooled_mean), (None if c.window_standardised else c.pooled_std)
    loc["stats"] = [(None, mu, sd, None, None)]
    if not c.window_standardised:
        loc["mu_m"], loc["sd_m"] = mu, sd
    else:
        loc["muw_"], loc["sdw_"] = c.window_mean, c.window_std
    if c.n_extra:
        loc["mu2"], loc["sd2"] = c.extra_mean, c.extra_std
    if c.learned_selector:
        loc.update(jS_=c.selector_rows, fbm_=c.selector_band_mean, fbs_=c.selector_band_std, fcm_=c.selector_channel_mean,
                   fcs_=c.selector_channel_std)
    return loc


# ---- cross-length distillation targets (SBP "Distill" networks) ---------------------------------------------------------------
def thirty_second_maps(maps: np.ndarray, starts: np.ndarray, table: pd.DataFrame):
    """30-s maps from the 10-s maps of the 2-s-step grid: M30(s) = log10 mean_j 10^m(s + 10 j) + 1e-30, j = 0, 1, 2, for the windows s
    with s + 20 <= 290.  Returns (maps30 (n, 12, 18, 40) float32, table of those windows).  Row order = order of the input rows."""
    out, keep = [], []
    for session, group in table.groupby("session", sort=False):
        position = {round(float(s), 3): i for s, i in zip(group.start, group.index)}
        for s, i in zip(group.start, group.index):
            if s + 20 > 290 + 1e-9:
                continue
            members = [position.get(round(float(s) + 10 * j, 3)) for j in range(3)]
            if any(m is None for m in members):
                continue
            out.append((i, np.log10(np.mean(10.0 ** maps[members].astype(np.float64), 0) + 1e-30).astype(np.float32)))
            keep.append(i)
    order = np.argsort(keep)                                                              # back to the order of the input rows
    keep = np.asarray(keep)[order]
    return np.stack([out[o][1] for o in order]), table.loc[keep].reset_index(drop=True)


def distillation_targets(train_table: pd.DataFrame, teacher_table: pd.DataFrame, teacher_prediction: np.ndarray, held_out=()) -> np.ndarray:
    """Teacher targets (N, 2) mmHg of the student's training windows: for the window starting at s the mean over the 30-s teacher windows
    u in {s - 20, ..., s} (2-s step, 0 <= u <= 270) of the in-sample teacher prediction (seed mean).  NaN for held-out people.
    teacher_table (n30 rows: session, start), teacher_prediction (n30, 2) mmHg."""
    lookup = {(ss, round(float(st), 3)): p for ss, st, p in zip(teacher_table.session, teacher_table.start, teacher_prediction)}
    targets = np.full((len(train_table), 2), np.nan)
    for i, (session, start, subject) in enumerate(zip(train_table.session, train_table.start, train_table.subject)):
        if subject in held_out:
            continue
        window_starts = [round(float(u), 3) for u in np.arange(max(0.0, start - 20), min(start, 270.0) + 1e-6, 2.0)]
        values = [lookup[(session, u)] for u in window_starts if (session, u) in lookup]
        assert values, (session, start)
        targets[i] = np.mean(values, 0)
    return targets


class MapTrainingSet(Dataset):
    """Training windows of a map network (standardised cube on the device) with z-scored labels, LDS weights and optional extras.

    cube (N, C, R, 40)   network input of every window (see `map_input_cube`)
    target (N, 2)        z-scored labels;  lds (N, 2) LDS weights;  person (N,) integer person id;  session (N,) integer session id
    teacher (N, 2), teacher_valid (N, 2)   z-scored distillation target and its validity (SBP "Distill" networks)
    `dataset[index]` with `index` a (B, G) integer array gathers (B, G, ...) tensors."""

    def __init__(self, cube: np.ndarray, table: WindowTable, lds_sigma: float, device, teacher_mmhg: np.ndarray | None = None):
        self.device = device
        raw_labels = np.ascontiguousarray(table.frame[["sbp", "dbp"]].to_numpy(np.float32))
        self.labels_z, self.label_mean, self.label_std = zscore_labels(raw_labels)
        self.cube = torch.tensor(cube, dtype=torch.float32, device=device)
        self.person_codes = pd.factorize(table.frame.subject)[0]
        self.session_codes = pd.factorize(table.frame.session)[0]
        lds = label_density_weights(raw_labels, self.person_codes, lds_sigma, single_precision=True) if lds_sigma else np.ones(raw_labels.shape)
        T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=device)                  # noqa: E731
        self.target, self.lds = T(self.labels_z), T(lds)
        self.person = torch.tensor(self.person_codes, device=device)
        self.session = torch.tensor(self.session_codes, device=device)
        self.teacher = self.teacher_valid = None
        if teacher_mmhg is not None:
            teacher = np.asarray(teacher_mmhg, np.float64)
            self.teacher_valid = T(np.isfinite(teacher).astype(np.float32))
            self.teacher = T(np.nan_to_num((teacher - self.label_mean) / self.label_std))
        self.num_windows = len(cube)
        self.num_sessions = int(self.session_codes.max()) + 1
        first = np.array([np.where(self.session_codes == k)[0][0] for k in range(self.num_sessions)])
        self.session_target = self.target[torch.tensor(first, device=device)]                          # (S, 2) z-scored label of every session

    def __len__(self):
        return self.num_windows

    def __getitem__(self, index):
        i = torch.as_tensor(np.asarray(index), device=self.device)                                      # (B, G)
        item = dict(index=i, x=self.cube[i], target=self.target[i], lds=self.lds[i], person=self.person[i], session=self.session[i])
        if self.teacher is not None:
            item.update(teacher=self.teacher[i], teacher_valid=self.teacher_valid[i])
        return item


def neighbour_index(sessions: np.ndarray) -> np.ndarray:
    """For every window of the unlabelled pool the index of the NEXT window of the same recording (the previous one for the last window of a
    recording): the partner of the mean-teacher consistency loss."""
    n = len(sessions)
    nxt = np.arange(n) + 1
    nxt[-1] = n - 2
    bad = (nxt >= n) | (sessions[np.minimum(nxt, n - 1)] != sessions)
    nxt[bad] = np.arange(n)[bad] - 1
    return nxt
