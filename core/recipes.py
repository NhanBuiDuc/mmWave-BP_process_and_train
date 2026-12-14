"""ALL tunable numbers of the system in ONE place (not meant to be edited by a user: `config.yaml` holds the user settings).

Where it sits in the data flow
    raw ADC -> readings -> features -> model inputs -> networks -> ensemble -> SBP / DBP
    This module is the bottom of the import chain (see `core/__init__.py`): it imports nothing from `core`; every other module reads its numbers here.

Sections, in the order of the data flow
  0. code version, people, window steps
  1. readings        the 9 sub-bin readings of the range grid and the reading sets of every network
  2. feature streams extra input streams of the DBP map networks
  3. durations       the 10 / 20 / 30 s branches: windows, readings, ensemble members, shrink factors and shares
  4. training input  window length / streams / extra readings of the training set of every network
  5. recipes         hyper-parameters of the nine networks (v8.2 system, 12 members per network) and the readable <-> internal name tables
  6. demo / LOPO     tiny sizes of `demo: true`, leave-one-person-out proxies and the files of its stored tables
  7. read-out fits   grids of the A3 weight search and of the G1 ridge, forward chunk of the map networks

Every network recipe below is the value used for the DEPLOYED weights: it equals the entry stored in the checkpoint (`hp` / `build_args[1]` of
`weights/<internal name>.pt`) and the arguments of the research queue.  To change a recipe edit the `Recipe` of the network here; to swap the loss
or the architecture change the class listed in `models.NETWORK_CLASSES`; the loss terms are assembled in `training.beat_loss` / `training.map_loss` from the
loss functions of `core/models/`.
(The `Recipe` fields and `VERSION` are part of the checkpoint fingerprint: changing any value here invalidates the stored checkpoints of that network
on purpose, `docs/DEVELOPER_GUIDE.md` lists what is re-run.)

Signal-processing constants (filters, tapers, bands, range-bin limits) are not here: they are the top block of `feature_extraction.py` and
`preprocessing.py`, next to the code that uses them.

Units and conventions
  step          one optimiser update; a step draws a fresh minibatch of `batch_size` windows FOR EACH of the 12 members (members never share a
                batch, a weight or a random number stream)
  learning rate AdamW; linear warm-up: lr * min(1, (step + 1) / warmup_steps), then constant
  SWA           the weights stored in the checkpoint are the running mean of the full state dict over the snapshots taken at every
                `swa_every`-th step from step `swa_start_fraction * steps` (integer division 2 / 3) to the end
  labels        z-scored with the mean / SD of the training windows (network output is z-scored; mmHg = output * SD + mean)
  windows       10-s (or 20-s) windows of the 5-minute radar step; reading 0 at a 2-s step (146 windows per person)
Members: seeds 0..11; the whole group is trained at once with `torch.manual_seed(seed0 * 7919 + 12)` and
`numpy.random.default_rng(seed0 * 104729 + 12)` (see `training.py`).
"""
from __future__ import annotations

from dataclasses import dataclass

# ====================================================================================================== 0. version, people, window steps
VERSION = "v8.2-refactor"       # written into every fingerprint / stats.json; EXTENSION POINT: changing it invalidates every stored checkpoint
# EXTENSION POINT (change the people): the 15 people of the data set, in the order used for the leave-one-person-out pairs.  The test people of the
# train / test split are NOT here: they are `split.test_people` of config.yaml.
ALL_PEOPLE = ["bao", "chengchun", "farchan", "ha", "hung", "jeff", "leon", "manh", "minh", "phat", "phuc", "phuoc_thien", "samchen", "tin", "yingli"]
RANGE_FFT_CHUNK_FRAMES = 25      # frames per batch of the range FFT in `process.py` (a speed / memory choice; no effect on the numbers)
STEP_S = 2                      # window step of reading 0 in the TRAINING set (seconds)
CHECK_STEP_S = 10               # window step of the in-sample check windows and of the proxy / test windows (seconds)

# ====================================================================================================== 1. readings
# A reading is the range grid sampled at a sub-bin offset (reading id -> offset in bins of the 256-point range FFT; positive = farther away).
# 0, -1, +1 come from the 512-point grid, +3, -3 from the 1024-point grid, +-4, +-5 from the 2048-point grid (`preprocessing.py`).
READING_IDS = (0, -1, 1, 3, -3, 4, -4, 5, -5)                   # all nine readings (DBP maps, DBP beat member, training feature files)
READING_OFFSET_BINS = {0: 0.0, -1: -0.5, 1: 0.5, 3: 0.25, -3: -0.25, 4: 0.125, -4: -0.125, 5: 0.375, -5: -0.375}
READINGS_5 = (0, -1, 1, 3, -3)                                  # SBP maps at 10 s, SBP beat member (TTA)
READINGS_3 = (0, -1, 1)                                         # SBP maps at 20 s / 30 s
SBP_CHECK_READINGS = (0, -1, 1)                                 # in-sample check windows of an SBP network
DBP_CHECK_READINGS = READING_IDS                                # ... of a DBP network

# ====================================================================================================== 2. feature streams
# Extra DBP streams of each map member, in channel order of the member's input (`feature_extraction.WindowMapComputer`).
DBP_STREAMS = {"BSXaDHn_dbp": ("bsm", "xr_rx", "xra_rx", "hf"), "NXa2n_dbp": ("bsm", "xr", "xra"), "BSXaHA_dbp": ("bsm", "xr", "xra", "hf")}

# ====================================================================================================== 3. durations
# EXTENSION POINT (add a measurement duration): one block per measurement length (equal to the deployed v8.2 constants).  A new length also needs
# its token slots in `feature_extraction.BEAT_SLOTS` and its own A3 weights (a new `train.py` read-out fit); see docs/DEVELOPER_GUIDE.md.
#   windows_10s      10-s windows averaged in one measurement (measurement = duration / 10 windows)
#   beat_window_s    window length of the SBP beat network input (10 = 10-s tokens, 20 = 20-s tokens)
#   beat_windows     windows of `beat_window_s` averaged in one measurement (20-s windows start every 10 s)
#   readings         reading ids used by the SBP maps, the SBP beat member (TTA) and the DBP members
#   sbp_map_members  the A3 members; their weights are NOT here: they are fitted by `train.py` and stored in stats.json ("a3")
#   dbp_map_members  identical in all three branches: the G1 ridge (G1_ridge.npz) is one fit over these three blocks
#   sbp / dbp        product  value = centre + shrink * (share * map part + (1 - share) * beat part - centre)
#   lopo_a3_proxy    networks that stand in for the A3 members inside the leave-one-person-out / split read-out fit (inner proxies)
DURATIONS = {
    10: dict(windows_10s=1, beat_window_s=10, beat_windows=1,
             readings=dict(sbp_maps=READINGS_5, sbp_beat=READINGS_5, dbp=READING_IDS),
             sbp_map_members=("XSxikdO_sbp", "PSxikdO_sbp"), sbp_beat_member="RBSt_Laug_sbp",
             dbp_map_members=("BSXaDHn_dbp", "NXa2n_dbp", "BSXaHA_dbp"), dbp_beat_member="RBNdm_dbp",
             sbp=dict(shrink=1.1, map_share=0.85), dbp=dict(shrink=1.3, ridge_share=0.4375), lopo_a3_proxy=("XSxi_sbp", "PSxi_sbp")),
    20: dict(windows_10s=2, beat_window_s=20, beat_windows=1,
             readings=dict(sbp_maps=READINGS_3, sbp_beat=READINGS_5, dbp=READING_IDS),
             sbp_map_members=("XSxikdO_sbp", "PSxi_sbp"), sbp_beat_member="RBS20t_sbp",
             dbp_map_members=("BSXaDHn_dbp", "NXa2n_dbp", "BSXaHA_dbp"), dbp_beat_member="RBNdm_dbp",
             sbp=dict(shrink=1.1, map_share=0.85), dbp=dict(shrink=1.3, ridge_share=0.4375), lopo_a3_proxy=("XSxi_sbp", "PSxi_sbp")),
    30: dict(windows_10s=3, beat_window_s=20, beat_windows=2,
             readings=dict(sbp_maps=READINGS_3, sbp_beat=READINGS_5, dbp=READING_IDS),
             sbp_map_members=("XSxikdO_sbp", "PSxi_sbp"), sbp_beat_member="RBS20t_sbp",
             dbp_map_members=("BSXaDHn_dbp", "NXa2n_dbp", "BSXaHA_dbp"), dbp_beat_member="RBNdm_dbp",
             sbp=dict(shrink=1.1, map_share=0.85), dbp=dict(shrink=1.3, ridge_share=0.4375), lopo_a3_proxy=("XSxi_sbp", "PSxi_sbp")),
}
DURATIONS_S = tuple(DURATIONS)                                  # (10, 20, 30)

# ====================================================================================================== 4. training input
#   window_s              length of the training windows
#   extra_streams         names of the extra feature streams of a DBP map network (DBP_STREAMS); the channel counts belong to the architecture
#   extra_train_readings  readings added to the TRAINING set at a 10-s step besides reading 0 at the 2-s step
# Fixed in dataset.py: training windows = reading 0 at a 2-s step (`dataset.STEP_S`); in-sample check windows = 10-s step.
TRAIN_INPUT = {
    "sbp-map-cnn-distill":               dict(window_s=10, extra_streams=(), extra_train_readings=()),
    "sbp-prototype-map-distill":         dict(window_s=10, extra_streams=(), extra_train_readings=()),
    "sbp-prototype-map":                 dict(window_s=10, extra_streams=(), extra_train_readings=()),
    "sbp-beat-transformer-10s":          dict(window_s=10, extra_streams=(), extra_train_readings=()),
    "sbp-beat-transformer-20s":          dict(window_s=20, extra_streams=(), extra_train_readings=()),
    "dbp-multistream-cnn":               dict(window_s=10, extra_streams=("bsm", "xr_rx", "xra_rx", "hf"), extra_train_readings=()),
    "dbp-learned-bin-selector-cnn":      dict(window_s=10, extra_streams=("bsm", "xr", "xra"), extra_train_readings=()),
    "dbp-subbin-augmented-cnn":          dict(window_s=10, extra_streams=("bsm", "xr", "xra", "hf"), extra_train_readings=(-1, 1, 3, -3, 4, -4, 5, -5)),
    "dbp-beat-transformer-wasserstein":  dict(window_s=10, extra_streams=(), extra_train_readings=()),
}

# ====================================================================================================== 5. recipes
# EXTENSION POINT (add a network): a `TRAIN_INPUT` entry above, a `_recipe(...)` entry in `RECIPES` below (readable name + internal checkpoint name),
# a class in `core/models/` registered in `models/__init__.py` (`NETWORK_CLASSES`), and (for the final ensemble) a `DURATIONS` member entry.
NUM_MEMBERS = 12

# TX slot order of the beat tokens is TX1, TX3, TX2; the 33 token channels are 3 TX x 11 range bins (absolute bins 9..19 of the block anchored
# one bin before the chest).  These are the `bins` / `txs` arguments of the beat network (distance embedding of the block).
BEAT_BLOCK_BINS = tuple(range(9, 20)) * 3
BEAT_BLOCK_TX = tuple(tx for tx in range(3) for _ in range(11))


@dataclass(frozen=True)
class Recipe:
    """Hyper-parameters of one network.  Fields that a network does not use keep their neutral default (0 / None / False)."""
    name: str                       # readable name (`train.models` of config.yaml)
    internal_name: str              # stem of the weights file `weights/<internal_name>.pt` (legacy name)
    family: str                     # "beat" (token Transformer), "sbp_map" or "dbp_map" (CNN on 40-cell spectral maps)
    target: str                     # "sbp" or "dbp": the target whose output column is used at inference
    shrink_k: float = 1.0           # `k` stored in the checkpoint (member shrink around the training centre at inference)
    window_seconds: int = 10        # length of the training windows (beat networks: 10 or 20 s; map networks 10 s)

    # --- optimisation
    steps: int = 600                # optimiser steps
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2      # AdamW decoupled weight decay
    batch_size: int = 32            # windows per member and step
    warmup_steps: int = 50          # linear warm-up steps
    swa_start_fraction: float = 2 / 3
    swa_every: int = 5              # steps between SWA snapshots
    head_dropout: float = 0.3       # dropout before the head's first layer (`drop`)
    mixed_precision: bool = True    # bf16 autocast on CUDA (beat networks only, `amp`)

    # --- loss
    lds_sigma: float = 5.0          # label-distribution-smoothing width, mmHg (sample weights from one label per training person)
    ccc_weight: float = 0.5         # weight of the (1 - concordance correlation) term
    target_weights: tuple | None = None   # (SBP, DBP) weights of the Huber / prototype / CCC / distillation terms (`tw`); None = both 1
    wasserstein_weight: float = 0.0       # `dm`: 1-D Wasserstein-1 distance between minibatch predictions and labels
    prototype_weight: float = 0.0         # `proto`: prototype-attention loss (SBP prototype networks)
    distillation_weight: float = 0.0      # `kd`: Huber to the 30-s teacher prediction (cross-length distillation)
    mean_teacher_weight: float = 0.0      # `mteach`: consistency to an EMA teacher on unlabelled windows
    mean_teacher_ema: float = 0.99        # `mt_ema`
    dldl: bool = False                    # label-distribution head (KL to a Gaussian soft label + |expectation - y|), DbpMultiStreamCnn
    selector_quality_weight: float = 0.0  # `lq`: ListNet loss of the learned bin selector (DbpLearnedBinSelectorCnn)
    selector_lr_multiplier: float = 10.0  # `lsel_lr`: learning-rate factor of the selector parameters

    # --- augmentation / regularisation (training only)
    mixup_probability: float = 0.0        # `xmi`: probability of mixing a window with one of ANOTHER person (extrapolating lambda)
    mixup_range: tuple = (-0.3, 1.3)      # `xm_lo`, `xm_hi`: lambda ~ U(lo, hi)
    frequency_mask: int = 0               # `fmask`: a random band of 0..fmask of the 40 cells zeroed in the map channels
    channel_mask: float = 0.0             # `cmask`: each of the 12 map channels zeroed with this probability
    transmitter_dropout: float = 0.0      # `txdrop`: each TX slot zeroed with this probability (>= 1 kept)
    beat_dropout: float = 0.0             # `tokdrop`: each real beat dropped with this probability (>= 1 kept)
    beat_slots: int = 0                   # `ktr`: the kept beats are gathered into at most this many slots
    token_dropout: float = 0.0            # `chdrop`: each (beat-independent) band token hidden with this probability
    input_noise: float = 0.0              # `noise`: Gaussian noise SD on the standardised input
    loop_augmentation: float = 0.0        # `laug`: probability of replacing a draw by its single-loop version (needs loop tokens)

    # --- map-network input (feature selection, all label-free; see map_inputs.MapInputConstants)
    crop_offset: int = 0                  # crop starts at chest bin + offset ...
    crop_length: int = 0                  # ... and has this many range bins (`chest:<offset>:<length>`)
    window_standardised: bool = False     # `astd`: standardise per (channel, absolute bin, cell) before the crop (DBP); False: pooled (SBP)
    extra_streams: tuple = ()             # names of the extra feature streams of a DBP network (feature_extraction.DBP_STREAMS)
    extra_stream_channels: tuple = ()     # channels of each extra stream (`x2g`)
    learned_selector: bool = False        # `lsel`: whole search region goes in, the network chooses 5 bins
    sub_bin_readings: tuple = ()          # extra readings added to the TRAINING set (BSXaHA: the 8 sub-bin readings)
    batch_norm_refresh_batches: int = 10  # train-mode forward passes on random training batches after SWA (map networks)

    def legacy_hp(self) -> dict:
        """The research hyper-parameter dict stored in the checkpoint (`hp`, `build_args[1]`); read back by `from_checkpoint` and by the
        verification scripts.  Keys / values are those of the deployed weights."""
        hp = dict(steps=self.steps, lr=self.learning_rate, wd=self.weight_decay, drop=self.head_dropout, batch=self.batch_size)
        if self.family == "beat":
            hp.update(warm=self.warmup_steps, tokdrop=self.beat_dropout, ktr=self.beat_slots, chdrop=self.token_dropout, noise=self.input_noise,
                      stem="grp", grp=[list(range(33))], lds=int(self.lds_sigma), ccc=self.ccc_weight)
            if self.target_weights:
                hp.update(tw=list(int(w) for w in self.target_weights), txdrop=self.transmitter_dropout)
            if self.name == "sbp-beat-transformer-10s":
                hp.update(test_batch=8, laug=self.loop_augmentation)
            if self.wasserstein_weight:
                hp.update(dm=self.wasserstein_weight)
            return hp
        hp.update(rsel=f"chest:{self.crop_offset}:{self.crop_length}", rpos=1)
        if self.family == "sbp_map":
            hp.update(chans="0-11", pstd=1, fmask=self.frequency_mask, lds=int(self.lds_sigma), ccc=self.ccc_weight,
                      txdrop=self.transmitter_dropout, tw=list(int(w) for w in self.target_weights), xmi=self.mixup_probability)
            if self.prototype_weight:
                hp["proto"] = self.prototype_weight
            return hp
        hp.update(astd=1, cmask=self.channel_mask, mteach=int(self.mean_teacher_weight), lds=int(self.lds_sigma), ccc=self.ccc_weight,
                  ctta=1, x2mode="fuse", chans="0-11", zdump=1, x2c=sum(self.extra_stream_channels), x2g=list(self.extra_stream_channels))
        if self.dldl:
            hp["dldl"] = 1
        if self.learned_selector:
            hp.update(lsel=1, lq=self.selector_quality_weight, lsel_tau=0)
        return hp


# ---------------------------------------------------------------------------------------------------------------- beat networks
# Token Transformers (models/beat_blocks.py).  Input: chest-anchored block of 33 channels (3 TX x 11 bins) x 2 bands x 64 samples per beat.
_BEAT = dict(family="beat", steps=1000, learning_rate=5e-4, weight_decay=0.05, batch_size=16, warmup_steps=100, head_dropout=0.3,
             beat_dropout=0.4, beat_slots=16, token_dropout=0.1, input_noise=0.1, lds_sigma=5.0, ccc_weight=0.5)

# ---------------------------------------------------------------------------------------------------------------- map networks
_SBP_MAP = dict(family="sbp_map", target="sbp", steps=600, learning_rate=1e-3, weight_decay=1e-2, batch_size=32, warmup_steps=50,
                head_dropout=0.3, lds_sigma=5.0, target_weights=(1.0, 0.0), frequency_mask=6, transmitter_dropout=0.33,
                mixup_probability=0.5, crop_offset=1, crop_length=9)
_DBP_MAP = dict(family="dbp_map", target="dbp", shrink_k=1.2, steps=600, learning_rate=1e-3, weight_decay=1e-2, batch_size=32,
                warmup_steps=50, head_dropout=0.5, lds_sigma=5.0, ccc_weight=0.5, channel_mask=0.4, mean_teacher_weight=1.0,
                window_standardised=True, crop_offset=1, crop_length=5)

def _recipe(name, **fields) -> Recipe:
    """A `Recipe` whose training input (window length, extra feature streams, extra training readings) comes from `TRAIN_INPUT`."""
    train_input = TRAIN_INPUT[name]
    return Recipe(name=name, window_seconds=train_input["window_s"], extra_streams=tuple(train_input["extra_streams"]),
                  sub_bin_readings=tuple(train_input["extra_train_readings"]), **fields)


RECIPES = {r.name: r for r in (
    _recipe("sbp-map-cnn-distill", internal_name="XSxikdO_sbp", ccc_weight=0.5, distillation_weight=1.0, **_SBP_MAP),
    _recipe("sbp-prototype-map-distill", internal_name="PSxikdO_sbp", ccc_weight=1.0, prototype_weight=1.0, distillation_weight=1.0, **_SBP_MAP),
    _recipe("sbp-prototype-map", internal_name="PSxi_sbp", ccc_weight=1.0, prototype_weight=1.0, **_SBP_MAP),
    _recipe("sbp-beat-transformer-10s", internal_name="RBSt_Laug_sbp", target="sbp", target_weights=(1.0, 0.0),
            transmitter_dropout=0.33, loop_augmentation=0.5, **_BEAT),
    _recipe("sbp-beat-transformer-20s", internal_name="RBS20t_sbp", target="sbp", target_weights=(1.0, 0.0), transmitter_dropout=0.33, **_BEAT),
    _recipe("dbp-multistream-cnn", internal_name="BSXaDHn_dbp", dldl=True, extra_stream_channels=(3, 12, 12, 12), **_DBP_MAP),
    _recipe("dbp-learned-bin-selector-cnn", internal_name="NXa2n_dbp", learned_selector=True, selector_quality_weight=0.1,
            extra_stream_channels=(3, 3, 3), **_DBP_MAP),
    _recipe("dbp-subbin-augmented-cnn", internal_name="BSXaHA_dbp", extra_stream_channels=(3, 3, 3, 12), **_DBP_MAP),
    _recipe("dbp-beat-transformer-wasserstein", internal_name="RBNdm_dbp", target="dbp", wasserstein_weight=1.0, **_BEAT),
)}

# The ONE readable <-> internal name table.  Readable names are what the user sees (config.yaml, logs, reports); internal names are the stems of the
# checkpoint files (`weights/<internal>.pt`) and of the stored research tables, so they must not change.
INTERNAL_NAME = {name: recipe.internal_name for name, recipe in RECIPES.items()}          # readable -> internal
READABLE_NAME = {internal: name for name, internal in INTERNAL_NAME.items()}               # internal -> readable

# `demo: true` of config.yaml (process.py and train.py): the SAME functions with small sizes (no separate code path).
#   seconds / sessions / range_batches: first `seconds` of the radar step of each session, range FFT in `range_batches` frame batches
#       (30 s = 11 windows of 10 s at the 2-s step per session = 22 reading-0 training windows for 2 sessions, and one 30-s window for the
#       cross-length distillation; a 10-s window is the shortest window of the pipeline, 20 s / 30 s windows need that much data, so ~5 s of
#       data cannot hold even one window)
#   recipe: fields of `Recipe` replaced when training (steps, batch, warm-up, SWA, BatchNorm refresh); members: seeds per network
DEMO_SIZES = dict(seconds=30, sessions=("Bao", "Phat"), range_batches=15, members=2,
            recipe=dict(steps=6, batch_size=8, warmup_steps=1, swa_every=1, batch_norm_refresh_batches=2))

# EXTENSION POINT (order of training): order of `train.py` with `models: all` (SBP maps, DBP maps, beat networks; the legacy queue order).
TRAINING_ORDER = tuple(RECIPES)

# ====================================================================================================== 6. demo / leave-one-person-out
# Members of the two read-outs fitted by `readouts.fit_readouts` (the fitting functions live in ensemble.py; the grids are section 7).
G1_RIDGE_BLOCKS = tuple(DURATIONS[10]["dbp_map_members"])            # frozen embeddings concatenated for the DBP ridge
A3_MEMBERS = {d: tuple(DURATIONS[d]["sbp_map_members"]) for d in DURATIONS_S}   # SBP map pair per length


# Leave-one-person-out (`evaluate.py` mode lopo, `evaluation.run_lopo`; legacy rule of `final_v8` / `newn4/autow.py` / `newn15/ridge15.py`).
# The read-outs of an outer fold (held-out person o) are fitted on predictions of "proxy" networks that saw neither o nor the inner person i
# (models trained on the other 13 people, one for every unordered pair {o, i}):
#   internal name, recipe, recipe changes     (XSxi = the SBP map CNN without the 30-s distillation; PSxi = the deployed `sbp-prototype-map`)
LOPO_PROXIES = (("PSxi_sbp", "sbp-prototype-map", {}),
                ("XSxi_sbp", "sbp-map-cnn-distill", {"distillation_weight": 0.0}),
                ("RBNdm_dbp", "dbp-beat-transformer-wasserstein", {}))
LOPO_SBP_READINGS = (0, -1, 1)              # SBP map readings of the LOPO (the training feature files hold sbp_c40 for these only; deployed: 5 at 10 s)
LOPO_BEAT_READINGS = (0, -1, 1)             # test readings of the DBP beat proxy (the ridge target uses all three)
LOPO_A3_PROXY = {d: tuple(DURATIONS[d]["lopo_a3_proxy"]) for d in DURATIONS_S}   # inner stand-ins of A3_MEMBERS
# Files of the stored LOPO tables (formats of the legacy research files, read by `readouts.py`):
LOPO_PROXY_TARGET = {"PSxi_sbp": "sbp", "XSxi_sbp": "sbp", "RBNdm_dbp": "dbp"}            # target of every proxy
LOPO_PROXY_FILE = {"PSxi_sbp": "inner_PSxip_sbp.csv", "XSxi_sbp": "inner_XSxip_sbp.csv", "RBNdm_dbp": "inner_RBNdmp_dbp.csv"}   # leave-two-out tables
LOPO_OOF_FILE = {"PSxi_sbp": "l30_PSxi_sbp.csv", "XSxi_sbp": "l30_XSxi_sbp.csv", "RBNdm_dbp": "l30_RBNdm_dbp.csv"}               # outer-fold tables


def recipe_by_internal_name(internal_name: str) -> Recipe:
    return RECIPES[READABLE_NAME[internal_name]]


# ====================================================================================================== 7. read-out fits
# EXTENSION POINT (change a read-out): the search grids of the two read-outs fitted by `readouts.py` (functions in `ensemble.py`).
G1_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)                              # G1 ridge target mixing: t = (1 - a) y + a m*
G1_RIDGE_PENALTIES = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)       # G1 ridge penalties lambda (grid)
A3_GRID_STEP = 0.0125                                                # A3 weight search: simplex grid step
MAP_BATCH = 256                                                      # rows per forward chunk of the map networks at inference
