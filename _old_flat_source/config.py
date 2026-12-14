"""All training hyper-parameters of the nine deployed networks in ONE place (v8.2 system, 12 members per network).

Every value below is the value used for the deployed weights: it equals the entry stored in the checkpoint (`hp` / `build_args[1]` of
`weights/<internal name>.pt`) and the arguments of the research queue (`MEMBERS` of the legacy `final_v8.py`).  To change a recipe edit
the `Recipe` of the network here; to swap the loss or the architecture change the class listed in `train.NETWORK_CLASSES` / the `loss` method
of that class in `models/` (one obvious place each).

Units and conventions
  step          one optimiser update; a step draws a fresh minibatch of `batch_size` windows FOR EACH of the 12 members (members never share a
                batch, a weight or a random number stream)
  learning rate AdamW; linear warm-up: lr * min(1, (step + 1) / warmup_steps), then constant
  SWA           the weights stored in the checkpoint are the running mean of the full state dict over the snapshots taken at every
                `swa_every`-th step from step `swa_start_fraction * steps` (integer division 2 / 3) to the end
  labels        z-scored with the mean / SD of the training windows (network output is z-scored; mmHg = output * SD + mean)
  windows       10-s (or 20-s) windows of the 5-minute radar step; reading 0 at a 2-s step (146 windows per person)
Members: seeds 0..11; the whole group is trained at once with `torch.manual_seed(seed0 * 7919 + 12)` and
`numpy.random.default_rng(seed0 * 104729 + 12)` (see `train.py`).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import settings

NUM_MEMBERS = 12
SEEDS = tuple(range(NUM_MEMBERS))

# TX slot order of the beat tokens is TX1, TX3, TX2; the 33 token channels are 3 TX x 11 range bins (absolute bins 9..19 of the block anchored
# one bin before the chest).  These are the `bins` / `txs` arguments of the beat network (distance embedding of the block).
BEAT_BLOCK_BINS = tuple(range(9, 20)) * 3
BEAT_BLOCK_TX = tuple(tx for tx in range(3) for _ in range(11))


@dataclass(frozen=True)
class Recipe:
    """Hyper-parameters of one network.  Fields that a network does not use keep their neutral default (0 / None / False)."""
    name: str                       # readable name (command line `--model`)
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

    # --- map-network input (feature selection, all label-free; see feature_extraction.MapInputConstants)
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

# Feature streams and training-only reading augmentation are algorithm recipe details.
RECIPE_INPUT = {
    "sbp-map-cnn-distill": ((), ()), "sbp-prototype-map-distill": ((), ()), "sbp-prototype-map": ((), ()),
    "sbp-beat-transformer-10s": ((), ()), "sbp-beat-transformer-20s": ((), ()),
    "dbp-multistream-cnn": (("bsm", "xr_rx", "xra_rx", "hf"), ()),
    "dbp-learned-bin-selector-cnn": (("bsm", "xr", "xra"), ()),
    "dbp-subbin-augmented-cnn": (("bsm", "xr", "xra", "hf"), (-1, 1, 3, -3, 4, -4, 5, -5)),
    "dbp-beat-transformer-wasserstein": ((), ()),
}

def _recipe(name, **fields) -> Recipe:
    """Build a fixed research recipe with its visible input duration from config.yaml."""
    train_input = settings.train_input(name)
    extra_streams, extra_readings = RECIPE_INPUT[name]
    declared = settings.load().get("models", {}).get(name)
    if declared is not None and int(declared["input_s"]) != int(train_input["window_s"]):
        raise ValueError(f"models.{name}.input_s conflicts with its training input configuration")
    return Recipe(name=name, window_seconds=train_input["window_s"], extra_streams=extra_streams,
                  sub_bin_readings=extra_readings, **fields)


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

def validate_config():
    """Reject mismatches between visible YAML architecture controls and the implemented models."""
    cfg = settings.load()
    selected = cfg["train"].get("models", "all")
    if selected != "all" and selected not in RECIPES:
        raise ValueError(f"train.models must be 'all' or one of {tuple(RECIPES)}; got {selected!r}")
    evaluate = cfg.get("evaluate", {})
    if evaluate.get("models", "all") != "all" and evaluate["models"] not in RECIPES:
        raise ValueError(f"evaluate.models must be 'all' or one of {tuple(RECIPES)}")
    if evaluate.get("duration", "all") != "all" and int(evaluate["duration"]) not in settings.durations():
        raise ValueError(f"evaluate.duration must be 'all' or one of {settings.durations()}")
    predict = cfg.get("predict", {})
    if predict.get("duration", "all") != "all" and int(predict["duration"]) not in settings.durations():
        raise ValueError(f"predict.duration must be 'all' or one of {settings.durations()}")
    visible = cfg.get("models", {})
    if set(visible) != set(RECIPES):
        raise ValueError(f"models must declare exactly the implemented architectures: {tuple(RECIPES)}")
    for name, recipe in RECIPES.items():
        entry = visible[name]
        if int(entry["input_s"]) != recipe.window_seconds:
            raise ValueError(f"models.{name}.input_s={entry['input_s']} conflicts with recipe input {recipe.window_seconds}s")
        needs_teacher = recipe.distillation_weight > 0
        if needs_teacher != ("teacher_s" in entry) or (needs_teacher and int(entry["teacher_s"]) != 30):
            raise ValueError(f"models.{name}: teacher_s must be 30 only for distillation architectures")
    for d in settings.durations():
        branch = settings.duration(d)
        for name in branch["sbp_map_members"] + [branch["sbp_beat_member"]] + branch["dbp_map_members"] + [branch["dbp_beat_member"]]:
            if name not in {r.internal_name for r in RECIPES.values()}:
                raise ValueError(f"ensemble duration {d} refers to unknown checkpoint {name}")
    if len(set(tuple(settings.duration(d)["dbp_map_members"]) for d in settings.durations())) != 1:
        raise ValueError("DBP map membership must be identical across measurement durations")

validate_config()

# `--demo` of preprocessing.py / loop_features.py / train.py: the SAME functions with small sizes (no separate code path).
#   seconds / sessions / range_batches: first `seconds` of the radar step of each session, range FFT in `range_batches` frame batches
#       (30 s = 11 windows of 10 s at the 2-s step per session = 22 reading-0 training windows for 2 sessions, and one 30-s window for the
#       cross-length distillation; a 10-s window is the shortest window of the pipeline, 20 s / 30 s windows need that much data, so ~5 s of
#       data cannot hold even one window)
#   recipe: fields of `Recipe` replaced when training (steps, batch, warm-up, SWA, BatchNorm refresh); members: seeds per network
DEMO = dict(seconds=30, sessions=("Bao", "Phat"), range_batches=15, members=2,
            recipe=dict(steps=6, batch_size=8, warmup_steps=1, swa_every=1, batch_norm_refresh_batches=2))

# Order of `train.py --all` (SBP maps, DBP maps, beat networks; the legacy queue order).
TRAINING_ORDER = tuple(RECIPES)

# Read-out fits (train.py --readouts; the functions live in ensemble.py).
G1_RIDGE_BLOCKS = tuple(settings.duration(10)["dbp_map_members"])    # frozen embeddings concatenated for the DBP ridge (`durations:` of config.yaml)
A3_MEMBERS = {d: tuple(settings.duration(d)["sbp_map_members"]) for d in settings.durations()}   # SBP map pair per length
A3_SHRINK_K = settings.duration(10)["sbp"]["shrink"]                 # k used by the A3 weight search


# Leave-one-person-out (train.py --lopo-fold / --lopo-pair, evaluate.py --lopo; legacy rule of `final_v8` / `newn4/autow.py` / `newn15/ridge15.py`).
# The read-outs of an outer fold (held-out person o) are fitted on predictions of "proxy" networks that saw neither o nor the inner person i
# (models trained on the other 13 people, one for every unordered pair {o, i}):
#   internal name, recipe, recipe changes     (XSxi = the SBP map CNN without the 30-s distillation; PSxi = the deployed `sbp-prototype-map`)
LOPO_PROXIES = (("PSxi_sbp", "sbp-prototype-map", {}),
                ("XSxi_sbp", "sbp-map-cnn-distill", {"distillation_weight": 0.0}),
                ("RBNdm_dbp", "dbp-beat-transformer-wasserstein", {}))
LOPO_SBP_READINGS = (0, -1, 1)              # SBP map readings of the LOPO (the training feature files hold sbp_c40 for these only; deployed: 5 at 10 s)
LOPO_BEAT_READINGS = (0, -1, 1)             # test readings of the DBP beat proxy (the ridge target uses all three)
LOPO_A3_PROXY = {d: tuple(settings.duration(d)["lopo_a3_proxy"]) for d in settings.durations()}   # inner stand-ins of A3_MEMBERS


def recipe_by_internal_name(internal_name: str) -> Recipe:
    return next(r for r in RECIPES.values() if r.internal_name == internal_name)
