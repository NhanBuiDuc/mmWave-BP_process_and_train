"""Training of the nine radar blood-pressure networks (12 members each) on the training people.

    python train.py --model dbp-beat-transformer-wasserstein --device cuda:3            # all 15 people, 12 members
    python train.py --model sbp-map-cnn-distill --holdout-subject bao --device cuda:3   # leave-one-person-out fold
    python train.py --all --device cuda:3                                                # the nine networks in the legacy order
    python train.py --readouts --models outputs/models [--lopo-dir <member OOF csv folder>]   # fit the G1 ridge and the A3 weights
    python train.py --lopo-fold bao --device cuda:3 --data <sessions>                    # LOPO job: networks of the fold without Bao
    python train.py --lopo-proxy RBNdm_dbp --part 0/4 --device cuda:3 --data <sessions>  # LOPO job: leave-two-out pairs of one proxy
    (the whole leave-one-person-out evaluation: `python evaluate.py --lopo ...`, README "Leave-one-person-out")

Inputs  : `--data DIR` (session folders: Omron labels), `--features DIR` (feature files of `preprocessing.py`, default data/features).
Outputs : `<out>/<InternalName>.pt` (same dict as the deployed weights: `state`, `build_args`, `build_kw`, `loc`, `cen`, `col`, `k`, `seeds` ...),
          `<out>/<InternalName>_fit.csv` (predictions of the 12 members on the in-sample check windows) and, for the three DBP map
          networks, `<out>/<InternalName>_z.npz` (frozen embeddings, the input of the G1 ridge).

Recipe of every network: `config.py` (one place).  Loss and architecture: the class named in `NETWORK_CLASSES` (`models/`), its `loss` method
for the beat networks and the functions of `models/sbp_cnn.py`, `models/sbp_prototype.py`, `models/dbp_cnn.py` for the map networks.

The 12 members of a network are trained TOGETHER as one module with a member axis (`models/layers.py`): member g has its own slice of every
parameter and draws its own minibatch every step, so members never share weights or data.  A group is seeded as
    torch.manual_seed(seed0 * 7919 + 12);   numpy.random.default_rng(seed0 * 104729 + 12)
(seed0 = 0 for the deployed weights; the member "seed" numbers 0..11 are only labels).

Loop of one step (beat networks)                          (map networks: see `train_map_members`)
    indices (B, G)  ->  dataset gather  ->  beat dropout  ->  Gaussian noise  ->  TX dropout  ->  band-token dropout  ->  forward (bf16)
    -> loss (Huber * LDS + CCC [+ Wasserstein]) -> backward -> AdamW + warm-up -> SWA snapshot every 5th step of the last third
After the last step the SWA average is loaded (map networks: + 10 train-mode passes to refresh BatchNorm statistics).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import dataset as ds
import settings
import ensemble
import evaluate
import feature_extraction as fe
import report_models
from config import (A3_MEMBERS, G1_RIDGE_BLOCKS, LOPO_A3_PROXY, LOPO_BEAT_READINGS, LOPO_PROXIES, LOPO_SBP_READINGS, NUM_MEMBERS, RECIPES,
                    TRAINING_ORDER, Recipe, BEAT_BLOCK_BINS, BEAT_BLOCK_TX, recipe_by_internal_name)
from models import beat_blocks as bb
from models import dbp_cnn, dbp_transformer, sbp_cnn, sbp_prototype, sbp_transformer
from utils import add_flags, configure, describe, echo, progress, say, summary

ROOT = Path(__file__).resolve().parent
DEFAULT_FEATURES = settings.path_of("features")                 # config.yaml: paths.features
DEFAULT_OUT = settings.path_of("models")                        # config.yaml: paths.models
DEMO_DIR = ROOT / "outputs" / "demo"
VERSION = "v8.2-refactor"
LOSS_EVERY = 25          # steps between two reads of the loss value (`loss.item()` = one GPU sync) for the progress bar and the log
ALL_PEOPLE = ["bao", "chengchun", "farchan", "ha", "hung", "jeff", "leon", "manh", "minh", "phat", "phuc", "phuoc_thien", "samchen", "tin", "yingli"]


# ====================================================================================================================== helpers
def resolve_device(name: str) -> torch.device:
    """`cpu` or `cuda:N`; GPU 0 (the shared A100) is refused."""
    device = torch.device(name)
    if device.type == "cuda" and (device.index in (None, 0)):
        raise SystemExit("GPU 0 is reserved: pass --device cuda:N with N >= 1")
    return device


# Network class of every recipe (swap the architecture of a recipe here).
NETWORK_CLASSES = {
    "sbp-map-cnn-distill": sbp_cnn.SbpMapCnnDistill,
    "sbp-prototype-map-distill": sbp_prototype.SbpPrototypeMapDistill,
    "sbp-prototype-map": sbp_prototype.SbpPrototypeMap,
    "sbp-beat-transformer-10s": sbp_transformer.SbpBeatTransformer10s,
    "sbp-beat-transformer-20s": sbp_transformer.SbpBeatTransformer20s,
    "dbp-multistream-cnn": dbp_cnn.DbpMultiStreamCnn,
    "dbp-learned-bin-selector-cnn": dbp_cnn.DbpLearnedBinSelectorCnn,
    "dbp-subbin-augmented-cnn": dbp_cnn.DbpSubBinAugmentedCnn,
    "dbp-beat-transformer-wasserstein": dbp_transformer.DbpBeatTransformerWasserstein,
}


class SwaAverager:
    """Running mean of the full state dict over snapshots (legacy SWA): from step `start` on, every `every`-th step."""

    def __init__(self, total_steps: int, start_fraction: float, every: int):
        self.start, self.every = int(total_steps * 2 // 3) if start_fraction == 2 / 3 else int(total_steps * start_fraction), every
        self.mean, self.count = None, 0

    def update(self, step: int, net: torch.nn.Module):
        if step < self.start or step % self.every:
            return
        snapshot = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
        if self.mean is None:
            self.mean, self.count = snapshot, 1
            return
        for k in self.mean:
            if self.mean[k].dtype.is_floating_point:
                self.mean[k] += (snapshot[k] - self.mean[k]) / (self.count + 1)
        self.count += 1

    def load_into(self, net: torch.nn.Module):
        net.load_state_dict({k: v.to(net.state_dict()[k].dtype) for k, v in self.mean.items()})


def make_optimizer(net, recipe: Recipe, parameter_groups=None):
    """AdamW + linear warm-up: lr * min(1, (step + 1) / warmup_steps)."""
    optimizer = torch.optim.AdamW(parameter_groups or net.parameters(), lr=recipe.learning_rate, weight_decay=recipe.weight_decay)
    warmup = recipe.warmup_steps
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))


def training_bar(loader, recipe: Recipe):
    """Progress bar over the steps of a training run (the loss is added to its postfix every `LOSS_EVERY` steps)."""
    return progress(enumerate(loader), total=recipe.steps, desc=recipe.name, unit="step", leave=False)


def report_run(recipe: Recipe, net, G, first_batch, first_loss, last_loss, seconds):
    """Shape / hyper-parameter summary of one finished training run (one block of lines)."""
    parameters = sum(p.numel() for p in net.parameters())
    describe(f"[train {recipe.name}] first batch", first_batch)
    say(f"[train {recipe.name}] members G={G}, parameters per member {parameters // G:,}, steps {recipe.steps}, batch {recipe.batch_size} "
        f"windows per member, lr {recipe.learning_rate:g}, loss/member first {first_loss:.4f} -> last {last_loss:.4f}, {seconds:.0f} s")


# ====================================================================================================================== beat networks
def _redraw_grouped_linear(module, xavier=False):
    """Draw the initial values of a GroupedLinear again, exactly as the legacy layer did (weight, then weight again for xavier / bias)."""
    d_in, d_out = module.w.shape[1], module.w.shape[2]
    bound = 1 / math.sqrt(d_in)
    module.w.data.uniform_(-bound, bound)
    if xavier:
        a = math.sqrt(6 / (d_in + d_out))
        module.w.data.uniform_(-a, a)
    elif module.b is not None:
        module.b.data.uniform_(-bound, bound)


def reproduce_legacy_initialisation(net: bb.BeatAxialTransformer, seed: int):
    """Give the beat network the SAME random initial weights as the legacy trainer for a given seed.

    The legacy network created its layers in a different order than `models.beat_blocks.BeatAxialTransformer`; the initial values come from one
    random stream, so the order matters.  This function re-seeds and re-draws every random parameter in the legacy creation order
    (conv stems, band projections, distance projection, TX embedding, band embedding, beat-time / scalar projections, the 4 sublayers
    [qkv xavier, out, mlp in, mlp out], pool query, pool key xavier, head).  Only needed to retrain a stored checkpoint bit for bit; the
    distribution of the initial weights is the same without it."""
    torch.manual_seed(seed)
    for stem in net.band_stems:                                                    # conv(33 -> 32), conv(32 -> 64) per band
        stem[0].reset_parameters()
        stem[2].reset_parameters()
    for projection in net.band_projection:
        _redraw_grouped_linear(projection)
    _redraw_grouped_linear(net.distance_projection)
    net.unused_tx_embedding.data.copy_(torch.randn(*net.unused_tx_embedding.shape) * 0.02)
    net.band_embedding.data.copy_(torch.randn(*net.band_embedding.shape) * 0.02)
    _redraw_grouped_linear(net.beat_time_projection)
    _redraw_grouped_linear(net.beat_scalar_projection)
    for sub in net.sublayers:
        _redraw_grouped_linear(sub.qkv, xavier=True)
        _redraw_grouped_linear(sub.out_proj)
        _redraw_grouped_linear(sub.mlp_in)
        _redraw_grouped_linear(sub.mlp_out)
    net.pool_query.data.copy_(torch.randn(*net.pool_query.shape) * 0.02)
    _redraw_grouped_linear(net.pool_key_projection, xavier=True)
    _redraw_grouped_linear(net.head_hidden)
    _redraw_grouped_linear(net.head_out)


def legacy_state_dict(net: bb.BeatAxialTransformer) -> dict:
    """State dict with the research parameter names of the deployed checkpoints (inverse of `beat_blocks.rename_legacy_state`)."""
    inverse = {new: old for old, new in bb.LEGACY_KEY_COMPONENTS.items()}
    return {".".join(inverse.get(part, part) for part in key.split(".")): v.detach().cpu() for key, v in net.state_dict().items()}


@dataclass
class TrainedBeatNetwork:
    net: bb.BeatAxialTransformer
    statistics: ds.BeatStatistics
    recipe: Recipe
    seconds: float
    loop_augmentation_used: bool


def train_beat_members(recipe: Recipe, windows: ds.BeatWindows, device, seed0=0, num_members=NUM_MEMBERS, legacy_init=True,
                       log=print) -> TrainedBeatNetwork:
    """Train the 12 members of a beat-token Transformer on `windows` (reading-0 windows of the training people)."""
    t0 = time.time()
    network_class = NETWORK_CLASSES[recipe.name]
    G = num_members
    seed = int(seed0) * 7919 + G
    torch.manual_seed(seed)
    train_set = ds.BeatTrainingSet(windows, recipe.lds_sigma, device)
    sampler = ds.MemberBatchSampler(len(train_set), recipe.batch_size, recipe.steps, seed0, G)
    loader = DataLoader(train_set, batch_size=None, sampler=sampler, generator=torch.Generator())   # own generator: iter() must not touch the global torch RNG
    net = network_class(BEAT_BLOCK_BINS, n_members=G, head_dropout=recipe.head_dropout)
    if legacy_init:
        reproduce_legacy_initialisation(net, seed)
    net = net.to(device).train()
    optimizer, scheduler = make_optimizer(net, recipe)
    swa = SwaAverager(recipe.steps, recipe.swa_start_fraction, recipe.swa_every)
    amp = recipe.mixed_precision and device.type == "cuda"
    use_loops = recipe.loop_augmentation > 0 and train_set.loop_waveforms is not None
    if recipe.loop_augmentation > 0 and not use_loops:
        log("WARNING: loop tokens (single-chirp-loop beat tokens) are not available -> training WITHOUT the loop augmentation "
            f"(recipe laug = {recipe.loop_augmentation}); see KNOWN_ISSUES.md")
    tx_of_channel = torch.tensor(BEAT_BLOCK_TX, device=device)
    slots = recipe.beat_slots
    say(f"[train {recipe.name}] inputs: waveforms {tuple(train_set.waveforms.shape)} {str(train_set.waveforms.dtype).replace('torch.', '')} "
        f"(windows, K beats, 33 channels, 2 bands, 64 samples), device {device}, SWA from step {swa.start} every {swa.every}")
    first_batch = first_loss = last_loss = None
    bar = training_bar(loader, recipe)
    for step, batch in bar:
        if first_batch is None:
            first_batch = batch
        mask = batch["mask"]                                                                  # (B, G, K) real beats
        # beat dropout: keep each real beat with prob 1 - p (>= 1), gather the kept beats (random order) into `slots` slots
        order, slot_mask = bb.drop_beats(mask, recipe.beat_dropout, slots)                   # (B, G, slots)
        gather = lambda t, extra: torch.gather(t, 2, order.view(*order.shape, *([1] * extra)).expand(*order.shape, *t.shape[3:]))   # noqa: E731
        w = gather(batch["waveforms"], 3).float()                                             # (B, G, slots, 33, 2, 64)
        if use_loops:                                                                         # single-loop version of the draw (laug)
            loops = gather(batch["loop_waveforms"], 4).float()                               # (B, G, slots, 4, 33, 2, 64)
            w = bb.loop_augmentation(w, loops, recipe.loop_augmentation)
        if recipe.input_noise:
            w = w + recipe.input_noise * torch.randn_like(w) * slot_mask[..., None, None, None]
        if recipe.transmitter_dropout:
            w = bb.drop_transmitters(w, recipe.transmitter_dropout, tx_of_channel)
        beat_time, scalars = gather(batch["beat_time"], 0), gather(batch["scalars"], 1)
        token_mask = bb.drop_channel_tokens(recipe.batch_size, G, 2, recipe.token_dropout, device)              # (B, G, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            prediction = net(w, slot_mask, beat_time, scalars, token_mask)                    # (B, G, 2) z-scored
        loss = beat_loss(recipe, prediction, batch["target"], batch["lds"])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % LOSS_EVERY == 0 or step == recipe.steps - 1:                              # the only GPU sync of the logging
            last_loss = loss.item() / G
            first_loss = last_loss if first_loss is None else first_loss
            bar.set_postfix(loss=f"{last_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
        swa.update(step, net)
    swa.load_into(net)
    net.eval()
    report_run(recipe, net, G, first_batch, first_loss, last_loss, time.time() - t0)
    return TrainedBeatNetwork(net, train_set.statistics, recipe, time.time() - t0, use_loops)


def beat_loss(recipe: Recipe, prediction, target, lds):
    """Loss of a beat network = `<NetworkClass>.loss` (models/): Huber * LDS * tw + ccc * (1 - CCC) * tw + wasserstein * W1, summed over members.
    The terms are added here in the order of the legacy trainer (Huber, CCC, Wasserstein) so that a retraining reproduces the stored weights bit
    for bit (floating-point addition is not associative); the value equals `NetworkClass.loss` up to rounding."""
    tw = None if recipe.target_weights is None else torch.tensor(recipe.target_weights, device=prediction.device)
    loss = bb.huber_lds_loss(prediction, target, lds, tw)
    if recipe.ccc_weight:
        loss = loss + recipe.ccc_weight * bb.concordance_loss(prediction, target, tw)
    if recipe.wasserstein_weight:
        loss = loss + recipe.wasserstein_weight * bb.wasserstein1_loss(prediction, target)
    return loss


def beat_predict(trained: TrainedBeatNetwork, windows: ds.BeatWindows, device) -> np.ndarray:
    """mmHg (N, G) of the network's target for beat windows (`beat_blocks.predict_members`: standardise, chunk, forward, de-standardise)."""
    s = trained.statistics
    stats = bb.BeatStatistics(s.token_mean, s.token_std, s.scalar_mean, s.scalar_std, s.label_mean, s.label_std, centre=0.0,
                              output_column=0 if trained.recipe.target == "sbp" else 1,
                              test_batch=8 if trained.recipe.name == "sbp-beat-transformer-10s" else 16,
                              use_amp=trained.recipe.mixed_precision, seeds=list(range(trained.net.n_members)), member_shrink=trained.recipe.shrink_k)
    block = bb.BeatBlock(windows.waveforms, windows.mask, windows.beat_time, windows.rr, windows.period)
    return bb.predict_members(trained.net, stats, block, str(device))


def beat_checkpoint(trained: TrainedBeatNetwork, people, centre, who, seeds, gpu_name) -> dict:
    r, s = trained.recipe, trained.statistics
    hp = r.legacy_hp()
    return dict(
        key=r.internal_name, kind="beat", target=r.target, col=0 if r.target == "sbp" else 1, k=r.shrink_k, cen=centre,
        G=trained.net.n_members, seeds=list(seeds), state=legacy_state_dict(trained.net),
        build_args=[hp, trained.net.n_members, 33, 2, 64, list(BEAT_BLOCK_BINS), list(BEAT_BLOCK_TX), 0], build_kw={}, hp=hp,
        loc=dict(mu=s.token_mean, sd=s.token_std, bmu=s.scalar_mean, bsd=s.scalar_std, ym=s.label_mean, ys=s.label_std, hp=hp,
                 npos=0, ngf=0, BSEL=0, amp=int(r.mixed_precision), loop_augmentation_used=trained.loop_augmentation_used),
        who=who, people=list(people), train_seconds=trained.seconds, gpu=gpu_name, version=VERSION)


# ====================================================================================================================== map networks
@dataclass
class TrainedMapNetwork:
    net: torch.nn.Module
    recipe: Recipe
    constants: fe.MapInputConstants
    label_mean: np.ndarray
    label_std: np.ndarray
    seconds: float
    prototypes: torch.Tensor | None = None            # (S, G, 128) final prototypes (SBP prototype networks)
    session_labels: torch.Tensor | None = None        # (S, 2) z-scored label of every training session
    train_cube: torch.Tensor | None = None            # kept for the in-sample embeddings (CPU)


def build_map_network(recipe: Recipe, num_members: int) -> torch.nn.Module:
    """Network of a map recipe (`NETWORK_CLASSES`)."""
    cls = NETWORK_CLASSES[recipe.name]
    if recipe.family == "sbp_map":
        return cls(num_members, recipe.head_dropout)
    if recipe.learned_selector:
        return cls(recipe.extra_stream_channels, num_members, recipe.head_dropout, recipe.crop_offset, recipe.crop_length, 17, 4)
    return cls(recipe.extra_stream_channels, num_members, recipe.head_dropout)


def map_predict_z(net, recipe: Recipe, cube: np.ndarray, device, batch=256) -> np.ndarray:
    """z-scored outputs (N, G, 2) of the trained map network for the windows `cube` (N, C, R, 40), as the legacy trainer predicted:
    SBP networks: `predict` (prototype networks blend head and prototype attention); DBP networks: mean of the full input and the 12 inputs
    with one map channel set to the training mean (test-time channel augmentation `ctta`)."""
    out = []
    net.eval()
    with torch.no_grad():
        for first in range(0, len(cube), batch):
            x = torch.tensor(cube[first:first + batch], dtype=torch.float32, device=device)       # (b, C, R, 40) shared by all members
            if recipe.family == "sbp_map":
                z = net.predict(x)
            else:
                xg = x[:, None].expand(-1, net.num_members, -1, -1, -1)
                z = net(xg)
                for channel in range(12):
                    masked = xg.clone()
                    masked[:, :, channel] = 0.0
                    z = z + net(masked)
                z = z / 13
            out.append(z.cpu().numpy())
    return np.concatenate(out)


def train_map_members(recipe: Recipe, windows: ds.MapWindows, device, seed0=0, num_members=NUM_MEMBERS, teacher_mmhg=None,
                      unlabelled: ds.MapWindows | None = None, log=print) -> TrainedMapNetwork:
    """Train the 12 members of a map network on `windows` (training rows).

    teacher_mmhg (N, 2): cross-length distillation targets of the rows (SBP "Distill" networks);  unlabelled: windows of other recordings for the
    mean teacher (DBP networks; the training windows themselves are always part of the pool, their labels are not used)."""
    t0 = time.time()
    G = num_members
    torch.manual_seed(int(seed0) * 7919 + G)
    constants = ds.fit_map_input_constants(windows.maps, windows.extra, recipe)
    cube, _, _ = ds.map_input_cube(windows, constants)
    say(f"[train {recipe.name}] inputs: maps {windows.maps.shape} -> network input cube {cube.shape} {cube.dtype} "
        f"(windows, channels, range bins, 40 frequency cells), device {device}")
    quality = None
    if recipe.learned_selector:                                           # label-free quality target of the learned bin selector
        band, _ = fe.selector_features(windows.maps, constants.selector_rows)
        snr = band[..., 4]                                                # cardiac SNR of the 17 rows
        quality = ((snr - snr.mean(1, keepdims=True)) / (snr.std(1, keepdims=True) + 1e-6)).astype(np.float32)
    train_set = ds.MapTrainingSet(cube, windows.table, recipe.lds_sigma, device, teacher_mmhg)
    sampler = ds.MemberBatchSampler(len(train_set), recipe.batch_size, recipe.steps, seed0, G)
    loader = DataLoader(train_set, batch_size=None, sampler=sampler, generator=torch.Generator())   # own generator: iter() must not touch the global torch RNG
    rng = sampler.generator
    net = build_map_network(recipe, G).to(device)
    quality_t = None if quality is None else torch.tensor(quality, device=device)

    # ---- mean teacher (DBP networks): EMA copy of the student, pool = training windows + unlabelled windows, partner = next window
    teacher = pool = pool_next = None
    if recipe.mean_teacher_weight:
        pool_parts, pool_sessions = [train_set.cube], [windows.table.frame.session.to_numpy().astype(str)]
        if unlabelled is not None:
            pool_parts.append(torch.tensor(ds.map_input_cube(unlabelled, constants)[0], dtype=torch.float32, device=device))
            pool_sessions.append(unlabelled.table.frame.session.to_numpy().astype(str))
        pool = torch.cat(pool_parts)
        pool_next = torch.tensor(ds.neighbour_index(np.concatenate(pool_sessions)), device=device)
        teacher = copy.deepcopy(net)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.train()
    groups = None
    if recipe.learned_selector:                                           # selector parameters learn 10x faster
        selector_ids = {id(p) for p in net.lsel.parameters()}
        groups = [{"params": [p for p in net.parameters() if id(p) not in selector_ids]},
                  {"params": list(net.lsel.parameters()), "lr": recipe.learning_rate * recipe.selector_lr_multiplier}]
    optimizer, scheduler = make_optimizer(net, recipe, groups)
    swa = SwaAverager(recipe.steps, recipe.swa_start_fraction, recipe.swa_every)
    bank = None
    if recipe.prototype_weight:
        bank = sbp_prototype.PrototypeBank(train_set.num_sessions, G, 128, train_set.session_target, device)
    tw = None if recipe.target_weights is None else tuple(recipe.target_weights)
    soft_label_sd = (dbp_cnn.DBP_TRAINING_RECIPE["dldl_soft_label_sd_mmhg"] / train_set.label_std).astype(np.float32)
    net.train()
    say(f"[train {recipe.name}] SWA from step {swa.start} every {swa.every}, then {recipe.batch_norm_refresh_batches} BatchNorm refresh batches")
    first_batch = first_loss = last_loss = None
    bar = training_bar(loader, recipe)
    for step, batch in bar:
        if first_batch is None:
            first_batch = batch
        bi = batch["index"]
        x, y, w, teacher_target = batch["x"], batch["target"], batch["lds"], None
        if recipe.distillation_weight:
            teacher_target = (batch["teacher"], batch["teacher_valid"])
        # --- augmentation, in the order of the legacy trainer
        if recipe.mixup_probability:                                                           # input mix-up with another person
            partner = sbp_cnn.draw_other_person_partners(bi, train_set.person, rng, len(train_set))
            pb = train_set[partner.cpu().numpy()]
            same = train_set.person[partner] == train_set.person[bi]
            partner_teacher = None if teacher_target is None else (pb["teacher"], pb["teacher_valid"])
            x, y, w, teacher_target = sbp_cnn.extrapolative_mixup(x, y, w, pb["x"], pb["target"], pb["lds"], same, recipe.mixup_probability,
                                                                   recipe.mixup_range, teacher_target, partner_teacher)
        if recipe.frequency_mask:
            x = sbp_cnn.frequency_mask(x, recipe.frequency_mask)
        if recipe.channel_mask:
            x = dbp_cnn.channel_mask(x, recipe.channel_mask)
        if recipe.transmitter_dropout:
            x = sbp_cnn.transmitter_dropout(x, recipe.transmitter_dropout)
        # --- forward and loss
        if recipe.family == "sbp_map":
            z = net.embed(x)
            prediction = net.head(z)
            loss = sbp_cnn.sbp_supervised_loss(prediction, y, w, recipe.ccc_weight, tw)
            if bank is not None:
                loss = loss + bank.loss(F.normalize(z, dim=-1), batch["session"], y, tw, recipe.prototype_weight)
            if teacher_target is not None:
                loss = loss + sbp_cnn.distillation_loss(prediction, teacher_target[0], teacher_target[1], recipe.distillation_weight, tw)
        else:
            prediction = net(x)
            elementwise = dbp_cnn.dldl_loss(net.last_logits, y, soft_label_sd) if recipe.dldl else F.huber_loss(prediction, y, reduction="none")
            loss = dbp_cnn.dbp_supervised_loss(elementwise, prediction, y, w, recipe.ccc_weight)
            if recipe.learned_selector:
                loss = loss + dbp_cnn.selector_quality_loss(net.last_h, quality_t[bi], recipe.selector_quality_weight)
            if teacher is not None:                                                            # consistency on unlabelled windows
                unlabelled_index = torch.tensor(rng.integers(0, len(pool), size=(recipe.batch_size, G)), device=device)
                with torch.no_grad():
                    teacher_prediction = teacher(pool[pool_next[unlabelled_index]])
                loss = loss + dbp_cnn.mean_teacher_loss(net(pool[unlabelled_index]), teacher_prediction, recipe.mean_teacher_weight, step,
                                                        recipe.steps)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if teacher is not None:
            dbp_cnn.update_mean_teacher(teacher, net, recipe.mean_teacher_ema)
        if step % LOSS_EVERY == 0 or step == recipe.steps - 1:                              # the only GPU sync of the logging
            last_loss = loss.item() / G
            first_loss = last_loss if first_loss is None else first_loss
            bar.set_postfix(loss=f"{last_loss:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
        swa.update(step, net)
    swa.load_into(net)
    net.train()                                                      # refresh the BatchNorm statistics of the averaged weights
    with torch.no_grad():
        for _ in progress(range(recipe.batch_norm_refresh_batches), desc="BatchNorm refresh", unit="batch", leave=False):
            net(train_set[sampler.draw()]["x"])
    net.eval()
    report_run(recipe, net, G, first_batch, first_loss, last_loss, time.time() - t0)
    result = TrainedMapNetwork(net, recipe, constants, train_set.label_mean, train_set.label_std, time.time() - t0)
    if recipe.prototype_weight:
        result.prototypes = sbp_prototype.final_prototypes(net, train_set.cube, train_set.session, train_set.num_sessions)
        result.session_labels = train_set.session_target
        net.prototypes, net.session_labels = result.prototypes, result.session_labels
    result.train_cube = cube
    return result


def map_predict_mmhg(trained: TrainedMapNetwork, windows: ds.MapWindows, device) -> np.ndarray:
    """(N, G, 2) mmHg predictions of both outputs for map windows."""
    cube, _, _ = ds.map_input_cube(windows, trained.constants)
    z = map_predict_z(trained.net, trained.recipe, cube, device)
    return z * trained.label_std + trained.label_mean


def map_embeddings(trained: TrainedMapNetwork, cube: np.ndarray, device, batch=256) -> np.ndarray:
    """Frozen window embeddings (N, G, D) float16 (input of the G1 ridge)."""
    out = []
    with torch.no_grad():
        for first in range(0, len(cube), batch):
            out.append(trained.net.embed(torch.tensor(cube[first:first + batch], dtype=torch.float32, device=device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def map_build_hp(recipe: Recipe) -> dict:
    """`hp` as stored in the deployed map checkpoints (`build_args[1]`): the recipe plus the entries the legacy builder added."""
    hp = recipe.legacy_hp()
    if recipe.family == "sbp_map" and recipe.distillation_weight:
        hp.update(kd=recipe.distillation_weight, _nch=12)
    if recipe.name == "dbp-subbin-augmented-cnn":
        hp["_nch"] = 12
    if recipe.learned_selector:
        hp.update(_o=recipe.crop_offset, _k=recipe.crop_length, _ns=17, _s0=4)
    return hp


def map_checkpoint(trained: TrainedMapNetwork, people, centre, who, seeds, gpu_name) -> dict:
    r = trained.recipe
    cfg = {"map": "se", "inorm": 1} if r.family == "sbp_map" else {"map": "cnn"}
    hp = map_build_hp(r)
    loc = ds.map_constants_to_loc(trained.constants, r)
    loc.update(ym=trained.label_mean, ys=trained.label_std)
    loc["hp"] = hp
    if trained.prototypes is not None:
        loc.update(Cf=trained.prototypes.cpu(), Ysess=trained.session_labels.cpu(), pa=0.5)
    shape = tuple(trained.train_cube.shape[1:])
    return dict(key=r.internal_name, kind="map", head=r.family == "sbp_map", target=r.target, col=0 if r.target == "sbp" else 1,
                k=r.shrink_k, cen=centre, G=trained.net.num_members, seeds=list(seeds),
                state={k: v.detach().cpu() for k, v in trained.net.state_dict().items()},
                build_args=[cfg, hp, trained.net.num_members, shape], build_kw={}, hp=hp, cfg=cfg, loc=loc, who=who, people=list(people),
                train_seconds=trained.seconds, gpu=gpu_name, version=VERSION)


# ====================================================================================================================== one network end to end
@dataclass
class Fit:
    checkpoint: dict
    check_table: pd.DataFrame          # in-sample check windows with the 12 member predictions p0..p11 (`_fit.csv`)
    embeddings: dict | None            # `_z.npz` content of the DBP map networks
    trained: object


def gpu_name(device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


def train_network(name: str, store: ds.FeatureStore, labels: pd.DataFrame, holdout=None, device=torch.device("cpu"), seed0=0,
                  num_members=NUM_MEMBERS, log=print, recipe_changes=None, with_check=True) -> Fit:
    """Train one network without the held-out person(s) (None = all people) and compute its in-sample check predictions.
    recipe_changes: optional {Recipe field: value} replacing fields of the recipe (`--demo` uses it for the short schedule).
    with_check=False skips the in-sample check rows and the embeddings (leave-two-out proxy networks: only their held-out predictions
    are used); the training itself is identical."""
    recipe = dataclasses.replace(RECIPES[name], **(recipe_changes or {}))
    sessions_all = [s for s in sorted(labels.index) if s in set(store.sessions())]
    people = ds.train_subjects(sorted(labels.loc[sessions_all].subject.unique()), holdout)
    sessions = [s for s in sessions_all if labels.loc[s].subject in people]
    centre = ds.centre_label(labels.loc[sessions], people, recipe.target)
    seeds = list(range(seed0, seed0 + num_members))
    log(f"{name}: {len(sessions)} sessions, {len(people)} people, centre {centre:.3f}")
    say(f"[train {name}] family {recipe.family}, target {recipe.target}, held out {holdout}, {num_members} members, seeds {seeds[0]}..{seeds[-1]}")
    if recipe.family == "beat":
        use_loops = recipe.loop_augmentation > 0 and store.has_loop_tokens(sessions)
        if recipe.loop_augmentation > 0 and not use_loops:
            log("WARNING: loop_features.py has not been run: no loop tokens, training WITHOUT the loop augmentation")
        windows = ds.build_beat_windows(store, labels, sessions, recipe.window_seconds, loops=use_loops)
        trained = train_beat_members(recipe, windows, device, seed0, num_members, log=log)
        checkpoint = beat_checkpoint(trained, people, centre, holdout or "__fit__", seeds, gpu_name(device))
        embeddings = table = None
        if not with_check:
            return Fit(checkpoint, None, None, trained)
        check = ds.build_beat_windows(store, labels, sessions, recipe.window_seconds, readings=ds.SBP_CHECK_READINGS, step_s=ds.CHECK_STEP_S)
        predictions = beat_predict(trained, check, device)                                    # (N, G) mmHg of the member's target
        say(f"[check predictions] {check.waveforms.shape[0]} in-sample windows -> {summary(predictions=predictions)} mmHg")
        table = check.table.frame[["base_session", "subject", "start", "go"]].rename(columns={"base_session": "session"})
    else:
        windows = ds.build_training_map_windows(store, labels, sessions, recipe)
        teacher_mmhg = None
        if recipe.distillation_weight:
            teacher_mmhg = distillation_teacher_targets(recipe, windows, holdout, device, seed0, num_members, log)
        pool = ds.build_unlabelled_pool(store, recipe, set(([] if holdout is None else ([holdout] if isinstance(holdout, str) else holdout))))
        if recipe.mean_teacher_weight and pool is None:
            log("WARNING: no unlabelled trial recordings (`trial_*.npz`) found: the mean-teacher pool holds the training windows only")
        trained = train_map_members(recipe, windows, device, seed0, num_members, teacher_mmhg, pool, log)
        if not with_check:
            return Fit(map_checkpoint(trained, people, centre, holdout or "__fit__", seeds, gpu_name(device)), None, None, trained)
        check = ds.build_check_map_windows(store, labels, sessions, recipe)
        mmhg = map_predict_mmhg(trained, check, device)
        predictions = mmhg[:, :, 0 if recipe.target == "sbp" else 1]
        say(f"[check predictions] {len(check.table)} in-sample windows -> {summary(both_outputs=mmhg, predictions=predictions)} mmHg")
        frame = check.table.frame
        table = frame[["base_session", "start", "go"]].rename(columns={"base_session": "session"})
        checkpoint = map_checkpoint(trained, people, centre, holdout or "__fit__", seeds, gpu_name(device))
        embeddings = None
        if recipe.family == "dbp_map":
            n_standard = int(sum(len(store.starts(s, 0)) for s in sessions))                  # standard training rows come first
            check_cube, _, _ = ds.map_input_cube(check, trained.constants)
            standard = windows.table.frame.iloc[:n_standard]
            embeddings = dict(z_tr=map_embeddings(trained, trained.train_cube[:n_standard], device),
                              z_te=map_embeddings(trained, check_cube, device),
                              ytr=standard[["sbp", "dbp"]].to_numpy(np.float32), subj_tr=standard.subject.to_numpy().astype(str),
                              ym=trained.label_mean, ys=trained.label_std, go_te=frame.go.to_numpy(), start_te=frame.start.to_numpy(),
                              session_te=frame.base_session.to_numpy().astype(str))
    table = table.reset_index(drop=True).assign(**{f"p{seed}": predictions[:, j] for j, seed in enumerate(seeds)})
    return Fit(checkpoint, table, embeddings, trained)


def distillation_teacher_targets(recipe: Recipe, windows: ds.MapWindows, holdout, device, seed0, num_members, log) -> np.ndarray:
    """Teacher of the cross-length distillation: the SAME network recipe (without distillation) trained on the 30-s maps of the training
    people; its in-sample prediction (mean over the 12 members, mmHg) averaged over the 30-s windows that contain a window is the target."""
    frame = windows.table.frame
    maps30, table30 = ds.thirty_second_maps(windows.maps, frame.start.to_numpy(), frame)
    teacher_recipe = Recipe(**{**recipe.__dict__, "distillation_weight": 0.0})
    teacher_windows = ds.MapWindows(ds.WindowTable(table30), maps30, None)
    log("  teacher on 30-s maps:")
    teacher = train_map_members(teacher_recipe, teacher_windows, device, seed0, num_members, log=log)
    prediction = map_predict_mmhg(teacher, teacher_windows, device).mean(1)                    # (n30, 2) mean over the 12 members
    held = set(() if holdout is None else ([holdout] if isinstance(holdout, str) else holdout))
    return ds.distillation_targets(frame, table30, prediction, held)


def save_fit(fit: Fit, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    name = fit.checkpoint["key"]
    torch.save(fit.checkpoint, out_dir / f"{name}.pt")
    if fit.check_table is not None:
        fit.check_table.to_csv(out_dir / f"{name}_fit.csv", index=False)
    if fit.embeddings is not None:
        np.savez(out_dir / f"{name}_z.npz", **fit.embeddings)
        describe(f"[save {name}] embeddings", fit.embeddings)
    size_mib = (out_dir / f"{name}.pt").stat().st_size / 2 ** 20
    say(f"[save {name}] checkpoint {out_dir / f'{name}.pt'} ({size_mib:.1f} MiB), check table "
        + ("skipped" if fit.check_table is None else f"{tuple(fit.check_table.shape)} -> {name}_fit.csv"))
    return out_dir / f"{name}.pt"


# ====================================================================================================================== leave-one-person-out
# Legacy method (`final_v8.py`: `ridge_g1`, `choose_a3`, `onefold`; `newn4/autow.py`, `newn15/ridge15.py`, `newloss/lopo_rbn.py` with RB_PAIR),
# reproduced here without shortcuts.  For the held-out person o (outer fold):
#   * the nine networks are trained on the other 14 people (`train_fold`); they predict o's windows.
#   * the read-outs of the fold are fitted ONLY on the 14 training people, from predictions that saw neither o nor the person they predict:
#       - G1 ridge (3 DBP map networks): standardised in-sample embeddings of the 14 people (taken from the fold's networks) -> ridge towards
#         t = (1 - a) y + a m*, where m* needs the beat member's prediction b_i of person i made by the leave-two-out model without {o, i}
#         (`ensemble.fit_g1_ridge`: alpha and lambda by an inner leave-one-person-out over the 14 people on the PRODUCT error);
#       - A3 weights (two SBP map networks): the simplex grid point with the lowest mean over the 14 people i of the product error of the
#         leave-two-out proxy models without {o, i} (`ensemble.choose_a3_weights`).
#   * the leave-two-out ("pair") models are trained on the remaining 13 people, once per unordered pair {a, b} and proxy network
#     (`config.LOPO_PROXIES`), and predict both a and b (`train_pair_batch`).
#   * the held-out person's measurements of 10 / 20 / 30 s are predicted with the deployed code path (`ensemble.run_networks`, per-measurement
#     slices of one 5-minute feature set) using the fold's networks and read-outs (`predict_held_out`).
# Folder layout of a run (`--lopo-out`, default outputs/lopo):
#   folds/<person>/    nine checkpoints, _fit.csv, _z.npz, oof_<proxy>.npz (the fold's own predictions of the proxy networks), readouts, DONE
#   pairs/<proxy>/<a>__<b>.npz   held-out predictions of the leave-two-out model without a and b (who, go, start, y, p (N, G))
#   inner_*.csv, lopo_oof/l30_*.csv, lopo_*.csv   tables in the formats of the stored legacy files
DEFAULT_LOPO = settings.path_of("lopo")
DEFAULT_MEMBER_LOPO = ROOT / "data" / "reference_predictions" / "member_lopo"
PROXY_TARGET = {"PSxi_sbp": "sbp", "XSxi_sbp": "sbp", "RBNdm_dbp": "dbp"}
PROXY_FILE = {"PSxi_sbp": "inner_PSxip_sbp.csv", "XSxi_sbp": "inner_XSxip_sbp.csv", "RBNdm_dbp": "inner_RBNdmp_dbp.csv"}
OOF_FILE = {"PSxi_sbp": "l30_PSxi_sbp.csv", "XSxi_sbp": "l30_XSxi_sbp.csv", "RBNdm_dbp": "l30_RBNdm_dbp.csv"}


def _proxy_spec(tag):
    return next((name, changes) for key, name, changes in LOPO_PROXIES if key == tag)


def _person_sessions(labels, store, people):
    available = set(store.sessions())
    return [s for s in sorted(labels.index) if labels.loc[s].subject in people and s in available]


def _atomic_savez(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez(temporary, **arrays)
    os.replace(temporary, path)


def proxy_predictions(trained, tag, store, labels, people, device) -> dict:
    """Held-out predictions of a proxy network for the 10-s windows (start a multiple of 10 s) of `people`:
    dict(who (N,), go (N,), start (N,), y (N,) mmHg label of the network's target, p (N, G) mmHg).  SBP map proxies: readings
    `LOPO_SBP_READINGS`; the DBP beat proxy: `LOPO_BEAT_READINGS` (no chest-candidate averaging, as the legacy leave-two-out files)."""
    recipe = trained.recipe
    sessions = _person_sessions(labels, store, set(people))
    if recipe.family == "beat":
        windows = ds.build_beat_windows(store, labels, sessions, recipe.window_seconds, readings=LOPO_BEAT_READINGS, step_s=ds.CHECK_STEP_S)
        p = beat_predict(trained, windows, device)
    else:
        windows = ds.build_map_windows(store, labels, sessions, recipe, readings=LOPO_SBP_READINGS, step_s=ds.CHECK_STEP_S, tag_readings=True)
        p = map_predict_mmhg(trained, windows, device)[:, :, 0 if recipe.target == "sbp" else 1]
    frame = windows.table.frame
    return dict(who=frame.subject.to_numpy().astype(str), go=frame.go.to_numpy(), start=frame.start.to_numpy(float),
                y=frame[recipe.target].to_numpy(float), p=np.asarray(p, np.float32))


def _peak_mib(device) -> float:
    """Largest GPU memory this process has reserved so far (MiB; 0 on the CPU)."""
    return torch.cuda.max_memory_reserved(device) / 2 ** 20 if device.type == "cuda" else 0.0


def _release_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train_fold(held_out_person, data_root, n_seeds=NUM_MEMBERS, device="cpu", features=None, out_dir=None, log=echo):
    """Outer fold of `held_out_person`: the nine networks on the other 14 people (12 seeds each) saved to `<out_dir>/folds/<person>/`, plus
    the fold's own predictions of the three proxy networks (`oof_<proxy>.npz`; XSxi = the SBP map CNN without distillation is trained in
    addition).  Resumable network by network; returns the fold folder.  Timing of every network: `timing.csv`."""
    fold_dir = Path(out_dir or DEFAULT_LOPO) / "folds" / held_out_person
    fold_dir.mkdir(parents=True, exist_ok=True)
    if (fold_dir / "DONE").exists():
        return fold_dir
    store, labels = ds.FeatureStore(features or DEFAULT_FEATURES), ds.read_labels(data_root)
    dev = resolve_device(str(device))
    jobs = [(name, RECIPES[name].internal_name, None) for name in TRAINING_ORDER] + [("sbp-map-cnn-distill", "XSxi_sbp", {"distillation_weight": 0.0})]
    for name, internal, changes in progress(jobs, desc=f"fold {held_out_person}", unit="network"):
        done = (fold_dir / "oof_XSxi_sbp.npz") if changes else (fold_dir / f"{internal}.pt")
        if done.exists():
            continue
        t0 = time.time()
        fit = train_network(name, store, labels, held_out_person, dev, 0, n_seeds, log=lambda s: None, recipe_changes=changes,
                            with_check=RECIPES[name].family == "dbp_map" and not changes)             # only the DBP map networks need check rows (G1 embeddings)
        if internal in PROXY_TARGET:                                                       # the fold's own out-of-fold predictions
            pred = proxy_predictions(fit.trained, internal, store, labels, [held_out_person], dev)
            training_people = ds.train_subjects(sorted(labels.subject.unique()), held_out_person)
            pred["cen"] = np.float64(ds.centre_label(labels, training_people, PROXY_TARGET[internal]))      # mean label of the 14 people
            _atomic_savez(fold_dir / f"oof_{internal}.npz", **pred)
        if not changes:
            save_fit(fit, fold_dir)
        seconds = time.time() - t0
        with open(fold_dir / "timing.csv", "a") as f:
            f.write(f"{internal},{seconds:.1f},{fit.trained.seconds:.1f},{gpu_name(dev)}\n")
        log(f"[fold {held_out_person}] {internal}: {seconds:.0f} s (training {fit.trained.seconds:.0f} s) on {gpu_name(dev)}, GPU memory peak {_peak_mib(dev):.0f} MiB")
        del fit
        _release_gpu()
    (fold_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    return fold_dir


def pair_list(people):
    """All unordered pairs {a, b} of `people` in the order of `ALL_PEOPLE`."""
    order = [p for p in ALL_PEOPLE if p in people]
    return [(a, b) for i, a in enumerate(order) for b in order[i + 1:]]


def train_proxy(excluded, predicted, tag, data_root, n_seeds=NUM_MEMBERS, device="cpu", features=None, out_dir=None, store=None, labels=None, log=echo):
    """Proxy network `tag` (`config.LOPO_PROXIES`) trained WITHOUT the people `excluded` (same recipe and seeds as the outer folds); it predicts the
    windows of the people `predicted` -> `pairs/<tag>/<predicted joined by __>.npz`.  Skips a finished file.
    leave-two-out (LOPO): excluded = predicted = [a, b].   split: excluded = test people + [i], predicted = [i]."""
    path = Path(out_dir or DEFAULT_LOPO) / "pairs" / tag / ("__".join(predicted) + ".npz")
    if path.exists():
        return path
    store = store or ds.FeatureStore(features or DEFAULT_FEATURES)
    labels = labels if labels is not None else ds.read_labels(data_root)
    dev = resolve_device(str(device))
    name, changes = _proxy_spec(tag)
    t0 = time.time()
    fit = train_network(name, store, labels, list(excluded), dev, 0, n_seeds, log=lambda s: None, recipe_changes=changes or None, with_check=False)
    _atomic_savez(path, **proxy_predictions(fit.trained, tag, store, labels, list(predicted), dev))
    log(f"[proxy {tag}] without {', '.join(excluded)}: {time.time() - t0:.0f} s (training {fit.trained.seconds:.0f} s) on {gpu_name(dev)}, GPU memory peak {_peak_mib(dev):.0f} MiB")
    del fit
    _release_gpu()
    return path


def train_pair(a, b, tag, data_root, n_seeds=NUM_MEMBERS, device="cpu", features=None, out_dir=None, store=None, labels=None, log=echo):
    """Leave-two-out proxy network `tag`: trained on the 13 people without a and b, predicts both (`pairs/<tag>/<a>__<b>.npz`)."""
    return train_proxy([a, b], [a, b], tag, data_root, n_seeds, device, features, out_dir, store, labels, log)


def train_pair_batch(tag, data_root, people=None, part=(0, 1), n_seeds=NUM_MEMBERS, device="cpu", features=None, out_dir=None, log=echo):
    """Pairs `part[0]`, `part[0] + part[1]`, ... of the pairs that contain at least one of `people` (default all 105 pairs of the 15 people)
    for the proxy network `tag`; one process runs many pairs (the feature files stay open).  Resumable pair by pair."""
    people = list(people or ALL_PEOPLE)
    pairs = [(a, b) for a, b in pair_list(ALL_PEOPLE) if a in people or b in people][part[0]::part[1]]
    store, labels = ds.FeatureStore(features or DEFAULT_FEATURES), ds.read_labels(data_root)
    store.cache_blocks = True                                       # the same 15 sessions are used by every pair (about 1 GB of beat blocks)
    for a, b in progress(pairs, desc=f"pairs {tag}", unit="pair"):
        train_pair(a, b, tag, data_root, n_seeds, device, features, out_dir, store, labels, log)


# ---------------------------------------------------------------------------------------------------------------- nested read-outs
def inner_table(lopo_dir, tag, outer=None) -> pd.DataFrame:
    """All finished proxy files of `tag` as one table in the format of the stored `inner_*.csv` (columns who, other, go, seed, rseed, start, p, y:
    the model trained without {who, other} predicts `who`).  A file named `<a>__<b>` (leave-two-out) gives other = the second person; a file
    named `<i>` (split: the model without the test people and i) gives other = `outer` (the key of the fold, e.g. SPLIT_KEY)."""
    frames = []
    for path in sorted((Path(lopo_dir) / "pairs" / tag).glob("*.npz")):
        if ".tmp" in path.name:
            continue
        names = path.stem.split("__")
        z = np.load(path)
        n, G = z["p"].shape
        who = z["who"].astype(str)
        seed = np.tile(np.arange(G), n)
        other = np.where(who == names[0], names[1], names[0]) if len(names) == 2 else np.full(len(who), outer)
        frames.append(pd.DataFrame(dict(who=np.repeat(who, G), other=np.repeat(other, G), go=np.repeat(z["go"], G), seed=seed,
                                        rseed=seed, start=np.repeat(z["start"], G), p=z["p"].reshape(-1).astype(np.float64), y=np.repeat(z["y"], G))))
    return pd.concat(frames, ignore_index=True)


def beat_pair_predictions(inner_beat: pd.DataFrame, outer: str) -> dict:
    """Ridge target inputs of the outer fold `outer` (legacy `RBNDM_PAIR` lookup): person i -> the beat proxy trained without {outer, i}
    predicts i; mean over seeds, readings -1 / 0 / +1 and windows."""
    chosen = inner_beat[(inner_beat.other == outer) & inner_beat.go.isin(LOPO_BEAT_READINGS[1:])]
    return chosen.groupby("who").p.mean().to_dict()


def load_embedding_blocks(directory) -> dict:
    """The three DBP map networks' `<block>_z.npz` of a folder -> dict(z_tr (N, G, 1088) float16 embeddings of the training rows, subjects (N,),
    labels (P,) DBP label of each person in `np.unique(subjects)` order, z_te (N_te, G, 1088) embeddings of the check rows, dims (3,), check =
    the npz of the first block (go_te, start_te, session_te))."""
    blocks = [np.load(Path(directory) / f"{b}_z.npz", allow_pickle=True) for b in G1_RIDGE_BLOCKS]
    for other in blocks[1:]:
        assert np.array_equal(blocks[0]["subj_tr"], other["subj_tr"]), "the blocks were trained on different rows"
    subjects = blocks[0]["subj_tr"].astype(str)
    people = np.unique(subjects)
    labels = np.array([float(blocks[0]["ytr"][subjects == p, 1][0]) for p in people])
    return dict(z_tr=np.concatenate([b["z_tr"] for b in blocks], -1), subjects=subjects, labels=labels,
                z_te=np.concatenate([b["z_te"] for b in blocks], -1), dims=np.array([b["z_tr"].shape[-1] for b in blocks]), check=blocks[0])


def fit_fold_g1(fold_dir, outer, inner_beat, held_out=None) -> dict:
    """G1 ridge of the outer fold: embeddings of the fold's networks (the training people), beat targets from the leave-two-out beat proxies.
    held_out: the people the fold's networks did not see (default [outer]; split: the test people)."""
    held_out = [outer] if held_out is None else list(held_out)
    block = load_embedding_blocks(fold_dir)
    z, subjects, labels = block["z_tr"], block["subjects"], block["labels"]
    people = np.unique(subjects)
    assert not set(held_out) & set(people) and len(people) == len(ALL_PEOPLE) - len(held_out), f"fold {outer}: unexpected training people {people}"
    beat = beat_pair_predictions(inner_beat, outer)
    missing = [p for p in people if p not in beat]
    assert not missing, f"leave-two-out beat predictions missing for {missing} (fold {outer})"
    return ensemble.fit_g1_ridge(z, subjects, labels, np.array([beat[p] for p in people]), float(labels.mean()))


def _columns(frame: pd.DataFrame) -> dict:
    return {c: frame[c].to_numpy() for c in ("who", "go", "seed", "start", "p", "y")}


def fit_fold_a3(inner_sbp: dict, outer, duration_s, n_seeds=NUM_MEMBERS):
    """A3 weights of the outer fold `outer` for one branch from the leave-two-out SBP map proxies (legacy `newn4/autow.choose`, readings as
    the deployed branch).  inner_sbp: proxy tag -> `inner_table`.  Returns (weights (2,), inner criterion)."""
    tags = LOPO_A3_PROXY[duration_s]
    readings = LOPO_SBP_READINGS
    own = {tag: inner_sbp[tag][inner_sbp[tag].other == outer] for tag in tags}
    label = own[tags[0]].groupby("who").y.first().to_dict()
    predictions, labels, centres, persons = [], [], [], []
    for person in sorted(label):
        measured = [evaluate.measurement_predictions({**_columns(own[tag][own[tag].who == person]), "cen": np.zeros(int((own[tag].who == person).sum()))},
                    duration_s, readings, n_seeds) for tag in tags]
        assert all(np.array_equal(m[1], measured[0][1]) for m in measured)
        predictions.append(np.stack([m[2] for m in measured], 1))
        labels.append(measured[0][3])
        centres.append(np.full(len(measured[0][3]), np.mean([v for q, v in label.items() if q != person])))     # mean label of the 13 others
        persons.append(measured[0][0])
    w, criterion, _ = ensemble.choose_a3_weights(np.concatenate(predictions), np.concatenate(labels), np.concatenate(centres), np.concatenate(persons),
                                                 duration_s=duration_s)
    return w, criterion


def fit_fold_readouts(fold_dir, outer, lopo_dir, n_seeds=NUM_MEMBERS, log=echo, held_out=None):
    """Nested read-outs of one outer fold from the proxy files of `lopo_dir`; written into the fold folder (`write_readouts`).
    held_out: people unseen by the fold's networks (default [outer]; split: the test people, `outer` = SPLIT_KEY)."""
    inner_beat = inner_table(lopo_dir, "RBNdm_dbp", outer)
    t0 = time.time()
    g1 = fit_fold_g1(fold_dir, outer, inner_beat, held_out)
    sbp_tags = sorted({tag for tags in LOPO_A3_PROXY.values() for tag in tags})
    inner_sbp = {tag: inner_table(lopo_dir, tag, outer) for tag in sbp_tags}
    a3 = {}
    for duration in ensemble.DURATIONS_S:
        weights, criterion = fit_fold_a3(inner_sbp, outer, duration, n_seeds)
        a3[duration] = dict(members=list(A3_MEMBERS[duration]), weights=[float(x) for x in weights], mean_abs_error_in_sample=criterion)
    write_readouts(fold_dir, g1, a3)
    log(f"[fold {outer}] G1 alpha {g1['alpha']} lambda {sorted(set(g1['lam'].tolist()))}, A3 weights "
        + ", ".join(f"{d} s {a3[d]['weights']}" for d in a3) + f" ({time.time() - t0:.0f} s)")
    return g1, a3


# ---------------------------------------------------------------------------------------------------------------- stored read-out files
def _encode(value):
    """numpy array -> {"dtype", "shape", "data"} (stats.json encoding, read back by `ensemble.decode_array`)."""
    if isinstance(value, (np.ndarray, torch.Tensor)):
        value = np.asarray(value.cpu().numpy() if isinstance(value, torch.Tensor) else value)
        return {"dtype": str(value.dtype), "shape": list(value.shape), "data": value.reshape(-1).tolist()}
    if isinstance(value, (tuple, list)):
        return list(value)
    return value.item() if isinstance(value, (np.floating, np.integer)) else value


def build_stats(models_dir, g1, a3) -> dict:
    """`stats.json` of a folder of checkpoints (same content as `weights/stats.json`): centre, per-network label statistics, map input
    constants (cut out of the checkpoints' `loc`), A3 members / weights per branch, G1 summary.  Inference reads no labels."""
    checkpoints = {recipe.internal_name: torch.load(Path(models_dir) / f"{recipe.internal_name}.pt", map_location="cpu", weights_only=False)
                   for recipe in RECIPES.values()}
    centre, members, map_input = {}, {}, {}
    for name, ckpt in checkpoints.items():
        recipe = recipe_by_internal_name(name)
        centre.setdefault(recipe.target, float(ckpt["cen"]))
        assert abs(centre[recipe.target] - float(ckpt["cen"])) < 1e-9, f"{name}: centre differs from the other networks of {recipe.target}"
        members[name] = dict(centre=float(ckpt["cen"]), label_mean=np.asarray(ckpt["loc"]["ym"], np.float64).tolist(),
                             label_std=np.asarray(ckpt["loc"]["ys"], np.float64).tolist(), output_column=int(ckpt["col"]),
                             seeds=[int(s) for s in ckpt["seeds"]], target=recipe.target)
        if recipe.family != "beat":
            constants = fe.MapInputConstants.from_checkpoint_loc(ckpt["loc"])
            map_input[name] = {f.name: _encode(getattr(constants, f.name)) for f in dataclasses.fields(constants)}
    people = sorted(checkpoints["RBNdm_dbp"]["people"])
    g1_entry = dict(alpha=float(g1["alpha"]), lam=[float(x) for x in g1["lam"]], centre=float(g1["centre"]), blocks=list(G1_RIDGE_BLOCKS),
                    dims=[int(d) for d in g1["dims"]], arrays_file="G1_ridge.npz")
    return dict(version=VERSION, centre=centre, training_people=people, members=members, map_input=map_input,
                a3={str(d): v for d, v in a3.items()}, g1=g1_entry)


def write_readouts(models_dir, g1, a3, beat_source="leave-two-out"):
    """Write `G1_ridge.npz` (arrays and fit diagnostics, same keys as `weights/G1_ridge.npz`), `G1_ridge_fit.csv` (G1 output on the check rows),
    `stats.json` and `choices.json` (A3 weights) into `models_dir`, next to the checkpoints; `predict.py --weights-dir` and
    `ensemble.load_ensemble` read them."""
    models_dir = Path(models_dir)
    block = load_embedding_blocks(models_dir)
    g1 = dict(g1, dims=block["dims"])
    np.savez(models_dir / "G1_ridge.npz", mu=g1["mu"], sd=g1["sd"], w=g1["w"], b=g1["b"], alpha=g1["alpha"], alpha_index=g1["alpha_index"], lam=g1["lam"],
             crit=g1["crit"], people=g1["people"], cen=g1["centre"], dims=block["dims"], alphas=g1["alphas"], lams=g1["lams"], bb=g1["beat_oof"],
             mstar=g1["m_star"], y=g1["labels"], blocks=np.array(G1_RIDGE_BLOCKS), beat_oof_source=beat_source, version=VERSION)
    p = ensemble.g1_apply(dict(mu=g1["mu"], sd=g1["sd"], w=g1["w"], b=g1["b"]), block["z_te"])
    check = block["check"]
    pd.DataFrame(dict(go=check["go_te"], start=check["start_te"], session=check["session_te"], **{f"p{g}": p[:, g] for g in range(p.shape[1])})
                 ).to_csv(models_dir / "G1_ridge_fit.csv", index=False)
    with open(models_dir / "stats.json", "w") as f:
        json.dump(build_stats(models_dir, g1, a3), f)
    with open(models_dir / "choices.json", "w") as f:
        json.dump({f"a3_{d}": dict(members=v["members"], w=v["weights"], crit=v["mean_abs_error_in_sample"]) for d, v in a3.items()}
                  | dict(g1=dict(alpha=float(g1["alpha"]), lam=[float(x) for x in g1["lam"]]), beat_source=beat_source), f, indent=1)


def member_oof_table(lopo_dir, tag, people=None) -> pd.DataFrame:
    """Out-of-fold predictions of proxy `tag` of the finished outer folds in the format of the stored `l30_*` member files (who, go, seed, rseed,
    start, p, y, cen, k = 1; cen = mean label of the 14 training people of the fold)."""
    frames = []
    for person in people or ALL_PEOPLE:
        path = Path(lopo_dir) / "folds" / person / f"oof_{tag}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        n, G = z["p"].shape
        seed = np.tile(np.arange(G), n)
        frames.append(pd.DataFrame(dict(who=person, go=np.repeat(z["go"], G), seed=seed, rseed=seed, start=np.repeat(z["start"], G),
                                        p=z["p"].reshape(-1).astype(np.float64), y=np.repeat(z["y"], G), cen=float(z["cen"]), k=1.0)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fit_readouts(models_dir=DEFAULT_OUT, lopo_dir=DEFAULT_MEMBER_LOPO, log=echo):
    """`--readouts`: the deployed read-outs of networks trained on all 15 people (legacy `final_v8.ridge` and `choose`).

    G1 ridge: in-sample embeddings `<models_dir>/<block>_z.npz` of the 15 people; the beat target of person i is the beat network's
    OUT-OF-FOLD prediction (`<lopo_dir>/l30_RBNdm_dbp.csv`: model without i; mean over seeds, readings -1 / 0 / +1, windows); alpha / lambda by
    leave-one-person-out over the 15 people.  A3 weights (10 / 20 / 30 s): `<lopo_dir>/l30_XSxi[Q]_sbp.csv`, `l30_PSxi[Q]_sbp.csv`
    (out-of-fold predictions of the two SBP map networks, file name with `Q` = 5 readings for 10 s when it exists), simplex grid search.
    Default `lopo_dir` = the stored legacy predictions; `outputs/lopo/lopo_oof` after `evaluate.py --lopo`.  Writes `G1_ridge.npz`,
    `G1_ridge_fit.csv`, `stats.json`, `choices.json` into `models_dir`."""
    models_dir, lopo_dir = Path(models_dir), Path(lopo_dir)
    block = load_embedding_blocks(models_dir)
    z, subjects, labels = block["z_tr"], block["subjects"], block["labels"]
    people = np.unique(subjects)
    columns = evaluate.read_csv_columns(lopo_dir / "l30_RBNdm_dbp.csv")
    keep = np.isin(columns["go"], LOPO_BEAT_READINGS[1:] + (0,))
    beat = np.array([columns["p"][keep & (columns["who"] == p)].mean() for p in people])
    t0 = time.time()
    g1 = ensemble.fit_g1_ridge(z, subjects, labels, beat, float(labels.mean()))
    log(f"[readouts] G1 ridge over {len(people)} people: alpha {g1['alpha']}, lambda per seed {sorted(set(g1['lam'].tolist()))}, "
        f"inner product MAE {g1['crit'][:, g1['alpha_index']].min(1).mean():.3f} ({time.time() - t0:.0f} s)")
    a3 = {}
    for duration in ensemble.DURATIONS_S:
        per_member = []
        readings = ensemble.READINGS_SBP_MAPS_20S_30S
        for tag in LOPO_A3_PROXY[duration]:
            base = tag.replace("_sbp", "")
            five = duration == 10 and (lopo_dir / f"l30_{base}Q_sbp.csv").exists()                      # stored files: 10 s with 5 readings
            readings = ensemble.READINGS_SBP_10S if five else readings
            path = lopo_dir / (f"l30_{base}Q_sbp.csv" if five else f"l30_{base}_sbp.csv")
            per_member.append(evaluate.measurement_predictions(evaluate.read_csv_columns(path), duration, readings))
        who, y, cen = per_member[0][0], per_member[0][3], per_member[0][4]
        assert all(np.array_equal(m[0], who) and np.array_equal(m[1], per_member[0][1]) for m in per_member)
        weights, criterion, _ = ensemble.choose_a3_weights(np.stack([m[2] for m in per_member], 1), y, cen, who, duration_s=duration)
        a3[duration] = dict(members=list(A3_MEMBERS[duration]), weights=[float(x) for x in weights], mean_abs_error_in_sample=criterion)
        log(f"[readouts] A3 {duration} s: weights {a3[duration]['weights']}, criterion {criterion:.4f}")
    write_readouts(models_dir, g1, a3, beat_source=str(lopo_dir))
    log(f"[readouts] wrote G1_ridge.npz, G1_ridge_fit.csv, stats.json, choices.json to {models_dir}")
    return g1, a3


# ---------------------------------------------------------------------------------------------------------------- prediction of the held-out person
def predict_held_out(fold, held_out_person, data_root, durations=(10, 20, 30), device="cpu", features=None, with_heads=False):
    """Measurements of the held-out person with the fold's networks and read-outs (`fold` = folder written by `train_fold` +
    `fit_fold_readouts`).  One run of `ensemble.run_networks` on the 30 windows of the 5-minute step (twice: 10-s branch, and 20 / 30-s branch);
    measurement m of length L takes the 10-s windows m L/10 ... and the beat windows of the branch (`durations:` of config.yaml: `windows_10s`,
    `beat_windows`; 20-s token windows start at the same times); the product of `ensemble.py` is evaluated per seed (the seed mean is the reported
    prediction, the two halves of the seeds give `q_half_a / q_half_b`).
    with_heads: also run the own heads of the DBP map networks (per-model report).
    Returns a list of dict(target, duration_s, subject, start_s, y, q, q_half_a, q_half_b, cen, n_seeds, members {name: value},
    components {name: (G,) value of every member seed}: A3, sbp_beat, the SBP map networks | g1, dbp_beat, head_<DBP map network>)."""
    members = ensemble.load_ensemble(fold)
    store, labels = ds.FeatureStore(features or DEFAULT_FEATURES), ds.read_labels(data_root)
    rows = []
    sessions = _person_sessions(labels, store, {held_out_person})
    for session in sessions:
        feature_set = ds.store_features(store, session)
        say(f"[predict {held_out_person}] recording {session}: {len(feature_set['start'])} available 10-s windows")
        if not len(feature_set["start"]):
            continue
        sbp_readings = tuple(go for go in ensemble.READINGS_SBP_10S if go in feature_set["sbp"])
        raw = {10: ensemble.run_networks(feature_set, 10, members, str(device), sbp_map_readings=sbp_readings, with_heads=with_heads)}
        if any(d > 10 for d in durations):
            raw[20] = ensemble.run_networks(feature_set, 20, members, str(device))
        label = labels.loc[session]
        starts = np.asarray(feature_set["start"], float)
        for duration in durations:
            cfg = settings.duration(duration)
            names, _ = ensemble.a3_weights(members, duration)
            base = raw[10 if cfg["beat_window_s"] == 10 else 20]
            n10 = cfg["windows_10s"]
            # Only score complete, contiguous measurements inside this recording.
            for first in range(0, len(starts) - n10 + 1, n10):
                w10 = np.arange(first, first + n10)
                if not np.allclose(starts[w10], starts[first] + 10 * np.arange(n10)):
                    continue
                wbeat = np.arange(first, first + cfg["beat_windows"])
                if len(wbeat) != cfg["beat_windows"]:
                    continue
                start_s = float(starts[first])
                part = {n: base[n][:, w10] for n in names}
                part.update(g1=base["g1"][:, w10], dbp_beat=base["dbp_beat"][w10], sbp_beat=base["sbp_beat"][:, wbeat])
                by_seed = ensemble.member_values_by_seed(part, duration, members)
                product = ensemble.combine_products(part, duration, members)
                for target, first_part, second, shrink, share in (("sbp", "A3", "sbp_beat", ensemble.SBP_SHRINK[duration], ensemble.SBP_MAP_SHARE[duration]),
                                                                   ("dbp", "g1", "dbp_beat", ensemble.DBP_SHRINK[duration], ensemble.DBP_RIDGE_SHARE[duration])):
                    centre = members.centre[target]
                    q = centre + shrink * (share * by_seed[first_part] + (1 - share) * by_seed[second] - centre)
                    assert abs(q.mean() - product[target]) < 1e-6, (target, q.mean(), product[target])
                    if target == "sbp":
                        parts = {name: np.asarray(raw[10][name][:, w10]).mean((0, 1))
                                 for name in ("XSxikdO_sbp", "PSxikdO_sbp", "PSxi_sbp")}
                        parts["standalone_RBSt_Laug_sbp"] = raw[10]["standalone_RBSt_Laug_sbp"][:, w10].mean((0, 1))
                        if "standalone_RBS20t_sbp" in base:
                            parts["standalone_RBS20t_sbp"] = base["standalone_RBS20t_sbp"][:, wbeat].mean((0, 1))
                    else:
                        parts = {name.removeprefix("head_"): np.median(raw[10][name][:, w10], 0).mean(0)
                                 for name in raw[10] if name.startswith("head_")}
                    components = {first_part: by_seed[first_part], second: by_seed[second], **parts}
                    half = len(q) // 2
                    rows.append(dict(target=target, duration_s=duration, subject=held_out_person, recording=session,
                                     position=session.rsplit("__", 1)[-1] if "__" in session else "single", start_s=start_s, y=float(label[target]),
                                     q=float(q.mean()), q_half_a=float(q[:half].mean()) if half else float("nan"),
                                     q_half_b=float(q[half:].mean()) if half else float("nan"), cen=float(centre), n_seeds=len(q),
                                     members={("G1" if first_part == "g1" else first_part): float(by_seed[first_part].mean()), second: float(by_seed[second].mean())},
                                     components=components))
    return rows


def held_out_rows(fold_of, people, cache_dir, prefix, data_root=None, durations=(10, 20, 30), device="cpu", features=None):
    """`predict_held_out(..., with_heads=True)` rows of `people`, each person from the folder `fold_of[person]`.  The rows of a person are kept in
    `<cache_dir>/<prefix><person>.json` (delete the file to recompute): the report is then recomputed without running a network."""
    rows = []
    store = ds.FeatureStore(features or DEFAULT_FEATURES)
    labels = ds.read_labels(data_root)
    for person in progress(people, desc="held-out people", unit="person"):
        cache = Path(cache_dir) / f"{prefix}{person}.json"
        meta_path = cache.with_suffix(".meta.json")
        recording_names = _person_sessions(labels, store, {person})
        inputs = [Path(fold_of[person]) / f"{r.internal_name}.pt" for r in RECIPES.values()]
        inputs += [store.directory / f"{s}.npz" for s in recording_names]
        fingerprint = dict(files=[dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in inputs if p.exists()],
                          durations=list(durations), recordings=recording_names, members=NUM_MEMBERS,
                          seeds=settings.load()["train"]["seeds"], seed0=settings.load()["train"]["seed0"], split=settings.split(),
                          branches={str(d): settings.duration(d) for d in durations})
        valid = False
        if cache.exists() and meta_path.exists():
            try:
                valid = json.loads(meta_path.read_text()) == fingerprint
            except (OSError, json.JSONDecodeError):
                valid = False
        if not valid:
            report_models.save_rows(cache, predict_held_out(fold_of[person], person, data_root, durations, device, features, with_heads=True))
            meta_path.write_text(json.dumps(fingerprint, sort_keys=True))
        rows += report_models.load_rows(cache)
    return rows


def predict_standalone(checkpoint_dir, model_name, people, data_root=None, durations=(10, 20, 30), device="cpu", features=None):
    """Predict one architecture from its checkpoint alone, without A3/G1 or unrelated networks.

    Standalone map and 10-s beat outputs are averaged over valid native 10-s windows in each
    measurement. The 20-s SBP beat model uses all native 20-s windows wholly inside it.
    """
    internal = RECIPES[model_name].internal_name
    checkpoint_path = Path(checkpoint_dir) / f"{internal}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"missing checkpoint for {model_name}: {checkpoint_path}")
    network, stats = ensemble.NETWORK_CLASSES[internal].from_checkpoint(str(checkpoint_path))
    target = RECIPES[model_name].target
    centre = float(stats.centre if hasattr(stats, "centre") else stats["cen"])
    store, labels = ds.FeatureStore(features or DEFAULT_FEATURES), ds.read_labels(data_root)
    sessions = _person_sessions(labels, store, set(people))
    output = []
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    constants = fe.MapInputConstants.from_checkpoint_loc(checkpoint["loc"]) if RECIPES[model_name].family != "beat" else None
    for session in sessions:
        feature_set = ds.store_features(store, session)
        if RECIPES[model_name].family == "sbp_map":
            readings = tuple(go for go in ensemble.READINGS_SBP_10S if go in feature_set["sbp"])
            cube, _, _ = fe.sbp_map_input(feature_set, readings, constants)
            pred = ensemble.map_head_predictions(network, cube).reshape(len(readings), len(feature_set["start"]), -1).mean(0)
            input_s = 10
        elif RECIPES[model_name].family == "dbp_map":
            readings = ensemble.READINGS_ALL
            if internal == "NXa2n_dbp":
                cube, _, _ = fe.dbp_selector_input(feature_set, readings, constants)
            else:
                cube, _, _ = fe.dbp_multistream_input(feature_set, readings, constants, internal)
            pred = network.predict_mmhg(torch.as_tensor(cube)).reshape(len(readings), len(feature_set["start"]), -1)
            pred = np.median(pred, axis=0)
            input_s = 10
        elif target == "dbp":
            tokens = feature_set["tok10"]
            idx, frac, weight, _ = fe.chest_candidates(tokens[0]["bpl"])
            pred = ensemble.dbp_beat_member_value(network, stats, tokens, idx, frac, weight, ensemble.READINGS_ALL, str(device))
            input_s = 10
        else:
            input_s = RECIPES[model_name].window_seconds
            token_key = "tok10" if input_s == 10 else "tok20"
            tokens = feature_set[token_key]
            idx, frac, weight, _ = fe.chest_candidates(tokens[0]["bpl"])
            readings = ensemble.READINGS_SBP_10S if input_s == 10 else ensemble.READINGS_SBP_10S
            pred = ensemble.sbp_beat_member_value(network, stats, tokens, idx, frac, weight, readings, str(device))
            pred = pred.mean(0)
        native_starts = np.asarray(feature_set["start"], float) if input_s == 10 else np.asarray(feature_set["tok20"][0]["start"], float)
        base_starts = np.asarray(feature_set["start"], float)
        for duration in durations:
            if duration < input_s:
                continue
            for first in range(0, len(base_starts) - duration // 10 + 1, duration // 10):
                start_s = float(base_starts[first])
                end_s = start_s + duration
                if input_s == 10:
                    idxs = np.flatnonzero((native_starts >= start_s) & (native_starts + 10 <= end_s))
                else:
                    idxs = np.flatnonzero((native_starts >= start_s) & (native_starts + input_s <= end_s))
                if not len(idxs) or not np.allclose(np.diff(native_starts[idxs]), 10):
                    continue
                member = np.asarray(pred[idxs]).mean(0)
                key = ("dbp_beat" if model_name == "dbp-beat-transformer-wasserstein" else
                       f"standalone_{internal}" if RECIPES[model_name].family == "beat" else internal)
                output.append(dict(target=target, duration_s=duration, subject=str(labels.loc[session].subject), recording=session,
                                   position=session.rsplit("__", 1)[-1] if "__" in session else "single", start_s=start_s,
                                   y=float(labels.loc[session][target]), q=float(member.mean()), cen=centre, n_seeds=len(member),
                                   q_half_a=float(member[:len(member)//2].mean()), q_half_b=float(member[len(member)//2:].mean()),
                                   members={model_name: float(member.mean())}, components={key: member}))
    return output


def run_lopo(data_root, out_dir=DEFAULT_LOPO, people=None, n_seeds=NUM_MEMBERS, device="cpu", features=None, durations=(10, 20, 30),
             train_missing=True, log=echo):
    """The whole leave-one-person-out evaluation (sequential; `outputs/lopo/run_lopo.sh` runs the same jobs in parallel on several GPUs):
    outer folds, leave-two-out proxy pairs, nested read-outs, held-out predictions.  Everything that is on disk is reused.
    Returns the list of rows of `predict_held_out` for all `people`."""
    out_dir = Path(out_dir)
    people = list(people or ALL_PEOPLE)
    if train_missing:
        for person in people:
            train_fold(person, data_root, n_seeds, device, features, out_dir, log)
        for tag, _, _ in LOPO_PROXIES:
            train_pair_batch(tag, data_root, people, (0, 1), n_seeds, device, features, out_dir, log)
    rows = []
    for person in people:
        fold = out_dir / "folds" / person
        fit_fold_readouts(fold, person, out_dir, n_seeds, log)
        rows.extend(predict_held_out(fold, person, data_root, durations, device, features))
    write_inner_tables(out_dir, people)
    return rows


def write_inner_tables(out_dir, people=None):
    """Write the leave-two-out tables (`inner_RBNdmp_dbp.csv`, ...) and the outer out-of-fold member tables (`lopo_oof/l30_*.csv`) of a run in the
    formats of the stored legacy files; `train.py --readouts --lopo-dir <out_dir>/lopo_oof` fits the deployed read-outs from them."""
    out_dir = Path(out_dir)
    (out_dir / "lopo_oof").mkdir(exist_ok=True)
    for tag, file in PROXY_FILE.items():
        if (out_dir / "pairs" / tag).exists():
            inner_table(out_dir, tag).to_csv(out_dir / file, index=False)
    for tag, file in OOF_FILE.items():
        table = member_oof_table(out_dir, tag, people)
        if len(table):
            table.to_csv(out_dir / "lopo_oof" / file, index=False)


# ====================================================================================================================== train / test split
# `split:` of config.yaml.  The test people are held out of EVERY model that is fitted:
#   * the nine networks are trained on the train people only (`models/`);
#   * the read-outs (G1 ridge, A3 weights) are fitted inside the train people exactly like an outer LOPO fold: the proxy networks of the nested
#     fit are trained without the test people AND without one train person i, and predict i (`train_proxy`, files `pairs/<proxy>/<i>.npz`);
#   * the test people are only predicted (`predict_held_out`) and scored (`report_models.test_report`).
# Folder `split.output`:  models/ (checkpoints, G1_ridge.npz, stats.json, ...), pairs/<proxy>/<i>.npz, test_rows_<person>.json, test_report.*
SPLIT_KEY = "__test__"          # value of the `other` column of the proxy tables of the split (the "outer fold" is the whole test set)


def split_folder() -> Path:
    return settings.resolve(settings.split()["output"])


def split_people(labels) -> tuple:
    """(train people, test people) of the split: `split.test_people` of config.yaml, every other subject of `labels` trains."""
    test = list(settings.split()["test_people"])
    unknown = [p for p in test if p not in set(labels.subject)]
    assert not unknown, f"split.test_people not found in the labels: {unknown}"
    return sorted(set(labels.subject) - set(test)), test


def split_train_labels(labels, train_people) -> dict:
    """One label per training person (mean of the person's recordings), per target: the training median of the baseline is taken over these."""
    return {t: labels[labels.subject.isin(train_people)].groupby("subject")[t].mean().to_numpy() for t in ("sbp", "dbp")}


def split_report(data_root=None, device="cpu", features=None, log=echo, model=None, durations=None, per_member=True, per_person=True):
    """Test report of the finished split: held-out predictions of the test people (from `test_rows_<person>.json`, or computed from the checkpoints of
    `models/` when missing), tables printed and saved as `test_report.csv / .json / .md`.  Used by `train.py` and `evaluate.py --split`."""
    out = split_folder()
    labels = ds.read_labels(data_root)
    train_people, test_people = split_people(labels)
    durations = tuple(durations or ensemble.DURATIONS_S)
    store = ds.FeatureStore(features or DEFAULT_FEATURES)
    stale = {n: stale_checkpoint_reason(out / "models" / f"{r.internal_name}.pt", r, store, labels, test_people) for n, r in RECIPES.items()
             if (out / "models" / f"{r.internal_name}.pt").exists()}
    stale = {n: why for n, why in stale.items() if why}
    if stale:                                          # an independent test needs checkpoints made from exactly the current train people / recordings
        raise SystemExit("stale checkpoints in outputs/split/models (run python train.py to retrain them):\n  " + "\n  ".join(f"{n}: {w}" for n, w in stale.items()))
    rows = held_out_rows({p: out / "models" for p in test_people}, test_people, out, "test_rows_", data_root, tuple(ensemble.DURATIONS_S), device, features)
    report = report_models.test_report(rows, split_train_labels(labels, train_people), durations=durations, model=model)
    paths = report_models.save_report(report, out, "test_report" if model is None and durations == tuple(ensemble.DURATIONS_S) else "test_report_filtered")
    echo(f"Test people {test_people}; train people {train_people}")
    persons = report_models.model_person_rows(rows, model, durations, train_labels=split_train_labels(labels, train_people)) if model else None
    for duration in durations:
        part = report_models.test_report(rows, split_train_labels(labels, train_people), durations=(duration,), model=model)
        part_persons = report_models.model_person_rows(rows, model, (duration,), train_labels=split_train_labels(labels, train_people)) if model else None
        echo(f"MEASUREMENT {duration}s\n" + report_models.format_report(part, per_member=per_member, per_person=per_person, person_table=part_persons))
    echo("saved " + ", ".join(str(p) for p in paths))
    return report


def stale_checkpoint_reason(path, recipe, store, labels, holdout):
    """None if the checkpoint at `path` was trained on the people / recordings that train_network would use NOW, else the reason.
    The centre (mean label of the training recordings) changes when feature files were added after the network was trained, so a checkpoint
    made while process.py was still running disagrees with the others (build_stats asserts equal centres)."""
    sessions_all = [s for s in sorted(labels.index) if s in set(store.sessions())]
    people = ds.train_subjects(sorted(labels.loc[sessions_all].subject.unique()), holdout)
    sessions = [s for s in sessions_all if labels.loc[s].subject in people]
    expected = ds.centre_label(labels.loc[sessions], people, recipe.target)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if sorted(ckpt["people"]) != sorted(people):
        return f"trained on {sorted(ckpt['people'])}, now {sorted(people)}"
    if abs(float(ckpt["cen"]) - expected) > 1e-9:
        return f"centre {float(ckpt['cen']):.4f} != {expected:.4f} of the {len(sessions)} recordings with features now (trained with fewer or different recordings)"
    return None


def train_split(data_root=None, device="cpu", n_seeds=NUM_MEMBERS, features=None, log=echo, model_names=None, seed0=0, overwrite=False):
    """Train selected networks on the split's training people; all-model runs also fit nested read-outs and report held-out results.

    Existing checkpoints are reused unless overwrite is true. A selected single-network run deliberately does not fit product read-outs,
    which require the complete deployed network set and out-of-fold proxy predictions.
    """
    out = split_folder()
    models = out / "models"
    store, labels = ds.FeatureStore(features or DEFAULT_FEATURES), ds.read_labels(data_root)
    train_people, test_people = split_people(labels)
    train_recordings, test_recordings = ds.split_recordings(settings.recordings(None if data_root is None else [data_root]), test_people)
    log(f"[split] train people {train_people}; test people {test_people}; recordings: {len(train_recordings)} train, {len(test_recordings)} test (not used)")
    dev = resolve_device(str(device))
    names = list(TRAINING_ORDER if model_names is None else model_names)
    for name in progress(names, desc="split networks", unit="network"):
        internal = RECIPES[name].internal_name
        if (models / f"{internal}.pt").exists() and not overwrite:
            stale = stale_checkpoint_reason(models / f"{internal}.pt", RECIPES[name], store, labels, test_people)
            if stale is None:
                continue
            log(f"[split] {internal}: existing checkpoint is STALE ({stale}) -> retraining")
        fit = train_network(name, store, labels, test_people, dev, seed0, n_seeds, log=log,
                            with_check=RECIPES[name].family == "dbp_map" and model_names is None)    # check rows: G1 embeddings
        save_fit(fit, models)
        log(f"[split] {internal}: {fit.trained.seconds:.0f} s on {gpu_name(dev)}")
        del fit
        _release_gpu()
    if model_names is not None:
        if len(model_names) == 1:
            name = model_names[0]
            native_duration = RECIPES[name].window_seconds
            rows = predict_standalone(models, name, test_people, data_root, (native_duration,), device, features)
            report = report_models.test_report(rows, split_train_labels(labels, train_people), durations=(native_duration,), model=name)
            log(report_models.format_report(report, per_member=True, per_person=True, person_table=report["persons"]))
            paths = report_models.save_report(report, out, f"test_{name}")
            log("saved " + ", ".join(str(p) for p in paths))
        else:
            log(f"[split] trained {', '.join(model_names)}; individual evaluation requires selecting one architecture")
        return None
    store.cache_blocks = True
    for tag, _, _ in LOPO_PROXIES:
        for person in progress(train_people, desc=f"proxy {tag}", unit="person"):
            train_proxy(test_people + [person], [person], tag, data_root, n_seeds, device, features, out, store, labels, log)
    fit_fold_readouts(models, SPLIT_KEY, out, n_seeds, log, held_out=test_people)
    return split_report(data_root, device, features, log)


# ====================================================================================================================== command line
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cfg = settings.load()["train"]
    parser.add_argument("--model", choices=list(RECIPES), help=f"readable network name (default: train.models of config.yaml = {cfg['models']})")
    parser.add_argument("--all", action="store_true", help="train the nine networks in the legacy order")
    parser.add_argument("--readouts", action="store_true", help="fit the G1 ridge and the A3 weights (ensemble.py)")
    parser.add_argument("--holdout-subject", default=None, help="leave this person out (default: train on all people)")
    parser.add_argument("--seeds", type=int, default=cfg["seeds"], help="members per network (seeds 0 .. seeds-1)")
    parser.add_argument("--seed0", type=int, default=cfg["seed0"])
    parser.add_argument("--device", default=cfg["device"], help="cpu or cuda:N (N >= 1)")
    parser.add_argument("--data", default=None, help="folder with the session folders (default: data.roots of config.yaml, 5min and 9points)")
    parser.add_argument("--features", default=str(DEFAULT_FEATURES))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--models", default=str(DEFAULT_OUT), help="--readouts: folder with the trained networks")
    parser.add_argument("--split", action=argparse.BooleanOptionalAction, default=None,
                        help="train / test split (`split:` of config.yaml: train people only, read-outs fitted inside them, report on the test people); "
                        "default: `split.enabled` of config.yaml when no --model / --all / --holdout-subject / --demo is given")
    parser.add_argument("--demo", action="store_true", help="quick GPU test: the same training code with config.DEMO sizes (16 windows, a few "
                        "steps, 2 members); reads outputs/demo/features (built by `preprocessing.py --demo`), writes outputs/demo/models")
    parser.add_argument("--lopo-dir", default=str(DEFAULT_MEMBER_LOPO), help="--readouts: folder with the out-of-fold member predictions "
                        "(l30_*.csv; default: the stored legacy ones; outputs/lopo/lopo_oof after a retrained LOPO run)")
    parser.add_argument("--lopo-fold", metavar="PERSON", help="LOPO job: train the nine networks of the fold without PERSON (+ XSxi proxy) into --lopo-out")
    parser.add_argument("--lopo-proxy", choices=[tag for tag, _, _ in LOPO_PROXIES], help="LOPO job: train the leave-two-out pairs of this proxy network")
    parser.add_argument("--part", default="0/1", help="--lopo-proxy: process pairs i, i + n, ... of the list (`i/n`)")
    parser.add_argument("--people", nargs="*", help="--lopo-proxy: only the pairs containing one of these people")
    parser.add_argument("--lopo-out", default=str(DEFAULT_LOPO), help="LOPO run folder (folds/, pairs/)")
    add_flags(parser)
    args = parser.parse_args(argv)
    configure(args.no_progress, args.quiet)
    if args.readouts:
        fit_readouts(args.models, args.lopo_dir)
        return
    if args.lopo_fold or args.lopo_proxy:
        if args.lopo_fold:
            train_fold(args.lopo_fold, args.data, args.seeds, args.device, args.features, args.lopo_out)
        else:
            index, count = (int(v) for v in args.part.split("/"))
            train_pair_batch(args.lopo_proxy, args.data, args.people, (index, count), args.seeds, args.device, args.features, args.lopo_out)
        return
    # Resolve config selection before choosing split mode. Previously split mode ran first and ignored train.models.
    if not (args.model or args.all) and not (args.holdout_subject or args.demo):
        args.all = cfg["models"] == "all"
        args.model = None if args.all else cfg["models"]
    if args.split or (args.split is None and settings.split()["enabled"] and not (args.holdout_subject or args.demo)):
        selected = None if args.all else [args.model]
        train_split(args.data, args.device, args.seeds, args.features, model_names=selected, seed0=args.seed0,
                    overwrite=bool(cfg.get("overwrite", False)))
        return
    device = resolve_device(args.device)
    recipe_changes = None
    if args.demo:
        from config import DEMO
        args.features, args.out = str(DEMO_DIR / "features"), str(DEMO_DIR / "models")
        args.seeds, recipe_changes = DEMO["members"], DEMO["recipe"]
    store, labels = ds.FeatureStore(args.features), ds.read_labels(args.data)
    names = list(TRAINING_ORDER if args.all else [args.model])
    bar = progress(names, desc="networks", unit="network")
    for name in bar:
        bar.set_postfix_str(name)
        output_dir = Path(args.out) if not args.holdout_subject else Path(args.out) / f"fold_{args.holdout_subject}"
        checkpoint = output_dir / f"{RECIPES[name].internal_name}.pt"
        if checkpoint.exists() and not bool(cfg.get("overwrite", False)):
            echo(f"{name}: checkpoint exists, reuse {checkpoint}")
            continue
        fit = train_network(name, store, labels, args.holdout_subject, device, args.seed0, args.seeds, log=echo, recipe_changes=recipe_changes)
        path = save_fit(fit, Path(args.out) if not args.holdout_subject else Path(args.out) / f"fold_{args.holdout_subject}")
        echo(f"{name}: saved {path} ({fit.trained.seconds:.0f} s on {gpu_name(device)})")


if __name__ == "__main__":
    main()
