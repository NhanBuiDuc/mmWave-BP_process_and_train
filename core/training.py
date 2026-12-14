"""Training of ONE network (12 members at once) and of a list of networks on all recordings.

Where it sits in the data flow:  features (`process.py`) -> model inputs (`dataset.py`) -> NETWORKS: TRAINING (this module) -> checkpoints
-> ensemble / evaluation.  Called by `train_runs.py` (what `train.py` runs), `lopo.py` (proxy networks and outer folds of the LOPO) and
`readouts.py` / `evaluation.py` through those.

Main function:  `train_network(name, store, labels, holdout, device, seed0, num_members, ...) -> Fit`   (one network end to end)
    holdout = person(s) whose recordings are NOT used (None = all people).  `train_or_reuse` adds the checkpoint fingerprint rule.
Inputs  : feature files of `process.py` (`data/features`) and the Omron labels of the session folders (`dataset.read_labels`).
Outputs : `<out>/<InternalName>.pt` (same dict as the deployed weights: `state`, `build_args`, `build_kw`, `loc`, `cen`, `col`, `k`, `seeds` ...),
          `<out>/<InternalName>_fit.csv` (predictions of the 12 members on the in-sample check windows) and, for the three DBP map
          networks, `<out>/<InternalName>_z.npz` (frozen embeddings, the input of the G1 ridge), `<InternalName>.pt.fp.json` (fingerprint).

Recipe of every network: `recipes.py`.  Loss and architecture: the class in `models.NETWORK_CLASSES` (`core/models/`), its `loss` method for the
beat networks and the functions of `models/sbp_cnn.py`, `models/sbp_prototype.py`, `models/dbp_cnn.py` for the map networks.
EXTENSION POINT (change a loss / hyper-parameter): the `Recipe` in `recipes.py`; the loss terms are built in `beat_loss` and `map_loss` below.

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

import copy
import dataclasses
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from core import dataset as ds
from core import map_inputs, settings
from core.models import NETWORK_CLASSES
from core.models import beat_blocks as bb
from core.models import dbp_cnn, sbp_cnn, sbp_prototype
from core.recipes import (BEAT_BLOCK_BINS, BEAT_BLOCK_TX, NUM_MEMBERS, RECIPES, VERSION, Recipe, recipe_by_internal_name)
from core.utils import describe, echo, fingerprint_path, fingerprint_problems, file_identity, file_sha256, progress, say, summary, write_fingerprint

LOSS_EVERY = 25          # steps between two reads of the loss value (`loss.item()` = one GPU sync) for the progress bar and the log


# ====================================================================================================================== helpers
def resolve_device(name: str) -> torch.device:
    """`cpu` or `cuda:N`; GPU 0 (the shared A100) is refused."""
    device = torch.device(name)
    if device.type == "cuda" and (device.index in (None, 0)):
        raise SystemExit("GPU 0 is reserved: set a device `cuda:N` with N >= 1 in config.yaml")
    settings.check_gpu_exists("device", str(device))
    return device


def peak_gpu_mib(device) -> float:
    """Largest GPU memory this process has reserved so far (MiB; 0 on the CPU)."""
    return torch.cuda.max_memory_reserved(device) / 2 ** 20 if device.type == "cuda" else 0.0


def release_gpu():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()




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
            f"(recipe laug = {recipe.loop_augmentation}); see docs/KNOWN_ISSUES.md")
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
    """Loss of a beat network (EXTENSION POINT: change or add a loss term of the beat networks here): Huber * LDS * tw + ccc * (1 - CCC) * tw +
    wasserstein * W1, summed over members.  The terms are added in the order of the legacy trainer (Huber, CCC, Wasserstein) so that a retraining
    reproduces the stored weights bit for bit (floating-point addition is not associative)."""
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
    constants: map_inputs.MapInputConstants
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


def _selector_quality_target(windows: ds.MapWindows, constants: map_inputs.MapInputConstants) -> np.ndarray:
    """Label-free quality target (n, 17) of the learned bin selector: the cardiac SNR of the 17 rows, standardised per window."""
    band, _ = map_inputs.selector_features(windows.maps, constants.selector_rows)
    snr = band[..., 4]                                                # cardiac SNR of the 17 rows
    return ((snr - snr.mean(1, keepdims=True)) / (snr.std(1, keepdims=True) + 1e-6)).astype(np.float32)


def _mean_teacher_pool(net, train_set: ds.MapTrainingSet, windows: ds.MapWindows, unlabelled, constants, device) -> tuple:
    """Mean teacher of the DBP networks: (EMA copy of the student, pool of input windows, index of each window's partner).  The pool = training
    windows + unlabelled windows; the partner of a window is the next window of the same recording."""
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
    return teacher, pool, pool_next


def _augment_map_batch(recipe: Recipe, batch: dict, train_set: ds.MapTrainingSet, rng) -> tuple:
    """Augmentation of one batch, in the order of the legacy trainer: mix-up with another person, frequency mask, channel mask, TX dropout.
    -> (x, y, w, teacher_target) with teacher_target = (teacher prediction, valid flag) or None."""
    bi = batch["index"]
    x, y, w, teacher_target = batch["x"], batch["target"], batch["lds"], None
    if recipe.distillation_weight:
        teacher_target = (batch["teacher"], batch["teacher_valid"])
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
    return x, y, w, teacher_target


def map_loss(recipe: Recipe, net, x, y, w, teacher_target, batch, bank, quality, soft_label_sd, tw):
    """Supervised loss of one batch of a map network (EXTENSION POINT: change or add a loss term of the map networks here).
    SBP maps: Huber * LDS + CCC [+ prototype loss] [+ distillation];  DBP maps: Huber (or DLDL) * LDS + CCC [+ selector quality loss]."""
    if recipe.family == "sbp_map":
        z = net.embed(x)
        prediction = net.head(z)
        loss = sbp_cnn.sbp_supervised_loss(prediction, y, w, recipe.ccc_weight, tw)
        if bank is not None:
            loss = loss + bank.loss(F.normalize(z, dim=-1), batch["session"], y, tw, recipe.prototype_weight)
        if teacher_target is not None:
            loss = loss + sbp_cnn.distillation_loss(prediction, teacher_target[0], teacher_target[1], recipe.distillation_weight, tw)
        return loss
    prediction = net(x)
    elementwise = dbp_cnn.dldl_loss(net.last_logits, y, soft_label_sd) if recipe.dldl else F.huber_loss(prediction, y, reduction="none")
    loss = dbp_cnn.dbp_supervised_loss(elementwise, prediction, y, w, recipe.ccc_weight)
    if recipe.learned_selector:
        loss = loss + dbp_cnn.selector_quality_loss(net.last_h, quality[batch["index"]], recipe.selector_quality_weight)
    return loss


def train_map_members(recipe: Recipe, windows: ds.MapWindows, device, seed0=0, num_members=NUM_MEMBERS, teacher_mmhg=None,
                      unlabelled: ds.MapWindows | None = None, log=print) -> TrainedMapNetwork:
    """Train the 12 members of a map network on `windows` (training rows).

    teacher_mmhg (N, 2): cross-length distillation targets of the rows (SBP "Distill" networks);  unlabelled: windows of other recordings for the
    mean teacher (DBP networks; the training windows themselves are always part of the pool, their labels are not used).
    The order of the random draws (global torch seed, sampler, network initialisation, prototype bank, augmentation, mean-teacher draws) is part
    of the numerical result: do not reorder the statements of this function."""
    t0 = time.time()
    G = num_members
    torch.manual_seed(int(seed0) * 7919 + G)
    constants = ds.fit_map_input_constants(windows.maps, windows.extra, recipe)
    cube, _, _ = ds.map_input_cube(windows, constants)
    say(f"[train {recipe.name}] inputs: maps {windows.maps.shape} -> network input cube {cube.shape} {cube.dtype} "
        f"(windows, channels, range bins, 40 frequency cells), device {device}")
    quality = _selector_quality_target(windows, constants) if recipe.learned_selector else None
    train_set = ds.MapTrainingSet(cube, windows.table, recipe.lds_sigma, device, teacher_mmhg)
    sampler = ds.MemberBatchSampler(len(train_set), recipe.batch_size, recipe.steps, seed0, G)
    loader = DataLoader(train_set, batch_size=None, sampler=sampler, generator=torch.Generator())   # own generator: iter() must not touch the global torch RNG
    rng = sampler.generator
    net = build_map_network(recipe, G).to(device)
    quality_t = None if quality is None else torch.tensor(quality, device=device)
    teacher = pool = pool_next = None
    if recipe.mean_teacher_weight:
        teacher, pool, pool_next = _mean_teacher_pool(net, train_set, windows, unlabelled, constants, device)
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
        x, y, w, teacher_target = _augment_map_batch(recipe, batch, train_set, rng)
        loss = map_loss(recipe, net, x, y, w, teacher_target, batch, bank, quality_t, soft_label_sd, tw)
        if teacher is not None:                                                            # mean teacher: consistency on unlabelled windows
            unlabelled_index = torch.tensor(rng.integers(0, len(pool), size=(recipe.batch_size, G)), device=device)
            with torch.no_grad():
                teacher_prediction = teacher(pool[pool_next[unlabelled_index]])
            loss = loss + dbp_cnn.mean_teacher_loss(net(pool[unlabelled_index]), teacher_prediction, recipe.mean_teacher_weight, step, recipe.steps)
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


def configured_recipe(name: str, recipe_changes=None) -> Recipe:
    """The recipe of a network as it is trained: `recipes.RECIPES[name]`, with `models.<name>.batch_size` of config.yaml (when given), then
    `recipe_changes` (the demo / test sizes; they win)."""
    changes = {}
    if settings.TRAIN.get("batch_size") is not None:                     # train.batch_size: one value for every network
        changes["batch_size"] = settings.TRAIN["batch_size"]
    elif "batch_size" in settings.MODELS.get(name, {}):
        changes["batch_size"] = settings.MODELS[name]["batch_size"]
    changes.update(recipe_changes or {})
    return dataclasses.replace(RECIPES[name], **changes)


def training_sessions(store: ds.FeatureStore, labels: pd.DataFrame, holdout=None) -> tuple:
    """(recordings, people) a network is trained on: every labelled recording with a feature file whose person is not in `holdout`."""
    sessions_all = [s for s in sorted(labels.index) if s in set(store.sessions())]
    if not sessions_all:
        raise SystemExit(f"no feature files of labelled recordings in {store.directory}: run `python process.py` first")
    people = ds.train_subjects(sorted(labels.loc[sessions_all].subject.unique()), holdout)
    return [s for s in sessions_all if labels.loc[s].subject in people], people


def _digest(items) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, default=str).encode()).hexdigest()[:20]


def training_fingerprint(name: str, store: ds.FeatureStore, labels: pd.DataFrame, holdout, seed0, num_members, recipe_changes=None, extra=None) -> dict:
    """Everything a trained network depends on (stored next to the checkpoint, compared before it is reused): the code version, the full recipe,
    the input / teacher duration, the people it was trained on and held out, the number of members and the group seed, the feature files
    (size, mtime) of the training recordings and their labels."""
    recipe = configured_recipe(name, recipe_changes)
    sessions, people = training_sessions(store, labels, holdout)
    files = [[session, *file_identity(store.path(session))] for session in sessions]
    if recipe.loop_augmentation > 0:
        files += [[f"loops_{session}", *file_identity(store.directory / f"loops_{session}.npz")] for session in sessions
                  if (store.directory / f"loops_{session}.npz").exists()]
    if recipe.mean_teacher_weight:
        files += [[trial, *file_identity(store.path(trial))] for trial in store.trial_sessions()]
    held = [] if holdout is None else ([holdout] if isinstance(holdout, str) else list(holdout))
    return dict(version=VERSION, network=name, recipe=dataclasses.asdict(recipe), input_s=recipe.window_seconds,
                teacher_s=settings.MODELS[name].get("teacher_s") if recipe.distillation_weight else None,
                train_people=people, held_out=sorted(held), num_members=num_members, seed0=seed0, group_seed=int(seed0) * 7919 + num_members,
                n_recordings=len(sessions), feature_files=_digest(files), labels=_digest([[s, labels.loc[s].subject, float(labels.loc[s].sbp), float(labels.loc[s].dbp)]
                                                                                       for s in sessions]), **(extra or {}))


def adopt_legacy_file(path, fingerprint, store, labels, holdout, kind) -> bool:
    """A checkpoint / proxy file without fingerprint (made by an older version) is ADOPTED (its fingerprint is written) only if it can be shown that it
    belongs to the current data: it is newer than every feature file it would be trained from, and (checkpoints) its people and its centre equal the
    ones a training would use now.  Its recipe and seeds cannot be checked: they are assumed to be the deployed ones.  -> True when adopted."""
    if fingerprint_path(path).exists():
        return False
    sessions, people = training_sessions(store, labels, holdout)
    newest = max(store.path(s).stat().st_mtime_ns for s in sessions)
    if Path(path).stat().st_mtime_ns <= newest:
        return False
    if kind == "checkpoint":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        recipe = recipe_by_internal_name(ckpt["key"])
        if sorted(ckpt["people"]) != sorted(people) or abs(float(ckpt["cen"]) - ds.centre_label(labels.loc[sessions], people, recipe.target)) > 1e-9:
            return False
    write_fingerprint(path, dict(fingerprint, sha256=file_sha256(path), adopted_legacy=True))
    echo(f"[adopt] {Path(path).name} has no fingerprint but is newer than the features and matches the current people / centre: adopted")
    return True


def refuse_if_stale(path, fingerprint):
    """Stop (SystemExit) when the file `path` does not match `fingerprint`: a stale checkpoint / proxy file is never reused and never overwritten
    without `train.overwrite: true`.  The stored fingerprint also holds the sha256 of the file itself."""
    stored = fingerprint_path(path)
    adopted = json.loads(stored.read_text()).get("adopted_legacy") if stored.exists() else None
    problems = fingerprint_problems(path, dict(fingerprint, sha256=file_sha256(path), **({"adopted_legacy": True} if adopted else {})))
    if problems:
        raise SystemExit(f"{path} does not match the current configuration and is NOT reused:\n  - " + "\n  - ".join(problems)
                         + "\nSet train.overwrite: true to retrain it, or point split.output / paths.models to another folder.")


def train_or_reuse(name, out_dir, store, labels, holdout, device, seed0, num_members, overwrite, log=echo, recipe_changes=None, with_check=True) -> bool:
    """Train the network `name` and save it (checkpoint + fingerprint) into `out_dir`, unless a checkpoint with the same fingerprint is there and
    `overwrite` is False (then it is reused).  A checkpoint that does not match is refused (`refuse_if_stale`).  -> True when trained."""
    path = Path(out_dir) / f"{RECIPES[name].internal_name}.pt"
    fp = training_fingerprint(name, store, labels, holdout, seed0, num_members, recipe_changes)
    if path.exists() and not overwrite:
        adopt_legacy_file(path, fp, store, labels, holdout, "checkpoint")
        refuse_if_stale(path, fp)
        log(f"[train] {name}: checkpoint {path.name} reused (its fingerprint matches the configuration)")
        return False
    fit = train_network(name, store, labels, holdout, resolve_device(str(device)), seed0, num_members, log=log, recipe_changes=recipe_changes, with_check=with_check)
    fingerprint_path(path).unlink(missing_ok=True)
    save_fit(fit, out_dir)
    write_fingerprint(path, dict(fp, sha256=file_sha256(path)))
    log(f"[train] {name}: {fit.trained.seconds:.0f} s on {gpu_name(resolve_device(str(device)))}, saved {path}")
    del fit
    release_gpu()
    return True


def train_network(name: str, store: ds.FeatureStore, labels: pd.DataFrame, holdout=None, device=torch.device("cpu"), seed0=0,
                  num_members=NUM_MEMBERS, log=print, recipe_changes=None, with_check=True) -> Fit:
    """Train one network without the held-out person(s) (None = all people) and compute its in-sample check predictions.
    recipe_changes: optional {Recipe field: value} replacing fields of the recipe (`--demo` uses it for the short schedule).
    with_check=False skips the in-sample check rows and the embeddings (leave-two-out proxy networks: only their held-out predictions
    are used); the training itself is identical."""
    recipe = configured_recipe(name, recipe_changes)
    sessions, people = training_sessions(store, labels, holdout)
    centre = ds.centre_label(labels.loc[sessions], people, recipe.target)
    seeds = list(range(seed0, seed0 + num_members))
    log(f"{name}: {len(sessions)} sessions, {len(people)} people, centre {centre:.3f}")
    say(f"[train {name}] family {recipe.family}, target {recipe.target}, held out {holdout}, {num_members} members, seeds {seeds[0]}..{seeds[-1]}")
    if recipe.family == "beat":
        use_loops = recipe.loop_augmentation > 0 and store.has_loop_tokens(sessions)
        if recipe.loop_augmentation > 0 and not use_loops:
            log("WARNING: process.py has not made the loop tokens: no loop tokens, training WITHOUT the loop augmentation")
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


