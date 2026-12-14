"""SBP map networks: the shared CNN (`SbpMapNetwork`) and `SbpMapCnnDistill`.

All three deployed SBP map members (`SbpMapCnnDistill`, `SbpPrototypeMapDistill`, `SbpPrototypeMap`, the last two in
`sbp_prototype.py`) have the SAME architecture (29,748 parameters per member, 12 members) and differ only in how they
were trained and how they predict:

    network                   weights file     training extras                              prediction
    SbpMapCnnDistill          XSxikdO_sbp.pt   Huber + 0.5 CCC + distillation (kd 1.0)      head
    SbpPrototypeMapDistill    PSxikdO_sbp.pt   Huber + 1.0 CCC + prototype loss + kd 1.0    0.5 head + 0.5 prototype attention
    SbpPrototypeMap           PSxi_sbp.pt      Huber + 1.0 CCC + prototype loss             0.5 head + 0.5 prototype attention

Input of every SBP map network (built by the feature-extraction stage):
    x (B, G, 14, 9, 40) float32   [or (B, 14, 9, 40), shared by all members]
        channels 0-11   12 virtual-channel (TX slot x 4 + RX) log10 power maps over 9 range bins (chest bin + 1 ... + 9
                        selected per window, `chest:1:9`) x 40 frequency cells, standardised per (channel, cell) with the
                        training mean / SD `mu_m`, `sd_m` (1, 12, 1, 40) (hp `pstd` 1) and clipped to [-6, 6]
        channels 12-13  position channels (absolute range bin, bin relative to the chest bin)
Output: z-scored predictions (B, G, 2) = (SBP, DBP); only SBP (column 0, `target_column`) is used.  mmHg =
    output * ys + ym with the label mean / SD stored in the checkpoint (`label_mean`, `label_std`).

Hyper-parameters that the deployed members reach are fixed here; options of the legacy trainer that their configuration
never uses (GAT / transformer encoders, gates, DLDL, set models, self-supervised pre-training, mean teacher, ...) were dropped.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (NUM_MEMBERS, GroupedLinear, MapCnnEncoder, checkpoint_stats, concordance_term, huber_per_element,
                     mean_max_pool, read_checkpoint, standardise_maps)

NUM_MAP_CHANNELS = 12          # virtual channels (3 TX slots x 4 RX)
NUM_POSITION_CHANNELS = 2
EMBEDDING_DIM = 128            # mean + max pooling of the 64-channel tokens

# Training recipe shared by the three SBP members (legacy hp; the trainer is `zoo_n3.fit_predict_g` / `zoo_s2n.fit_predict_g`).
# AdamW(lr, weight_decay) with a linear warm-up over `warmup_steps`; every step draws a fresh random batch of
# `batch` windows PER MEMBER (members see different batches).  Stochastic weight averaging: from step 2/3 of the run,
# every 5th step, the full state_dict is averaged (running mean, 40 snapshots for 600 steps); the average is loaded, then 10
# forward passes in train mode refresh the BatchNorm statistics on random training batches, then eval().
SBP_TRAINING_RECIPE = dict(
    steps=600, lr=1e-3, weight_decay=1e-2, batch=32, warmup_steps=50, head_dropout=0.3,
    lds_sigma=5.0,                         # LDS sample weights (dataset.label_density_weights)
    target_weights=(1.0, 0.0),             # `tw`: loss on SBP only (the DBP output is trained with zero weight)
    frequency_mask_max_width=6,            # `fmask`: random band of 0..6 of the 40 cells zeroed in the 12 map channels
    transmitter_dropout=0.33,              # `txdrop`
    mixup_probability=0.5, mixup_range=(-0.3, 1.3),   # `xmi`, `xm_lo`, `xm_hi`
    distillation_weight=1.0,               # `kd` (only the two "Distill" members)
)


class SbpMapNetwork(nn.Module):
    """12 independent members of the SBP map CNN (squeeze-excite gate + 3 conv stages + mean/max pooling + 2-layer head).

    Parameters per member 29,748:  me.se1/se2 (12 -> 6 -> 12), me.f (3 grouped conv blocks 14 -> 16 -> 32 -> 64), h1 (128 -> 32),
    h2 (32 -> 2).  Parameter names are those of the saved checkpoints.
    """

    def __init__(self, num_members=NUM_MEMBERS, head_dropout=SBP_TRAINING_RECIPE["head_dropout"]):
        super().__init__()
        self.num_members, self.head_dropout = num_members, head_dropout
        self.me = MapCnnEncoder(NUM_MAP_CHANNELS, NUM_POSITION_CHANNELS, use_se=True, groups=num_members)
        self.h1 = GroupedLinear(EMBEDDING_DIM, 32, num_members)
        self.h2 = GroupedLinear(32, 2, num_members)
        self.label_mean = self.label_std = None           # set by from_checkpoint (z-score -> mmHg)
        self.target_column = 0

    def _to_members(self, x):
        """(B, C, R, F) shared input -> (B, G, C, R, F) view; (B, G, C, R, F) is returned unchanged."""
        if x.dim() == 4:
            x = x[:, None].expand(-1, self.num_members, -1, -1, -1)
        return x

    def embed(self, x):
        """Window embedding.  x (B, G, 14, R, F) -> (B, G, 128).

        Map channels are standardised per sample and per channel over (R, F) ((x - mean) / (std + 1e-6), legacy `inorm`),
        gated by the SE block, concatenated with the 2 position channels (which are NOT standardised again), encoded by the
        conv stack into (B, G, T, 64) tokens and pooled by [mean over tokens, max over tokens].
        """
        x = self._to_members(x)
        B, G, _, R, F_ = x.shape
        maps = standardise_maps(x[:, :, :NUM_MAP_CHANNELS], (3, 4)).reshape(B, G * NUM_MAP_CHANNELS, R, F_)
        tokens = self.me(maps, x[:, :, NUM_MAP_CHANNELS:])
        return mean_max_pool(tokens)

    def head(self, z):
        """z (B, G, 128) -> (B, G, 2): h2(gelu(h1(dropout(z))))  (dropout only in training)."""
        return self.h2(F.gelu(self.h1(F.dropout(z, self.head_dropout, self.training))))

    def forward(self, x):
        """x (B, G, 14, R, F) -> z-scored (SBP, DBP) head output (B, G, 2)."""
        return self.head(self.embed(x))

    def predict_mmhg(self, x):
        """Blood pressure of the target (SBP) in mmHg per member: (B, G) numpy float64.  Needs the checkpoint label stats."""
        with torch.no_grad():
            out = self.predict(self._to_members(x)).cpu().numpy()
        out = out * np.asarray(self.label_std) + np.asarray(self.label_mean)
        return out[:, :, self.target_column]

    def predict(self, x):
        """z-scored prediction used at inference (head only for this class; prototype classes override)."""
        return self.forward(x)

    @classmethod
    def from_checkpoint(cls, path):
        """Load `weights/<name>.pt`.  Returns (model in eval mode, stats dict).

        stats: ym, ys (label mean / SD of the 15 training people, (2,)), cen (mean SBP label of the people = centre
        of the LOPO shrinkage), col (target column), k (final scale k of the member), seeds, and the input standardisation
        mu_m, sd_m (1, 12, 1, 40) with BINS / S_ / specs (range-bin geometry of the map).  Prototype classes add Cf, Ysess, pa, tau.
        """
        ckpt = read_checkpoint(path)
        hp = ckpt["build_args"][1]
        model = cls(num_members=ckpt["G"], head_dropout=hp["drop"])
        model.load_state_dict(ckpt["state"])
        model.eval()
        stats = checkpoint_stats(ckpt, ["ym", "ys", "mu_m", "sd_m", "BINS", "S_", "specs", "npos"])
        stats.update(cen=ckpt["cen"], col=ckpt["col"], k=ckpt["k"], seeds=ckpt["seeds"])
        model.label_mean, model.label_std, model.target_column = stats["ym"], stats["ys"], ckpt["col"]
        model._load_prototypes(ckpt, stats)
        return model, stats

    def _load_prototypes(self, ckpt, stats):
        """Hook for the prototype classes."""


class SbpMapCnnDistill(SbpMapNetwork):
    """XSxikdO_sbp: SBP map CNN trained with cross-length distillation; predicts with the head (no prototypes).

    Distillation (`distillation_loss`): the student (10-s maps) is also trained to reproduce, as a Huber target, the
    mean prediction of a TEACHER (the same network trained on 30-s maps of the same training people, "kd out"): for window
    start s the target is the mean over the 12 teacher members and over the 30-s windows u in {s - 20, ..., s} (2-s steps) of
    the teacher's in-sample prediction.  Teacher targets are NaN for windows without a teacher window (weight 0).
    Loss = Huber(pred, y) * LDS * tw  +  0.5 * sum (1 - CCC) * tw  +  1.0 * Huber(pred, teacher) * valid * tw   (see the functions).
    """

    CCC_WEIGHT = 0.5


# ----------------------------------------------------------------------------------------------------------------------
# Training losses and batch augmentations (exact legacy formulas; z-scored labels, shapes (B, G, 2) = batch x member x target)
# ----------------------------------------------------------------------------------------------------------------------
def sbp_supervised_loss(pred, y, sample_weights, ccc_weight, target_weights=SBP_TRAINING_RECIPE["target_weights"]):
    """Supervised part of the SBP loss.

    pred, y (B, G, 2) z-scored; sample_weights (B, G, 2) LDS weights (mixed with the same lambda as y under mixup).
    Huber (delta 1 SD) element loss * LDS weight * target weight tw, mean over the batch and the 2 targets, SUMMED over the
    members (every member is trained independently, so the sum gives each member its own full gradient):
        L = sum_g mean_{b,t} [ w_{b,g,t} * tw_t * huber(pred - y) ]  +  ccc_weight * sum_{g,t} tw_t * (1 - CCC_{g,t})
    where CCC is the per-member concordance over the batch (layers.concordance_term).
    """
    tw = torch.as_tensor(target_weights, dtype=pred.dtype, device=pred.device)
    elementwise = huber_per_element(pred, y) * sample_weights * tw
    loss = elementwise.mean((0, 2)).sum()
    return loss + ccc_weight * concordance_term(pred, y, tw)


def distillation_loss(pred, teacher_target, teacher_valid, weight=SBP_TRAINING_RECIPE["distillation_weight"],
                      target_weights=SBP_TRAINING_RECIPE["target_weights"]):
    """Cross-length distillation term: weight * sum_g mean_{b,t} [ tw_t * valid * huber(pred - teacher) ].

    teacher_target (B, G, 2) = (teacher_mmHg - ym) / ys, NaN replaced by 0; teacher_valid (B, G, 2) in {0, 1} (isfinite).
    Under mixup the target is mixed with the same lambda as the label and the validity is the product of both partners'.
    """
    tw = torch.as_tensor(target_weights, dtype=pred.dtype, device=pred.device)
    return weight * (huber_per_element(pred, teacher_target) * teacher_valid * tw).mean((0, 2)).sum()


def draw_other_person_partners(batch_index, subject, generator, num_windows, tries=50):
    """Random partner window of ANOTHER person for every (batch, member) entry.

    batch_index (B, G) long tensor of the batch windows, subject (n,) long tensor of the person of every training window,
    generator: numpy Generator.  Draws uniform window indices, re-draws (up to `tries` times) the entries that belong to the same
    person as the batch window.  Entries still equal after `tries` are handled by the caller (lambda forced to 1).
    """
    device = batch_index.device
    partner = torch.tensor(generator.integers(0, num_windows, size=tuple(batch_index.shape)), device=device)
    for _ in range(tries):
        same = subject[partner] == subject[batch_index]
        if not same.any():
            break
        redraw = torch.tensor(generator.integers(0, num_windows, size=tuple(batch_index.shape)), device=device)
        partner = torch.where(same, redraw, partner)
    return partner


def extrapolative_mixup(x, y, w, x_partner, y_partner, w_partner, same_person,
                        probability=SBP_TRAINING_RECIPE["mixup_probability"], lam_range=SBP_TRAINING_RECIPE["mixup_range"],
                        teacher=None, teacher_partner=None):
    """Input mixup with a window of another person, with EXTRAPOLATING coefficients (legacy hp `xmi`, "N2 (b')").

    lam ~ U(lo, hi) = U(-0.3, 1.3); with probability 1 - `probability` (0.5) lam = 1 (no mixing); lam = 1 if the partner is the same
    person.  x, x_partner (B, G, C, R, F); y, w, ... (B, G, 2).  All channels (maps AND position channels) are mixed:
        x' = lam x + (1 - lam) x_partner;  y' = lam y + (1 - lam) y_partner;  w' = lam w + (1 - lam) w_partner.
    teacher = (target (B,G,2), valid (B,G,2)) of the batch windows, teacher_partner likewise: mixed target with the same lam,
    valid = valid * valid_partner.  Returns x', y', w', teacher'.
    """
    lo, hi = lam_range
    lam = lo + (hi - lo) * torch.rand(x.shape[0], x.shape[1], device=x.device)
    lam = torch.where(torch.rand_like(lam) < probability, lam, torch.ones_like(lam))
    lam = torch.where(same_person, torch.ones_like(lam), lam)
    lx = lam.view(*lam.shape, *([1] * (x.dim() - 2)))
    mixed = lambda a, b: lam[..., None] * a + (1 - lam[..., None]) * b                    # noqa: E731
    new_teacher = None
    if teacher is not None:
        new_teacher = (mixed(teacher[0], teacher_partner[0]), teacher[1] * teacher_partner[1])
    return lx * x + (1 - lx) * x_partner, mixed(y, y_partner), mixed(w, w_partner), new_teacher


def frequency_mask(x, max_width=SBP_TRAINING_RECIPE["frequency_mask_max_width"]):
    """Zero a random band of 0..max_width consecutive frequency cells in the 12 map channels (not the position channels).

    x (B, G, 14, R, F): width ~ U{0..max_width}, start ~ U[0, F - width] per (window, member); 0 = the standardised training mean.
    """
    B, G, _, _, F_ = x.shape
    width = torch.randint(0, max_width + 1, (B, G), device=x.device)
    start = (torch.rand(B, G, device=x.device) * (F_ - width + 1)).long()
    cells = torch.arange(F_, device=x.device)
    mask = (cells >= start[..., None]) & (cells < (start + width)[..., None])             # (B, G, F)
    return torch.cat([x[:, :, :NUM_MAP_CHANNELS].masked_fill(mask.view(B, G, 1, 1, F_), 0.0),
                      x[:, :, NUM_MAP_CHANNELS:]], 2)


def transmitter_dropout(x, probability=SBP_TRAINING_RECIPE["transmitter_dropout"]):
    """Zero the map channels of each TX slot with the given probability (at least one TX slot is always kept).

    x (B, G, 14, R, F): drop[b, g, tx] ~ Bernoulli(p) for the 3 TX slots (channels 4 tx .. 4 tx + 3); if all three are dropped
    a random one is restored.
    """
    B, G = x.shape[:2]
    drop = torch.rand(B, G, 3, device=x.device) < probability
    all_dropped = drop.all(-1, keepdim=True)
    keep_one = torch.zeros_like(drop).scatter_(-1, torch.randint(0, 3, (B, G, 1), device=x.device), True)
    drop = drop & ~(all_dropped & keep_one)
    channel_tx = torch.arange(NUM_MAP_CHANNELS, device=x.device) // 4                      # (12,) channel -> TX slot
    mask = torch.zeros(B, G, x.shape[2], dtype=torch.bool, device=x.device)
    mask[:, :, :NUM_MAP_CHANNELS] = drop[:, :, channel_tx]
    return x.masked_fill(mask.view(B, G, -1, 1, 1), 0.0)
