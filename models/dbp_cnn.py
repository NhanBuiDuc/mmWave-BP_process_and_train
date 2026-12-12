"""DBP map networks: `DbpMultiStreamCnn`, `DbpLearnedBinSelectorCnn`, `DbpSubBinAugmentedCnn`.

The three deployed DBP map members share one design (12 members each):

    stream A    12 map channels (z-scored log10 power maps, `m40`) + 2 position channels -> grouped CNN (`me.f`, no SE gate)
                -> mean/max pool                                             -> 128-d
    streams B.. each extra stream (2 position channels appended) -> its own grouped CNN (`f2s.i`, last stage 32 channels)
                -> mean/max pool                                             -> 64-d per stream
    head        concat -> dropout 0.5 -> h1 (-> 32) -> GELU -> h2 (-> n_outputs)

The head output is NOT the deployed prediction: DBP is predicted by a ridge (G1) on the frozen EMBEDDING (output of `embed`,
384 / 320 / 384 numbers per member and window); the head is only used to train the embedding.

    network                      weights            extra streams (channels)                 embedding  parameters / member
    DbpMultiStreamCnn            BSXaDHn_dbp.pt     bsm 3, xr_rx 12, xra_rx 12, hf 12         384        107,402
    DbpLearnedBinSelectorCnn     NXa2n_dbp.pt       bsm 3, xr 3, xra 3  (+ learned selector)  320         80,382
    DbpSubBinAugmentedCnn        BSXaHA_dbp.pt      bsm 3, xr 3, xra 3, hf 12                 384         98,210

Input (cube layout, all float32, built by the feature-extraction stage; B windows, G = 12 members; a (B, C, R, F) input is shared
by all members):
    x (B, G, 12 + 2 + sum(streams), R, F) with R = 5 range bins (chest bin + 1 ... + 5, `chest:1:5`) and F = 40 frequency cells
        0-11   map channels, standardised with the statistics of the ABSOLUTE range bin (hp `astd`): z = clip((m40 - muw_) / sdw_, -6, 6)
               (muw_, sdw_ (1, 12, 18, 40) in the checkpoint stats) and then the 5 rows selected
        12-13  position channels (absolute bin, bin relative to the chest bin)
        14..   extra streams in the order above, standardised with mu2, sd2 (1, sum(streams), 1, 40) (prior-crop statistics)
    DbpLearnedBinSelectorCnn takes the WHOLE search region instead (B, G, 23, 17, 40): 17 range bins (absolute bins 4-20) and
    chooses the 5 rows itself (see `LearnedBinSelector`); channels 0-11 maps, 12 selector features (see `select`), 13 per-channel
    selector features (unused at inference), 14-22 the three streams.
No SE gate and no per-sample map standardisation (hp `inorm` is off) in the DBP networks.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (NUM_MEMBERS, GroupedConvStack, GroupedLinear, MapCnnEncoder, checkpoint_stats, concordance_term,
                     huber_per_element, mean_max_pool, read_checkpoint)

NUM_MAP_CHANNELS = 12
NUM_POSITION_CHANNELS = 2
DLDL_GRID = torch.tensor(np.round(np.arange(-5.0, 5.0 + 1e-9, 0.1), 6), dtype=torch.float32)   # 101 z-score bins

# Training recipe of the DBP map members (legacy hp `_HD` of final_v8; trainers zoo_n10 / zoo_n1sele / zoo_n7).  AdamW lr 1e-3,
# weight decay 1e-2, linear warm-up 50 steps, batch 32 per member, 600 steps, SWA over the last third (every 5th step; see
# sbp_cnn.SBP_TRAINING_RECIPE), BatchNorm refresh with 10 train-mode passes.
DBP_TRAINING_RECIPE = dict(
    steps=600, lr=1e-3, weight_decay=1e-2, batch=32, warmup_steps=50, head_dropout=0.5,
    lds_sigma=5.0, ccc_weight=0.5,
    channel_mask_probability=0.4,          # `cmask`: each of the 12 map channels zeroed with probability 0.4 (train only)
    mean_teacher_weight=1.0, mean_teacher_ema=0.99,   # `mteach`, `mt_ema`
    dldl_soft_label_sd_mmhg=2.0,           # DLDL soft label SD (DbpMultiStreamCnn only)
    selector_lr_multiplier=10.0,           # `lsel_lr` (DbpLearnedBinSelectorCnn)
    selector_quality_weight=0.1,           # `lq`
    selector_temperature=0.5,              # `lsel_ts`
)


class DbpStreamNetwork(nn.Module):
    """Common body of the three DBP networks: stream A CNN + one CNN per extra stream + head.

    extra_stream_channels: channels of every extra stream, e.g. (3, 12, 12, 12).  n_outputs: 2 (z-scored SBP, DBP) or
    2 * 101 (DLDL logits).  The embedding size is 128 + 64 * len(extra_stream_channels).
    """

    def __init__(self, extra_stream_channels, n_outputs=2, num_members=NUM_MEMBERS, head_dropout=DBP_TRAINING_RECIPE["head_dropout"]):
        super().__init__()
        self.num_members, self.head_dropout = num_members, head_dropout
        self.extra_stream_channels = tuple(int(c) for c in extra_stream_channels)
        self.me = MapCnnEncoder(NUM_MAP_CHANNELS, NUM_POSITION_CHANNELS, use_se=False, groups=num_members)
        self.f2s = nn.ModuleList([GroupedConvStack(c + NUM_POSITION_CHANNELS, 32, num_members) for c in self.extra_stream_channels])
        self.embedding_dim = 128 + 64 * len(self.extra_stream_channels)
        self.h1 = GroupedLinear(self.embedding_dim, 32, num_members)
        self.h2 = GroupedLinear(32, n_outputs, num_members)
        self.label_mean = self.label_std = None
        self.target_column = 1

    def _to_members(self, x):
        if x.dim() == 4:
            x = x[:, None].expand(-1, self.num_members, -1, -1, -1)
        return x

    def embed_selected(self, x, row_factor=None):
        """Embedding of the cube x (B, G, C, R, F) with C = 14 + sum(streams) -> (B, G, embedding_dim).

        row_factor (B, G, R), optional: multiplies the 12 map channels per range row (the learned selector passes ~1 here,
        see `LearnedBinSelector`).  Stream A: maps + positions -> `me`; stream i: [stream i channels, positions] -> `f2s[i]`
        -> (B, G, 32, T) -> [mean, max] over T (64-d).  Concatenation order: A, stream 0, stream 1, ...
        """
        B, G, _, R, F_ = x.shape
        maps = x[:, :, :NUM_MAP_CHANNELS]
        positions = x[:, :, NUM_MAP_CHANNELS:NUM_MAP_CHANNELS + NUM_POSITION_CHANNELS]
        if row_factor is not None:
            maps = maps * row_factor[:, :, None, :, None]
        parts = [mean_max_pool(self.me(maps.reshape(B, G * NUM_MAP_CHANNELS, R, F_), positions))]      # (B, G, 128)
        offset = NUM_MAP_CHANNELS + NUM_POSITION_CHANNELS
        for stream, channels in zip(self.f2s, self.extra_stream_channels):
            xs = torch.cat([x[:, :, offset:offset + channels], positions], 2)                          # (B, G, c + 2, R, F)
            offset += channels
            h = stream(xs.reshape(B, G * (channels + NUM_POSITION_CHANNELS), R, F_))                   # (B, G * 32, R // 2, F // 4)
            t = h.view(B, G, 32, -1)
            parts.append(torch.cat([t.mean(-1), t.amax(-1)], -1))                                      # (B, G, 64)
        return torch.cat(parts, -1)

    def embed(self, x):
        """Frozen window embedding (B, G, embedding_dim) from the input cube (see the module docstring)."""
        return self.embed_selected(self._to_members(x))

    def head(self, z):
        """z (B, G, D) -> (B, G, 2): h2(gelu(h1(dropout(z, 0.5))))."""
        return self.h2(F.gelu(self.h1(F.dropout(z, self.head_dropout, self.training))))

    def forward(self, x):
        """x (B, G, C, R, F) -> z-scored (SBP, DBP) head output (B, G, 2)."""
        return self.head(self.embed(x))

    @classmethod
    def from_checkpoint(cls, path):
        """Load `weights/<name>.pt`.  Returns (model in eval mode, stats dict).

        stats: ym, ys (label mean / SD, (2,)), cen, col, k, seeds, the map standardisation muw_, sdw_ (1, 12, 18, 40) (+ mw_, kcm),
        mu2, sd2 (extra streams), BINS (18 absolute bins 3-20), S_ (search region 4-20), specs (bin-selection rule), npos, NX2, and for
        the selector network jS_, fbm_, fbs_, fcm_, fcs_ (selector feature standardisation).  The embedding standardisation
        used by the ridge lives in G1_ridge.npz (the `_z.npz` files hold the in-sample embeddings, not statistics).
        """
        ckpt = read_checkpoint(path)
        model = cls._from_hp(ckpt["build_args"][1], ckpt["G"])
        model.load_state_dict(ckpt["state"])
        model.eval()
        stats = checkpoint_stats(ckpt, ["ym", "ys", "muw_", "sdw_", "mw_", "kcm", "mu2", "sd2", "BINS", "S_", "specs", "npos",
                                        "NX2", "jS_", "fbm_", "fbs_", "fcm_", "fcs_"])
        stats.update(cen=ckpt["cen"], col=ckpt["col"], k=ckpt["k"], seeds=ckpt["seeds"])
        model.label_mean, model.label_std, model.target_column = stats["ym"], stats["ys"], ckpt["col"]
        return model, stats

    def predict_mmhg(self, x):
        """Head prediction of the target (DBP) in mmHg, (B, G) numpy (not the deployed predictor, see the module docstring)."""
        with torch.no_grad():
            out = self.forward(x).cpu().numpy()
        return (out * np.asarray(self.label_std) + np.asarray(self.label_mean))[:, :, self.target_column]


class DbpMultiStreamCnn(DbpStreamNetwork):
    """BSXaDHn_dbp: streams bsm (3) + xr_rx (12) + xra_rx (12) + hf (12) (per-RX-channel coherency streams); 384-d embedding.

    The head is a label-distribution (DLDL) head: h2 outputs 2 x 101 logits over the z-score grid -5 .. 5 (step 0.1) and the
    network output is the expectation sum_k softmax(logits)_k grid_k per target.  Training loss = DLDL (below) * LDS weights
    + 0.5 * (1 - CCC) + 1.0 * mean-teacher consistency.
    """

    def __init__(self, extra_stream_channels=(3, 12, 12, 12), num_members=NUM_MEMBERS, head_dropout=0.5):
        super().__init__(extra_stream_channels, 2 * len(DLDL_GRID), num_members, head_dropout)

    def head(self, z):
        """z (B, G, D) -> expected z-scored (SBP, DBP) (B, G, 2); `last_logits` (B, G, 2, 101) is kept for the loss."""
        out = super().head(z)
        self.last_logits = out.view(*out.shape[:-1], 2, len(DLDL_GRID))
        return dldl_expectation(self.last_logits)

    @classmethod
    def _from_hp(cls, hp, num_members):
        assert hp.get("dldl"), "DbpMultiStreamCnn expects the DLDL head"
        return cls(hp["x2g"], num_members, hp["drop"])


class DbpSubBinAugmentedCnn(DbpStreamNetwork):
    """BSXaHA_dbp: streams bsm (3) + xr (3) + xra (3) + hf (12); 384-d embedding; plain 2-output head (Huber).

    "Sub-bin augmented": the TRAINING set contains, besides the standard range reading (offset 0), the 8 sub-bin range readings
    of each window (go +-1 = +-0.5 bin, +-3 = +-0.25, +-4 = +-0.125, +-5 = +-0.375 bin; same labels), so the embedding is
    trained on, and test windows are averaged over, several range-grid alignments.  Loss = Huber * LDS + 0.5 CCC + mean teacher.
    """

    def __init__(self, extra_stream_channels=(3, 3, 3, 12), num_members=NUM_MEMBERS, head_dropout=0.5):
        super().__init__(extra_stream_channels, 2, num_members, head_dropout)

    @classmethod
    def _from_hp(cls, hp, num_members):
        return cls(hp["x2g"], num_members, hp["drop"])


class LearnedBinSelector(nn.Module):
    """Per-member scorer of the 17 candidate range rows (absolute bins S0 .. S0 + 16 = 4 .. 20), choosing the K = 5 best.

    score_b = theta[round(b - chest_index) clipped to [RMIN, RMAX]] + h_b,    h_b = l2(gelu(l1([band features_b (8), Fourier(b - c*)])))
    theta (G, 27): a learned prior over the offset to the chest bin (initialised to +A inside the legacy crop `chest:1:5`
    and -A - 0.05 d outside, d = distance to the crop, A = 1); h: small MLP (15 -> 16 -> 1, last layer zero-initialised) of the 8
    label-free band features of the row and 7 Fourier features of (b - chest fraction) / 5.
    Parameters: theta, l1.w/b, l2.w/b (the legacy names `lsel.*`).
    """

    def __init__(self, num_members=NUM_MEMBERS, crop_offset=1, crop_size=5, num_rows=17, first_bin=4, num_band_features=8, amplitude=1.0):
        super().__init__()
        self.num_members, self.num_rows, self.first_bin = num_members, num_rows, first_bin
        self.rmin, self.rmax = first_bin - 16, first_bin + num_rows - 1 - 6              # chest gate 6-16
        offsets = np.arange(self.rmin, self.rmax + 1)
        d = np.where(offsets < crop_offset, crop_offset - offsets,
                     np.where(offsets > crop_offset + crop_size - 1, offsets - (crop_offset + crop_size - 1), 0))
        theta = np.where(d == 0, amplitude, -amplitude - 0.05 * d).astype(np.float32)
        self.theta = nn.Parameter(torch.tensor(theta)[None].repeat(num_members, 1))
        self.l1 = GroupedLinear(num_band_features + 7, 16, num_members)
        self.l2 = GroupedLinear(16, 1, num_members, init="zero")
        self.register_buffer("bins", torch.arange(first_bin, first_bin + num_rows, dtype=torch.float32), persistent=False)

    @staticmethod
    def fourier(u):
        """u (...,) = (bin - reference) / 5 -> (..., 7): [u, sin(w u), cos(w u)] with w = (5 / 21) 2 pi {1, 2, 4}."""
        ang = u[..., None] * (5.0 / 21.0) * 2 * math.pi * torch.tensor([1.0, 2.0, 4.0], device=u.device)
        return torch.cat([u[..., None], torch.sin(ang), torch.cos(ang)], -1)

    def forward(self, band_features, chest_fraction, chest_index):
        """band_features (B, G, 17, 8), chest_fraction / chest_index (B, G) -> (score, h), both (B, G, 17)."""
        B = band_features.shape[0]
        bins = self.bins[None, None]                                                    # (1, 1, 17)
        offset = (bins - chest_index[..., None]).round().long().clamp(self.rmin, self.rmax) - self.rmin   # (B, G, 17)
        theta = torch.gather(self.theta[None].expand(B, -1, -1), 2, offset)
        features = torch.cat([band_features, self.fourier((bins - chest_fraction[..., None]) / 5.0)], -1)
        h = self.l2(F.gelu(self.l1(features)))[..., 0]
        return theta + h, h


class DbpLearnedBinSelectorCnn(DbpStreamNetwork):
    """NXa2n_dbp: DBP CNN with streams bsm (3) + xr (3) + xra (3) whose 5 range rows are chosen by a LEARNED selector.

    Input: the whole search region x (B, G, 23, 17, 40) (see the module docstring).  `select` scores the 17 rows with
    `LearnedBinSelector`, keeps the 5 best (sorted by range) of all 12 map channels and of the 9 stream channels, replaces the
    position channels by the positions of the chosen rows, and `embed` runs the common body on (B, G, 23, 5, 40) -> 320-d.
    Training adds the selector losses (`selector_quality_loss`, weight 0.1) and a 10x learning rate on the selector parameters.
    """

    def __init__(self, extra_stream_channels=(3, 3, 3), num_members=NUM_MEMBERS, head_dropout=0.5, crop_offset=1, crop_size=5,
                 num_rows=17, first_bin=4):
        super().__init__(extra_stream_channels, 2, num_members, head_dropout)
        self.crop_size = crop_size
        self.first_bin = first_bin
        self.lsel = LearnedBinSelector(num_members, crop_offset, crop_size, num_rows, first_bin)   # registered last as in the legacy net
        self.selector_temperature = DBP_TRAINING_RECIPE["selector_temperature"]

    @classmethod
    def _from_hp(cls, hp, num_members):
        assert hp.get("lsel") and not hp.get("lsel_cont") and not hp.get("lsel_frozen") and not hp.get("csel") and not hp.get("cselavg")
        return cls(hp["x2g"], num_members, hp["drop"], crop_offset=hp["_o"], crop_size=hp["_k"], num_rows=hp["_ns"], first_bin=hp["_s0"])

    def select(self, x):
        """x (B, G, 23, 17, F) whole-region pack -> (selected (B, G, 23, 5, F), row_factor (B, G, 5)).

        Channels of x: 0-11 standardised maps; 12 = selector pack: [:8] band features per row (standardised with fbm_, fbs_),
        [0, F-2] chest fraction, [0, F-1] chest index (rounded bin); 13 = per-channel features (not read at inference);
        14-22 extra streams.  Rows chosen: indices of the top-5 scores, sorted ascending.  Position channels of the output:
        ((b - 14) / 5, (b - chest fraction) / 5) for the absolute bin b = first_bin + row.
        row_factor = 1 + m - stopgrad(m) with m = sigmoid((score - threshold) / 0.5), threshold = mean of the 5th and 6th best
        score (stop-gradient): numerically ~1 (it only carries the straight-through gradient to the scorer in training).
        """
        B, G, _, _, F_ = x.shape
        K = self.crop_size
        maps, band = x[:, :, :NUM_MAP_CHANNELS], x[:, :, NUM_MAP_CHANNELS, :, :8]
        chest_fraction, chest_index = x[:, :, NUM_MAP_CHANNELS, 0, F_ - 2], x[:, :, NUM_MAP_CHANNELS, 0, F_ - 1]
        score, h = self.lsel(band, chest_fraction, chest_index)                          # (B, G, 17)
        self.last_score, self.last_h = score, h
        top = score.topk(K + 1, -1).values
        idx = score.topk(K, -1).indices.sort(-1).values                                  # (B, G, K)
        threshold = (0.5 * (top[..., K - 1] + top[..., K])).detach()
        soft = torch.sigmoid((score - threshold[..., None]) / self.selector_temperature)
        row_factor = (1.0 + soft - soft.detach()).gather(-1, idx)                        # (B, G, K)
        selected_maps = maps.gather(3, idx[:, :, None, :, None].expand(B, G, NUM_MAP_CHANNELS, K, F_))
        bin_abs = idx.float() + self.first_bin
        positions = torch.stack([(bin_abs - 14.0) / 5.0, (bin_abs - chest_fraction[..., None]) / 5.0], 2)[..., None]
        positions = positions.expand(B, G, 2, K, F_)
        n_streams = sum(self.extra_stream_channels)
        streams = x[:, :, 14:14 + n_streams].gather(3, idx[:, :, None, :, None].expand(B, G, n_streams, K, F_))
        return torch.cat([selected_maps, positions, streams], 2), row_factor

    def embed(self, x):
        """Frozen embedding (B, G, 320) of the whole-region pack x (B, G, 23, 17, 40) (or shared (B, 23, 17, 40))."""
        selected, row_factor = self.select(self._to_members(x))
        return self.embed_selected(selected, row_factor)


# ----------------------------------------------------------------------------------------------------------------------
# Training losses (exact legacy formulas; z-scored labels, (B, G, 2) = batch x member x target)
# ----------------------------------------------------------------------------------------------------------------------
def dldl_expectation(logits):
    """Expectation of the softmax over the DLDL grid.  logits (B, G, 2, 101) -> (B, G, 2)."""
    grid = DLDL_GRID.to(logits.device)
    return (torch.softmax(logits.float(), -1) * grid).sum(-1)


def dldl_loss(logits, y, soft_label_sd, lam=1.0):
    """Label-distribution-learning loss (legacy `bloss_n10.dldl`).

    logits (B, G, 2, 101), y (B, G, 2) z-scored, soft_label_sd (2,) = 2 mmHg / ys per target.  Soft label
    q_k propto exp(-(grid_k - y)^2 / (2 sd^2)); per element: KL(q || softmax(logits)) + lam * |E_p[grid] - y| (lam 1).
    Returns (B, G, 2).
    """
    grid = DLDL_GRID.to(logits.device)
    log_p = torch.log_softmax(logits.float(), -1)
    sd = torch.as_tensor(np.asarray(soft_label_sd, np.float32), device=logits.device)[None, None, :, None]
    log_q = -(grid - y[..., None]) ** 2 / (2.0 * sd ** 2)
    log_q = log_q - torch.logsumexp(log_q, -1, keepdim=True)
    kl = (log_q.exp() * (log_q - log_p)).sum(-1)
    expectation = (log_p.exp() * grid).sum(-1)
    return kl + lam * (expectation - y).abs()


def dbp_supervised_loss(elementwise_loss, pred, y, sample_weights, ccc_weight=DBP_TRAINING_RECIPE["ccc_weight"]):
    """Supervised part of the DBP loss: sum_g mean_{b,t}[ w * element ] + ccc_weight * sum_{g,t} (1 - CCC).

    elementwise_loss (B, G, 2): Huber (layers.huber_per_element(pred, y)) for the plain head, `dldl_loss(...)` for DbpMultiStreamCnn;
    pred (B, G, 2) the network output (for DLDL the expectation); sample_weights (B, G, 2) LDS weights
    (layers.label_density_weights, sigma 5).  Both targets are trained (no `tw`).
    """
    loss = (elementwise_loss * sample_weights).mean((0, 2)).sum()
    return loss + ccc_weight * concordance_term(pred, y)


def channel_mask(x, probability=DBP_TRAINING_RECIPE["channel_mask_probability"]):
    """Training augmentation `cmask`: each of the 12 map channels is zeroed (= standardised mean) with probability 0.4.

    x (B, G, C, R, F); only channels 0-11 can be masked (position and stream channels are kept).
    """
    B, G, C = x.shape[:3]
    active = torch.zeros(C, dtype=torch.bool, device=x.device)
    active[:NUM_MAP_CHANNELS] = True
    mask = (torch.rand(B, G, C, device=x.device) < probability) & active
    return x.masked_fill(mask.view(B, G, -1, 1, 1), 0.0)


def mean_teacher_loss(student_prediction, teacher_prediction, weight, step, steps):
    """Mean-teacher consistency on UNLABELLED windows (legacy hp `mteach` = 1).

    A teacher network (a copy of the student, kept in train mode, no gradient; its BatchNorm buffers are copied from the student) predicts
    the NEXT window of the same unlabelled session; the student predicts a random unlabelled window u:
        L = weight * ramp * sum_g mean_{b,t} (student(window_u) - teacher(window_next(u)))^2,  ramp = min(1, (step + 1) / max(1, steps // 3)).
    The unlabelled pool = all training windows (labels unused) + unlabelled windows of the unlabelled trial recordings (other people).
    After each optimiser step the teacher is updated by `update_mean_teacher`.
    """
    ramp = min(1.0, (step + 1) / max(1, steps // 3))
    return weight * ramp * ((student_prediction - teacher_prediction) ** 2).mean((0, 2)).sum()


@torch.no_grad()
def update_mean_teacher(teacher, student, ema=DBP_TRAINING_RECIPE["mean_teacher_ema"]):
    """teacher <- ema * teacher + (1 - ema) * student for the parameters; buffers (BN statistics) copied from the student."""
    for p_teacher, p_student in zip(teacher.parameters(), student.parameters()):
        p_teacher.mul_(ema).add_(p_student.detach(), alpha=1 - ema)
    for b_teacher, b_student in zip(teacher.buffers(), student.buffers()):
        b_teacher.copy_(b_student)


def selector_quality_loss(score_h, cardiac_snr_z, weight=DBP_TRAINING_RECIPE["selector_quality_weight"]):
    """Label-free quality supervision of the bin selector (ListNet), hp `lq` = 0.1.

    score_h (B, G, 17) the selector's learned part h; cardiac_snr_z (B, G, 17) the z-scored (over the 17 rows of the window)
    cardiac SNR of each row (band feature column 4 of the packed features, same for all members).
    L = weight * sum_g mean_b [ - sum_r softmax(snr)_r log_softmax(h)_r ].
    The selector parameters use a 10x learning rate.
    """
    target = torch.softmax(cardiac_snr_z, -1)
    return weight * (-(target * torch.log_softmax(score_h, -1)).sum(-1)).mean(0).sum()
