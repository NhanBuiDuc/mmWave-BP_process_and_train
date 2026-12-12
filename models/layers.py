"""Grouped layers shared by all networks.

Every deployed network is trained as an ensemble of G = 12 independent members (one per random seed) that share one
forward pass.  Member g owns slice g of every parameter, and the members never exchange information.  All tensors
therefore carry the member axis G right after the batch axis:

    activations  (B, G, ...)           B = batch of windows, G = members
    linear       weight (G, d_in, d_out), bias (G, d_out)
    layer norm   weight / bias (G, d)
    conv         Conv2d(G * c_in, G * c_out, groups=G): the channel axis of an image is (G * c) member-major,
                 i.e. channels [g * c, (g + 1) * c) belong to member g.

The parameter names and shapes are exactly those of the saved checkpoints (`weights/*.pt`, key `state`).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_MEMBERS = 12


class GroupedLinear(nn.Module):
    """One linear map per member.

    x (B, G, ..., d_in) -> (B, G, ..., d_out); member g uses weight[g] (d_in, d_out) and bias[g] (d_out).
    Parameters: `w` (G, d_in, d_out), `b` (G, d_out) (None when bias=False).
    init: "default" = PyTorch Linear init U(-1/sqrt(d_in), 1/sqrt(d_in)), "xavier" = Xavier uniform weight and zero
    bias, "zero" = all zeros.  (Only matters for training; the weights are loaded from checkpoints.)
    """

    def __init__(self, d_in, d_out, groups=NUM_MEMBERS, bias=True, init="default"):
        super().__init__()
        self.groups = groups
        bound = 1 / math.sqrt(d_in)
        w = torch.empty(groups, d_in, d_out).uniform_(-bound, bound)
        if init == "xavier":
            a = math.sqrt(6 / (d_in + d_out))
            w.uniform_(-a, a)
        elif init == "zero":
            w.zero_()
        self.w = nn.Parameter(w)
        if bias:
            b = torch.empty(groups, d_out).uniform_(-bound, bound) if init == "default" else torch.zeros(groups, d_out)
            self.b = nn.Parameter(b)
        else:
            self.b = None

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(shape[0], self.groups, -1, shape[-1])            # (B, G, N, d_in)
        y = torch.einsum("bgni,gio->bgno", flat, self.w)                  # (B, G, N, d_out)
        if self.b is not None:
            y = y + self.b[None, :, None]
        return y.reshape(*shape[:-1], y.shape[-1])


class GroupedLayerNorm(nn.Module):
    """Layer norm over the last axis with a separate scale / shift per member.

    x (B, G, ..., d) -> same shape.  Parameters: `w` (G, d) init 1, `b` (G, d) init 0.
    """

    def __init__(self, d, groups=NUM_MEMBERS):
        super().__init__()
        self.groups = groups
        self.w = nn.Parameter(torch.ones(groups, d))
        self.b = nn.Parameter(torch.zeros(groups, d))

    def forward(self, x):
        shape = [1, self.groups] + [1] * (x.dim() - 3) + [x.shape[-1]]
        return F.layer_norm(x, (x.shape[-1],)) * self.w.view(shape) + self.b.view(shape)


class GroupedConvBlock(nn.Sequential):
    """3 x 3 convolution (padding 1) + batch norm + GELU, one independent convolution per member.

    Input (B, G * c_in, H, W) -> (B, G * c_out, H, W).  Children (legacy parameter names): `0` = Conv2d(G * c_in,
    G * c_out, 3, padding=1, groups=G) -> weight (G * c_out, c_in, 3, 3); `1` = BatchNorm2d(G * c_out) (statistics are
    per member because every channel is normalised separately); `2` = GELU.
    """

    def __init__(self, c_in, c_out, groups=NUM_MEMBERS):
        super().__init__(
            nn.Conv2d(groups * c_in, groups * c_out, 3, padding=1, groups=groups),
            nn.BatchNorm2d(groups * c_out),
            nn.GELU(),
        )


class GroupedConvStack(nn.Sequential):
    """The 3-stage convolution encoder used by every map network (children named `0` ... `4` as in the checkpoints).

    [ConvBlock(c_in, 16), MaxPool(1, 2), ConvBlock(16, 32), MaxPool(2, 2), ConvBlock(32, c_last)]
    (B, G * c_in, R, F) -> (B, G * c_last, R // 2, F // 4)   (R range bins, F frequency cells; floor division).
    """

    def __init__(self, c_in, c_last, groups=NUM_MEMBERS):
        super().__init__(
            GroupedConvBlock(c_in, 16, groups), nn.MaxPool2d((1, 2)),
            GroupedConvBlock(16, 32, groups), nn.MaxPool2d(2),
            GroupedConvBlock(32, c_last, groups),
        )


class MapCnnEncoder(nn.Module):
    """Grouped CNN encoder of one (range x frequency) map stream, shared by all six map networks.

    forward(maps, positions):
        maps       (B, G * C, R, F)    C = 12 virtual-channel maps of every member, channel axis member-major
        positions  (B, G, P, R, F)     P = 2 position channels (absolute bin, bin relative to the chest bin)
        1. optional squeeze-and-excitation gate (`use_se`, SBP networks): s = mean over (R, F) -> (B, G, C);
           w = sigmoid(se2(gelu(se1(s)))) with se1: C -> C // 2, se2: C // 2 -> C; maps = maps * w (B, G*C, 1, 1)
        2. concatenate the position channels -> (B, G * (C + P), R, F)
        3. conv stack f (3 x [conv3x3 + BN + GELU], MaxPool (1,2) then (2,2)) -> (B, G * 64, R // 2, F // 4)
        4. returns tokens (B, G, T, 64) with T = (R // 2) * (F // 4) (one token per output cell)
    Parameters (legacy names): `se1.w/b`, `se2.w/b` (only with SE), `f.*` (GroupedConvStack).
    """

    def __init__(self, map_channels=12, position_channels=2, use_se=False, groups=NUM_MEMBERS):
        super().__init__()
        self.groups, self.map_channels, self.out_channels = groups, map_channels, 64
        if use_se:
            hidden = max(1, map_channels // 2)
            self.se1 = GroupedLinear(map_channels, hidden, groups)
            self.se2 = GroupedLinear(hidden, map_channels, groups)
        self.use_se = use_se
        self.f = GroupedConvStack(map_channels + position_channels, 64, groups)

    def forward(self, maps, positions):
        B, _, R, F_ = maps.shape
        G, C = self.groups, self.map_channels
        if self.use_se:
            s = maps.view(B, G, C, -1).mean(-1)                           # (B, G, C) channel descriptors
            w = torch.sigmoid(self.se2(F.gelu(self.se1(s))))              # (B, G, C) gates in (0, 1)
            maps = maps * w.reshape(B, G * C, 1, 1)
        x = torch.cat([maps.view(B, G, C, R, F_), positions], 2)          # (B, G, C + P, R, F)
        h = self.f(x.reshape(B, -1, R, F_))                               # (B, G * 64, R // 2, F // 4)
        return h.view(B, G, 64, -1).transpose(2, 3)                       # (B, G, T, 64)


def mean_max_pool(tokens):
    """tokens (B, G, T, c) -> (B, G, 2c): concatenation of the mean and the maximum over the T tokens."""
    return torch.cat([tokens.mean(2), tokens.amax(2)], -1)


def standardise_maps(x, dims, eps=1e-6):
    """Per-sample, per-channel z-score over the spatial axes `dims` (legacy `inorm`): (x - mean) / (std + eps).

    std is the unbiased (n - 1) standard deviation, as `torch.Tensor.std` default.
    """
    return (x - x.mean(dims, keepdim=True)) / (x.std(dims, keepdim=True) + eps)


def drop_path(x, p, training):
    """Stochastic depth per (sample, member): x (B, G, ...) is zeroed with probability p, kept values scaled 1 / (1 - p)."""
    if not training or p == 0:
        return x
    keep = (torch.rand(x.shape[0], x.shape[1], *([1] * (x.dim() - 2)), device=x.device) >= p).to(x.dtype)
    return x * keep / (1 - p)


def grouped_attention(q, k, v, heads, dropout, training, bias=None):
    """Multi-head scaled dot-product attention for all members at once.

    q (B, G, Tq, d), k / v (B, G, Tk, d) -> (B, G, Tq, d).  bias (G, heads, Tq, Tk): optional additive logit bias.
    """
    B, G, Tq, d = q.shape
    Tk = k.shape[2]

    def split(t, T):                                                      # (B, G, T, d) -> (B*G, heads, T, d/heads)
        return t.reshape(B, G, T, heads, d // heads).permute(0, 1, 3, 2, 4).reshape(B * G, heads, T, d // heads)

    mask = None if bias is None else bias[None].expand(B, -1, -1, -1, -1).reshape(B * G, heads, Tq, Tk)
    a = F.scaled_dot_product_attention(split(q, Tq), split(k, Tk), split(v, Tk), attn_mask=mask,
                                       dropout_p=dropout if training else 0.0)
    return a.reshape(B, G, heads, Tq, d // heads).permute(0, 1, 3, 2, 4).reshape(B, G, Tq, d)


class GroupedTransformerBlock(nn.Module):
    """Pre-norm Transformer block per member with LayerScale and optional drop path.

    x (B, G, T, d) [+ pos (1, G, T, d) added to the attention input] -> (B, G, T, d):
        h = n1(x) (+ pos); x = x + drop_path(g1 * o(attention(qkv(h))));
        x = x + drop_path(g2 * m2(dropout(gelu(m1(n2(x))))))
    Parameters: n1.*, n2.* (GroupedLayerNorm), qkv (d -> 3d, xavier), o, m1 (d -> 2d), m2 (2d -> d), g1, g2 (G, d)
    LayerScale vectors initialised with `layer_scale`.
    """

    def __init__(self, d, heads, groups=NUM_MEMBERS, dropout=0.1, layer_scale=1.0, drop_path_p=0.0):
        super().__init__()
        self.n1, self.n2 = GroupedLayerNorm(d, groups), GroupedLayerNorm(d, groups)
        self.qkv, self.o = GroupedLinear(d, 3 * d, groups, init="xavier"), GroupedLinear(d, d, groups)
        self.m1, self.m2 = GroupedLinear(d, 2 * d, groups), GroupedLinear(2 * d, d, groups)
        self.g1 = nn.Parameter(torch.full((groups, d), float(layer_scale)))
        self.g2 = nn.Parameter(torch.full((groups, d), float(layer_scale)))
        self.heads, self.dropout, self.drop_path_p = heads, dropout, drop_path_p

    def forward(self, x, pos=None, bias=None):
        h = self.n1(x) if pos is None else self.n1(x) + pos
        q, k, v = self.qkv(h).chunk(3, -1)
        attn = grouped_attention(q, k, v, self.heads, self.dropout, self.training, bias)
        x = x + drop_path(self.g1[None, :, None] * self.o(attn), self.drop_path_p, self.training)
        m = self.m2(F.dropout(F.gelu(self.m1(self.n2(x))), self.dropout, self.training))
        return x + drop_path(self.g2[None, :, None] * m, self.drop_path_p, self.training)


def label_density_weights(y, person_labels, sigma=5.0):
    """Label-distribution-smoothing (LDS) sample weights, legacy hp `lds` (sigma in mmHg, default 5).

    y (N, 2) window labels in mmHg (SBP, DBP); person_labels (P, 2) one label per training person.
    density_t(i) = sum_p exp(-(y_i,t - label_p,t)^2 / (2 sigma^2));  w = density^-0.5;  w / mean(w) per target.
    Returns float64 (N, 2) weights with mean 1 per column (rare labels weigh more).
    """
    y, lab = torch.as_tensor(y, dtype=torch.float64), torch.as_tensor(person_labels, dtype=torch.float64)
    dens = torch.exp(-(y[:, None, :] - lab[None, :, :]) ** 2 / (2 * sigma ** 2)).sum(1)      # (N, 2)
    w = dens ** -0.5
    return w / w.mean(0, keepdim=True)


def huber_per_element(pred, target):
    """torch Huber loss (delta = 1), no reduction.  Targets are z-scored, so delta = 1 SD."""
    return F.huber_loss(pred, target, reduction="none")


def concordance_term(pred, target, target_weights=None):
    """sum over members and targets of (1 - CCC) of the mini-batch (legacy `ccc` loss, before the weight).

    pred, target (B, G, T).  CCC = 2 cov / (var_p + var_y + (mean_p - mean_y)^2 + 1e-6) with population variances,
    computed over the batch axis.  target_weights (T,): per-target weight (legacy `tw`), default 1.
    """
    pm, ym = pred.mean(0, keepdim=True), target.mean(0, keepdim=True)
    cov = ((pred - pm) * (target - ym)).mean(0)                           # (G, T)
    ccc = 2 * cov / (pred.var(0, unbiased=False) + target.var(0, unbiased=False) + (pm - ym)[0] ** 2 + 1e-6)
    return ((1 - ccc) * (1.0 if target_weights is None else target_weights)).sum()


def read_checkpoint(path):
    """Load a `weights/<InternalName>.pt` file on CPU (a plain dict: `state`, `build_args`, `loc`, `cen`, `col`, `k`, ...)."""
    return torch.load(path, map_location="cpu", weights_only=False)


def checkpoint_stats(checkpoint, names):
    """Pick the named constants of `checkpoint["loc"]` (the trainer's local variables saved with the weights) as numpy arrays.

    Missing or None entries are returned as None; torch tensors become numpy arrays; scalars stay scalars.
    """
    loc, stats = checkpoint["loc"], {}
    for name in names:
        value = loc.get(name)
        stats[name] = value.cpu().numpy() if isinstance(value, torch.Tensor) else value
    return stats
