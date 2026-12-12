"""Building blocks shared by the three beat-token Transformers (SBP 10 s, SBP 20 s, DBP).

Everything here is plain PyTorch.  Twelve independently trained members (random seeds) are stored in ONE module: every
weight has a leading member axis ``G`` and a batch carries the member axis as its second dimension, ``(B, G, ...)``.
Members never mix.

Contents
--------
* member-grouped layers (``GroupedLinear``, ``GroupedLayerNorm``, ``drop_path``) come from ``layers.py``,
* ``AxialSublayer``        pre-norm attention + MLP over one axis of a token tensor,
* ``BeatAxialTransformer`` the network itself (per-band conv stem -> embeddings -> axial attention -> attention pooling -> head),
* ``BeatBlock`` / ``chest_anchored_block`` / ``standardise_block``   the model input and how it is cut from the token array,
* ``BeatStatistics``       the normalisation constants stored next to the weights,
* ``predict_members``      the inference path (standardise, chunk, forward, de-standardise, pick the BP column),
* ``chest_candidate_predictions`` / ``sbp_candidate_readout`` / ``dbp_candidate_readout``   chest-candidate test-time augmentation,
* the training losses and regularisers (``lds_weights``, ``huber_lds_loss``, ``concordance_loss``, ``wasserstein1_loss``,
  ``beat_training_loss``, ``drop_beats``, ``drop_transmitters``, ``drop_channel_tokens``, ``loop_augmentation``).

Tensor conventions (B = batch of windows, G = members = 12, K = beat slots, C = 33 token channels, NB = 2 bands, S = 64 samples, d = 64)
  token waveforms  w  (B, G, K, C, NB, S)   band 0 = displacement 0.7-20 Hz, band 1 = SCG envelope 0.7-8 Hz; 64 samples per beat
  beat mask        m  (B, G, K) bool        True = real beat (False = padding slot)
  beat time        tk (B, G, K)             beat time divided by the window length
  beat scalars     bs (B, G, K, 2)          standardised (RR_k / T, T)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import GroupedLayerNorm, GroupedLinear as _GroupedLinear, drop_path

# --------------------------------------------------------------------------------------------------------------- constants
RANGE_BIN_M = 0.04682                    # metres per range bin used by the distance embedding (legacy DIST_PER_BIN)
N_MEMBERS = 12                           # seeds 0-11 trained together
N_CHANNELS = 33                          # token channels of one block = 3 TX x 11 range bins
N_TX = 3                                 # TX slots in the token array (TX 1, 3, 2)
N_BINS_BLOCK = 11                        # range bins of one block (anchored at the chest bin)
N_BINS_SEARCH = 16                       # range bins of the stored token array per TX (absolute bins 4 ... 19)
FIRST_SEARCH_BIN = 4                     # absolute range bin of token-array bin 0 (legacy beatsel_rb.S0)
N_BANDS = 2
N_SAMPLES = 64                           # samples of one beat window [t_k - 0.3 T, t_k + 0.7 T)
MODEL_DIM = 64
N_HEADS = 4
N_AXIAL_LAYERS = 2                       # axial layer = spatial sublayer + temporal sublayer  -> 4 sublayers
STEM_CHANNELS = (32, 64)
N_PARAMETERS_PER_MEMBER = 195_042

# bin offset (in range bins) of each radar "reading" go, used to carry the chest candidates of reading 0 to the other readings
READING_OFFSET_BINS = {0: 0.0, -1: -0.5, 1: 0.5, 3: 0.25, -3: -0.25, 4: 0.125, -4: -0.125, 5: 0.375, -5: -0.375}
SBP_READINGS = (0, -1, 1, 3, -3)                                  # readings read out by the SBP beat members
DBP_READINGS = (0, -1, 1, 3, -3, 4, -4, 5, -5)                    # readings read out by the DBP beat member


# ------------------------------------------------------------------------------------------ grouped layers (from layers.py)
def member_parameter(n_members: int, *shape: int, std: float = 0.02) -> nn.Parameter:
    """Learned tensor ``(G, *shape)`` initialised N(0, std)."""
    return nn.Parameter(torch.randn(n_members, *shape) * std)


class GroupedLinear(_GroupedLinear):
    """``layers.GroupedLinear`` with the legacy dtype handling of the beat networks (bit-identical to legacy ``zoo_wbn.GLinear``).

    The weight is cast to the dtype of the input before the einsum and the bias to the dtype of the product.  Under bf16 autocast the
    activations of the conv stem are bf16, so the bias is added in bf16 (the plain ``layers.GroupedLinear`` would add the float32 bias and
    return float32).  In float32 both are the same.  Parameter names (w, b) are unchanged.
    """

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(shape[0], self.groups, -1, shape[-1])                                       # (B, G, N, d_in)
        y = torch.einsum("bgni,gio->bgno", flat, self.w.to(x.dtype))                                  # (B, G, N, d_out)
        if self.b is not None:
            y = y + self.b.to(y.dtype)[None, :, None]
        return y.reshape(*shape[:-1], y.shape[-1])


# --------------------------------------------------------------------------------------------------------- axial sublayer
class AxialSublayer(nn.Module):
    """Pre-norm attention + MLP over axis -2 of ``x (B, G, M, T, d)``  (M independent sequences of T tokens).

        x = x + drop_path(gamma_1 * Out(Attention(LN(x))))
        x = x + drop_path(gamma_2 * MLP2(GELU(MLP1(LN(x)))))        MLP: d -> 2d -> d, gamma = LayerScale (init ``layer_scale``)

    ``key_mask (B, G, M, T)`` bool (True = attend) hides padding tokens from the attention.
    """

    def __init__(self, n_members: int, d: int, n_heads: int, drop_path_rate: float, layer_scale: float, dropout: float):
        super().__init__()
        self.n_members, self.n_heads, self.dropout, self.drop_path_rate = n_members, n_heads, dropout, drop_path_rate
        self.attn_norm, self.mlp_norm = GroupedLayerNorm(d, n_members), GroupedLayerNorm(d, n_members)
        self.qkv = GroupedLinear(d, 3 * d, n_members, init="xavier")
        self.out_proj = GroupedLinear(d, d, n_members)
        self.mlp_in, self.mlp_out = GroupedLinear(d, 2 * d, n_members), GroupedLinear(2 * d, d, n_members)
        self.attn_scale = nn.Parameter(torch.full((n_members, d), layer_scale))
        self.mlp_scale = nn.Parameter(torch.full((n_members, d), layer_scale))

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, G, M, T, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).chunk(3, -1)                                  # each (B, G, M, T, d)
        heads = lambda t: t.reshape(B * G * M, T, self.n_heads, d // self.n_heads).transpose(1, 2)   # (B*G*M, H, T, d/H)
        mask = None if key_mask is None else key_mask.reshape(B * G * M, 1, 1, T)
        a = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        a = a.transpose(1, 2).reshape(B, G, M, T, d)
        scale_shape = (1, G, 1, 1, d)
        x = x + drop_path(self.attn_scale.view(scale_shape).to(x.dtype) * self.out_proj(a), self.drop_path_rate, self.training)
        h = self.mlp_out(F.dropout(F.gelu(self.mlp_in(self.mlp_norm(x))), self.dropout, self.training))
        return x + drop_path(self.mlp_scale.view(scale_shape).to(x.dtype) * h, self.drop_path_rate, self.training)


# --------------------------------------------------------------------------------------------------------------- network
class BeatAxialTransformer(nn.Module):
    """Beat-token axial Transformer, 12 members at once.  Shared by RBSt_Laug_sbp, RBS20t_sbp and RBNdm_dbp.

    Token = (beat k, band b).  One token summarises all 33 channels of the block: a per-band conv stem reads the 33 channels as input
    channels (so the channels are mixed by the convolution, not by attention), hence one *spatial* token per (beat, band).

    forward(w, beat_mask, beat_time, beat_scalars, token_mask=None):
      w            (B, G, K, 33, 2, 64)  standardised, clipped, zero on padded beats
      beat_mask    (B, G, K) bool
      beat_time    (B, G, K)             beat time / window length
      beat_scalars (B, G, K, 2)          standardised (RR_k / T, T)
      token_mask   (B, G, 2) bool or None  band tokens kept (training channel dropout); None = all kept
      -> (B, G, 2)  z-scored (SBP, DBP); the caller selects the column of the member's target.

    Data flow (d = 64):
      stem_b   : Conv1d(33 -> 32, k7, s2) GELU Conv1d(32 -> 64, k5, s2) GELU over the 64 samples (grouped over members), then
                 [mean over time, max over time] (B*K, 128) -> Linear 128 -> d, + band embedding        -> (B, G, K, 2, d)
      LN, + Linear(Fourier(distance of the block's mean bin))      (sin / cos at 1, 2, 4, 8, 16 cycles / m, constant per network)
          + Linear(Fourier(beat time / window))  (sin / cos at 0.5, 1, 2, 4, 8)  + Linear(beat scalars)
      2 x [spatial sublayer (attend across the 2 band tokens of one beat) ; temporal sublayer (attend across the K beats of
           one band, padded beats masked)]
      LN, attention pooling with one learned query over all real (beat, band) tokens -> (B, G, d) -> LN -> dropout -> Linear 32 -> GELU -> Linear 2
    """

    def __init__(self, bin_of_channel, n_members: int = N_MEMBERS, n_bands: int = N_BANDS, n_samples: int = N_SAMPLES,
                 d_model: int = MODEL_DIM, n_heads: int = N_HEADS, n_axial_layers: int = N_AXIAL_LAYERS,
                 drop_path_rate: float = 0.1, layer_scale: float = 0.1, dropout: float = 0.1, head_dropout: float = 0.3):
        super().__init__()
        G, d = n_members, d_model
        self.n_members, self.n_bands, self.n_samples, self.d_model, self.head_dropout = G, n_bands, n_samples, d_model, head_dropout
        n_channels = len(bin_of_channel)
        c1, c2 = STEM_CHANNELS
        self.band_stems = nn.ModuleList([
            nn.Sequential(nn.Conv1d(G * n_channels, G * c1, 7, 2, 3, groups=G), nn.GELU(),
                          nn.Conv1d(G * c1, G * c2, 5, 2, 2, groups=G), nn.GELU()) for _ in range(n_bands)])
        self.stem_out_channels = c2
        self.band_projection = nn.ModuleList([GroupedLinear(2 * c2, d, G) for _ in range(n_bands)])
        self.band_embedding = member_parameter(G, n_bands, d)
        self.embedding_norm = GroupedLayerNorm(d, G)
        # distance embedding of the block: the mean absolute bin of the 33 channels, Fourier features (constant)
        distance_m = RANGE_BIN_M * float(np.mean(bin_of_channel))
        # Legacy op order (bit-identical): the distance is rounded to a float32 tensor FIRST, then (2 pi * distance) is a float32
        # product, then times the five frequencies:  ((2 pi) * d32) * f.   (Multiplying the python float 2 pi * d in double first and
        # rounding afterwards differs by 1 float32 ulp.)
        distance = torch.tensor([distance_m], dtype=torch.float32)                                    # (1,)
        angles = 2 * math.pi * distance[:, None] * torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0])[None]      # (1, 5) float32
        self.register_buffer("distance_features", torch.cat([angles.sin(), angles.cos()], -1), persistent=False)   # (1, 10)
        self.distance_projection = GroupedLinear(10, d, G)
        self.register_buffer("time_frequencies", torch.tensor([0.5, 1.0, 2.0, 4.0, 8.0]), persistent=False)
        self.beat_time_projection = GroupedLinear(10, d, G)
        self.beat_scalar_projection = GroupedLinear(2, d, G)
        n_sub = 2 * n_axial_layers
        self.sublayers = nn.ModuleList([
            AxialSublayer(G, d, n_heads, drop_path_rate * (i + 1) / n_sub, layer_scale, dropout) for i in range(n_sub)])
        self.sublayer_kinds = ["spatial", "temporal"] * n_axial_layers
        self.final_norm = GroupedLayerNorm(d, G)
        self.pool_query = member_parameter(G, 1, d)
        self.pool_key_projection = GroupedLinear(d, d, G, init="xavier")
        self.pooled_norm = GroupedLayerNorm(d, G)
        self.head_hidden = GroupedLinear(d, 32, G)
        self.head_out = GroupedLinear(32, 2, G)
        # Present in the stored weights but never used by the forward pass (the per-TX embedding of the per-channel stems;
        # with the grouped stem all channels share one token).  Kept so that the checkpoints load strictly (KNOWN_ISSUES).
        self.unused_tx_embedding = member_parameter(G, N_TX, d)

    def forward(self, w, beat_mask, beat_time, beat_scalars, token_mask=None):
        B, G, K, C, NB, S = w.shape
        d = self.d_model
        # --- per-band conv stem: channels of the block are the conv input channels (grouped over members)
        embeddings = []
        for band in range(NB):
            x = w[..., band, :].permute(0, 2, 1, 3, 4).reshape(B * K, G * C, S)                  # (B*K, G*33, 64)
            h = self.band_stems[band](x).view(B, K, G, self.stem_out_channels, -1)                # (B, K, G, 64, 16)
            h = torch.cat([h.mean(-1), h.amax(-1)], -1).permute(0, 2, 1, 3)                       # (B, G, K, 128)
            embeddings.append(self.band_projection[band](h) + self.band_embedding[None, :, None, band])   # (B, G, K, d)
        e = self.embedding_norm(torch.stack(embeddings, 3))                                       # (B, G, K, NB, d)
        distance = self.distance_projection(self.distance_features[None].expand(G, -1, -1)[None])[0]    # (G, 1, d)
        angle = 2 * math.pi * beat_time[..., None] * self.time_frequencies                        # (B, G, K, 5)
        beat = self.beat_time_projection(torch.cat([angle.sin(), angle.cos()], -1)) + self.beat_scalar_projection(beat_scalars)   # (B, G, K, d)
        t = e + distance[None, :, None] + beat[:, :, :, None]                                     # (B, G, K, NB, d)
        # --- axial attention: spatial over the NB band tokens of a beat, temporal over the K beats of a band
        if token_mask is None:
            token_mask = torch.ones(B, G, NB, dtype=torch.bool, device=w.device)
        spatial_keys = token_mask[:, :, None, :].expand(-1, -1, K, -1)                            # (B, G, K, NB)
        temporal_keys = beat_mask[:, :, None, :].expand(-1, -1, NB, -1)                           # (B, G, NB, K)
        for kind, sublayer in zip(self.sublayer_kinds, self.sublayers):
            if kind == "spatial":
                t = sublayer(t, spatial_keys)
            else:
                t = sublayer(t.transpose(2, 3), temporal_keys).transpose(2, 3)
        t = self.final_norm(t)
        # --- attention pooling over all real (beat, band) tokens
        real = (beat_mask[..., None] & token_mask[:, :, None, :]).reshape(B, G, K * NB)
        tokens = t.reshape(B, G, K * NB, d)
        score = torch.einsum("gqd,bgkd->bgqk", self.pool_query.to(tokens.dtype), self.pool_key_projection(tokens)) / math.sqrt(d)
        attn = score.float().masked_fill(~real[:, :, None], float("-inf")).softmax(-1).to(tokens.dtype)    # (B, G, 1, K*NB)
        pooled = self.pooled_norm(torch.einsum("bgqk,bgkd->bgqd", attn, tokens).reshape(B, G, d))        # (B, G, d)
        hidden = F.gelu(self.head_hidden(F.dropout(pooled, self.head_dropout, self.training)))
        return self.head_out(hidden).float()                                                      # (B, G, 2)

    @classmethod
    def from_checkpoint(cls, path: str) -> tuple["BeatAxialTransformer", "BeatStatistics"]:
        """Load a ``weights/<InternalName>.pt`` beat checkpoint (no legacy imports).  -> (network in eval mode, statistics).

        Checks that the stored architecture is the one implemented here (one group of all 33 channels, per-band conv stem, 2 axial
        layers, no position / gate / selection inputs).  Stored keys are renamed with ``rename_legacy_state``.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        hp, n_members, n_channels, n_bands, n_samples, bins, txs = ckpt["build_args"][:7]
        assert hp["stem"] == "grp" and [list(g) for g in hp["grp"]] == [list(range(n_channels))], "stored net is not the one-group stem"
        assert not any(ckpt["build_args"][7:]) and not ckpt["build_kw"], "stored net uses position / gate inputs"
        assert hp.get("ax_l", 2) == N_AXIAL_LAYERS and hp.get("tx_d", MODEL_DIM) == MODEL_DIM and hp.get("tx_h", N_HEADS) == N_HEADS
        assert hp.get("ax_mode", "axial") == "axial" and hp.get("pool_q", 1) == 1
        loc = ckpt["loc"]
        for key in ("npos", "ngf"):
            assert not int(loc.get(key, 0) or 0), key
        assert not loc.get("BSEL") and not int(loc["hp"].get("test_sub", 0) or 0)
        net = cls(bins, n_members, n_bands, n_samples, MODEL_DIM, N_HEADS, N_AXIAL_LAYERS,
                  float(hp.get("tx_dp", 0.1)), float(hp.get("tx_ls", 0.1)), float(hp.get("tx_p", 0.1)), float(hp["drop"]))
        net.load_state_dict(rename_legacy_state(ckpt["state"]), strict=True)
        net.eval()
        stats = BeatStatistics(
            token_mean=np.asarray(loc["mu"]), token_std=np.asarray(loc["sd"]), scalar_mean=np.asarray(loc["bmu"]),
            scalar_std=np.asarray(loc["bsd"]), label_mean=np.asarray(loc["ym"]), label_std=np.asarray(loc["ys"]),
            centre=float(ckpt["cen"]), output_column=int(ckpt["col"]), test_batch=int(loc["hp"].get("test_batch", 16)),
            use_amp=bool(int(loc["hp"].get("amp", 1))), seeds=list(ckpt["seeds"]), member_shrink=float(ckpt["k"]))
        return net, stats

    def predict(self, stats: "BeatStatistics", block: "BeatBlock", device: str = "cpu", use_amp: bool | None = None) -> np.ndarray:
        """Member predictions in mmHg (N, G) of the checkpoint's target for the windows of ``block`` (see ``predict_members``)."""
        return predict_members(self, stats, block, device, use_amp)


# ---------------------------------------------------------------------------------- checkpoint key mapping (documented)
# The stored state dicts use short research names.  Each dotted component of a stored key is renamed with this table
# (a component never changes meaning, so a per-component map is exact).  Everything else (w, b, 0, 2 ...) is unchanged.
LEGACY_KEY_COMPONENTS = {
    "etx": "unused_tx_embedding", "eband": "band_embedding", "q": "pool_query", "stems": "band_stems", "spj": "band_projection",
    "eln": "embedding_norm", "dpj": "distance_projection", "tpj": "beat_time_projection", "bpj": "beat_scalar_projection",
    "subs": "sublayers", "nf": "final_norm", "kp": "pool_key_projection", "hln": "pooled_norm", "h1": "head_hidden", "h2": "head_out",
    "n1": "attn_norm", "n2": "mlp_norm", "o": "out_proj", "m1": "mlp_in", "m2": "mlp_out", "g1": "attn_scale", "g2": "mlp_scale",
}


def rename_legacy_state(state: dict) -> dict:
    """Stored (research-code) state dict -> state dict of ``BeatAxialTransformer`` (see ``LEGACY_KEY_COMPONENTS``)."""
    return {".".join(LEGACY_KEY_COMPONENTS.get(part, part) for part in key.split(".")): value for key, value in state.items()}


# ------------------------------------------------------------------------------------------------------- model input
@dataclass
class BeatBlock:
    """Network input of N windows (one block of 11 bins x 3 TX per window).

    waveforms (N, K, 33, 2, 64) float32  beat windows, channel = TX-major x 11 bins, band 0 displacement / band 1 SCG envelope
    mask      (N, K) bool                real beats
    beat_time (N, K)                     beat time / window length
    rr        (N, K)                     RR_k / T
    period    (N,)                       T, the heart period of the window in seconds
    """
    waveforms: np.ndarray
    mask: np.ndarray
    beat_time: np.ndarray
    rr: np.ndarray
    period: np.ndarray

    @staticmethod
    def concatenate(blocks: list["BeatBlock"]) -> "BeatBlock":
        return BeatBlock(*[np.concatenate([getattr(b, f) for b in blocks]) for f in ("waveforms", "mask", "beat_time", "rr", "period")])


def chest_anchored_block(tokens: dict, chest_bin: np.ndarray | None = None) -> tuple[BeatBlock, np.ndarray]:
    """Cut the 11-bin x 3-TX block out of the stored 16-bin x 3-TX token array, anchored at the chest bin.

    tokens: dict with ``W`` (N, K, 48, 2, 64) (TX-major x 16 bins), ``m``, ``tk``, ``rr``, ``T``, ``ci`` (N,) chest bin index inside
    the 16-bin search region (0 = absolute bin 4).  chest_bin overrides ``ci`` (used by the chest-candidate TTA).
    The block starts one bin below the chest: start = clip(ci - 1, 0, 16 - 11).  -> (BeatBlock, start (N,)).
    """
    ci = np.asarray(tokens["ci"] if chest_bin is None else chest_bin).astype(int)
    start = np.clip(ci - 1, 0, N_BINS_SEARCH - N_BINS_BLOCK)                                      # (N,)
    bins = start[:, None] + np.arange(N_BINS_BLOCK)[None]                                         # (N, 11)
    channels = np.concatenate([tx * N_BINS_SEARCH + bins for tx in range(N_TX)], 1)               # (N, 33)
    waveforms = np.take_along_axis(np.asarray(tokens["W"]), channels[:, None, :, None, None], axis=2).astype(np.float32)
    block = BeatBlock(waveforms, np.asarray(tokens["m"]), np.asarray(tokens["tk"]), np.asarray(tokens["rr"]), np.asarray(tokens["T"]))
    return block, start


@dataclass
class BeatStatistics:
    """Constants stored with a checkpoint (all radar / label statistics of the training people; no label files are needed).

    token_mean, token_std     (33, 2, 64)  per-(channel, band, sample) mean / SD over the real training beats
    scalar_mean, scalar_std   (2,)         mean / SD of (RR / T, T) over the real training beats
    label_mean, label_std     (2,)         mean / SD of the (SBP, DBP) training labels (the network output is z-scored)
    centre                    float        mean label of the target for the 15 training people (``cen``)
    output_column             0 = SBP, 1 = DBP
    test_batch                windows per forward chunk at inference;  use_amp: bf16 autocast on CUDA (as trained)
    """
    token_mean: np.ndarray
    token_std: np.ndarray
    scalar_mean: np.ndarray
    scalar_std: np.ndarray
    label_mean: np.ndarray
    label_std: np.ndarray
    centre: float
    output_column: int
    test_batch: int
    use_amp: bool
    seeds: list
    member_shrink: float


# ------------------------------------------------------------------------------------------------------------ inference
def standardise_waveforms(waveforms: torch.Tensor, mask: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """clip((w - mean) / std, -6, 6), zero on padded beats.  waveforms (n, K, 33, 2, 64), mask (n, K), mean / std (33, 2, 64)."""
    return torch.clamp((waveforms - mean) / std, -6, 6) * mask[..., None, None, None]


def standardise_scalars(rr: np.ndarray, period: np.ndarray, mask: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """((RR / T, T) - mean) / std, zero on padded beats.  rr, mask (n, K), period (n,) -> (n, K, 2)."""
    scalars = np.stack([rr, np.broadcast_to(period[:, None], rr.shape)], -1)
    return ((scalars - mean) / std) * mask[..., None]


@torch.no_grad()
def predict_members(net: BeatAxialTransformer, stats: BeatStatistics, block: BeatBlock, device: str = "cpu",
                    use_amp: bool | None = None) -> np.ndarray:
    """Member predictions in mmHg of the target of the checkpoint: (N, G) for N windows (G = 12 seeds).

    Windows are processed in chunks of ``stats.test_batch``; beat slots that are padding in every window of a chunk are trimmed.
    bf16 autocast only on CUDA (legacy ``amp``); on CPU everything is float32.
    """
    net = net.to(device).eval()
    amp = (stats.use_amp if use_amp is None else use_amp) and device.startswith("cuda")
    G = net.n_members
    mean = torch.tensor(stats.token_mean, dtype=torch.float32, device=device)
    std = torch.tensor(stats.token_std, dtype=torch.float32, device=device)
    expand = lambda t: t[:, None].expand(-1, G, *t.shape[1:])                                     # (n, ...) -> (n, G, ...)  # noqa: E731
    chunks = []
    for first in range(0, len(block.waveforms), stats.test_batch):
        idx = np.arange(first, min(len(block.waveforms), first + stats.test_batch))
        mask = torch.tensor(block.mask[idx], device=device)
        w = standardise_waveforms(torch.tensor(block.waveforms[idx], device=device), mask, mean, std)
        scalars = torch.tensor(standardise_scalars(block.rr[idx], block.period[idx], block.mask[idx], stats.scalar_mean, stats.scalar_std),
                               dtype=torch.float32, device=device)
        beat_time = torch.tensor(block.beat_time[idx], dtype=torch.float32, device=device)
        k_used = int(np.nonzero(block.mask[idx].any(0))[0].max()) + 1                             # trim all-padding slots
        w, mask, beat_time, scalars = w[:, :k_used], mask[:, :k_used], beat_time[:, :k_used], scalars[:, :k_used]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = net(expand(w), expand(mask), expand(beat_time), expand(scalars))                # (n, G, 2) z-scored
        chunks.append(out.float().cpu().numpy())
    z = np.concatenate(chunks)
    mmhg = z * np.asarray(stats.label_std) + np.asarray(stats.label_mean)                          # (N, G, 2)
    return mmhg[:, :, stats.output_column]


# ------------------------------------------------------------------------------------ chest-candidate test-time augmentation
def chest_candidate_predictions(net: BeatAxialTransformer, stats: BeatStatistics, tokens_by_reading: dict, readings,
                                candidate_bin: np.ndarray, candidate_fraction: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Predictions of one beat member for the standard chest block and for every chest candidate, per reading.

    tokens_by_reading[go]  token dict of reading go (``W`` (nW, K, 48, 2, 64), ``m``, ``tk``, ``rr``, ``T``, ``ci``)
    candidate_bin          (nW, J) int, candidate bin of reading 0 in the search region (>= 0), -1 = no candidate (uses the standard chest)
    candidate_fraction     (nW, J) fractional absolute chest bin of reading 0
    For reading go the candidate j is carried over as  round(fraction - offset(go)) - 4, clipped to 0..15 (np.round: halves to even),
    the block is re-anchored there and the member is run.  -> P (n_readings, J + 1, nW, G); slot 0 = standard block.
    """
    n_windows, n_cand = candidate_bin.shape
    out = np.zeros((len(readings), n_cand + 1, n_windows, net.n_members))
    for i, go in enumerate(readings):
        tokens = tokens_by_reading[go]
        blocks = [chest_anchored_block(tokens)[0]]
        for j in range(n_cand):
            has = candidate_bin[:, j] >= 0
            moved = np.clip(np.round(candidate_fraction[:, j] - READING_OFFSET_BINS[go]) - FIRST_SEARCH_BIN, 0, N_BINS_SEARCH - 1)
            chest = np.where(has, moved, np.asarray(tokens["ci"])).astype(int)
            blocks.append(chest_anchored_block(tokens, chest)[0])
        pred = predict_members(net, stats, BeatBlock.concatenate(blocks), device)                 # ((J+1) * nW, G)
        out[i] = np.asarray(pred, np.float64).reshape(n_cand + 1, n_windows, -1)
    return out


def sbp_candidate_readout(slots: np.ndarray, candidate_weight: np.ndarray) -> np.ndarray:
    """SBP read-out: per reading, breathing-power-weighted sum over the candidates.
    slots (R, J+1, nW, G); candidate_weight (nW, J), rows sum to 1.  -> (R, nW, G).  (The mean over readings, windows and members is
    taken by the caller / product.)"""
    assert np.allclose(candidate_weight.sum(1), 1.0)
    return (slots[:, 1:] * candidate_weight.T[None, :, :, None]).sum(1)


def dbp_candidate_readout(slots: np.ndarray, candidate_weight: np.ndarray) -> np.ndarray:
    """DBP read-out: per candidate the MEDIAN over the readings, then the breathing-power-weighted sum over the candidates.
    slots (R, J+1, nW, G); candidate_weight (nW, J)  -> (nW, G)."""
    assert np.allclose(candidate_weight.sum(1), 1.0)
    median = np.median(slots[:, 1:], 0)                                                            # (J, nW, G)
    return (median * candidate_weight.T[:, :, None]).sum(0)


# --------------------------------------------------------------------------------------------------------------- losses
def lds_weights(labels: np.ndarray, subjects: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """Label-distribution-smoothing weights per window and target.
    labels (N, 2) mmHg, subjects (N,) person id (one label per person).  w = (sum_p exp(-(y - y_p)^2 / 2 sigma^2))^-0.5, normalised to mean 1."""
    people = np.unique(subjects)
    person_labels = np.array([labels[subjects == p][0] for p in people], np.float64)               # (P, 2)
    weights = np.ones(labels.shape, np.float64)
    for t in range(labels.shape[1]):
        density = np.exp(-(labels[:, t:t + 1] - person_labels[None, :, t]) ** 2 / (2 * sigma ** 2)).sum(1)
        weights[:, t] = density ** -0.5
    return weights / weights.mean(0, keepdims=True)


def huber_lds_loss(pred: torch.Tensor, target: torch.Tensor, lds: torch.Tensor | None, target_weight: torch.Tensor | None) -> torch.Tensor:
    """sum over members and targets of mean over the batch of  tw_t * lds_i,t * Huber(pred - target)  (Huber delta 1, z-scored labels).
    pred, target (B, G, 2); lds (B, G, 2) or None; target_weight (2,) or None."""
    loss = F.huber_loss(pred.float(), target, reduction="none")
    if lds is not None:
        loss = loss * lds
    if target_weight is not None:
        loss = loss * target_weight
    return loss.mean((0, 2)).sum()


def concordance_loss(pred: torch.Tensor, target: torch.Tensor, target_weight: torch.Tensor | None = None) -> torch.Tensor:
    """sum over members and targets of  tw_t * (1 - CCC)  over the minibatch (CCC = 2 cov / (var_p + var_y + (mean_p - mean_y)^2 + 1e-6))."""
    p, y = pred.float(), target
    mp, my = p.mean(0, keepdim=True), y.mean(0, keepdim=True)
    cov = ((p - mp) * (y - my)).mean(0)
    ccc = 2 * cov / (p.var(0, unbiased=False) + y.var(0, unbiased=False) + (mp - my)[0] ** 2 + 1e-6)
    return ((1 - ccc) * (target_weight if target_weight is not None else 1.0)).sum()


def wasserstein1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Distribution matching: sum over members and targets of the 1-D Wasserstein-1 distance between the minibatch predictions and labels,
    mean_i |sort(p)_i - sort(y)_i|."""
    return (torch.sort(pred.float(), 0).values - torch.sort(target, 0).values).abs().mean(0).sum()


def beat_training_loss(pred, target, lds=None, target_weight=None, ccc_weight: float = 0.5, wasserstein_weight: float = 0.0):
    """Total loss of a beat member (summed over the 12 members):  Huber*LDS*tw  +  wasserstein_weight * W1  +  ccc_weight * (1-CCC)*tw.
    SBP members: target_weight = (1, 0), ccc 0.5, no W1.   DBP member: no target_weight, ccc 0.5, wasserstein 1.0.
    pred (B, G, 2), target (B, G, 2) z-scored."""
    loss = huber_lds_loss(pred, target, lds, target_weight)
    if wasserstein_weight:
        loss = loss + wasserstein_weight * wasserstein1_loss(pred, target)
    if ccc_weight:
        loss = loss + ccc_weight * concordance_loss(pred, target, target_weight)
    return loss


# ------------------------------------------------------------------------------------------ training-time regularisers
def drop_beats(mask: torch.Tensor, drop_probability: float, max_slots: int):
    """Beat dropout: each real beat is kept with prob 1 - p, at least one beat kept; the kept beats are gathered (random order) into at
    most ``max_slots`` slots.  mask (B, G, K) -> (slot_index (B, G, max_slots), slot_mask (B, G, max_slots))."""
    r = torch.rand(mask.shape, device=mask.device)
    keep = mask & (r >= drop_probability)
    none = ~keep.any(-1, keepdim=True)
    first = torch.zeros_like(mask)
    first.scatter_(-1, mask.float().argmax(-1, keepdim=True), True)
    keep = torch.where(none, first & mask, keep)
    order = torch.where(keep, r, r + 2.0).argsort(-1)[..., :max_slots]                              # kept beats first
    return order, torch.gather(keep, -1, order)


def drop_transmitters(w: torch.Tensor, drop_probability: float, tx_of_channel: torch.Tensor, n_tx: int = N_TX) -> torch.Tensor:
    """TX dropout: all channels of a TX are set to 0 (= training mean after standardisation), independently per window and member,
    at least one TX kept.  w (B, G, K, C, NB, S)."""
    B, G = w.shape[:2]
    dropped = torch.rand(B, G, n_tx, device=w.device) < drop_probability
    all_dropped = dropped.all(-1, keepdim=True)
    rescued = torch.zeros_like(dropped).scatter_(-1, torch.randint(0, n_tx, (B, G, 1), device=w.device), True)
    dropped = dropped & ~(all_dropped & rescued)
    return w.masked_fill(dropped[..., tx_of_channel][:, :, None, :, None, None], 0.0)


def drop_channel_tokens(batch: int, n_members: int, n_tokens: int, drop_probability: float, device) -> torch.Tensor:
    """Channel dropout: whole band tokens hidden from spatial attention and pooling (at least token 0 kept). -> (B, G, n_tokens) bool."""
    keep = torch.rand(batch, n_members, n_tokens, device=device) >= drop_probability
    none = ~keep.any(-1, keepdim=True)
    return keep | (none & (torch.arange(n_tokens, device=device) == 0))


def loop_augmentation(w: torch.Tensor, w_single_loop: torch.Tensor, probability: float) -> torch.Tensor:
    """Loop augmentation (laug) of the 10-s SBP network: with probability p per (window, member) all beats of a draw are replaced by the
    same beats built from ONE randomly chosen single loop instead of the loop average.
    w (B, G, K, C, NB, S) standard tokens; w_single_loop (B, G, K, NA, C, NB, S) the NA = 4 single-loop versions of the same beats."""
    B, G, K = w.shape[:3]
    use_alt = torch.rand(B, G, device=w.device) < probability
    which = torch.randint(0, w_single_loop.shape[3], (B, G), device=w.device)[..., None].expand(-1, -1, K)       # (B, G, K)
    alt = torch.gather(w_single_loop, 3, which[..., None, None, None, None].expand(-1, -1, -1, 1, *w.shape[3:]))[:, :, :, 0]
    return torch.where(use_alt[:, :, None, None, None, None], alt, w)
