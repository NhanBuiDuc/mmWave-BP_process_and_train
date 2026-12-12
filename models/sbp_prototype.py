"""SBP map networks with prototype attention: `SbpPrototypeMap` and `SbpPrototypeMapDistill`.

Same CNN as `SbpMapNetwork` (see sbp_cnn.py); what is added is a second, non-parametric predictor.  Every TRAINING SESSION
(one measurement session of one person, 15 sessions) is summarised by a prototype = the mean L2-normalised window embedding of
that session, computed per member, plus the session's z-scored label.  A test window is compared with the 15 prototypes of
its member:

    zn = normalize(embed(x))                                  (B, G, 128)
    d2[b, g, k] = || zn[b, g] - C[k, g] ||^2                   (B, G, 15)   squared distance to the prototype of session k
    attention   = softmax_k(-d2 / tau)                         tau = 0.2    (hp `proto_tau`)
    prototype_prediction = attention @ Ysess                   (B, G, 2)    attention-weighted mean of the session labels
    output = (1 - pa) * head(embed(x)) + pa * prototype_prediction          pa = 0.5   (hp `proto_out`)

C (15, 12, 128), Ysess (15, 2) and pa are stored in the checkpoint (`loc`: Cf, Ysess, pa) and returned by from_checkpoint.

The prototype loss during training (`PrototypeBank`) uses EMA prototypes: after every step the batch mean of the normalised
embeddings of each (session, member) updates the stored prototype with C <- 0.9 C + 0.1 mean (first visit: C <- mean), and a
window is attended only to the prototypes of the OTHER sessions that already exist (leave-own-session-out), so the loss
asks the network to put a window near sessions with a similar label.  Weights of the loss: 1.0 (hp `proto`), tau 0.2.
"""

import torch
import torch.nn.functional as F

from .layers import huber_per_element
from .sbp_cnn import SBP_TRAINING_RECIPE, SbpMapNetwork

PROTOTYPE_TAU = 0.2            # softmax temperature (hp proto_tau)
PROTOTYPE_OUTPUT_WEIGHT = 0.5  # pa: weight of the prototype prediction at test time (hp proto_out)
PROTOTYPE_EMA = 0.1            # a: EMA coefficient of the training prototypes (hp proto_a)
PROTOTYPE_LOSS_WEIGHT = 1.0    # hp proto


class SbpPrototypeMap(SbpMapNetwork):
    """PSxi_sbp: SBP map CNN + prototype attention, no distillation.  Training: Huber * LDS + 1.0 CCC + 1.0 prototype loss.

    Extra state after from_checkpoint: `prototypes` (15, 12, 128) float32, `session_labels` (15, 2) float32 (z-scored),
    `prototype_weight` (pa), `tau`.
    """

    CCC_WEIGHT = 1.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prototypes = self.session_labels = None
        self.prototype_weight, self.tau = PROTOTYPE_OUTPUT_WEIGHT, PROTOTYPE_TAU

    def _load_prototypes(self, ckpt, stats):
        loc = ckpt["loc"]
        self.prototypes, self.session_labels = loc["Cf"].float().cpu(), loc["Ysess"].float().cpu()
        self.prototype_weight, self.tau = float(loc["pa"]), float(ckpt["build_args"][1].get("proto_tau", PROTOTYPE_TAU))
        stats.update(Cf=self.prototypes.numpy(), Ysess=self.session_labels.numpy(), pa=self.prototype_weight, tau=self.tau)

    def prototype_prediction(self, z):
        """z (B, G, 128) embedding -> attention-weighted session labels (B, G, 2) (z-scored)."""
        zn = F.normalize(z, dim=-1)
        d2 = ((zn[:, :, None, :] - self.prototypes.transpose(0, 1)[None]) ** 2).sum(-1)    # (B, G, 15)
        attention = (-d2 / self.tau).softmax(-1)
        return torch.einsum("bgk,kt->bgt", attention, self.session_labels)

    def predict(self, x):
        z = self.embed(x)
        return (1 - self.prototype_weight) * self.head(z) + self.prototype_weight * self.prototype_prediction(z)


class SbpPrototypeMapDistill(SbpPrototypeMap):
    """PSxikdO_sbp: `SbpPrototypeMap` additionally trained with the cross-length distillation term (see `SbpMapCnnDistill`
    and `sbp_cnn.distillation_loss`; kd weight 1.0).  Same prediction path (0.5 head + 0.5 prototype attention)."""


class PrototypeBank:
    """EMA prototypes + prototype-attention loss of the training loop (not used at inference).

    num_sessions S (15), members G, dim D (128).  Usage per step:  loss = bank.loss(zn, session_of_batch, labels, ...)
    where zn = normalize(embed(x_batch)) (B, G, D) with gradient.
    """

    def __init__(self, num_sessions, num_members, dim, session_labels, device="cpu"):
        self.num_sessions, self.num_members = num_sessions, num_members
        self.centres = torch.zeros(num_sessions * num_members, dim, device=device)        # EMA prototypes, (session, member) flat
        self.seen = torch.zeros(num_sessions * num_members, device=device)                # 1 once a prototype exists
        self.session_labels = session_labels                                              # (S, 2) z-scored label of each session

    @torch.no_grad()
    def update(self, zn, session, ema=PROTOTYPE_EMA):
        """zn (B, G, D) detached normalised embeddings, session (B, G) long.  C <- (1-a) C + a mean_batch (first visit: mean)."""
        G, D = self.num_members, zn.shape[-1]
        flat = (session * G + torch.arange(G, device=zn.device)[None]).reshape(-1)
        sums = torch.zeros_like(self.centres).index_add_(0, flat, zn.reshape(-1, D))
        counts = torch.zeros(self.centres.shape[0], device=zn.device).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
        hit = counts > 0
        batch_mean = sums[hit] / counts[hit, None]
        self.centres[hit] = torch.where(self.seen[hit, None] > 0, (1 - ema) * self.centres[hit] + ema * batch_mean, batch_mean)
        self.seen[hit] = 1.0

    def loss(self, zn, session, y, target_weights=SBP_TRAINING_RECIPE["target_weights"], weight=PROTOTYPE_LOSS_WEIGHT,
             tau=PROTOTYPE_TAU):
        """Update the prototypes with the batch, then the leave-own-session-out attention loss.

        zn (B, G, D) normalised embeddings (with gradient), session (B, G), y (B, G, 2) z-scored (mixed) labels:
            attention over the other sessions' existing prototypes, prediction = attention @ session_labels,
            loss = weight * sum_g mean_{b,t} [ tw_t * huber(prediction - y) ].
        """
        self.update(zn.detach(), session)
        G = self.num_members
        centres = self.centres.view(self.num_sessions, G, -1).transpose(0, 1)             # (G, S, D)
        d2 = ((zn[:, :, None, :] - centres[None]) ** 2).sum(-1)                           # (B, G, S)
        sessions = torch.arange(self.num_sessions, device=zn.device)[None, None]
        valid = (self.seen.view(self.num_sessions, G).T[None] > 0) & (sessions != session[..., None])
        attention = (-d2 / tau).masked_fill(~valid, float("-inf")).softmax(-1)
        prediction = torch.einsum("bgk,kt->bgt", attention, self.session_labels)
        tw = torch.as_tensor(target_weights, dtype=zn.dtype, device=zn.device)
        return weight * (huber_per_element(prediction, y) * tw).mean((0, 2)).sum()


@torch.no_grad()
def final_prototypes(model, windows, session_index, num_sessions, batch=256):
    """Prototypes of the trained network used at test time.

    windows (n, G, 14, R, F) training inputs, session_index (n,) long: C[k, g] = mean over the windows of session k of
    normalize(embed(window))[g].  Returns (num_sessions, G, 128).
    """
    z = torch.cat([F.normalize(model.embed(windows[i:i + batch]), dim=-1) for i in range(0, len(windows), batch)])   # (n, G, D)
    centres = torch.zeros(num_sessions, z.shape[1], z.shape[2], device=z.device).index_add_(0, session_index, z)
    return centres / torch.bincount(session_index, minlength=num_sessions).float()[:, None, None]
