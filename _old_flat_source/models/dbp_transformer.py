"""Diastolic-BP beat-token Transformer (member RBNdm_dbp of the deployed v8.2 system; its read-out is the "RBN16gB" term of the DBP product).

Same network as the SBP members (``BeatAxialTransformer``, 195,042 parameters per member, 12 members) reading the chest-anchored
11-bin x 3-TX block of the beat tokens of a 10-s window; output column 1 (DBP).  It is trained on BOTH targets (no target weights,
so the SBP output exists but is not used) with the extra distribution-matching term:

  loss = sum_g,t mean_batch  LDS * Huber(z-scored pred, z-scored label)  +  1.0 * W1(pred, label)  +  0.5 * sum_g,t (1 - CCC)

W1 = mean_i |sort(pred)_i - sort(label)_i| over the minibatch (counteracts shrinkage towards the mean).  Batch 16, 1000 steps, AdamW
lr 5e-4, wd 0.05, 100 warm-up steps, SWA over the last third, beat dropout 0.4 into 16 slots, channel-token dropout 0.1, input noise
0.1; no TX dropout, no loop augmentation.  Inference chunk 16 windows.

Deployed read-out (``dbp_beat_member_value``): all 9 readings (0, +-1, +-3, +-4, +-5), each re-anchored at every chest candidate; per candidate the
MEDIAN over the 9 readings, then the breathing-power-weighted sum over the candidates -> (nW, 12).

Dropped from the research code (not reached by the deployed member): ranking margin loss (rk), embedding mixup (xm / xmi), beta-NLL head (nll),
tail weights, and everything listed in ``sbp_transformer.py``.
"""
from __future__ import annotations

import numpy as np
import torch

from .beat_blocks import (BeatAxialTransformer, BeatStatistics, DBP_READINGS, beat_training_loss, chest_candidate_predictions,
                          dbp_candidate_readout)

DBP_WASSERSTEIN_WEIGHT = 1.0


class DbpBeatTransformerWasserstein(BeatAxialTransformer):
    """RBNdm_dbp: DBP from the beat tokens of a 10-s window.  See the module docstring."""
    INTERNAL_NAME = "RBNdm_dbp"
    WINDOW_SECONDS = 10
    OUTPUT_COLUMN = 1
    LOOP_AUGMENTATION = 0.0

    @staticmethod
    def loss(pred: torch.Tensor, target: torch.Tensor, lds: torch.Tensor) -> torch.Tensor:
        """pred, target (B, G, 2) z-scored, lds (B, G, 2) LDS weights -> scalar (sum over members)."""
        return beat_training_loss(pred, target, lds, None, ccc_weight=0.5, wasserstein_weight=DBP_WASSERSTEIN_WEIGHT)


def dbp_beat_member_value(net: BeatAxialTransformer, stats: BeatStatistics, tokens_by_reading: dict, candidate_bin: np.ndarray,
                          candidate_fraction: np.ndarray, candidate_weight: np.ndarray, readings=DBP_READINGS,
                          device: str = "cpu") -> np.ndarray:
    """Deployed DBP read-out of the beat member (legacy "RBN16gB"): -> (nW, 12) mmHg.  The product takes the mean over windows / members."""
    slots = chest_candidate_predictions(net, stats, tokens_by_reading, readings, candidate_bin, candidate_fraction, device)
    return dbp_candidate_readout(slots, candidate_weight)
