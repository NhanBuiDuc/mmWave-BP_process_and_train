"""Systolic-BP beat-token Transformers (members RBSt_Laug_sbp and RBS20t_sbp of the deployed v8.2 system).

Both are the same network (``BeatAxialTransformer``, 195,042 parameters per member, 12 members) trained on the SBP target only
(target weights (1, 0): the DBP output column is untrained and must not be used).  They differ in the beat tokens they read and in
the training recipe:

                       SbpBeatTransformer10s (RBSt_Laug_sbp)       SbpBeatTransformer20s (RBS20t_sbp)
  window length        10 s  (up to 24 beat slots)                 20 s  (up to 48 beat slots)
  token block          chest-anchored 11 bins x 3 TX               chest-anchored 11 bins x 3 TX (tokens of the 20-s window)
  loop augmentation    laug 0.5 (training only)                    none
  weights file         weights/RBSt_Laug_sbp.pt                    weights/RBS20t_sbp.pt
  inference chunk      8 windows                                   16 windows
  deployed read-out    chest-candidate TTA at readings 0, +-1, +-3, mean over readings, weight 0.15 in the SBP product (10 s)
                       (20 s and 30 s measurements: every 20-s window, same TTA, mean over the windows, weight 0.15)

Training recipe (identical for both except ``loop_augmentation``): batch 16, 1000 steps, AdamW lr 5e-4, wd 0.05, 100 warm-up steps, SWA
(average of the weights every 5th step over the last third), beat dropout 0.4 into at most 16 slots, channel-token dropout 0.1,
Gaussian input noise 0.1, TX dropout 0.33, Huber(z-scored SBP) x LDS(sigma 5) x tw + 0.5 x (1 - CCC) x tw with tw = (1, 0).
The stored weights are the SWA average.

Dropped from the research code (checked: the deployed members never reach them): the position / gate / selection-jitter inputs
(``npos``, ``ngf``, ``bsel``), the attention-merge and top-M channel selection heads (``agate``, ``tsel``), the multi-group / multi-scale / per-channel
stems, the temporal / spatial-only axial modes, several pooling queries, test-time beat-subset averaging (``test_sub``), the
heteroscedastic / ranking / mixup extras of the DBP trainer.
"""
from __future__ import annotations

import numpy as np

from .beat_blocks import (BeatAxialTransformer, BeatStatistics, SBP_READINGS, chest_candidate_predictions,
                          sbp_candidate_readout)

class SbpBeatTransformer10s(BeatAxialTransformer):
    """RBSt_Laug_sbp: SBP from the beat tokens of a 10-s window.  See the module docstring.
    Training settings (window length, loop augmentation 0.5, TX dropout, loss weights) are the recipe `sbp-beat-transformer-10s` in recipes.py."""


class SbpBeatTransformer20s(BeatAxialTransformer):
    """RBS20t_sbp: SBP from the beat tokens of a 20-s window (also used for 30-s measurements, window by window).
    Training settings: the recipe `sbp-beat-transformer-20s` in recipes.py."""


def sbp_beat_member_value(net: BeatAxialTransformer, stats: BeatStatistics, tokens_by_reading: dict, candidate_bin: np.ndarray,
                          candidate_fraction: np.ndarray, candidate_weight: np.ndarray, readings=SBP_READINGS,
                          device: str = "cpu") -> np.ndarray:
    """Deployed SBP read-out of a beat member with chest-candidate test-time augmentation.

    For every reading and every chest candidate the chest-anchored block is re-built and the 12 members are run
    (``chest_candidate_predictions``); per reading the candidates are combined with the breathing-power weights (``candidate_weight``,
    (nW, J), rows sum to 1).  -> (R, nW, 12) mmHg.  The product takes the MEAN over readings, windows and members of this array.
    (Candidates come from the 5 band powers of reading 0:  ``candidate_bin``, ``candidate_fraction``, ``candidate_weight``.)
    """
    slots = chest_candidate_predictions(net, stats, tokens_by_reading, readings, candidate_bin, candidate_fraction, device)
    return sbp_candidate_readout(slots, candidate_weight)
