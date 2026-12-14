"""The nine network architectures and the table that connects them to the recipes.

Where it sits in the data flow: model inputs (`feature_extraction`, `dataset`) -> NETWORKS (this package) -> ensemble (`ensemble.py`).
Each class holds the layers, the loss (`loss` / `*_loss` functions of its file) and the loading of its checkpoint (`from_checkpoint`).
Files: `sbp_cnn.py`, `sbp_prototype.py` (SBP map CNNs), `dbp_cnn.py` (three DBP map CNNs), `sbp_transformer.py`, `dbp_transformer.py` (beat-token
Transformers on top of `beat_blocks.py`), `layers.py` (the member axis: 12 members trained as one module).

EXTENSION POINT (add a network): write the class in a file of this package, import it here and add one line to `NETWORK_CLASSES`; then add its
`Recipe` in `core/recipes.py` (same readable name).  `training.py` and `ensemble.py` look the class up in this table.
"""
from .dbp_cnn import DbpLearnedBinSelectorCnn, DbpMultiStreamCnn, DbpSubBinAugmentedCnn
from .dbp_transformer import DbpBeatTransformerWasserstein
from .sbp_cnn import SbpMapCnnDistill
from .sbp_prototype import SbpPrototypeMap, SbpPrototypeMapDistill
from .sbp_transformer import SbpBeatTransformer10s, SbpBeatTransformer20s

# readable network name (`recipes.RECIPES`) -> class.  The order is the training / loading order of `recipes.TRAINING_ORDER`.
NETWORK_CLASSES = {
    "sbp-map-cnn-distill": SbpMapCnnDistill,
    "sbp-prototype-map-distill": SbpPrototypeMapDistill,
    "sbp-prototype-map": SbpPrototypeMap,
    "sbp-beat-transformer-10s": SbpBeatTransformer10s,
    "sbp-beat-transformer-20s": SbpBeatTransformer20s,
    "dbp-multistream-cnn": DbpMultiStreamCnn,
    "dbp-learned-bin-selector-cnn": DbpLearnedBinSelectorCnn,
    "dbp-subbin-augmented-cnn": DbpSubBinAugmentedCnn,
    "dbp-beat-transformer-wasserstein": DbpBeatTransformerWasserstein,
}
