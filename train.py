"""Training.   Run:  python train.py     (settings: `train:`, `split:` and `models:` of config.yaml)

Input : data/features (from process.py) and the Omron labels of the session folders in `data.roots`
Output (TRAINED checkpoints; the DEPLOYED ones are in weights/ and are never touched):
  split.enabled: true   split.output/models/   the networks of `train.models` trained on the TRAIN people only (a distillation network also trains its
                        30-s teacher inside the train people), every checkpoint with a `.fp.json` fingerprint.
                        train.models = one name / a list: ONLY those networks are trained (no proxy network, no A3 / G1 fit), then they are evaluated on
                        every eligible recording of the test people at their native input length: every member and the seed ensemble
                        (split.output/test_report_<names>.*, predictions_<names>.csv).
                        train.models = all: the nine networks, then the A3 / G1 read-outs fitted inside the train people (proxy networks without the
                        test people and without one train person), then the evaluation of every network and of the final ensemble at 10 / 20 / 30 s
                        (split.output/test_report.*, predictions.csv).
  split.enabled: false  paths.models/          the networks trained on ALL recordings (no independent test set, nothing is evaluated)
`train.seeds` members per network are trained together (grouped training), seeded from `train.seed0`.  A finished checkpoint is reused when its
fingerprint matches the configuration, refused when it does not, and always retrained with `train.overwrite: true`.
`demo: true` trains tiny networks into outputs/demo/models.
"""
from core import evaluation, settings, train_runs
from core.recipes import DEMO_SIZES
from core.utils import echo


def main():
    cfg = settings.TRAIN
    names = evaluation.model_names(cfg["models"])
    if settings.DEMO:
        echo(f"[train] demo sizes: {DEMO_SIZES['members']} members, {DEMO_SIZES['recipe']['steps']} steps -> {settings.TRAINED_DIR}")
        train_runs.train_all(names, cfg["device"], DEMO_SIZES["members"], recipe_changes=DEMO_SIZES["recipe"], seed0=cfg["seed0"], overwrite=cfg["overwrite"])
    elif settings.SPLIT_ENABLED:
        echo(f"[train] split: test people {settings.TEST_PEOPLE} are held out of every fitted model -> {settings.SPLIT_DIR}")
        train_runs.train_split(cfg["device"], cfg["seeds"], names, cfg["seed0"], cfg["overwrite"])
        evaluate = settings.EVALUATE
        evaluation.split_evaluation(names, evaluation.native_durations(names), cfg["device"], evaluate["people"], evaluate["per_member"], evaluate["per_person"])
    else:
        echo(f"[train] split is disabled: {len(names)} network(s) on all recordings -> {settings.TRAINED_DIR} (no independent test set, nothing is evaluated)")
        train_runs.train_all(names, cfg["device"], cfg["seeds"], seed0=cfg["seed0"], overwrite=cfg["overwrite"])


if __name__ == "__main__":
    main()
