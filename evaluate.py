"""Evaluation.   Run:  python evaluate.py     (settings: `evaluate:` of config.yaml; `split:` for the people; seeds from `train:`)

  split      (default) report of the TEST people from the TRAINED checkpoints in split.output/models, no retraining.  Every eligible recording of the
             test people (5min and every 9points position) is scored.  evaluate.models = all: each of the nine architectures on its own, the A3 / G1
             read-outs and the final ensemble; = one name: that architecture only (needs only its checkpoint).  evaluate.duration = all | 10 | 20 | 30:
             the measurement length; each architecture is evaluated at every length it supports ("deployed" or "standalone" protocol, N/A otherwise).
             -> split.output/test_report*.csv / .json / .md and predictions*.csv
  lopo       leave-one-person-out by retraining (hours, GPU): the nine networks without each person in turn, nested read-outs, every measurement
             of 10 / 20 / 30 s predicted -> paths.lopo/lopo_<sbp|dbp>_L<10|20|30>.csv and lopo_metrics.json (MAE / ME / SD per branch)
  per-model  error of every individual network of the finished LOPO run -> paths.lopo/per_model_metrics.*
  from-csv   the report of the last split evaluation rebuilt from its predictions*.csv (no network is run)
Only `mode: lopo` retrains anything.  MAE = mean over people of the person's mean |error|; the baseline predicts the median label of the training people.
"""
from core import evaluation, settings


def main():
    cfg = settings.EVALUATE
    mode = cfg["mode"]
    if mode == "split":
        return evaluation.split_evaluation(cfg["models"], cfg["duration"], cfg["device"], cfg["people"], cfg["per_member"], cfg["per_person"],
                                           cfg.get("overwrite", False))
    if mode == "lopo":
        people = None if cfg["people"] == "all" else cfg["people"]
        return evaluation.lopo_evaluation(people, settings.TRAIN["seeds"], settings.TRAIN["device"], evaluation.duration_list(cfg["duration"]))
    if mode == "per-model":
        return evaluation.per_model_report(cfg["models"], cfg["duration"], cfg["device"], cfg["per_member"], cfg["per_person"], cfg.get("overwrite", False))
    return evaluation.report_from_csv(cfg["models"], cfg["duration"], cfg["people"], cfg["per_member"], cfg["per_person"])


if __name__ == "__main__":
    main()
