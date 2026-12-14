"""All algorithms of the radar blood-pressure system.  The four entry points (`process.py`, `train.py`, `evaluate.py`, `predict.py`) only read
`config.yaml` (through `settings.py`) and call the functions named below.

Data flow                                   module(s)
  raw ADC (adc_data.bin)                    preprocessing.py            -> range grids -> 9 "readings" per frame
  readings                                  feature_extraction.py       -> maps, streams, beat tokens of every 10-s / 20-s window
                                            loop_features.py            -> single-loop tokens (training augmentation only)
  features + Omron labels                   dataset.py                  -> training windows, labels, LDS weights
  features                                  map_inputs.py               -> input cubes of the map networks (crop, position channels, standardisation)
  model inputs                              models/                     -> the nine networks (12 members each, trained as one module)
  training                                  training.py                 -> one network end to end;  lopo.py: proxy networks / outer folds;
                                            readouts.py                 -> A3 weights + G1 ridge;  train_runs.py: train_all / train_split
  networks + read-outs                      ensemble.py                 -> SBP / DBP products of one measurement
  products + labels                         scoring.py, report.py, evaluation.py   -> metrics, tables, reports
  one measurement from the ADC              prediction.py               -> chains preprocessing -> features -> ensemble (predict.py)

Import graph (an arrow means "imports"; there are no cycles, a module never imports from a module on its right):

    utils, recipes                                            (import nothing from core; every tunable number is in recipes.py)
      <- settings                                              (config.yaml, paths, list of recordings)
      <- feature_extraction <- preprocessing <- loop_features <- preprocessing_steps (library, not used by the entry points)
      <- map_inputs                                            (feature_extraction)
      <- dataset                                               (feature_extraction, map_inputs, settings)
      <- models/*  (standalone, imports nothing from core)
      <- ensemble                                              (models, feature_extraction, map_inputs)
      <- scoring <- readouts                                   (ensemble, scoring)
      <- training <- lopo <- train_runs                        (dataset, models; readouts)
      <- report <- evaluation                                  (training, lopo, readouts, train_runs, report)
      <- prediction                                            (preprocessing, feature_extraction, ensemble)

Entry point -> modules:  process.py: preprocessing, loop_features | train.py: train_runs, evaluation | evaluate.py: evaluation | predict.py: prediction
Where to change what: `docs/DEVELOPER_GUIDE.md` (every EXTENSION POINT comment in the code is listed there).
"""
