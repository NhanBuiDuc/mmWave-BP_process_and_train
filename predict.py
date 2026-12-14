"""Blood pressure of one measurement (raw ADC -> SBP / DBP).   Run:  python predict.py     (settings: `predict:` of config.yaml)

Input : `predict.session_dir`  a recording folder with adc_data.bin and frame_clock.csv (and steps.csv); no labels are read
        `predict.start_s`, `predict.duration` (all | 10 | 20 | 30), `predict.device`, `predict.weights_source` (deployed | trained)
Output: SBP and DBP in mmHg printed on the screen (the header says whether DEPLOYED or TRAINED weights were used); nothing is written.
        duration all: the three measurement lengths from the same start, one result each (the loaded networks and the range FFT are shared).
"""
from core import prediction, settings


def main():
    cfg = settings.PREDICT
    return prediction.predict(cfg["session_dir"], cfg["start_s"], cfg["duration"], cfg["device"], cfg["weights_source"])


if __name__ == "__main__":
    main()
