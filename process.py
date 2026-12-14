"""Data processing: raw ADC -> features.   Run:  python process.py     (settings: `data.roots` and `process:` of config.yaml)

Input : the session folders of `data.roots` (adc_data.bin, frame_clock.csv, steps.csv, bp_readings.csv)
Output: data/features/<recording>.npz        the 9 sub-bin readings -> maps, streams and beat tokens of every window  (preprocessing.py)
        data/features/loops_<recording>.npz  single-loop beat tokens, the training augmentation of the 10-s beat network (loop_features.py)
Recordings that already have a file are skipped (`process.overwrite: true` rebuilds them); an incomplete adc_data.bin is skipped with a warning.
`demo: true` processes only the first 30 s of Bao and Phat into outputs/demo/features.
"""
import numpy as np

from core import loop_features, preprocessing, settings
from core.recipes import DEMO_SIZES, RANGE_FFT_CHUNK_FRAMES
from core.utils import echo


def main():
    cfg = settings.PROCESS
    recordings = settings.recordings()                       # 5min: one per session, 9points: one per radar step
    max_seconds, chunk = None, RANGE_FFT_CHUNK_FRAMES
    if settings.DEMO:
        recordings = [r for r in recordings if any(part in r.name for part in DEMO_SIZES["sessions"])]
        max_seconds = DEMO_SIZES["seconds"]
        chunk = int(np.ceil(DEMO_SIZES["seconds"] * preprocessing.C.FS / DEMO_SIZES["range_batches"]))
    echo(f"[process] {len(recordings)} recordings from {[str(p) for p in settings.DATA_ROOTS]} -> {settings.FEATURES_DIR}")
    preprocessing.process_recordings(recordings, settings.FEATURES_DIR, cfg["device"], cfg["threads"], cfg["overwrite"], max_seconds, chunk)
    loop_features.process_recordings(recordings, settings.FEATURES_DIR, cfg["threads"], max_seconds)


if __name__ == "__main__":
    main()
