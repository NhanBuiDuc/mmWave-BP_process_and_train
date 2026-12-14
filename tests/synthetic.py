"""A small synthetic dataset for the demo-scale tests of train / evaluate / predict (no real recording is read or written).

`build(folder)` makes, inside `folder` (tests use outputs/tmp_tests/):
    data/5min/<date>_<Person>_lan1/        session folders with the two files `settings.recordings()` needs (an empty adc_data.bin and bp_readings.csv)
    data/9points/<date>_<Person>_lan1/     sessions with steps.csv: two radar steps P1, P2 -> two recordings `<folder>__P1`, `<folder>__P2`
    features/<recording>.npz               the 30-s mini feature files of tests/fixtures/mini_features (Bao / Phat), copied under the names of the recordings
so that people, labels, recordings of both roots and feature files exist exactly as in the real layout.  The feature content is the same two 30-s
excerpts for every person (the plumbing is tested, not the accuracy).  Train people: Pa Pb Pc Pd (Pa also has two 9points steps); test people: Te (5min only),
Tf (5min + two 9points steps), Tg (5min only, NO feature file: must be reported as not used).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MINI = HERE / "fixtures" / "mini_features"
SESSIONS_5MIN = {"Pa": (118, 76), "Pb": (126, 80), "Pc": (110, 70), "Pd": (134, 86), "Te": (122, 78), "Tf": (114, 74), "Tg": (130, 84)}
SESSIONS_9POINTS = {"Pa": [(120, 77), (122, 78), (116, 75)], "Tf": [(112, 72), (118, 76), (124, 79)]}      # Omron before / between / after the two steps
SOURCE = {"Pa": "Bao", "Pb": "Phat", "Pc": "Bao", "Pd": "Phat", "Te": "Bao", "Tf": "Phat", "Tg": "Bao"}


def build(folder) -> dict:
    """Create the synthetic dataset in `folder`; -> dict(roots=[5min, 9points], features=folder/features)."""
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "features").mkdir(parents=True)
    five, nine = folder / "data" / "5min", folder / "data" / "9points"
    for person, (sbp, dbp) in SESSIONS_5MIN.items():
        session = five / f"20261201_{person}_lan1"
        session.mkdir(parents=True)
        (session / "adc_data.bin").write_bytes(b"")
        (session / "bp_readings.csv").write_text("reading_id,step,name,t_end_s,sbp,dbp\n"
                                                 f"1,2,Omron 1,60,{sbp},{dbp}\n2,4,Omron 2,400,{sbp + 2},{dbp + 2}\n")
        if person != "Tg":                                                         # Tg has no feature file
            _copy(SOURCE[person], f"20261201_{person}_lan1", folder)
    for person, omron in SESSIONS_9POINTS.items():
        session = nine / f"20261202_{person}_lan1"
        session.mkdir(parents=True)
        (session / "adc_data.bin").write_bytes(b"")
        (session / "steps.csv").write_text("step,name,type,t_start_s,t_end_s,frame_start,frame_end,status\n"
                                           "1,Omron 1,cuff,0,60,0,12000,done\n2,Radar 1 · P1,radar,65,305,13000,61000,done\n"
                                           "3,Omron 2,cuff,305,370,61000,74000,done\n4,Radar 2 · P2,radar,375,615,75000,123000,done\n"
                                           "5,Omron 3,cuff,615,660,123000,132000,done\n")
        rows = "".join(f"{i + 1},{2 * i + 1},Omron {i + 1},{60 + i},{s},{d}\n" for i, (s, d) in enumerate(omron))
        (session / "bp_readings.csv").write_text("reading_id,step,name,t_end_s,sbp,dbp\n" + rows)
        for position in ("P1", "P2"):
            _copy(SOURCE[person], f"20261202_{person}_lan1__{position}", folder)
    return dict(roots=[five, nine], features=folder / "features")


def _copy(source, name, folder):
    shutil.copy(MINI / f"20261105_{source}_lan1.npz", folder / "features" / f"{name}.npz")
    loops = MINI / f"loops_20261105_{source}_lan1.npz"
    if loops.exists():
        shutil.copy(loops, folder / "features" / f"loops_{name}.npz")
