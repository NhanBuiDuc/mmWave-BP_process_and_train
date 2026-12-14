"""Demo helpers: progress bars and shape logs.  Neither changes any computation or consumes random numbers.

    PROGRESS  False (CLI flag `--no-progress`) switches every tqdm bar off.
    VERBOSE   False (CLI flag `--quiet`) silences `say`, `describe` and `stage`.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

from tqdm import tqdm

PROGRESS = True
VERBOSE = True
MAX_KEYS = 12                                    # `describe` prints at most this many keys of a dict


def configure(no_progress: bool = False, quiet: bool = False):
    """Set the two switches (called by the command line of every script)."""
    global PROGRESS, VERBOSE
    PROGRESS, VERBOSE = not no_progress, not quiet


def add_flags(parser):
    """Add `--no-progress` and `--quiet` to an argparse parser."""
    parser.add_argument("--no-progress", action="store_true", help="switch the tqdm progress bars off")
    parser.add_argument("--quiet", action="store_true", help="no shape / dtype / timing lines")


def progress(iterable=None, **kw):
    """`tqdm(iterable, **kw)`, disabled when `PROGRESS` is False.  Use `desc=`, `unit=`, `total=`, `leave=`."""
    kw.setdefault("disable", not PROGRESS)
    return tqdm(iterable, **kw)


def say(message: str):
    """Print one line (above any active progress bar) unless `--quiet`."""
    if VERBOSE:
        tqdm.write(message)


def echo(message: str):
    """Print one line (above any active progress bar) always, also with `--quiet` (warnings, final results)."""
    tqdm.write(message)


def fmt(x) -> str:
    """`shape dtype` of an array / tensor, `len=n` of a list, `type value` of anything else (scalars)."""
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        return f"{tuple(x.shape)} {str(x.dtype).replace('torch.', '')}"
    if isinstance(x, (list, tuple)):
        return f"{type(x).__name__} len={len(x)}"
    return f"{type(x).__name__} {x}" if isinstance(x, (int, float, str, bool)) else type(x).__name__


def describe(name: str, x):
    """Print `name: shape, dtype` (dict: one line per key, first `MAX_KEYS` keys then `... N more`)."""
    if not VERBOSE:
        return
    if isinstance(x, dict):
        say(f"{name}: dict of {len(x)}")
        for key in list(x)[:MAX_KEYS]:
            say(f"  {name}[{key}]: {fmt(x[key])}")
        if len(x) > MAX_KEYS:
            say(f"  ... {len(x) - MAX_KEYS} more")
    else:
        say(f"{name}: {fmt(x)}")


def summary(**items) -> str:
    """`a (shape) dtype, b (shape) dtype`; a dict value is shown as `dict[n] of <first value>`."""
    parts = []
    for key, value in items.items():
        if isinstance(value, dict):
            first = next(iter(value.values()), None)
            parts.append(f"{key} dict[{len(value)}] of {fmt(first)}")
        else:
            parts.append(f"{key} {fmt(value)}")
    return ", ".join(parts)


class Stage:
    """Handle of `stage()`; `out(**arrays)` records the outputs printed at the exit line."""

    def __init__(self):
        self.outputs = ""

    def out(self, **items):
        self.outputs = summary(**items)


@contextmanager
def stage(name: str, unit_note: str = "", **inputs):
    """One line at entry (inputs) and one at exit (outputs, elapsed time):

        with stage("range grids", "frames at 200 Hz", adc=adc) as st:
            ...
            st.out(grid512=g)
    """
    t0 = time.time()
    note = f" [{unit_note}]" if unit_note else ""
    say(f"[{name}] in: {summary(**inputs)}{note}")
    st = Stage()
    yield st
    say(f"[{name}] out: {st.outputs} ({time.time() - t0:.1f} s)")
