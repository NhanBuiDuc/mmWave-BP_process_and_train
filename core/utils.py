"""Progress bars (tqdm) and shape logs.  Neither changes any computation or consumes random numbers.  Both are ON in the four entry points;
the regression tests switch them off with `configure(no_progress=True, quiet=True)`.

    PROGRESS  False switches every tqdm bar off.
    VERBOSE   False silences `say`, `describe` and `stage`.

Position: used by every module of `core/` (progress bars, log lines, fingerprints); imports nothing from `core`.
"""
from __future__ import annotations

import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

from tqdm import tqdm

PROGRESS = True
VERBOSE = True
MAX_KEYS = 12                                    # `describe` prints at most this many keys of a dict


def configure(no_progress: bool = False, quiet: bool = False):
    """Set the two switches."""
    global PROGRESS, VERBOSE
    PROGRESS, VERBOSE = not no_progress, not quiet


def progress(iterable=None, **kw):
    """`tqdm(iterable, **kw)`, disabled when `PROGRESS` is False.  Use `desc=`, `unit=`, `total=`, `leave=`."""
    kw.setdefault("disable", not PROGRESS)
    return tqdm(iterable, **kw)


def say(message: str):
    """Print one line (above any active progress bar) unless `VERBOSE` is False."""
    if VERBOSE:
        tqdm.write(message)


def echo(message: str):
    """Print one line (above any active progress bar) always, also when `VERBOSE` is False (warnings, final results)."""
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


# ====================================================================================================== fingerprints (cache integrity)
# A checkpoint, a proxy prediction file or a stored network output is reused only if the fingerprint written next to it (a small JSON file: a dict
# of everything the file depends on) equals the fingerprint of the current run.  No fingerprint file = unknown origin = not reused.
def file_sha256(path) -> str:
    """sha256 of a file (read in 8 MiB blocks)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path):
    """[size, mtime in ns] of a file (cheap stand-in for its content: feature files are large and are never edited in place)."""
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def fingerprint_path(path) -> Path:
    """`<file>.fp.json` next to `<file>`."""
    path = Path(path)
    return path.with_name(path.name + ".fp.json")


def write_fingerprint(path, items: dict):
    """Write the fingerprint `items` (JSON-able dict) of the file `path` next to it."""
    fingerprint_path(path).write_text(json.dumps(items, sort_keys=True, default=str, indent=1))


def fingerprint_problems(path, items: dict) -> list:
    """Why the file `path` may NOT be reused for a run whose fingerprint is `items`: a list of readable reasons ([] = the file is usable)."""
    path, stored_path = Path(path), fingerprint_path(path)
    if not path.exists():
        return [f"{path.name} does not exist"]
    if not stored_path.exists():
        return [f"{path.name} has no fingerprint file (made by another version or by hand)"]
    stored, wanted = json.loads(stored_path.read_text()), json.loads(json.dumps(items, sort_keys=True, default=str))
    return [f"{key}: stored {str(stored.get(key))[:80]} != current {str(wanted.get(key))[:80]}" for key in sorted(set(stored) | set(wanted))
            if stored.get(key) != wanted.get(key)]
