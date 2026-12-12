"""Helpers for the training verification: obtain the arrays the LEGACY research code hands to its trainers (tests only, imports legacy).

The legacy drivers (`runs_5min/**/lopo_*.py`) build the training arrays at module level and then call the trainer in their fold loop.
`final_v8.exec_driver` executes the driver source in-process with the trainer replaced by a stub; this is the same idea, with one change:
the legacy copy shipped with the delivery has no caches (the paths in the driver sources point to `<legacy>/runs_5min/...`), so the
source text is read with the legacy root replaced by the ORIGINAL research folder, which holds the caches (read only).

    PYTHONPATH=<delivery>/mmwave_bp_delivery/legacy python ...
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
from pathlib import Path

DELIVERY_LEGACY = "/home/buiducnhan/Project/mmWave/delivery/mmwave_bp_delivery/legacy"
ORIGINAL_ROOT = "/home/buiducnhan/Project/mmWave"
FIT = "__fit__"


def exec_legacy_driver(key: str, option=None):
    """Run the LOPO driver of member `key` up to its first trainer call; returns (driver globals, (args, kwargs) of that call)."""
    sys.path.insert(0, DELIVERY_LEGACY)
    v8 = importlib.import_module("fivemin.final_v8")
    member = v8.MEMBERS[key]
    path = Path(DELIVERY_LEGACY) / "runs_5min" / member["driver"]
    source = path.read_text().replace(DELIVERY_LEGACY, ORIGINAL_ROOT)
    module = importlib.import_module("fivemin." + member["zoo"])
    function_name = "fit_predict_g" if member["kind"] == "map" else "fit_predict"
    original = getattr(module, function_name)
    calls, writes = [], []

    class Stop(Exception):
        pass

    def stub(*args, **kwargs):
        calls.append((args, kwargs))
        raise Stop

    env = v8._member_env(key, option)
    old_env = {k: os.environ.get(k) for k in env}
    old_argv, old_path = sys.argv, list(sys.path)
    os.environ.update(env)
    sys.argv = [str(path), f"verify_{key}"] + list(member["argv"])
    g = {"__name__": "__main__", "__file__": str(path)}
    setattr(module, function_name, stub)
    try:
        with v8._no_writes(writes):
            exec(compile(source, str(path), "exec"), g)
    except Stop:
        pass
    finally:
        setattr(module, function_name, original)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        sys.argv = old_argv
        sys.path[:] = old_path
    assert calls, f"{key}: the driver never reached the trainer"
    return g, calls[0], v8


def legacy_training_call(key: str):
    """(globals, v8 module, args, kwargs) the legacy trainer gets for the all-people fit of member `key`."""
    g, _, v8 = exec_legacy_driver(key)
    captured = []
    result = v8.trainer_call(key, g, FIT, stub=lambda args, kwargs: captured.append((args, kwargs)) or (args, kwargs))
    args, kwargs = captured[0]
    return g, v8, args, kwargs
