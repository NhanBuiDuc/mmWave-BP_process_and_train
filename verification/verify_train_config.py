"""config.py reproduces the hyper-parameters stored in the deployed checkpoints (`hp`, `build_args[1]`, k, col, seeds)."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train  # noqa: E402
from config import RECIPES  # noqa: E402

ok_all = True
for name, r in RECIPES.items():
    c = torch.load(ROOT / "weights" / f"{r.internal_name}.pt", map_location="cpu", weights_only=False)
    hp = train.map_build_hp(r) if r.family != "beat" else r.legacy_hp()
    stored = c["build_args"][1] if r.family != "beat" else c["build_args"][0]
    diff = {k: (hp.get(k), stored.get(k)) for k in set(hp) | set(stored) if hp.get(k) != stored.get(k)}
    meta_ok = (c["k"] == r.shrink_k and c["col"] == (0 if r.target == "sbp" else 1))
    ok = not diff and meta_ok
    ok_all &= ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name} ({r.internal_name}): hp differences {diff}, k/col ok {meta_ok}")
print("PASS" if ok_all else "FAIL")
