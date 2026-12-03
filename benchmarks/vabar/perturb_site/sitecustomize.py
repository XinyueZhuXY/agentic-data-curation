"""Installs the noise / push hooks (../perturb_hook.py) in every process of a VABAR run when VABAR_PERTURB_CFG is set
(collect.py --action-noise / --perturb). bench_run's pool workers are spawned processes, so the patch must happen at
interpreter start; the hooks attach as the patched modules are first imported. Loaded by path (sys.path untouched)."""
import os

if os.environ.get("VABAR_PERTURB_CFG"):
    import importlib.util
    import json
    import sys
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location("perturb_hook", Path(__file__).resolve().parents[1] / "perturb_hook.py")
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules["perturb_hook"] = _mod
    _spec.loader.exec_module(_mod)
    _mod.install(json.loads(os.environ["VABAR_PERTURB_CFG"]))
