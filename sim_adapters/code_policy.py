"""Load an agent-authored Python code-as-policy artifact."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def load_policy_module(path: Path) -> ModuleType:
    path = path.expanduser().resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(f"agent2policy_{digest}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load policy module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    finally:
        sys.path.pop(0)
    return module


def load_code_policy(path: Path, form: str = "step") -> type:
    """The `Policy` class of a policy.py, checked against the backend's code form."""
    policy_type = getattr(load_policy_module(path), "Policy", None)
    if not isinstance(policy_type, type):
        raise TypeError("code policy must define class Policy")
    if form == "tools":
        if not callable(getattr(policy_type, "run", None)):
            raise TypeError("Policy must define run(self, tools)")
    elif not callable(getattr(policy_type, "reset", None)) or not callable(getattr(policy_type, "act", None)):
        raise TypeError("Policy must define reset(self) and act(self, observation, state)")
    return policy_type
