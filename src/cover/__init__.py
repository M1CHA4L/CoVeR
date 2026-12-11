"""CoVeR: Dual-speed conformal reward auditing and OOD perplexity gating for HiL-SERL."""
from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "paths": ("cover.paths", None),
    "ConformalPurifier": ("cover.conformal_purify", "ConformalPurifier"),
    "TrajectoryRecord": ("cover.conformal_purify", "TrajectoryRecord"),
    "DualSpeedCoVeR": ("cover.online_head_verify", "DualSpeedCoVeR"),
    "FastDualKernelEnsemble": ("cover.online_head_verify", "FastDualKernelEnsemble"),
    "OODPerplexityGate": ("cover.ood_ppl", "OODPerplexityGate"),
    "binary_ppl": ("cover.ood_ppl", "binary_ppl"),
    "extract_vlm_logits": ("cover.ood_ppl", "extract_vlm_logits"),
    "margin_for_ppl": ("cover.ood_ppl", "margin_for_ppl"),
    "OnlineFalsePositiveRisk": ("cover.risk_verify", "OnlineFalsePositiveRisk"),
    "RiskAwareRewards": ("cover.risk_verify", "RiskAwareRewards"),
    "Terminal": ("cover.verify", "Terminal"),
    "VerifiedRewards": ("cover.verify", "VerifiedRewards"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _LAZY_EXPORTS[name]
    mod = importlib.import_module(mod_name)
    val = mod if attr_name is None else getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
