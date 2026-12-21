"""One standalone entry point for discovering and running TTA templates."""
from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any, Mapping

import numpy as np

from ._registry import all_templates

_LOADED = False

# Agent-facing prior catalog. Additional registered implementations remain
# callable by name as controls and for backward compatibility.
_PRIOR_TEMPLATES = frozenset({'periodic_residual', 'event_residual', 'weather_residual',
    'neighbor_residual', 'state_analogue', 'spectral_residual', 'lowrank_residual'})
_EXPERIMENTAL = frozenset({'spectral_residual', 'lowrank_residual'})


def _load_templates() -> None:
    global _LOADED
    if _LOADED:
        return
    from . import methods
    for module in pkgutil.iter_modules(methods.__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{methods.__name__}.{module.name}")
    _LOADED = True


def _template_info(template: Any) -> dict[str, Any]:
    signature = inspect.signature(template.implementation)
    options = {}
    for name, param in signature.parameters.items():
        if name == "context":
            continue
        options[name] = {"default": None if param.default is inspect.Parameter.empty else param.default,
                         "required": param.default is inspect.Parameter.empty}
    options["strength"] = {"default": 0.5, "required": False}
    return {"name": template.name, "description": template.description,
            "category": "experimental_prior" if template.name in _EXPERIMENTAL else
                        "prior" if template.name in _PRIOR_TEMPLATES else "baseline",
            "required_inputs": list(template.required_inputs), "options": options,
            "details": inspect.getdoc(template.implementation) or ""}


def _validate(data: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    required = ("past_predictions", "past_targets", "current_forecast")
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError(f"missing common inputs: {', '.join(missing)}")
    past = np.asarray(data["past_predictions"], dtype=np.float64)
    target = np.asarray(data["past_targets"], dtype=np.float64)
    current = np.asarray(data["current_forecast"], dtype=np.float64)
    if past.ndim != 3 or target.shape != past.shape or current.shape != past.shape[1:]:
        raise ValueError("expected past_predictions/past_targets [history, channel, lead] and current_forecast [channel, lead]")
    if not all(past.shape) or not np.isfinite(current).all():
        raise ValueError("history, channel and lead dimensions must be nonempty; current_forecast must be finite")
    valid = np.isfinite(past) & np.isfinite(target)
    if "history_mask" in data:
        mask = np.asarray(data["history_mask"], dtype=bool)
        if mask.shape != past.shape:
            raise ValueError("history_mask must match the history arrays")
        valid &= mask
    residual = np.where(valid, target - past, np.nan)
    availability = "caller_supplied_completed_history"
    has_times = "history_available_at" in data
    has_issued = "issued_at" in data
    if has_times != has_issued:
        raise ValueError("history_available_at and issued_at must be provided together")
    if has_times:
        try:
            available = np.asarray(data["history_available_at"]).astype("datetime64[ns]")
            issued = np.asarray(data["issued_at"]).astype("datetime64[ns]")
        except (ValueError, TypeError) as exc:
            raise ValueError("history_available_at and issued_at must be valid datetime values") from exc
        if available.shape != (past.shape[0],) or issued.size != 1:
            raise ValueError("history_available_at must be [history] and issued_at a scalar")
        issued = issued.reshape(())
        if np.isnat(available).any() or np.isnat(issued):
            raise ValueError("availability timestamps cannot be NaT")
        if np.any(available > issued):
            raise ValueError("history contains a label not yet available at issued_at")
        availability = "history_available_at_checked"
    result = dict(data)
    result.update(past_predictions=past, past_targets=target, current_forecast=current,
                  valid_mask=valid, residual=residual)
    return result, availability


def _channels(data: Mapping[str, Any], count: int) -> np.ndarray:
    if "channel_indices" not in data or data["channel_indices"] is None:
        return np.arange(count, dtype=int)
    raw = np.asarray(data["channel_indices"])
    if raw.ndim != 1 or raw.dtype.kind not in "iu":
        raise ValueError("channel_indices must be a one-dimensional integer array")
    selected = raw.astype(int)
    if np.any(selected < 0) or np.any(selected >= count) or len(np.unique(selected)) != len(selected):
        raise ValueError("channel_indices must be distinct and in range")
    return selected


def template_tool(action: str, *, template: str | None = None,
                  data: Mapping[str, Any] | None = None,
                  options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """List, inspect, or apply a template; all templates use this single tool.

    For ``run``, historical forecasts and labels must already have been
    revealed. If timestamps are supplied they are checked; without timestamps
    the caller is responsible for providing completed history only. The tool
    never receives the current forecast's future target.
    """
    _load_templates()
    registry = all_templates()
    if action in {"list", "list_all"}:
        names = _PRIOR_TEMPLATES if action == "list" else registry.keys()
        return {"templates": [_template_info(registry[name]) for name in sorted(names)]}
    if action not in {"describe", "run"}:
        raise ValueError("action must be list, list_all, describe, or run")
    if template not in registry:
        raise ValueError(f"unknown template: {template!r}")
    entry = registry[template]
    if action == "describe":
        return _template_info(entry)
    if not isinstance(data, Mapping):
        raise ValueError("run requires a data mapping")
    ctx, availability = _validate(data)
    missing = [key for key in entry.required_inputs if key not in ctx]
    if missing:
        raise ValueError(f"template {template!r} requires: {', '.join(missing)}")
    channels = _channels(ctx, ctx["current_forecast"].shape[0])
    kwargs = dict(options or {})
    strength = float(kwargs.pop("strength", 0.5))
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    correction, details = entry.implementation(ctx, **kwargs)
    correction = np.asarray(correction, dtype=np.float64)
    if correction.shape != ctx["current_forecast"].shape or not np.isfinite(correction).all():
        raise ValueError("template returned invalid or non-finite correction")
    prediction = ctx["current_forecast"].copy()
    prediction[channels] += strength * correction[channels]
    return {"prediction": prediction,
            "diagnostics": {"template": template, "strength": strength,
                            "history_windows": int(ctx["past_predictions"].shape[0]),
                            "channels_applied": channels.tolist(),
                            "label_availability": availability, **details}}
