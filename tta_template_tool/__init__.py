"""Standalone extensible tool for causal time-series TTA templates."""
from .core import template_tool
from .calendar import build_calendar_phases

__all__ = ["template_tool", "build_calendar_phases"]

from .pipeline import (TemplateProtocol, list_pipeline_templates, pipeline_template,
                       inverse_standardize, restore_linear_trend, restore_harmonic, inverse_log1p)
__all__ += ["TemplateProtocol", "list_pipeline_templates", "pipeline_template",
            "inverse_standardize", "restore_linear_trend", "restore_harmonic", "inverse_log1p"]
