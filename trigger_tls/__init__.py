"""Causal, benchmark-specific GRU Trigger with TLS targets."""
from .core import TriggerGRU, TriggerConfig, MetricScaler, smooth_oracle_labels, VersionThreshold

__all__ = ["TriggerGRU", "TriggerConfig", "MetricScaler", "smooth_oracle_labels", "VersionThreshold"]
