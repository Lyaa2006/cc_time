"""Backbone selection and local checkpoint configuration."""
from pathlib import Path
import os

BACKBONES = ("timesfm25", "chronos2", "timesfm3")
_DEFAULTS = {
    "timesfm25": "/mnt/lyaa/time_series/foundation_baselines/foundation_baselines/weights/timesfm-2.5",
    "chronos2": "/mnt/lyaa/time_series/search_improve/models/chronos-2",
    "timesfm3": "/mnt/lyaa/time_series/foundation_baselines/checkpoints/timesfm-3.0-pytorch",
}

def checkpoint_for(name, override=None):
    if name not in BACKBONES:
        raise ValueError(f"unsupported backbone: {name}")
    if override is not None:
        return Path(override)
    return Path(os.environ.get("OPENMLE_" + name.upper() + "_CHECKPOINT", _DEFAULTS[name]))


def make_tools(checkpoint, cache_dir, device='cpu'):
    """Create the TimeRSI backbone adapter without loading it at import time."""
    from timersi_u1.tools import Tools
    return Tools(str(checkpoint), device, cache_dir)
