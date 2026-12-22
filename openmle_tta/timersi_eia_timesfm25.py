"""Compatibility alias for the EIA-930 model interface."""
import sys
from .interfaces.eia930 import timesfm25 as _module
sys.modules[__name__] = _module
