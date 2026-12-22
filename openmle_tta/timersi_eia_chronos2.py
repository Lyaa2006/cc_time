"""Compatibility alias for the EIA-930 model interface."""
import sys
from .interfaces.eia930 import chronos2 as _module
sys.modules[__name__] = _module
