"""Compatibility alias for the experimental NYCBIKE TimesFM 3 interface."""
import sys
from .interfaces.nycbike import timesfm3 as _module
sys.modules[__name__] = _module
