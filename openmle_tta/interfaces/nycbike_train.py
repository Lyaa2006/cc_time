"""Compatibility alias for the experimental NYCBIKE interface."""
import sys
from .nycbike import train as _module
sys.modules[__name__] = _module
