"""Compatibility alias for the EIA-930 dataset interface."""
import sys
from .eia930 import test_ledger as _module
sys.modules[__name__] = _module
