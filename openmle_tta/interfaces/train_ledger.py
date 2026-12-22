"""Compatibility alias for the EIA-930 dataset interface."""
import sys
from .eia930 import train_ledger as _module
sys.modules[__name__] = _module
