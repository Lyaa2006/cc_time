"""Common in-memory representation of a dataset's hourly panel."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Panel:
    times: np.ndarray
    causal: np.ndarray
    observed: np.ndarray
    channels: list
