"""Small internal registry; all templates share one public tool entry point."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Template:
    name: str
    description: str
    required_inputs: tuple[str, ...]
    implementation: Callable[..., tuple[np.ndarray, dict]]


_TEMPLATES: dict[str, Template] = {}


def register(name: str, description: str, *, required_inputs: tuple[str, ...] = ()):
    def decorate(function: Callable[..., tuple[np.ndarray, dict]]):
        if name in _TEMPLATES:
            raise ValueError(f"duplicate TTA template: {name}")
        _TEMPLATES[name] = Template(name, description, tuple(required_inputs), function)
        return function
    return decorate


def all_templates() -> dict[str, Template]:
    return _TEMPLATES
