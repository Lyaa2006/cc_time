"""Explicit scalar fitness selected from a dataset metric protocol."""
from dataclasses import dataclass
import math
from numbers import Real

@dataclass(frozen=True)
class SearchObjective:
    metric: str = 'mae'
    direction: str = 'minimize'

    def __post_init__(self):
        if not isinstance(self.metric,str) or not self.metric.strip() or self.metric != self.metric.strip():
            raise ValueError('objective metric must be a nonempty metric key')
        if self.direction not in ('minimize','maximize'):
            raise ValueError('objective direction must be minimize or maximize')

    @property
    def maximize(self):return self.direction=='maximize'

    def value(self,metrics):
        value=metrics.get(self.metric)
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(float(value)):
            raise ValueError(f'objective {self.metric!r} is missing, non-scalar, or non-finite')
        return float(value)

    def improvement(self,incumbent,candidate):
        return (candidate-incumbent if self.maximize else incumbent-candidate)/max(abs(incumbent),1e-12)

    def as_dict(self):return {'metric':self.metric,'direction':self.direction}
