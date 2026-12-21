"""Share same-predictor matured residuals across an explicit geographic graph."""
import numpy as np


def geographic_calibration(past_base, past_target, current_base, weights, *,
                           window=56, min_support=3, min_neighbors=2,
                           own_fraction=0.5, strength=0.5):
    """Blend own median residual and weighted neighbors; return baseline if unsupported.

    Absolute residual pooling requires comparable target units and scales. Graph
    provenance and time availability must be checked by the caller. Unsupported
    neighbors are excluded; if too few remain, use own residual only.
    """
    p, y, base, w = (np.asarray(a, float) for a in (past_base, past_target, current_base, weights))
    if p.ndim != 3 or y.shape != p.shape or base.shape != (1, *p.shape[1:]) or w.shape != (p.shape[1], p.shape[1]):
        raise ValueError('incompatible forecasts or graph')
    if not np.isfinite(base).all() or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('baseline and nonnegative graph must be finite')
    if not all(isinstance(v, int) and v >= 1 for v in (window, min_support, min_neighbors)) or not 0 <= own_fraction <= 1 or not 0 <= strength <= 1:
        raise ValueError('invalid support or blend settings')
    w = w.copy()
    np.fill_diagonal(w, 0.0)
    residual = np.ma.masked_invalid(y[-window:] - p[-window:])
    count = (~np.ma.getmaskarray(residual)).sum(axis=0)
    own = np.ma.filled(np.ma.median(residual, axis=0), 0.0)
    valid = count >= min_support
    den = w @ valid.astype(float)
    n = (w > 0).astype(int) @ valid.astype(int)
    neighbor = np.divide(w @ np.where(valid, own, 0.0), den, out=np.zeros_like(own), where=den > 0)
    combined = np.where((n >= min_neighbors) & (den > 0), own_fraction * own + (1 - own_fraction) * neighbor, own)
    return base + strength * np.where(valid, combined, 0.0)[None, :, :]
