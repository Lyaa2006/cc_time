"""Optional task-local graph construction from groups or observed history."""
import numpy as np


def group_weights(groups):
    """Equal within-group weights; None denotes no supplied group."""
    groups = list(groups)
    w = np.zeros((len(groups), len(groups)), float)
    for i, group in enumerate(groups):
        if group is None:
            continue
        for j, other in enumerate(groups):
            if i != j and other is not None and group == other:
                w[i, j] = 1.0
    sums = w.sum(axis=1, keepdims=True)
    return np.divide(w, sums, out=np.zeros_like(w), where=sums > 0)


def residual_similarity_weights(past_base, past_target, *, neighbors=3, min_overlap=10):
    """Positive residual correlations over historical origins and leads.

    Inputs must be matched forecasts and strictly mature targets; the caller
    enforces availability and chooses comparable channels and fitting window.
    Per-pair complete observations are required. Negative correlations and
    unsupported rows receive zero weight. No learned state is persisted here.
    """
    p, y = np.asarray(past_base, float), np.asarray(past_target, float)
    if p.ndim != 3 or y.shape != p.shape or np.isinf(p).any() or np.isinf(y).any():
        raise ValueError('history must be matching [origin,channel,lead] arrays')
    if not isinstance(neighbors, int) or neighbors < 1 or not isinstance(min_overlap, int) or min_overlap < 2:
        raise ValueError('invalid neighbors or min_overlap')
    n = p.shape[1]
    residual = (y - p).transpose(1, 0, 2).reshape(n, -1)
    w = np.zeros((n, n), float)
    for i in range(n):
        for j in range(i + 1, n):
            mask = np.isfinite(residual[i]) & np.isfinite(residual[j])
            if mask.sum() < min_overlap:
                continue
            a, b = residual[i, mask], residual[j, mask]
            a, b = a - a.mean(), b - b.mean()
            den = np.linalg.norm(a) * np.linalg.norm(b)
            if den > 0:
                w[i, j] = w[j, i] = max(0.0, float(a @ b / den))
    for i in range(n):
        order = np.argsort(-w[i], kind='stable')
        w[i, order[neighbors:]] = 0
        if w[i].sum() > 0:
            w[i] /= w[i].sum()
    return w
