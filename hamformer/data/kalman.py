"""Causal Kalman filtering for trajectory-derived flow series.

Flow obtained by aggregating GPS traces into five-minute bins at a node is
noisy for two reasons that have nothing to do with traffic: sampling (only a
fraction of vehicles are probes) and assignment error (a trace near a boundary
may be binned to the wrong cell).  Both are approximately additive and
zero-mean at the five-minute scale, which is exactly the regime a local-level
state-space model handles well.

Model (per node, independently):

    x_t = x_{t-1} + w_t,   w_t ~ N(0, q)     latent flow level
    y_t = x_t     + v_t,   v_t ~ N(0, r)     observed count

Only the forward pass is run, so the value at step t uses observations up to t
and nothing later.  There is deliberately no backward (RTS) pass: it would carry
the forecast horizon into the input window, and test data into training.

`q`, `r` and the initial level are estimated per node from the first `n_fit`
steps, which the loader sets to the training partition: r from the lag-one
autocovariance of the first difference, q from the variance that remains.
"""
from __future__ import annotations

import numpy as np


def _estimate_qr(y: np.ndarray) -> tuple:
    """Estimate observation and process noise from a single series."""
    y = y[np.isfinite(y)]
    if y.size < 8:
        return 1.0, 1.0
    d1 = np.diff(y)
    # For a local-level model, Var(d1) = q + 2r and Cov(d1_t, d1_{t+1}) = -r.
    v = float(np.var(d1))
    c = float(np.mean((d1[:-1] - d1[:-1].mean()) * (d1[1:] - d1[1:].mean())))
    r = max(-c, 1e-3)
    q = max(v - 2 * r, 1e-3)
    return q, r


def kalman_filter_series(y: np.ndarray, n_fit: int) -> np.ndarray:
    """Forward-filter a 1-D series with NaNs allowed (treated as missing)."""
    y = np.asarray(y, dtype=np.float64)
    fit = y[:n_fit]
    fit = fit[np.isfinite(fit)]
    q, r = _estimate_qr(fit)

    # Start at the training mean with a wide prior: the first observation then
    # sets the level, and a gap before it is not filled from the future.
    x, P = (float(fit.mean()) if fit.size else 0.0), 1e4
    out = np.empty(y.shape[0])
    for t in range(y.shape[0]):
        P = P + q                                   # predict
        if np.isfinite(y[t]):                       # update
            K = P / (P + r)
            x = x + K * (y[t] - x)
            P = (1.0 - K) * P
        out[t] = x
    return out


def kalman_filter(flow: np.ndarray, n_fit: int,
                  clip_nonnegative: bool = True) -> np.ndarray:
    """Filter a [T, N] flow matrix column-wise.

    A missing entry (NaN) takes the level estimated from the observations
    before it.
    """
    flow = np.asarray(flow, dtype=np.float64)
    out = np.empty_like(flow)
    for n in range(flow.shape[1]):
        out[:, n] = kalman_filter_series(flow[:, n], n_fit)
    if clip_nonnegative:
        out = np.maximum(out, 0.0)
    return out
