"""Synthetic randomized experiments with one-sided noncompliance and known truth.

Used by the tests (and later wrapped by the release-pipeline simulation). Every
user has a latent complier type S ~ Bernoulli(e(x)); exposure is D = T * S, so
control users are never exposed. Potential visits are Y(0) ~ Bernoulli(mu0(x))
and, for compliers, Y(1) ~ Bernoulli(mu0(x) + tau_c(x)); never-takers have
Y(1) = Y(0) (exclusion). Exposure can be made to depend on the baseline visit
propensity, which is what biases naive exposed-vs-unexposed comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class SimRCT:
    x: np.ndarray  # (n, k) float64 features
    t: np.ndarray  # assignment, int8
    s: np.ndarray  # latent complier type, int8
    d: np.ndarray  # exposure = t * s, int8
    y: np.ndarray  # observed visit, int8
    e: np.ndarray  # true reach e(x)
    mu0: np.ndarray  # true baseline visit probability
    tau_c: np.ndarray  # true complier effect at x
    cace: float  # E[tau_c(X) | S = 1], population version
    itt: float  # E[e(X) tau_c(X)], population version


def simulate_rct(
    n: int,
    seed: int,
    p_treat: float = 0.85,
    k: int = 4,
    reach_intercept: float = -1.5,
    reach_on_activity: float = 1.0,
    base_intercept: float = -3.0,
    base_on_activity: float = 0.8,
    tau_intercept: float = 0.10,
    tau_slope: float = 0.03,
) -> SimRCT:
    """One randomized test. Feature x0 is 'activity': it raises both the baseline
    visit probability and the chance of being shown an ad (when reach_on_activity > 0)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    t = (rng.random(n) < p_treat).astype(np.int8)
    e = _sigmoid(reach_intercept + reach_on_activity * x[:, 0])
    mu0 = _sigmoid(base_intercept + base_on_activity * x[:, 0])
    tau = np.clip(tau_intercept + tau_slope * x[:, 1], 0.0, 1.0 - mu0)
    s = (rng.random(n) < e).astype(np.int8)
    d = (t * s).astype(np.int8)
    u = rng.random(n)
    y0 = u < mu0
    y1 = u < mu0 + tau  # coupled draws, so Y(1) >= Y(0) for compliers
    y = np.where(d == 1, y1, y0).astype(np.int8)
    cace = float((e * tau).sum() / e.sum())
    itt = float((e * tau).mean())
    return SimRCT(x=x, t=t, s=s, d=d, y=y, e=e, mu0=mu0, tau_c=tau, cace=cace, itt=itt)
