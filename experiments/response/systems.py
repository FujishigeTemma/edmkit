"""Toy systems with known structure and a computable interventional ground truth.

Every system is a batched discrete-time step ``S_{t+1} = step(S_t, t, eps_t)`` on a state of
shape (B, n). The observed pair is ``x = S[:, ix]`` and ``y = S[:, iy]`` (plus optional observation
noise). The true response R_{Y<-X}(h) is obtained by perturbing the latent state component ``ix`` at
time t by +-delta and re-running h steps with the *same* noise draws (common random numbers).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class System:
    name: str
    n: int
    ix: int
    iy: int
    step: Callable  # (S (B,n), t int, eps (B, ...)) -> S
    init: Callable  # rng -> S0 (n,)
    eps_shape: tuple
    truth: dict  # {"xy": 0/1, "yx": 0/1} structural links
    u: Callable | None = None  # (states (T,n), t (T,)) -> (T, d_u) known covariates
    season: int | None = None  # period of a known season (for seasonal surrogates)
    notes: str = ""
    burn: int = 300
    meta: dict = field(default_factory=dict)


def simulate(sys: System, T: int, rng: np.random.Generator):
    eps = rng.standard_normal((T + sys.burn, *sys.eps_shape))
    S = np.empty((T + sys.burn + 1, sys.n))
    S[0] = sys.init(rng)
    for t in range(T + sys.burn):
        S[t + 1] = sys.step(S[t][None], t, eps[t][None])[0]
    return S[sys.burn : sys.burn + T], eps[sys.burn :], np.arange(sys.burn, sys.burn + T)


def true_response(sys: System, S: np.ndarray, eps: np.ndarray, tt: np.ndarray, H: int, rng, n_points: int = 400):
    """Raw-unit derivatives d y_{t+h}/d x_t and d x_{t+h}/d y_t averaged over sampled t (common noise)."""
    T = len(S)
    ts = rng.choice(np.arange(T - H), size=min(n_points, T - H), replace=False)
    out = {}
    for direction, ia, ib in (("xy", sys.ix, sys.iy), ("yx", sys.iy, sys.ix)):
        scale = max(np.std(S[:, ia]), 1e-12) * 1e-5
        P = np.concatenate([S[ts], S[ts]])
        P[: len(ts), ia] += scale
        P[len(ts) :, ia] -= scale
        R = []
        for h in range(H):
            e = np.concatenate([eps[ts + h], eps[ts + h]])
            P = sys.step(P, np.concatenate([tt[ts + h], tt[ts + h]]), e)
            R.append(np.mean((P[: len(ts), ib] - P[len(ts) :, ib]) / (2 * scale)))
        out[direction] = np.array(R)
    return out


# ---------------------------------------------------------------- systems


def logistic(bxy: float, byx: float, sd: float, rx=3.8, ry=3.5, name="logistic"):
    """Sugihara et al. 2012 coupled logistic maps; byx = effect of X on Y. Dynamic noise sd."""

    def step(S, t, e):
        x, y = S[:, 0], S[:, 1]
        xn = x * (rx - rx * x - bxy * y) + sd * e[:, 0]
        yn = y * (ry - ry * y - byx * x) + sd * e[:, 1]
        return np.clip(np.stack([xn, yn], 1), 1e-3, 1 - 1e-3)

    return System(name, 2, 0, 1, step, lambda r: r.uniform(0.2, 0.4, 2), (2,), {"xy": int(byx != 0), "yx": int(bxy != 0)})


def ricker(c_yx: float, c_xy: float, sd: float, name="ricker"):
    """Two-species Ricker with multiplicative (log-normal) process noise; observed in log abundance."""

    def step(S, t, e):
        x, y = np.exp(S[:, 0]), np.exp(S[:, 1])
        xn = S[:, 0] + 3.1 * (1 - x - c_xy * y) + sd * e[:, 0]
        yn = S[:, 1] + 2.6 * (1 - y - c_yx * x) + sd * e[:, 1]
        return np.stack([xn, yn], 1)

    return System(name, 2, 0, 1, step, lambda r: np.log(r.uniform(0.3, 0.6, 2)), (2,), {"xy": int(c_yx != 0), "yx": int(c_xy != 0)})


def seasonal(sd: float, amp: float = 0.8, P: int = 12, c_yx: float = 0.0, name="seasonal"):
    """Two Ricker populations forced by the same seasonal signal (Moran effect). Uncoupled unless c_yx."""

    def step(S, t, e):
        s = amp * np.sin(2 * np.pi * np.asarray(t) / P)
        x, y = np.exp(S[:, 0]), np.exp(S[:, 1])
        xn = S[:, 0] + 1.8 * (1 - x) + s + sd * e[:, 0]
        yn = S[:, 1] + 1.5 * (1 - y - c_yx * x) + s + sd * e[:, 1]
        return np.stack([xn, yn], 1)

    def u(S, t):
        return np.stack([np.sin(2 * np.pi * t / P), np.cos(2 * np.pi * t / P)], 1)

    return System(name, 2, 0, 1, step, lambda r: np.log(r.uniform(0.3, 0.6, 2)), (2,), {"xy": int(c_yx != 0), "yx": 0}, u=u, season=P)


def trend(sd: float, T_ref: int, name="trend"):
    """Two uncoupled nonlinear AR processes that both track the same slow deterministic ramp."""

    def step(S, t, e):
        g = 3.0 * np.asarray(t) / T_ref
        x, y = S[:, 0], S[:, 1]
        xn = 0.85 * x + 0.15 * g + 0.3 * np.sin(2.0 * (x - g)) + sd * e[:, 0]
        yn = 0.8 * y + 0.2 * g + 0.3 * np.cos(1.5 * (y - g)) + sd * e[:, 1]
        return np.stack([xn, yn], 1)

    def u(S, t):
        return (t / T_ref)[:, None]

    return System(name, 2, 0, 1, step, lambda r: np.zeros(2), (2,), {"xy": 0, "yx": 0}, u=u, burn=0)


def hidden_driver(sd: float, observe_z: bool, name="hidden"):
    """Unobserved stochastic driver Z -> X (lag 1) and Z -> Y (lag 2). No X-Y link at all."""

    def step(S, t, e):
        x, y, z, zp = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
        zn = 0.8 * z + e[:, 2]
        xn = 0.4 * x + 0.8 * np.tanh(z) + sd * e[:, 0]
        yn = 0.4 * y + 0.8 * np.tanh(zp) + sd * e[:, 1]
        return np.stack([xn, yn, zn, z], 1)

    u = (lambda S, t: S[:, 2:4]) if observe_z else None
    return System(name, 4, 0, 1, step, lambda r: np.zeros(4), (3,), {"xy": 0, "yx": 0}, u=u)


def var_linear(b_yx: float, name="var"):
    def step(S, t, e):
        x, y = S[:, 0], S[:, 1]
        return np.stack([0.5 * x + e[:, 0], 0.5 * y + b_yx * x + e[:, 1]], 1)

    return System(name, 2, 0, 1, step, lambda r: np.zeros(2), (2,), {"xy": int(b_yx != 0), "yx": 0})


def rossler(eps_c: float, sd: float, name="rossler", dt=0.02, every=25):
    """Two Roessler oscillators, X -> Y diffusive coupling on the first coordinate, SDE (Euler-Maruyama)."""
    a, b, c, w1, w2 = 0.15, 0.2, 10.0, 1.015, 0.985

    def f(S):
        x1, x2, x3, y1, y2, y3 = (S[:, i] for i in range(6))
        return np.stack(
            [
                -w1 * x2 - x3,
                w1 * x1 + a * x2,
                b + x3 * (x1 - c),
                -w2 * y2 - y3 + eps_c * (x1 - y1),
                w2 * y1 + a * y2,
                b + y3 * (y1 - c),
            ],
            1,
        )

    def step(S, t, e):
        for k in range(every):
            S = S + dt * f(S)
            S = S + sd * np.sqrt(dt) * np.concatenate([e[:, k, 0:1], np.zeros_like(S[:, :2]), e[:, k, 1:2], np.zeros_like(S[:, :2])], 1)
        return S

    return System(name, 6, 0, 3, step, lambda r: np.array([1.0, 1.0, 0.0, -1.0, 0.5, 0.0]), (every, 2), {"xy": int(eps_c != 0), "yx": 0}, burn=200)


def configs(N: int = 1000):
    """(label, system, obs_noise_fraction, use_u, N, notes)."""
    C = []
    # coupled logistic maps (deterministic CCM showcase) and their stochastic versions
    for sd in (0.0, 0.01, 0.03):
        C.append((f"logistic_uni_sd{sd}", logistic(0.0, 0.1, sd), 0.0, False, N))
        C.append((f"logistic_bi_sd{sd}", logistic(0.02, 0.1, sd), 0.0, False, N))
        C.append((f"logistic_none_sd{sd}", logistic(0.0, 0.0, sd), 0.0, False, N))
    C.append(("logistic_uni_sd0.01_obs0.2", logistic(0.0, 0.1, 0.01), 0.2, False, N))
    C.append(("logistic_uni_sd0.01_N200", logistic(0.0, 0.1, 0.01), 0.0, False, 200))
    # strong forcing -> (near) synchrony of the driven map
    C.append(("logistic_strong_sd0.0", logistic(0.0, 1.0, 0.0, rx=3.7, ry=3.7), 0.0, False, N))
    C.append(("logistic_strong_sd0.01", logistic(0.0, 1.0, 0.01, rx=3.7, ry=3.7), 0.0, False, N))
    # ecological Ricker with process noise
    C.append(("ricker_uni", ricker(0.3, 0.0, 0.1), 0.0, False, N))
    C.append(("ricker_uni_obs0.3", ricker(0.3, 0.0, 0.1), 0.3, False, N))
    C.append(("ricker_none", ricker(0.0, 0.0, 0.1), 0.0, False, N))
    # common season (Moran effect), with and without the season as a known covariate
    C.append(("season_none_noU", seasonal(0.1), 0.0, False, N))
    C.append(("season_none_U", seasonal(0.1), 0.0, True, N))
    C.append(("season_uni_U", seasonal(0.1, c_yx=0.5), 0.0, True, N))
    C.append(("season_uni_noU", seasonal(0.1, c_yx=0.5), 0.0, False, N))
    # common trend
    C.append(("trend_none_noU", trend(0.3, N), 0.0, False, N))
    C.append(("trend_none_U", trend(0.3, N), 0.0, True, N))
    # hidden stochastic common driver
    C.append(("hidden_none_Zunobs", hidden_driver(0.5, False), 0.0, False, N))
    C.append(("hidden_none_Zobs", hidden_driver(0.5, True), 0.0, True, N))
    # linear sanity check
    C.append(("var_uni", var_linear(0.4), 0.0, False, N))
    # continuous-time chaotic oscillators with dynamic noise
    C.append(("rossler_uni_weak", rossler(0.07, 0.5), 0.0, False, N))
    C.append(("rossler_uni_strong", rossler(0.3, 0.5), 0.0, False, N))
    C.append(("rossler_none", rossler(0.0, 0.5), 0.0, False, N))
    C.append(("rossler_uni_weak_obs0.2", rossler(0.07, 0.5), 0.2, False, N))
    return C
