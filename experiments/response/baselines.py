"""Baselines reported side by side with the response estimator: CCM (Sugihara 2012, with the
lag scan of Ye 2015 and surrogate tests) and linear Granger causality (VAR F-test)."""

from __future__ import annotations

import numpy as np
from scipy import stats


def delay_embed(v: np.ndarray, E: int, tau: int = 1):
    t = np.arange((E - 1) * tau, len(v))
    M = np.stack([v[t - k * tau] for k in range(E)], axis=1)
    return M, t


def _simplex(lib: np.ndarray, lib_t: np.ndarray, lib_target: np.ndarray, q: np.ndarray, q_t: np.ndarray, E: int, theiler: int):
    D = np.sqrt(((q[:, None, :] - lib[None, :, :]) ** 2).sum(-1))
    D = np.where(np.abs(q_t[:, None] - lib_t[None, :]) <= theiler, np.inf, D)
    k = E + 1
    nn = np.argpartition(D, k - 1, axis=1)[:, :k]
    d = np.take_along_axis(D, nn, axis=1)
    order = np.argsort(d, axis=1)
    nn = np.take_along_axis(nn, order, axis=1)
    d = np.take_along_axis(d, order, axis=1)
    d1 = np.maximum(d[:, :1], 1e-12)
    w = np.exp(-d / d1)
    w = np.where(np.isfinite(d), w, 0.0)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-300)
    return (w * lib_target[nn]).sum(1)


def _rho(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def choose_E(v: np.ndarray, Emax: int = 6) -> int:
    """Simplex self-prediction (Tp=1, leave-one-out with Theiler window) to choose E."""
    best, bestE = -np.inf, 1
    for E in range(1, Emax + 1):
        M, t = delay_embed(v, E)
        M, t = M[:-1], t[:-1]
        target = v[t + 1]
        p = _simplex(M, t, target, M, t, E, theiler=E)
        r = _rho(p, target)
        if r > best + 1e-3:
            best, bestE = r, E
    return bestE


def xmap(effect: np.ndarray, cause: np.ndarray, E: int, lib_size: int | None, rng, lag: int = 0, n_samples: int = 1):
    """Cross-map from the shadow manifold of `effect` to `cause_{t+lag}` (CCM for cause -> effect)."""
    M, t = delay_embed(effect, E)
    ok = (t + lag >= 0) & (t + lag < len(cause))
    M, t = M[ok], t[ok]
    target = cause[t + lag]
    n = len(M)
    rhos = []
    for _ in range(n_samples):
        if lib_size is None or lib_size >= n:
            lib = np.arange(n)
        else:
            lib = rng.choice(n, size=lib_size, replace=False)
        p = _simplex(M[lib], t[lib], target[lib], M, t, E, theiler=E)
        rhos.append(_rho(p, target))
    return np.array(rhos)


def ebisuzaki(v: np.ndarray, rng) -> np.ndarray:
    n = len(v)
    f = np.fft.rfft(v - v.mean())
    ph = rng.uniform(0, 2 * np.pi, size=len(f))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(np.abs(f) * np.exp(1j * ph), n=n) + v.mean()


def seasonal_surrogate(v: np.ndarray, phase: np.ndarray, rng) -> np.ndarray:
    """Deyle et al. 2016: seasonal mean by phase bin + shuffled anomalies."""
    v.copy()
    clim = np.zeros_like(v)
    for p in np.unique(phase):
        m = phase == p
        clim[m] = v[m].mean()
    anom = v - clim
    return clim + rng.permutation(anom)


def ccm(
    cause: np.ndarray, effect: np.ndarray, *, phase: np.ndarray | None = None, n_surr: int = 49, n_lib: int = 6, n_samples: int = 10, seed: int = 0
) -> dict:
    """CCM test of cause -> effect, reporting every raw quantity."""
    rng = np.random.default_rng(seed)
    E = choose_E(effect)
    M, _ = delay_embed(effect, E)
    n = len(M)
    sizes = np.unique(np.linspace(max(E + 2, 10), n, n_lib).astype(int))
    curve = [xmap(effect, cause, E, int(s), rng, n_samples=n_samples if s < n else 1) for s in sizes]
    rho_min = float(curve[0].mean())
    rho_max = float(curve[-1].mean())
    # convergence: fraction of small-library samples reaching the full-library skill
    p_conv = float((curve[0] >= rho_max).mean())
    lags = list(range(-4, 5))
    lag_rho = [float(xmap(effect, cause, E, None, rng, lag=lag)[0]) for lag in lags]
    surr = np.array([xmap(effect, ebisuzaki(cause, rng), E, None, rng)[0] for _ in range(n_surr)])
    p_surr = float((1 + (surr >= rho_max).sum()) / (n_surr + 1))
    res = {
        "E": E,
        "lib_sizes": sizes.tolist(),
        "rho_curve": [float(c.mean()) for c in curve],
        "rho_Lmin": rho_min,
        "rho_Lmax": rho_max,
        "delta_rho": rho_max - rho_min,
        "p_conv": p_conv,
        "p_surr": p_surr,
        "surr_q95": float(np.quantile(surr, 0.95)),
        "lags": lags,
        "lag_rho": lag_rho,
        "best_lag": lags[int(np.argmax(lag_rho))],
    }
    if phase is not None:
        ss = np.array([xmap(effect, seasonal_surrogate(cause, phase, rng), E, None, rng)[0] for _ in range(n_surr)])
        res["p_surr_season"] = float((1 + (ss >= rho_max).sum()) / (n_surr + 1))
        res["surr_season_q95"] = float(np.quantile(ss, 0.95))
    return res


def granger(cause: np.ndarray, effect: np.ndarray, u: np.ndarray | None = None, Lmax: int = 4) -> dict:
    """Linear Granger F-test: do lags of `cause` improve the VAR equation of `effect`? Lag order by AIC."""
    T = len(effect)

    def design(L, with_cause):
        t = np.arange(Lmax, T)
        cols = [np.ones(len(t))] + [effect[t - k] for k in range(1, L + 1)]
        if with_cause:
            cols += [cause[t - k] for k in range(1, L + 1)]
        if u is not None:
            u2 = u if u.ndim == 2 else u[:, None]
            cols += [u2[t - 1, j] for j in range(u2.shape[1])]
        return np.stack(cols, 1), effect[t]

    best = None
    for L in range(1, Lmax + 1):
        X, yv = design(L, True)
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        rss = ((yv - X @ beta) ** 2).sum()
        aic = len(yv) * np.log(rss / len(yv)) + 2 * X.shape[1]
        if best is None or aic < best[0]:
            best = (aic, L)
    assert best is not None
    L = best[1]
    Xf, yv = design(L, True)
    Xr, _ = design(L, False)
    bf, *_ = np.linalg.lstsq(Xf, yv, rcond=None)
    br, *_ = np.linalg.lstsq(Xr, yv, rcond=None)
    rss_f = ((yv - Xf @ bf) ** 2).sum()
    rss_r = ((yv - Xr @ br) ** 2).sum()
    df1, df2 = L, len(yv) - Xf.shape[1]
    F = ((rss_r - rss_f) / df1) / (rss_f / df2)
    p = float(stats.f.sf(F, df1, df2))
    k0 = 1 + L
    return {"L": L, "F": float(F), "p": p, "coef_sum": float(bf[k0 : k0 + L].sum() * np.std(cause) / max(np.std(effect), 1e-12))}
