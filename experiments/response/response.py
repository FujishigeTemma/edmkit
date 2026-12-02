"""Interventional response estimator on a reconstructed state (orthogonalized / double ML form).

State at time t: ``z_t = (x_t, w_t)`` with ``w_t = (x_{t-1}, ..., x_{t-L+1}, y_t, ..., y_{t-L+1}, u_t)``,
``u_t`` = known exogenous covariates (season, trend, an observed driver).

Estimand for X -> Y at horizon h (standardized units, sd(y)/sd(x))::

    theta_h = E[ v_t * y_{t+h} ] / E[ v_t^2 ],    v_t = x_t - E[x_t | w_t]

i.e. the overlap-weighted average response of y_{t+h} to the part of x_t that is *not* determined by
the rest of the state. If y_{t+h} = f(x_t, w_t) + noise, theta_h = E[Var(x|w) f'] / E[Var(x|w)]
(exact for locally linear f, Stein-weighted otherwise); theta_h = 0 whenever E[y_{t+h} | x_t, w_t]
does not depend on x_t, whatever the nonlinearity of f in w.

Identifiability: kappa = E[v_t^2] / Var(x_t) (positivity / overlap). kappa -> 0 means x_t is
(nearly) a function of the rest of the state, and no observational estimate of the response exists.

Estimation: partially-linear double ML (Chernozhukov et al. 2018) with S-Map nuisance regressions,
K contiguous folds with a gap for cross-fitting, HAC (Newey-West) standard errors on the score.
A plug-in average derivative (mean of S-Map slopes) is also returned for comparison.
"""

from __future__ import annotations

import numpy as np

from edmkit.smap import coefficients


def build_state(x, y, u, L: int, H: int):
    """Z (n, 2L + d_u) with column 0 = x_t and column L = y_t; targets Ty, Tx (n, H); times t."""
    T = len(x)
    t = np.arange(L - 1, T - H)
    cols = [x[t - k] for k in range(L)] + [y[t - k] for k in range(L)]
    if u is not None:
        u2 = u if u.ndim == 2 else u[:, None]
        cols += [u2[t, j] for j in range(u2.shape[1])]
    Z = np.stack(cols, axis=1)
    Ty = np.stack([y[t + h] for h in range(1, H + 1)], axis=1)
    Tx = np.stack([x[t + h] for h in range(1, H + 1)], axis=1)
    return Z, Ty, Tx, t


def contiguous_folds(n: int, K: int, gap: int):
    edges = np.linspace(0, n, K + 1).astype(int)
    folds = []
    for k in range(K):
        test = np.arange(edges[k], edges[k + 1])
        train = np.concatenate([np.arange(0, max(edges[k] - gap, 0)), np.arange(min(edges[k + 1] + gap, n), n)])
        folds.append((train, test))
    return folds


def _smap_predict(Xtr, Ytr, Xte, theta, alpha=1e-6):
    """S-Map prediction and slopes with inputs standardized on the training block."""
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    if A.shape[1] == 0:
        return np.broadcast_to(Ytr.mean(0), (len(Xte), Ytr.shape[1])).copy(), np.zeros((len(Xte), 0, Ytr.shape[1]))
    C = coefficients(A, Ytr, B, theta=theta, alpha=alpha)  # (m, E+1, k)
    pred = C[:, 0] + np.einsum("mi,mij->mj", B, C[:, 1:])
    return pred, C[:, 1:] / sd[None, :, None]


def newey_west_var(psi: np.ndarray, bandwidth: int) -> float:
    """Long-run variance of a mean-zero score series."""
    n = len(psi)
    psi = psi - psi.mean()
    v = psi @ psi / n
    for lag in range(1, min(bandwidth, n - 1) + 1):
        w = 1 - lag / (bandwidth + 1)
        v += 2 * w * (psi[:-lag] @ psi[lag:]) / n
    return max(v, 1e-300)


def residualize(Z, T, col, folds, thetas):
    """Out-of-fold residuals of T (n, k) and of Z[:, col] given the other columns, theta chosen per target by OOF MSE.

    Also returns the plug-in average slope of T w.r.t. Z[:, col] from the full-state S-Map.
    """
    others = [j for j in range(Z.shape[1]) if j != col]
    n, k = T.shape
    best_T = (np.full(k, np.inf), np.zeros((n, k)), np.zeros(k))
    best_v = (np.inf, np.zeros(n), 0.0)
    slopes_by_theta = {}
    for th in thetas:
        rT = np.zeros((n, k))
        rv = np.zeros(n)
        slope = np.zeros((n, k))
        rfull = np.zeros((n, k))
        for train, test in folds:
            p, _ = _smap_predict(Z[train][:, others], T[train], Z[test][:, others], th)
            rT[test] = T[test] - p
            pv, _ = _smap_predict(Z[train][:, others], Z[train][:, [col]], Z[test][:, others], th)
            rv[test] = Z[test, col] - pv[:, 0]
            pf, s = _smap_predict(Z[train], T[train], Z[test], th)
            rfull[test] = T[test] - pf
            slope[test] = s[:, col, :]
        mseT = (rT**2).mean(0)
        upd = mseT < best_T[0]
        best_T = (np.where(upd, mseT, best_T[0]), np.where(upd[None], rT, best_T[1]), np.where(upd, th, best_T[2]))
        msev = (rv**2).mean()
        if msev < best_v[0]:
            best_v = (msev, rv, th)
        slopes_by_theta[th] = (slope, (rfull**2).mean(0))
    # plug-in slope: theta with best full-state prediction, per target
    plug = np.zeros(k)
    full_mse = np.full(k, np.inf)
    for th, (slope, mse) in slopes_by_theta.items():
        upd = mse < full_mse
        full_mse = np.where(upd, mse, full_mse)
        plug = np.where(upd, slope.mean(0), plug)
    return {"rT": best_T[1], "theta_T": best_T[2], "rv": best_v[1], "theta_v": best_v[2], "plugin": plug, "full_mse": full_mse}


def dml_direction(Z, T, col, t, folds, thetas, H):
    r = residualize(Z, T, col, folds, thetas)
    v = r["rv"]
    var_col = Z[:, col].var()
    J = (v**2).mean()
    kappa = J / max(var_col, 1e-12)
    est, se, z = [], [], []
    n = len(v)
    bw = int(np.floor(4 * (n / 100) ** (2 / 9))) + H
    for h in range(H):
        yt = r["rT"][:, h]
        th = (yt * v).sum() / max((v**2).sum(), 1e-300)
        psi = (yt - th * v) * v
        s = np.sqrt(newey_west_var(psi, bw) / n) / max(J, 1e-300)
        est.append(th)
        se.append(s)
        z.append(th / s)
    return {
        "theta": est,
        "se": se,
        "z": z,
        "kappa": float(kappa),
        "plugin": r["plugin"].tolist(),
        "full_mse": r["full_mse"].tolist(),
        "smap_theta_T": r["theta_T"].tolist(),
        "smap_theta_v": float(r["theta_v"]),
        "v2": (v**2),
        "t": t,
    }


def response(x, y, u=None, *, H: int = 3, Ls=(1, 2, 3), thetas=(0.0, 1.0, 3.0), K: int = 5) -> dict:
    """Estimate theta_h for X -> Y ("xy") and Y -> X ("yx"), h = 1..H, for every embedding length in `Ls`.

    The returned ``"xy"`` / ``"yx"`` entries are the L selected by out-of-fold one-step prediction of
    the effect from the full state (smallest L within 1%); ``"by_L"`` keeps all of them.
    """
    x = (np.asarray(x, float) - np.mean(x)) / np.std(x)
    y = (np.asarray(y, float) - np.mean(y)) / np.std(y)
    if u is not None:
        u = np.asarray(u, float)
        u = (u - u.mean(0)) / np.where(u.std(0) < 1e-12, 1, u.std(0))
    by_L = {}
    for L in Ls:
        Z, Ty, Tx, t = build_state(x, y, u, L, H)
        folds = contiguous_folds(len(Z), K, gap=L + H)
        by_L[L] = {"xy": dml_direction(Z, Ty, 0, t, folds, thetas, H), "yx": dml_direction(Z, Tx, L, t, folds, thetas, H)}
    out = {"by_L": by_L}
    for d in ("xy", "yx"):
        mses = {L: by_L[L][d]["full_mse"][0] for L in Ls}
        best = min(mses.values())
        L_sel = min(L for L in Ls if mses[L] <= best * 1.01 + 1e-12)
        out[d] = dict(L=L_sel, **by_L[L_sel][d])
    return out
