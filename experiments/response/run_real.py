"""Real-data arm: response estimator vs CCM vs Granger on real pairs with known / unknown direction,
plus semi-synthetic controls driven by real seasonal drivers (exact truth).

Usage::

    uv run --group dev python experiments/response/run_real.py run        # compute -> results/real.jsonl
    uv run --group dev python experiments/response/run_real.py summarize  # -> real.csv, real_summary.md, figs/real_*.png

Every record is one (dataset, pair, covariates, direction, [seed]). CCM does not use covariates, so it
is computed once per (pair, direction[, seed]) and copied into every covariate record (``ccm_shared``).
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import datasets as D  # noqa: E402
from baselines import ccm, granger  # noqa: E402
from response import response  # noqa: E402

RES = HERE / "results"
FIGS = RES / "figs"
JSONL = RES / "real.jsonl"
H = 3
ALPHA = 0.05
SEMI_B = (0.0, 0.05, 0.15, 0.4)
SEMI_SEEDS = tuple(range(10))
SEMI_PHI, SEMI_SEASON, SEMI_NOISE = 0.6, 0.3, 0.3  # AR coef, seasonal-term scale, noise sd
SEMI_BURN = 30


# ----------------------------------------------------------------------------- covariates


def season_cols(phase_angle: np.ndarray, harmonics: int = 1) -> list[np.ndarray]:
    return [f(k * phase_angle) for k in range(1, harmonics + 1) for f in (np.sin, np.cos)]


def covariate_options(angle: np.ndarray | None, n: int) -> dict[str, np.ndarray | None]:
    """Declared up front (not tuned): none / season (1 harmonic) / season+trend / season2h+trend; trend only if no season."""
    trend = np.arange(n) / n
    if angle is None:
        return {"none": None, "trend": trend[:, None]}
    return {
        "none": None,
        "season": np.stack(season_cols(angle), 1),
        "season+trend": np.stack([*season_cols(angle), trend], 1),
        "season2h+trend": np.stack([*season_cols(angle, 2), trend], 1),
    }


def daily_angle(doy: np.ndarray) -> np.ndarray:
    return 2 * np.pi * (doy - 1) / 365.25


def daily_phase(doy: np.ndarray) -> np.ndarray:
    return (doy - 1) * 24 // 366  # 24 ~half-month bins for the seasonal surrogate


def monthly_angle(month: np.ndarray) -> np.ndarray:
    return 2 * np.pi * (month - 1) / 12


# ----------------------------------------------------------------------------- tasks


def real_tasks() -> list[dict]:
    T = []

    c = D.camels()
    lq = np.log1p(c["q"])
    cam = dict(
        dataset="camels_01022500",
        angle=daily_angle(c["doy"]),
        phase=daily_phase(c["doy"]),
        Ls=(1, 2, 3),
        dates=(str(c["date"][0]), str(c["date"][-1])),
    )
    T.append(
        dict(
            cam,
            pair="prcp|log1p_q",
            x=c["prcp"],
            y=lq,
            xname="prcp",
            yname="log1p_q",
            transform="prcp raw mm/day (59% zeros, not transformed); streamflow log1p(cfs)",
            labels=dict(
                xy=(1, "precipitation generates runoff: physically certain positive control"),
                yx=(0, "river discharge cannot change basin precipitation at daily scale"),
            ),
        )
    )
    T.append(
        dict(
            cam,
            pair="log1p_q|tmax",
            x=lq,
            y=c["tmax"],
            xname="log1p_q",
            yname="tmax",
            transform="streamflow log1p(cfs); tmax raw degC",
            labels=dict(
                xy=(0, "river flow does not change basin air temperature at daily scale"),
                yx=(None, "tmax -> flow plausible via snowmelt / evapotranspiration, not certain at daily scale"),
            ),
        )
    )

    p = D.paramecium_didinium()
    T.append(
        dict(
            dataset="paramecium_didinium",
            pair="paramecium|didinium",
            x=p["paramecium"],
            y=p["didinium"],
            xname="paramecium",
            yname="didinium",
            angle=None,
            phase=None,
            Ls=(1, 2),
            dates=("t=0", "t=35.08 d"),
            transform="raw counts/ml; sampling treated as regular (~0.5 d; one time stamp 15.99 after 16.02 is a typo in the file)",
            labels=dict(
                xy=(1, "prey -> predator (Didinium feeds on Paramecium); N=71"),
                yx=(1, "predator -> prey (predation mortality); N=71"),
            ),
        )
    )

    s = D.sardine_anchovy_sst()
    sard = dict(dataset="sardine_anchovy_sst", angle=None, phase=None, Ls=(1, 2), dates=(str(s["year"][0]), str(s["year"][-1])))
    tr = "as provided (standardized / first-differenced as in Sugihara 2012)"
    for fish in ("sardine", "anchovy"):
        for sst in ("sio_sst", "np_sst"):
            T.append(
                dict(
                    sard,
                    pair=f"{fish}|{sst}",
                    x=s[fish],
                    y=s[sst],
                    xname=fish,
                    yname=sst,
                    transform=tr,
                    labels=dict(
                        xy=(0, "fish landings do not drive ocean temperature"),
                        yx=(None, "SST -> fish: disputed in the literature (Sugihara 2012 vs. later critiques); raw only"),
                    ),
                )
            )
    T.append(
        dict(
            sard,
            pair="sardine|anchovy",
            x=s["sardine"],
            y=s["anchovy"],
            xname="sardine",
            yname="anchovy",
            transform=tr,
            labels=dict(
                xy=(None, "sardine-anchovy interaction disputed (Sugihara 2012: none); raw only"),
                yx=(None, "sardine-anchovy interaction disputed (Sugihara 2012: none); raw only"),
            ),
        )
    )

    air = D.airline()
    co2 = D.co2()
    a1 = D.window(air, (1949, 1), (1960, 12))
    c1 = D.window(co2, (1960, 1), (1971, 12))
    assert np.all(a1["month"] == c1["month"])
    shifted = (0, "time-shifted series from different decades: causation impossible by construction")
    T.append(
        dict(
            dataset="shifted_airline_co2",
            pair="log1p_airline|co2",
            x=np.log1p(a1["passengers"]),
            y=c1["co2"],
            xname="log1p_airline(1949-60)",
            yname="co2(1960-71)",
            angle=monthly_angle(a1["month"]),
            phase=a1["month"],
            Ls=(1, 2),
            dates=("1949-01|1960-01", "1960-12|1971-12"),
            transform="airline log1p; CO2 monthly 'Average' ppm raw; aligned by month index, same calendar months",
            labels=dict(xy=shifted, yx=shifted),
        )
    )
    mm = D.melbourne_monthly()
    a2 = D.window(air, (1949, 1), (1958, 12))
    assert np.all(a2["month"] == mm["month"])
    T.append(
        dict(
            dataset="shifted_airline_melbourne",
            pair="log1p_airline|melb_tmin",
            x=np.log1p(a2["passengers"]),
            y=mm["temp"],
            xname="log1p_airline(1949-58)",
            yname="melb_tmin_monthly(1981-90)",
            angle=monthly_angle(a2["month"]),
            phase=a2["month"],
            Ls=(1, 2),
            dates=("1949-01|1981-01", "1958-12|1990-12"),
            transform="airline log1p; Melbourne monthly mean of daily min temp, raw degC; aligned by calendar month",
            labels=dict(xy=shifted, yx=shifted),
        )
    )
    c2 = D.window(co2, (1958, 3), (1983, 12))
    s2 = D.window(D.sunspots(), (1958, 3), (1983, 12))
    assert np.all(c2["month"] == s2["month"])
    nopath = "no physical pathway visible at monthly scale (solar-cycle irradiance change ~0.1% has no detectable monthly CO2 signal; CO2 cannot affect sunspots)"
    T.append(
        dict(
            dataset="co2_sunspots",
            pair="co2|sqrt_sunspots",
            x=c2["co2"],
            y=np.sqrt(s2["sunspots"]),
            xname="co2",
            yname="sqrt_sunspots",
            angle=monthly_angle(c2["month"]),
            phase=c2["month"],
            Ls=(1, 2, 3),
            dates=("1958-03", "1983-12"),
            transform="CO2 raw ppm; sunspots sqrt",
            labels=dict(xy=(0, nopath), yx=(0, nopath)),
        )
    )
    return T


def semi_drivers() -> dict[str, dict]:
    t = D.camels_tmax_full()
    m = D.melbourne_daily()
    keep = m["year"] <= 1984  # 4 years (N=1461) to match CAMELS length and keep CCM affordable
    return {
        "camels_tmax": dict(x=t["tmax"], doy=t["doy"], dates=(str(t["date"][0]), str(t["date"][-1]))),
        "melbourne_tmin": dict(x=m["temp"][keep], doy=m["doy"][keep], dates=(str(m["date"][keep][0]), str(m["date"][keep][-1]))),
    }


def semi_generate(xraw: np.ndarray, doy: np.ndarray, b: float, seed: int):
    """y_{t+1} = 0.6 y_t + b tanh(xs_t) + s_t + eta_t; s_t = 0.3 * (annual harmonic fit of xs), eta ~ 0.3 t4/sqrt(2)."""
    rng = np.random.default_rng(1000 + seed)
    xs = (xraw - xraw.mean()) / xraw.std()
    A = np.stack([np.ones_like(xs), *season_cols(daily_angle(doy))], 1)
    coef, *_ = np.linalg.lstsq(A, xs, rcond=None)
    s = SEMI_SEASON * (A[:, 1:] @ coef[1:])
    eta = SEMI_NOISE * rng.standard_t(4, size=len(xs)) / np.sqrt(2.0)
    y = np.zeros(len(xs))
    for t in range(len(xs) - 1):
        y[t + 1] = SEMI_PHI * y[t] + b * np.tanh(xs[t]) + s[t] + eta[t]
    sl = slice(SEMI_BURN, None)
    return xs[sl], y[sl], doy[sl]


def semi_tasks() -> list[dict]:
    T = []
    for name, d in semi_drivers().items():
        for b in SEMI_B:
            for seed in SEMI_SEEDS:
                T.append(dict(semi=True, driver=name, b=b, seed=seed, dates=d["dates"]))
    return T


# ----------------------------------------------------------------------------- running


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def _p_bonf(z) -> float:
    z = np.asarray(z, float)
    return float(min(1.0, len(z) * np.min(2 * stats.norm.sf(np.abs(z)))))


def _resp_dir(res: dict, d: str, keep_v2: bool) -> dict:
    def clean(r):
        r = dict(r)
        v2, t = np.asarray(r.pop("v2")), np.asarray(r.pop("t"))
        r["n"] = len(v2)
        r["t_range"] = [int(t[0]), int(t[-1])]
        r["v2_mean"] = float(v2.mean())
        if keep_v2:
            r["v2"] = np.round(v2, 6)
        r["p_bonf"] = _p_bonf(r["z"])
        return r

    out = clean(res[d])
    out["by_L"] = {L: clean(res["by_L"][L][d]) for L in res["by_L"]}
    return out


def run_real_task(task: dict) -> list[dict]:
    x, y = np.asarray(task["x"], float), np.asarray(task["y"], float)
    n = len(x)
    phase = task["phase"]
    cc = {"xy": ccm(x, y, phase=phase, seed=1), "yx": ccm(y, x, phase=phase, seed=2)}
    recs = []
    for cov, u in covariate_options(task["angle"], n).items():
        res = response(x, y, u, H=H, Ls=task["Ls"])
        for d in ("xy", "yx"):
            cause, effect = (x, y) if d == "xy" else (y, x)
            cn, en = (task["xname"], task["yname"]) if d == "xy" else (task["yname"], task["xname"])
            uu = None if u is None else (u - u.mean(0)) / np.where(u.std(0) < 1e-12, 1, u.std(0))
            recs.append(
                dict(
                    kind="real",
                    dataset=task["dataset"],
                    pair=task["pair"],
                    covariates=cov,
                    direction=d,
                    cause=cn,
                    effect=en,
                    truth=task["labels"][d][0],
                    justification=task["labels"][d][1],
                    transform=task["transform"],
                    dates=task["dates"],
                    N=n,
                    Ls=list(task["Ls"]),
                    ccm_phase="none" if phase is None else ("month" if phase.max() <= 12 else "doy_24bins"),
                    response=_resp_dir(res, d, keep_v2=True),
                    ccm=cc[d],
                    ccm_shared=True,
                    granger=granger(cause, effect, uu),
                )
            )
    return recs


def run_semi_task(task: dict) -> list[dict]:
    d = semi_drivers()[task["driver"]]
    xs, y, doy = semi_generate(d["x"], d["doy"], task["b"], task["seed"])
    n = len(xs)
    phase = daily_phase(doy)
    cc = {"xy": ccm(xs, y, phase=phase, seed=1), "yx": ccm(y, xs, phase=phase, seed=2)}
    # response() re-standardizes the (burn-trimmed) series; derivative of y w.r.t. response's x units, in sd(y) units
    scale = xs.std() / y.std()
    sech2 = 1.0 / np.cosh(xs) ** 2
    recs = []
    opts = covariate_options(daily_angle(doy), n)
    opts.pop("season2h+trend")  # the generator's season is a single harmonic; keep the 3 declared options
    for cov, u in opts.items():
        res = response(xs, y, u, H=H, Ls=(1, 2, 3))
        for dd in ("xy", "yx"):
            cause, effect = (xs, y) if dd == "xy" else (y, xs)
            uu = None if u is None else (u - u.mean(0)) / np.where(u.std(0) < 1e-12, 1, u.std(0))
            r = _resp_dir(res, dd, keep_v2=False)
            truth_extra = {}
            if dd == "xy":
                for L, rL in [("sel", res["xy"])] + [(L, res["by_L"][L]["xy"]) for L in res["by_L"]]:
                    v2, t = rL["v2"], rL["t"]
                    w = (v2 * sech2[t]).sum() / v2.sum()
                    truth_extra[str(L)] = dict(
                        theta_true=[task["b"] * SEMI_PHI ** (h - 1) * w * scale for h in range(1, H + 1)],
                        R_true=[task["b"] * SEMI_PHI ** (h - 1) * sech2[t].mean() * scale for h in range(1, H + 1)],
                    )
            else:
                truth_extra = {"sel": dict(theta_true=[0.0] * H, R_true=[0.0] * H)}
            recs.append(
                dict(
                    kind="semi",
                    dataset=f"semi_{task['driver']}",
                    pair=f"{task['driver']}|y_semi",
                    covariates=cov,
                    direction=dd,
                    cause="x" if dd == "xy" else "y",
                    effect="y" if dd == "xy" else "x",
                    b=task["b"],
                    seed=task["seed"],
                    truth=int(task["b"] != 0) if dd == "xy" else 0,
                    justification=(
                        "semi-synthetic: y_{t+1}=0.6y_t+b tanh(xs_t)+s_t+eta_t, s_t in phase with x's season, eta~t4; "
                        + ("x->y iff b!=0" if dd == "xy" else "y never enters x (real driver)")
                    ),
                    transform="driver standardized; y generated",
                    dates=task["dates"],
                    N=n,
                    Ls=[1, 2, 3],
                    ccm_phase="doy_24bins",
                    truth_theta=truth_extra,
                    truth_note="theta_true(h) = b*0.6^(h-1)*sum(v2*sech^2(x_t))/sum(v2) in response units (interventional on x_t only; "
                    "the observational theta_h for h>1 also contains the x_t -> x_{t+1} autocorrelation path, so h>1 truth is a lower bound "
                    "of what the estimand converges to)",
                    response=r,
                    ccm=cc[dd],
                    ccm_shared=True,
                    granger=granger(cause, effect, uu),
                )
            )
    return recs


def _run_any(task: dict) -> list[dict]:
    return run_semi_task(task) if task.get("semi") else run_real_task(task)


def run(procs: int = 4) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    tasks = real_tasks() + semi_tasks()
    with open(JSONL, "w") as f, Pool(procs) as pool:
        for i, recs in enumerate(pool.imap_unordered(_run_any, tasks)):
            for r in recs:
                f.write(json.dumps(_jsonable(r)) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(tasks)}] {recs[0]['dataset']} {recs[0]['pair']} b={recs[0].get('b')} seed={recs[0].get('seed')}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    else:
        import summarize_real

        summarize_real.main()
