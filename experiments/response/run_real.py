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

import datasets as D
from baselines import ccm, granger
from response import response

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
    cam = {
        "dataset": "camels_01022500",
        "angle": daily_angle(c["doy"]),
        "phase": daily_phase(c["doy"]),
        "Ls": (1, 2, 3),
        "dates": (str(c["date"][0]), str(c["date"][-1])),
    }
    T.append(
        dict(
            cam,
            pair="prcp|log1p_q",
            x=c["prcp"],
            y=lq,
            xname="prcp",
            yname="log1p_q",
            transform="prcp raw mm/day (59% zeros, not transformed); streamflow log1p(cfs)",
            labels={
                "xy": (1, "precipitation generates runoff: physically certain positive control"),
                "yx": (0, "river discharge cannot change basin precipitation at daily scale"),
            },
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
            labels={
                "xy": (0, "river flow does not change basin air temperature at daily scale"),
                "yx": (None, "tmax -> flow plausible via snowmelt / evapotranspiration, not certain at daily scale"),
            },
            # diagnostic (added after seeing the Q -> tmax false positive): observed weather driver prcp_t..prcp_{t-2} as covariates
            extra_covs={"season+trend+prcp3": np.stack([c["prcp"], np.r_[0.0, c["prcp"][:-1]], np.r_[0.0, 0.0, c["prcp"][:-2]]], 1)},
        )
    )
    # diagnostic (added after seeing the prcp -> Q miss at L >= 2): same-day effect. x'_t = prcp_{t+1} so that the state w_t
    # (which contains flow y_t) is pre-treatment and h = 1 is the same-day response of flow to rain.
    T.append(
        dict(
            cam,
            pair="prcp_lead1|log1p_q",
            x=c["prcp"][1:],
            y=lq[:-1],
            angle=daily_angle(c["doy"][:-1]),
            phase=daily_phase(c["doy"][:-1]),
            dates=(str(c["date"][0]), str(c["date"][-2])),
            xname="prcp(t+1)",
            yname="log1p_q",
            transform="prcp shifted one day earlier (x_t = prcp_{t+1}) so same-day rain->flow is inside the formulation; streamflow log1p(cfs)",
            labels={
                "xy": (1, "rain on a day raises flow on that day and after (h=1 is same-day)"),
                "yx": (0, "river discharge cannot change future basin precipitation"),
            },
        )
    )

    p = D.paramecium_didinium()
    T.append(
        {
            "dataset": "paramecium_didinium",
            "pair": "paramecium|didinium",
            "x": p["paramecium"],
            "y": p["didinium"],
            "xname": "paramecium",
            "yname": "didinium",
            "angle": None,
            "phase": None,
            "Ls": (1, 2),
            "dates": ("t=0", "t=35.08 d"),
            "transform": "raw counts/ml; sampling treated as regular (~0.5 d; one time stamp 15.99 after 16.02 is a typo in the file)",
            "labels": {
                "xy": (1, "prey -> predator (Didinium feeds on Paramecium); N=71"),
                "yx": (1, "predator -> prey (predation mortality); N=71"),
            },
        }
    )

    s = D.sardine_anchovy_sst()
    sard = {"dataset": "sardine_anchovy_sst", "angle": None, "phase": None, "Ls": (1, 2), "dates": (str(s["year"][0]), str(s["year"][-1]))}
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
                    labels={
                        "xy": (0, "fish landings do not drive ocean temperature"),
                        "yx": (None, "SST -> fish: disputed in the literature (Sugihara 2012 vs. later critiques); raw only"),
                    },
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
            labels={
                "xy": (None, "sardine-anchovy interaction disputed (Sugihara 2012: none); raw only"),
                "yx": (None, "sardine-anchovy interaction disputed (Sugihara 2012: none); raw only"),
            },
        )
    )

    air = D.airline()
    co2 = D.co2()
    a1 = D.window(air, (1949, 1), (1960, 12))
    c1 = D.window(co2, (1960, 1), (1971, 12))
    assert np.all(a1["month"] == c1["month"])
    shifted = (0, "time-shifted series from different decades: causation impossible by construction")
    T.append(
        {
            "dataset": "shifted_airline_co2",
            "pair": "log1p_airline|co2",
            "x": np.log1p(a1["passengers"]),
            "y": c1["co2"],
            "xname": "log1p_airline(1949-60)",
            "yname": "co2(1960-71)",
            "angle": monthly_angle(a1["month"]),
            "phase": a1["month"],
            "Ls": (1, 2),
            "dates": ("1949-01|1960-01", "1960-12|1971-12"),
            "transform": "airline log1p; CO2 monthly 'Average' ppm raw; aligned by month index, same calendar months",
            "labels": {"xy": shifted, "yx": shifted},
        }
    )
    mm = D.melbourne_monthly()
    a2 = D.window(air, (1949, 1), (1958, 12))
    assert np.all(a2["month"] == mm["month"])
    T.append(
        {
            "dataset": "shifted_airline_melbourne",
            "pair": "log1p_airline|melb_tmin",
            "x": np.log1p(a2["passengers"]),
            "y": mm["temp"],
            "xname": "log1p_airline(1949-58)",
            "yname": "melb_tmin_monthly(1981-90)",
            "angle": monthly_angle(a2["month"]),
            "phase": a2["month"],
            "Ls": (1, 2),
            "dates": ("1949-01|1981-01", "1958-12|1990-12"),
            "transform": "airline log1p; Melbourne monthly mean of daily min temp, raw degC; aligned by calendar month",
            "labels": {"xy": shifted, "yx": shifted},
        }
    )
    c2 = D.window(co2, (1958, 3), (1983, 12))
    s2 = D.window(D.sunspots(), (1958, 3), (1983, 12))
    assert np.all(c2["month"] == s2["month"])
    nopath = "no physical pathway visible at monthly scale (solar-cycle irradiance change ~0.1% has no detectable monthly CO2 signal; CO2 cannot affect sunspots)"
    T.append(
        {
            "dataset": "co2_sunspots",
            "pair": "co2|sqrt_sunspots",
            "x": c2["co2"],
            "y": np.sqrt(s2["sunspots"]),
            "xname": "co2",
            "yname": "sqrt_sunspots",
            "angle": monthly_angle(c2["month"]),
            "phase": c2["month"],
            "Ls": (1, 2, 3),
            "dates": ("1958-03", "1983-12"),
            "transform": "CO2 raw ppm; sunspots sqrt",
            "labels": {"xy": (0, nopath), "yx": (0, nopath)},
        }
    )
    return T


def semi_drivers() -> dict[str, dict]:
    t = D.camels_tmax_full()
    m = D.melbourne_daily()
    keep = m["year"] <= 1984  # 4 years (N=1461) to match CAMELS length and keep CCM affordable
    return {
        "camels_tmax": {"x": t["tmax"], "doy": t["doy"], "dates": (str(t["date"][0]), str(t["date"][-1]))},
        "melbourne_tmin": {"x": m["temp"][keep], "doy": m["doy"][keep], "dates": (str(m["date"][keep][0]), str(m["date"][keep][-1]))},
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
                T.append({"semi": True, "driver": name, "b": b, "seed": seed, "dates": d["dates"]})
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
    opts = covariate_options(task["angle"], n)
    for name, extra in task.get("extra_covs", {}).items():
        base = opts["season+trend"] if "season+trend" in opts else opts["trend"]
        opts[name] = np.concatenate([base, extra], 1)
    for cov, u in opts.items():
        res = response(x, y, u, H=H, Ls=task["Ls"])
        for d in ("xy", "yx"):
            cause, effect = (x, y) if d == "xy" else (y, x)
            cn, en = (task["xname"], task["yname"]) if d == "xy" else (task["yname"], task["xname"])
            uu = None if u is None else (u - u.mean(0)) / np.where(u.std(0) < 1e-12, 1, u.std(0))
            recs.append(
                {
                    "kind": "real",
                    "dataset": task["dataset"],
                    "pair": task["pair"],
                    "covariates": cov,
                    "direction": d,
                    "cause": cn,
                    "effect": en,
                    "truth": task["labels"][d][0],
                    "justification": task["labels"][d][1],
                    "transform": task["transform"],
                    "dates": task["dates"],
                    "N": n,
                    "Ls": list(task["Ls"]),
                    "ccm_phase": "none" if phase is None else ("month" if phase.max() <= 12 else "doy_24bins"),
                    "response": _resp_dir(res, d, keep_v2=True),
                    "ccm": cc[d],
                    "ccm_shared": True,
                    "granger": granger(cause, effect, uu),
                }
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
                    truth_extra[str(L)] = {
                        "theta_true": [task["b"] * SEMI_PHI ** (h - 1) * w * scale for h in range(1, H + 1)],
                        "R_true": [task["b"] * SEMI_PHI ** (h - 1) * sech2[t].mean() * scale for h in range(1, H + 1)],
                    }
            else:
                truth_extra = {"sel": {"theta_true": [0.0] * H, "R_true": [0.0] * H}}
            recs.append(
                {
                    "kind": "semi",
                    "dataset": f"semi_{task['driver']}",
                    "pair": f"{task['driver']}|y_semi",
                    "covariates": cov,
                    "direction": dd,
                    "cause": "x" if dd == "xy" else "y",
                    "effect": "y" if dd == "xy" else "x",
                    "b": task["b"],
                    "seed": task["seed"],
                    "truth": int(task["b"] != 0) if dd == "xy" else 0,
                    "justification": (
                        "semi-synthetic: y_{t+1}=0.6y_t+b tanh(xs_t)+s_t+eta_t, s_t in phase with x's season, eta~t4; "
                        + ("x->y iff b!=0" if dd == "xy" else "y never enters x (real driver)")
                    ),
                    "transform": "driver standardized; y generated",
                    "dates": task["dates"],
                    "N": n,
                    "Ls": [1, 2, 3],
                    "ccm_phase": "doy_24bins",
                    "truth_theta": truth_extra,
                    "truth_note": "theta_true(h) = b*0.6^(h-1)*sum(v2*sech^2(x_t))/sum(v2) in response units (interventional on x_t only; "
                    "the observational theta_h for h>1 also contains the x_t -> x_{t+1} autocorrelation path, so h>1 truth is a lower bound "
                    "of what the estimand converges to)",
                    "response": r,
                    "ccm": cc[dd],
                    "ccm_shared": True,
                    "granger": granger(cause, effect, uu),
                }
            )
    return recs


def _run_any(task: dict) -> list[dict]:
    return run_semi_task(task) if task.get("semi") else run_real_task(task)


def _valid_lines() -> list[str]:
    out = []
    for ln in JSONL.read_text().splitlines() if JSONL.exists() else []:
        try:
            json.loads(ln)
        except json.JSONDecodeError:
            continue
        out.append(ln)
    return out


def _task_key(t: dict) -> tuple:
    if t.get("semi") or t.get("kind") == "semi":
        return ("semi", t.get("driver") or t["dataset"].removeprefix("semi_"), float(t["b"]), int(t["seed"]))
    return ("real", t["pair"])


def run(procs: int = 4, pairs: list[str] | None = None) -> None:
    """Run everything (rewrites real.jsonl), or only the real pairs named in `pairs` (their old records are replaced)."""
    RES.mkdir(parents=True, exist_ok=True)
    if pairs == ["resume"]:
        # keep complete records (a killed run can leave a truncated last line), run only the missing tasks
        keep = _valid_lines()
        JSONL.write_text("".join(ln + "\n" for ln in keep))
        done = {_task_key(json.loads(ln)) for ln in keep}
        tasks = [t for t in real_tasks() + semi_tasks() if _task_key(t) not in done]
        mode = "a"
    elif pairs:
        tasks = [t for t in real_tasks() if t["pair"] in pairs]
        keep = [ln for ln in _valid_lines() if json.loads(ln)["pair"] not in pairs]
        JSONL.write_text("".join(ln + "\n" for ln in keep))
        mode = "a"
    else:
        tasks = real_tasks() + semi_tasks()
        mode = "w"
    with open(JSONL, mode) as f, Pool(procs) as pool:
        for i, recs in enumerate(pool.imap_unordered(_run_any, tasks)):
            f.writelines(json.dumps(_jsonable(r)) + "\n" for r in recs)
            f.flush()
            print(f"[{i + 1}/{len(tasks)}] {recs[0]['dataset']} {recs[0]['pair']} b={recs[0].get('b')} seed={recs[0].get('seed')}", flush=True)


# ----------------------------------------------------------------------------- summaries

C_T1, C_T0, C_NA = "#257de0", "#f47230", "#8c8c8c"  # truth = 1 / 0 / None
C_METHOD = {"response": "#257de0", "ccm": "#f47230", "ccm_season": "#00b894", "granger": "#d28e05"}
COV_STYLE = {"none": "-", "season": "--", "season+trend": ":", "trend": "--", "season2h+trend": "-."}


def load() -> list[dict]:
    with open(JSONL) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def decisions(r: dict) -> dict:
    c = r["ccm"]
    ps = c.get("p_surr_season")
    return dict(
        response=r["response"]["p_bonf"] < ALPHA,
        ccm=(c["p_surr"] < ALPHA) and (c["delta_rho"] > 0),
        ccm_season=None if ps is None else bool((ps < ALPHA) and (c["delta_rho"] > 0)),
        granger=r["granger"]["p"] < ALPHA,
        **{f"response_L{L}": rL["p_bonf"] < ALPHA for L, rL in r["response"]["by_L"].items()},
    )


def flat(r: dict) -> dict:
    rs, c, g = r["response"], r["ccm"], r["granger"]
    row = {k: r.get(k) for k in ("kind", "dataset", "pair", "covariates", "direction", "cause", "effect", "truth", "b", "seed", "N")}
    row.update(L_sel=rs["L"], kappa=rs["kappa"], p_bonf=rs["p_bonf"], smap_theta_v=rs["smap_theta_v"])
    for h in range(H):
        row[f"theta_h{h + 1}"] = rs["theta"][h]
        row[f"se_h{h + 1}"] = rs["se"][h]
        row[f"z_h{h + 1}"] = rs["z"][h]
        row[f"plugin_h{h + 1}"] = rs["plugin"][h]
    for L, rL in rs["by_L"].items():
        row[f"kappa_L{L}"] = rL["kappa"]
        row[f"p_bonf_L{L}"] = rL["p_bonf"]
        for h in range(H):
            row[f"z_L{L}_h{h + 1}"] = rL["z"][h]
    if r["kind"] == "semi":
        for h in range(H):
            row[f"theta_true_h{h + 1}"] = r["truth_theta"]["sel"]["theta_true"][h]
    row.update(
        ccm_E=c["E"],
        ccm_rho_Lmin=c["rho_Lmin"],
        ccm_rho_Lmax=c["rho_Lmax"],
        ccm_delta_rho=c["delta_rho"],
        ccm_p_conv=c["p_conv"],
        ccm_p_surr=c["p_surr"],
        ccm_p_surr_season=c.get("p_surr_season"),
        ccm_surr_q95=c["surr_q95"],
        ccm_best_lag=c["best_lag"],
        ccm_rho_lag0=c["lag_rho"][c["lags"].index(0)],
        granger_L=g["L"],
        granger_F=g["F"],
        granger_p=g["p"],
        granger_coef_sum=g["coef_sum"],
    )
    row.update({f"pos_{k}": v for k, v in decisions(r).items()})
    return row


def write_csv(rows: list[dict]) -> None:
    import csv

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(RES / "real.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _f(v, d=2) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "+" if v else "."
    if isinstance(v, (int, np.integer)):
        return str(v)
    return f"{v:.{d}f}" if abs(v) < 1e4 else f"{v:.2e}"


def _pf(p) -> str:
    return "-" if p is None else (f"{p:.3f}" if p >= 1e-3 else f"{p:.0e}")


def confusion(recs: list[dict], method: str) -> dict:
    out = {"TP": 0, "TN": 0, "FP": 0, "FN": 0, "NA": 0}
    for r in recs:
        pos = decisions(r)[method]
        if r["truth"] is None or pos is None:
            out["NA"] += 1
            continue
        key = ("TP" if pos else "FN") if r["truth"] == 1 else ("FP" if pos else "TN")
        out[key] += 1
    return out


def _ccm_unique(recs: list[dict]) -> list[dict]:
    """CCM is covariate-independent: count it once per (dataset, pair, direction, b, seed)."""
    seen, out = set(), []
    for r in recs:
        k = (r["dataset"], r["pair"], r["direction"], r.get("b"), r.get("seed"))
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def md_real(real: list[dict]) -> list[str]:
    L = []
    L.append("## 1. Real pairs: raw outputs\n")
    L.append(
        "Columns: θ̂_h ± se and z_h for h = 1..3 at the selected L (smallest L whose OOF one-step MSE is within 1% of the best); "
        "`p_B` = min_h two-sided p × 3 (Bonferroni); `z(L)` = min_h-p z for every L tried; κ = overlap; plug-in = mean S-Map slope (h=1..3). "
        "CCM (covariate-free, identical across covariate rows): ρ at max library, Δρ = ρ_Lmax − ρ_Lmin, p_surr (Ebisuzaki, 49 surrogates, min 0.02), "
        "p_seas (seasonal surrogate), best cross-map lag (negative = cause leads, Ye 2015). Granger: VAR F-test p with the same u. "
        "Decision columns R/C/Cs/G: `+` positive by the declared rule, `.` negative.\n"
    )
    pairs = list(dict.fromkeys((r["dataset"], r["pair"]) for r in real))
    for ds, pr in pairs:
        rs = [r for r in real if r["dataset"] == ds and r["pair"] == pr]
        r0 = rs[0]
        L.append(f"### {ds}: {pr}  (N={r0['N']}, {r0['dates'][0]} .. {r0['dates'][1]})\n")
        L.append(f"Transform: {r0['transform']}. CCM phase: {r0['ccm_phase']}.\n")
        for d in ("xy", "yx"):
            rd = [r for r in rs if r["direction"] == d]
            L.append(f"- **{rd[0]['cause']} → {rd[0]['effect']}**: truth = {rd[0]['truth']} — {rd[0]['justification']}")
        L.append("")
        L.append(
            "| dir | cov | truth | L | κ | θ̂_1±se | θ̂_2±se | θ̂_3±se | z_1,z_2,z_3 | p_B | z(L) by L | plug-in | ρ_Lmax | Δρ | p_surr | p_seas | lag | Granger p | R | C | Cs | G |"
        )
        L.append("|" + "---|" * 22)
        for r in sorted(rs, key=lambda r: (r["direction"], r["covariates"])):
            s, c, g = r["response"], r["ccm"], r["granger"]
            dec = decisions(r)
            zl = "; ".join(
                f"L{Lk}:" + _f(rL["z"][int(np.argmax(np.abs(rL["z"])))], 1) + ("*" if rL["p_bonf"] < ALPHA else "") for Lk, rL in s["by_L"].items()
            )
            L.append(
                f"| {r['cause']}→{r['effect']} | {r['covariates']} | {_f(r['truth'])} | {s['L']} | {_f(s['kappa'], 3)} | "
                + " | ".join(f"{s['theta'][h]:+.3f}±{s['se'][h]:.3f}" for h in range(H))
                + f" | {', '.join(_f(z, 1) for z in s['z'])} | {_pf(s['p_bonf'])} | {zl} | {', '.join(_f(p) for p in s['plugin'])} | "
                f"{_f(c['rho_Lmax'])} | {_f(c['delta_rho'])} | {_pf(c['p_surr'])} | {_pf(c.get('p_surr_season'))} | {c['best_lag']} | {_pf(g['p'])} | "
                f"{_f(dec['response'])} | {_f(dec['ccm'])} | {_f(dec['ccm_season'])} | {_f(dec['granger'])} |"
            )
        L.append("")
    return L


def md_confusion(real: list[dict]) -> list[str]:
    L = ["## 2. Confusion tables on labelled real directions (truth ∈ {0,1}; None excluded and counted as NA)\n"]
    L.append(
        "Rules (DESIGN.md §3): response p_B < 0.05; CCM p_surr < 0.05 and Δρ > 0; CCM-season p_seas < 0.05 and Δρ > 0 "
        "(NA where no season exists); Granger p < 0.05. "
        "Response and Granger depend on the covariate option; CCM does not and is counted once per pair-direction.\n"
    )
    L.append("| method | covariates | n | TP | FN | TN | FP | NA |")
    L.append("|---|---|---|---|---|---|---|---|")
    covs = list(dict.fromkeys(r["covariates"] for r in real))
    for m in ("response", "granger"):
        for cov in covs:
            sub = [r for r in real if r["covariates"] == cov]
            c = confusion(sub, m)
            L.append(f"| {m} | {cov} | {len(sub)} | {c['TP']} | {c['FN']} | {c['TN']} | {c['FP']} | {c['NA']} |")
    for m in ("ccm", "ccm_season"):
        sub = _ccm_unique(real)
        c = confusion(sub, m)
        L.append(f"| {m} | (cov-free) | {len(sub)} | {c['TP']} | {c['FN']} | {c['TN']} | {c['FP']} | {c['NA']} |")
    L.append("")
    L.append("Response by fixed L (no L selection), per covariate option:\n")
    L.append("| L | covariates | TP | FN | TN | FP |")
    L.append("|---|---|---|---|---|---|")
    for Lk in ("1", "2", "3"):
        for cov in covs:
            sub = [r for r in real if r["covariates"] == cov and Lk in r["response"]["by_L"]]
            if not sub:
                continue
            c = confusion(sub, f"response_L{Lk}")
            L.append(f"| {Lk} | {cov} | {c['TP']} | {c['FN']} | {c['TN']} | {c['FP']} |")
    L.append("")
    L.append("### Errors on labelled directions (every method, every covariate option)\n")
    L.append("| method | dataset | direction | truth | covariates where wrong |")
    L.append("|---|---|---|---|---|")
    for m in ("response", "granger", "ccm", "ccm_season"):
        groups: dict = {}
        for r in real:
            pos = decisions(r)[m]
            if r["truth"] is None or pos is None or bool(pos) == bool(r["truth"]):
                continue
            k = (r["dataset"], f"{r['cause']}→{r['effect']}", r["truth"])
            groups.setdefault(k, []).append(r["covariates"] if m in ("response", "granger") else "(cov-free)")
        for (ds, dr, tr), cv in groups.items():
            L.append(f"| {m} | {ds} | {dr} | {tr} | {', '.join(dict.fromkeys(cv))} |")
    L.append("")
    return L


def md_semi(semi: list[dict]) -> list[str]:
    L = ["## 3. Semi-synthetic controls on real drivers\n"]
    L.append(
        f"y_(t+1) = {SEMI_PHI} y_t + b·tanh(xs_t) + s_t + η_t, xs = standardized real driver, s_t = {SEMI_SEASON} × (annual harmonic fit of xs) "
        f"(in phase with x's season, so b = 0 is a pure seasonality trap), η = {SEMI_NOISE}·t₄/√2 (heavy-tailed, sd {SEMI_NOISE}). "
        f"First {SEMI_BURN} steps dropped. Drivers: CAMELS 01022500 daymet tmax 2000-2003 and Melbourne daily min temp 1981-1984 (N = 1431 after burn). "
        f"{len(SEMI_SEEDS)} seeds per b. truth(x→y) = 1 iff b ≠ 0; truth(y→x) = 0. "
        "θ_true(h) = b·0.6^(h−1)·Σ v̂²_t sech²(xs_t)/Σ v̂²_t in response units (sd(x)/sd(y)) using the estimator's own out-of-fold v̂²; "
        "this is the *interventional* (x_t only) value — the observational estimand at h > 1 additionally contains the x_t → x_(t+1) path "
        "(tmax is strongly autocorrelated), so only h = 1 is an exact target.\n"
    )
    L.append("### 3a. Detection rate (fraction of seeds positive) — x→y is power for b>0 / FPR for b=0; y→x is always FPR\n")
    L.append(
        "| driver | dir | covariates | b | response | granger | ccm | ccm_season | mean z_1 | mean θ̂_1 | mean θ_true_1 | 95% CI covers θ_true_1 | mean κ | L_sel counts |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    drivers = list(dict.fromkeys(r["dataset"] for r in semi))
    covs = list(dict.fromkeys(r["covariates"] for r in semi))
    for ds in drivers:
        for d in ("xy", "yx"):
            for cov in covs:
                for b in SEMI_B:
                    sub = [r for r in semi if r["dataset"] == ds and r["direction"] == d and r["covariates"] == cov and r["b"] == b]
                    if not sub:
                        continue
                    rate = {m: np.mean([decisions(r)[m] for r in sub]) for m in ("response", "granger", "ccm", "ccm_season")}
                    th = np.array([r["response"]["theta"][0] for r in sub])
                    se = np.array([r["response"]["se"][0] for r in sub])
                    tt = np.array([r["truth_theta"]["sel"]["theta_true"][0] for r in sub])
                    cover = np.mean(np.abs(th - tt) <= 1.96 * se)
                    Ls = dict(sorted({Lk: sum(r["response"]["L"] == Lk for r in sub) for Lk in (1, 2, 3)}.items()))
                    L.append(
                        f"| {ds} | {sub[0]['cause']}→{sub[0]['effect']} | {cov} | {b} | {rate['response']:.1f} | {rate['granger']:.1f} | {rate['ccm']:.1f} | "
                        f"{rate['ccm_season']:.1f} | {np.mean([r['response']['z'][0] for r in sub]):+.2f} | {th.mean():+.4f} | {tt.mean():+.4f} | {cover:.1f} | "
                        f"{np.mean([r['response']['kappa'] for r in sub]):.3f} | {Ls} |"
                    )
    L.append("")
    L.append("### 3b. Pooled confusion (both drivers, all b, all seeds)\n")
    L.append("| method | covariates | TP | FN | TN | FP |")
    L.append("|---|---|---|---|---|---|")
    for m in ("response", "granger"):
        for cov in covs:
            c = confusion([r for r in semi if r["covariates"] == cov], m)
            L.append(f"| {m} | {cov} | {c['TP']} | {c['FN']} | {c['TN']} | {c['FP']} |")
    for m in ("ccm", "ccm_season"):
        c = confusion(_ccm_unique(semi), m)
        L.append(f"| {m} | (cov-free) | {c['TP']} | {c['FN']} | {c['TN']} | {c['FP']} |")
    L.append("")
    return L


def fig_z(real: list[dict]) -> None:
    import matplotlib.pyplot as plt

    rows = sorted(real, key=lambda r: (r["dataset"], r["pair"], r["direction"], r["covariates"]))
    n = len(rows)
    fig, ax = plt.subplots(figsize=(9, 0.2 * n + 1.5))
    ax.axvspan(-1.96, 1.96, color="#e6e6e6", zorder=0)
    zb = stats.norm.isf(ALPHA / (2 * H))
    for v in (-zb, zb):
        ax.axvline(v, color="#999999", lw=0.8, ls=":")
    col = {1: C_T1, 0: C_T0, None: C_NA}
    marks = ["o", "s", "^"]
    clip = 15
    for i, r in enumerate(rows):
        for h, z in enumerate(r["response"]["z"]):
            ax.scatter(np.clip(z, -clip, clip), i, color=col[r["truth"]], marker=marks[h], s=22, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{r['dataset'][:22]} {r['cause'][:14]}→{r['effect'][:14]} [{r['covariates']}]" for r in rows], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(-clip - 0.5, clip + 0.5)
    ax.set_xlabel(f"z_h of response estimator (selected L); grey band ±1.96, dotted ±{zb:.2f} (Bonferroni ×3); clipped at ±{clip}")
    from matplotlib.lines import Line2D

    h1 = [Line2D([], [], marker="o", ls="", color=c, label=lab) for c, lab in ((C_T1, "truth 1"), (C_T0, "truth 0"), (C_NA, "truth unknown"))]
    h2 = [Line2D([], [], marker=m, ls="", color="#555555", label=f"h={k + 1}") for k, m in enumerate(marks)]
    ax.legend(handles=h1 + h2, loc="lower right", fontsize=7, frameon=False)
    ax.set_title("Response z by pair / direction / covariate option", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "real_z_by_pair.png", dpi=150)
    plt.close(fig)


def fig_power(semi: list[dict]) -> None:
    import matplotlib.pyplot as plt

    drivers = list(dict.fromkeys(r["dataset"] for r in semi))
    covs = list(dict.fromkeys(r["covariates"] for r in semi))
    fig, axes = plt.subplots(len(drivers), 2, figsize=(10, 3.6 * len(drivers)), squeeze=False, sharey=True)
    for i, ds in enumerate(drivers):
        for j, d in enumerate(("xy", "yx")):
            ax = axes[i, j]
            sub = [r for r in semi if r["dataset"] == ds and r["direction"] == d]
            for m in ("response", "granger"):
                for cov in covs:
                    rate = [np.mean([decisions(r)[m] for r in sub if r["b"] == b and r["covariates"] == cov]) for b in SEMI_B]
                    ax.plot(SEMI_B, rate, COV_STYLE[cov], marker="o", ms=4, lw=2, color=C_METHOD[m], label=f"{m} [{cov}]")
            u = _ccm_unique(sub)
            for m in ("ccm", "ccm_season"):
                rate = [np.mean([decisions(r)[m] for r in u if r["b"] == b]) for b in SEMI_B]
                ax.plot(SEMI_B, rate, "-", marker="s", ms=4, lw=2, color=C_METHOD[m], label=m)
            ax.axhline(ALPHA, color="#999999", lw=0.8, ls=":")
            ax.set_title(f"{ds}: {'x→y (power; b=0 is FPR)' if d == 'xy' else 'y→x (truth 0: FPR)'}", fontsize=9)
            ax.set_xlabel("b")
            ax.set_ylim(-0.03, 1.03)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[i, 0].set_ylabel("detection rate over seeds")
    axes[0, 1].legend(fontsize=6.5, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(FIGS / "real_semisynth_power.png", dpi=150)
    plt.close(fig)


def fig_ccm(real: list[dict]) -> None:
    import matplotlib.pyplot as plt

    u = [r for r in _ccm_unique(real) if r["truth"] is not None]
    k = len(u)
    nc = 4
    nr = int(np.ceil(k / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(12, 2.6 * nr), squeeze=False)
    for a, r in zip(axes.flat, u, strict=False):
        c = r["ccm"]
        col = C_T1 if r["truth"] == 1 else C_T0
        a.plot(c["lib_sizes"], c["rho_curve"], "-o", ms=3, lw=2, color=col)
        a.axhline(c["surr_q95"], color="#555555", lw=1, ls="--", label="Ebisuzaki q95")
        if "surr_season_q95" in c:
            a.axhline(c["surr_season_q95"], color="#00b894", lw=1, ls=":", label="seasonal q95")
        a.set_title(f"{r['dataset'][:20]}\n{r['cause'][:18]}→{r['effect'][:18]} (truth {r['truth']})", fontsize=7)
        a.tick_params(labelsize=6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    for a in list(axes.flat)[k:]:
        a.axis("off")
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.supxlabel("library size", fontsize=8)
    fig.supylabel("cross-map ρ", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "real_ccm_rho.png", dpi=150)
    plt.close(fig)


DIAGNOSIS_FILE = RES / "real_diagnosis.md"


def summarize() -> None:
    recs = load()
    FIGS.mkdir(parents=True, exist_ok=True)
    write_csv([flat(r) for r in recs])
    real = [r for r in recs if r["kind"] == "real"]
    semi = [r for r in recs if r["kind"] == "semi"]
    L = ["# Real-data arm: response estimator vs CCM vs Granger\n"]
    L.append(f"Generated by `run_real.py summarize` from `results/real.jsonl` ({len(recs)} records: {len(real)} real, {len(semi)} semi-synthetic).\n")
    L.append(
        "Covariate options (declared before looking at results, all reported): `none`; `season` = sin/cos of the annual phase; "
        "`season+trend` = + linear time index; `season2h+trend` = 2 harmonics + trend (added because a single harmonic cannot represent "
        "the airline / CO2 seasonal shape); non-seasonal datasets use `none` / `trend`. Response: H = 3, θ_smap ∈ {0, 1, 3}, K = 5 folds; "
        "Ls = (1, 2) for N < 150 else (1, 2, 3).\n"
    )
    if DIAGNOSIS_FILE.exists():
        L.append(DIAGNOSIS_FILE.read_text())
    L += md_confusion(real)
    L += md_semi(semi)
    L += md_real(real)
    (RES / "real_summary.md").write_text("\n".join(L) + "\n")
    fig_z(real)
    fig_power(semi)
    fig_ccm(real)
    print(f"wrote {RES / 'real_summary.md'}, {RES / 'real.csv'}, figs")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run(pairs=sys.argv[2:] or None)
    else:
        summarize()
