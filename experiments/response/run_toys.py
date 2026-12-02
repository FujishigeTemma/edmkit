"""Toy-model arm: response estimator vs CCM vs Granger on every config of ``systems.configs()``.

    uv run experiments/response/run_toys.py run [--reps 20] [--workers 3] [--n-surr 49]
    uv run experiments/response/run_toys.py summarize

``run`` writes one JSON line per (config, rep, direction) to results/toys.jsonl (all raw outputs, without
per-point arrays); ``summarize`` writes results/toys.csv, results/toys_summary.md and results/figs/toys_*.png.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import re
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from baselines import ccm, granger
from response import response
from systems import System, configs, gs_check, simulate, true_derivatives

RES = HERE / "results"
FIGS = RES / "figs"
H = 3
LS = (1, 2, 3)
ALPHA = 0.05


# ---------------------------------------------------------------- labels


def classes(label: str, sys_: System, obs: float) -> list[str]:
    c = []
    det = re.search(r"_sd0\.0(_|$)", label) is not None  # no dynamic noise (observation noise allowed)
    c.append("deterministic" if det else "stochastic")
    if label.startswith("season"):
        c.append("seasonal")
    if label.startswith("trend"):
        c.append("trend")
    if label.startswith("hidden"):
        c.append("hidden driver")
    if obs > 0:
        c.append("obs noise")
    if label.startswith("rossler"):
        c.append("continuous-time")
    return c


def gs_configs(gs: list[dict]) -> set[str]:
    """GS class from the two-copy test: copies collapse in >= 4/5 seeds and, for the clipped logistic map, the smooth
    conditional Lyapunov exponent is negative (otherwise the collapse is an artifact of the clip)."""
    return {g["config"] for g in gs if g["n_collapsed"] >= 4 and (g["smooth_cle"] is None or g["smooth_cle"] < 0)}


def response_idx(label: str, sys_: System) -> list[int] | None:
    """Latent indices of the driven subsystem for unidirectional configs (None otherwise)."""
    t = sys_.truth
    if t["xy"] + t["yx"] != 1 or label.startswith(("season", "trend", "hidden")):
        return None
    if label.startswith("rossler"):
        return [3, 4, 5]
    if label.startswith("henon"):
        return [2]
    return [sys_.iy] if t["xy"] else [sys_.ix]


def smooth_cle_logistic(label: str, sys_: System, rng) -> float | None:
    """Conditional Lyapunov exponent of the driven logistic map ignoring the clip (mean log|d f / d resp|)."""
    if not label.startswith("logistic"):
        return None
    S, _, _ = simulate(sys_, 20000, rng)
    x, y = S[:, 0], S[:, 1]
    rx, ry, bxy, byx = sys_.meta["par"]
    if sys_.truth["xy"]:
        return float(np.mean(np.log(np.abs(ry - 2 * ry * y - byx * x))))
    return float(np.mean(np.log(np.abs(rx - 2 * rx * x - bxy * y))))


def gs_table(n_seeds: int = 5, T: int = 2000) -> list[dict]:
    rows = []
    for label, s, obs, use_u, N in configs():
        idx = response_idx(label, s)
        if idx is None:
            continue
        res = [gs_check(s, idx, T, np.random.default_rng(1000 + k)) for k in range(n_seeds)]
        rows.append(
            {
                "config": label,
                "resp_idx": idx,
                "final_spread": [r["final_spread"] for r in res],
                "n_collapsed": int(sum(r["final_spread"] < 1e-8 for r in res)),
                "lyap_est": float(np.mean([r["lyap_est"] for r in res])),
                "smooth_cle": smooth_cle_logistic(label, s, np.random.default_rng(7)),
            }
        )
    return rows


# ---------------------------------------------------------------- one replicate


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def _truth_on(d: np.ndarray, v2: np.ndarray, t: np.ndarray):
    D = d[t]
    return D.mean(0), (v2[:, None] * D).sum(0) / v2.sum()


def _p_resp(z) -> tuple[list[float], float]:
    p = [float(2 * stats.norm.sf(abs(zz))) for zz in z]
    return p, float(min(1.0, H * min(p)))


def run_one(job):
    ci, rep, n_surr = job
    label, s, obs, use_u, N = configs()[ci]
    seed = (zlib.crc32(label.encode()) + 7919 * rep) % (2**32)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    S, eps, tt = simulate(s, N, rng)
    if not np.all(np.isfinite(S)):
        return [{"config": label, "rep": rep, "seed": int(seed), "error": "non-finite simulation"}]
    lat = {"x": S[:, s.ix], "y": S[:, s.iy]}
    orng = np.random.default_rng(seed + 1)
    ob = {k: v + obs * np.std(v) * orng.standard_normal(len(v)) for k, v in lat.items()}
    x, y = ob["x"], ob["y"]
    u = s.u(S, tt) if use_u else None
    D = true_derivatives(s, S, eps, tt, H)
    d = {"xy": D["xy"] * np.std(x) / np.std(y), "yx": D["yx"] * np.std(y) / np.std(x)}
    t1 = time.time()
    r = response(x, y, u, H=H, Ls=LS)
    t2 = time.time()
    phase = (tt % s.season) if s.season else None
    cc = {"xy": ccm(x, y, phase=phase, n_surr=n_surr, seed=rep), "yx": ccm(y, x, phase=phase, n_surr=n_surr, seed=rep)}
    t3 = time.time()
    gr = {"xy": granger(x, y, u), "yx": granger(y, x, u)}
    t4 = time.time()
    rows = []
    for dr in ("xy", "yx"):
        by_L: dict[int, dict[str, Any]] = {}
        for L in LS:
            e = r["by_L"][L][dr]
            Rt, Tt = _truth_on(d[dr], e["v2"], e["t"])
            p, pb = _p_resp(e["z"])
            by_L[L] = {
                "theta": e["theta"],
                "se": e["se"],
                "z": e["z"],
                "kappa": e["kappa"],
                "plugin": e["plugin"],
                "full_mse": e["full_mse"],
                "smap_theta_T": e["smap_theta_T"],
                "smap_theta_v": e["smap_theta_v"],
                "p": p,
                "p_bonf": pb,
                "R_true": Rt,
                "theta_true": Tt,
                "n": len(e["t"]),
            }
        sel = r[dr]["L"]
        bl = by_L[sel]
        cover = [bool(abs(bl["theta"][h] - bl["theta_true"][h]) <= 1.96 * bl["se"][h]) for h in range(H)]
        c = cc[dr]
        det_ccm = bool(c["p_surr"] < ALPHA and c["delta_rho"] > 0)
        det_ccm_season = bool(c["p_surr_season"] < ALPHA and c["delta_rho"] > 0) if "p_surr_season" in c else None
        rows.append(
            {
                "config": label,
                "rep": rep,
                "seed": int(seed),
                "direction": dr,
                "truth": s.truth[dr],
                "classes": classes(label, s, obs),
                "N": N,
                "obs": obs,
                "use_u": use_u,
                "season": s.season,
                "L_sel": sel,
                "response": dict(L=sel, **{k: v for k, v in bl.items()}),
                "by_L": by_L,
                "R_true": bl["R_true"],
                "theta_true": bl["theta_true"],
                "R_true_allt": d[dr].mean(0),
                "cover95": cover,
                "ccm": c,
                "granger": gr[dr],
                "det": {"response": bool(bl["p_bonf"] < ALPHA), "ccm": det_ccm, "ccm_season": det_ccm_season, "granger": bool(gr[dr]["p"] < ALPHA)},
                "det_by_L": {L: bool(by_L[L]["p_bonf"] < ALPHA) for L in LS},
                "time": {"sim_truth": t1 - t0, "response": t2 - t1, "ccm": t3 - t2, "granger": t4 - t3},
            }
        )
    return [_jsonable(rw) for rw in rows]


def cmd_run(args):
    RES.mkdir(parents=True, exist_ok=True)
    C = configs()
    jobs = [(ci, rep, args.n_surr) for ci in range(len(C)) for rep in range(args.reps)]
    if args.only:
        jobs = [j for j in jobs if C[j[0]][0] in args.only.split(",")]
    out = RES / args.out
    t0 = time.time()
    n = 0
    with open(out, "w") as f, Pool(args.workers) as pool:
        for rows in pool.imap_unordered(run_one, jobs, chunksize=1):
            f.writelines(json.dumps(rw) + "\n" for rw in rows)
            f.flush()
            n += 1
            if n % 20 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {out}")
    gs = gs_table()
    (RES / "toys_gs.json").write_text(json.dumps(_jsonable(gs), indent=1))


# ---------------------------------------------------------------- summaries


def load(path=None):
    with open(path or RES / "toys.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if "error" not in r], [r for r in rows if "error" in r]


def _q(a, q):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)], float)
    return float(np.quantile(a, q)) if len(a) else float("nan")


def _f(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float) and not np.isfinite(v):
        return "nan"
    if isinstance(v, float):
        return f"{v:.{nd}g}" if abs(v) < 1e-3 and v != 0 else f"{v:.{nd}f}"
    return str(v)


def confusion(rows, key, sub=None):
    out = {"TP": 0, "FN": 0, "TN": 0, "FP": 0}
    for r in rows:
        if sub is not None and not sub(r):
            continue
        dv = r["det"].get(key, None)
        if dv is None:
            continue
        if r["truth"] == 1:
            out["TP" if dv else "FN"] += 1
        else:
            out["FP" if dv else "TN"] += 1
    return out


def _conf_str(c):
    return f"{c['TP']} / {c['FN']} / {c['TN']} / {c['FP']}"


def write_csv(rows):
    cols = ["config", "rep", "direction", "truth", "L_sel", "kappa"]
    cols += [f"{k}{h}" for k in ("theta", "se", "z", "theta_true", "R_true", "plugin") for h in range(1, H + 1)]
    cols += [
        "p_bonf",
        "ccm_rho_Lmax",
        "ccm_delta_rho",
        "ccm_p_surr",
        "ccm_p_surr_season",
        "ccm_best_lag",
        "ccm_E",
        "granger_p",
        "granger_F",
        "granger_L",
    ]
    cols += ["det_response", "det_ccm", "det_ccm_season", "det_granger", "classes"]
    with open(RES / "toys.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            b = r["response"]
            v = [r["config"], r["rep"], r["direction"], r["truth"], r["L_sel"], b["kappa"]]
            for k in ("theta", "se", "z", "theta_true", "R_true", "plugin"):
                v += list(b[k])
            c, g = r["ccm"], r["granger"]
            v += [b["p_bonf"], c["rho_Lmax"], c["delta_rho"], c["p_surr"], c.get("p_surr_season", ""), c["best_lag"], c["E"], g["p"], g["F"], g["L"]]
            v += [r["det"]["response"], r["det"]["ccm"], r["det"]["ccm_season"], r["det"]["granger"], "|".join(r["classes"])]
            f.write(",".join("" if x is None else str(x) for x in v) + "\n")


def write_md(rows, errors, gs, runtime):
    cfgs = list(dict.fromkeys(r["config"] for r in rows))
    L = []
    w = L.append
    w("# Toy-model arm: response estimator vs CCM vs Granger\n")
    w(f"Configs: {len(cfgs)}, replicates per config: {len({r['rep'] for r in rows})}, rows (config x rep x direction): {len(rows)}.")
    w(f"Simulation errors (dropped, listed): {len(errors)} {[(e['config'], e['rep']) for e in errors]}. {runtime}\n")
    w("Units: theta in standardized units of the observed series (sd(effect)/sd(cause) per unit). Truth = latent-state derivative")
    w("(central difference, common random numbers); with observation noise the observed-scale truth is the latent derivative")
    w("times sd_obs(cause)/sd_obs(effect), so attenuation of theta-hat relative to it is a finding, not a mislabel.\n")
    w("Rules (DESIGN.md §3): response = min_h two-sided p x H (Bonferroni) < 0.05 at the selected L; CCM = p_surr (Ebisuzaki) < 0.05 and")
    w("delta_rho > 0 (ccm_season: same with the seasonal surrogate, seasonal configs only); Granger = p < 0.05.\n")

    w("## 1. Per config and direction (raw values first)\n")
    w("med = median over replicates, [q25, q75]. cov = fraction of replicates with |theta-hat_h - theta_true_h| <= 1.96 se_h (selected L).")
    w("Det columns = number of replicates detected / total.\n")
    hdr = "| config | dir | truth | R_true h1,h2,h3 (med) | theta_true h1,h2,h3 (med) | theta-hat h1 med [IQR] | h2 | h3 | z h1,h2,h3 (med) | kappa med [IQR] | L_sel counts | cov h1,h2,h3 | CCM rho_Lmax | CCM d_rho | CCM p_surr (med) | best_lag (mode) | Granger p (med) | det resp | det CCM | det Granger |"
    w(hdr)
    w("|" + "|".join(["---"] * (hdr.count("|") - 1)) + "|")
    for cfg in cfgs:
        for dr in ("xy", "yx"):
            R = [r for r in rows if r["config"] == cfg and r["direction"] == dr]
            if not R:
                continue
            b = [r["response"] for r in R]
            Rt = ", ".join(_f(_q([x["R_true"][h] for x in R], 0.5)) for h in range(H))
            Tt = ", ".join(_f(_q([x["theta_true"][h] for x in R], 0.5)) for h in range(H))
            th = [
                f"{_f(_q([x['theta'][h] for x in b], 0.5))} [{_f(_q([x['theta'][h] for x in b], 0.25))}, {_f(_q([x['theta'][h] for x in b], 0.75))}]"
                for h in range(H)
            ]
            zz = ", ".join(_f(_q([x["z"][h] for x in b], 0.5), 2) for h in range(H))
            ka = f"{_f(_q([x['kappa'] for x in b], 0.5))} [{_f(_q([x['kappa'] for x in b], 0.25))}, {_f(_q([x['kappa'] for x in b], 0.75))}]"
            Lc = " ".join(f"{Lv}:{sum(x['L_sel'] == Lv for x in R)}" for Lv in LS)
            cov = ", ".join(f"{np.mean([x['cover95'][h] for x in R]):.2f}" for h in range(H))
            c = [x["ccm"] for x in R]
            lagvals, lagcnt = np.unique([x["best_lag"] for x in c], return_counts=True)
            ps = _f(_q([x["p_surr"] for x in c], 0.5))
            if "p_surr_season" in c[0]:
                ps += f" (season {_f(_q([x['p_surr_season'] for x in c], 0.5))})"
            n = len(R)
            dc = f"{sum(x['det']['ccm'] for x in R)}/{n}"
            if R[0]["det"]["ccm_season"] is not None:
                dc += f" (season {sum(x['det']['ccm_season'] for x in R)}/{n})"
            w(
                f"| {cfg} | {dr} | {R[0]['truth']} | {Rt} | {Tt} | {th[0]} | {th[1]} | {th[2]} | {zz} | {ka} | {Lc} | {cov} | "
                f"{_f(_q([x['rho_Lmax'] for x in c], 0.5))} | {_f(_q([x['delta_rho'] for x in c], 0.5))} | {ps} | {int(lagvals[np.argmax(lagcnt)])} | "
                f"{_f(_q([x['granger']['p'] for x in R], 0.5))} | {sum(x['det']['response'] for x in R)}/{n} | {dc} | {sum(x['det']['granger'] for x in R)}/{n} |"
            )
    w("")

    w("## 2. Confusion counts (TP / FN / TN / FP), unit = (config, rep, direction)\n")
    methods = ["response", "ccm", "granger"]
    w("| subset | " + " | ".join(methods) + " |")
    w("|---|" + "---|" * len(methods))
    subsets = [
        ("all", None),
        ("kappa < 0.05", lambda r: r["response"]["kappa"] < 0.05),
        ("kappa >= 0.05", lambda r: r["response"]["kappa"] >= 0.05),
        ("kappa < 0.01", lambda r: r["response"]["kappa"] < 0.01),
        ("0.01 <= kappa < 0.05", lambda r: 0.01 <= r["response"]["kappa"] < 0.05),
        ("0.05 <= kappa < 0.2", lambda r: 0.05 <= r["response"]["kappa"] < 0.2),
        ("kappa >= 0.2", lambda r: r["response"]["kappa"] >= 0.2),
    ]
    for name, sub in subsets:
        w(f"| {name} | " + " | ".join(_conf_str(confusion(rows, m, sub)) for m in methods) + " |")
    w("")
    w("CCM with the seasonal surrogate instead (seasonal configs only): " + _conf_str(confusion(rows, "ccm_season")))
    w("")
    w("Response detection at each fixed L (all rows): " + "; ".join(f"L={Lv}: " + _conf_str(_conf_by_L(rows, Lv)) for Lv in LS))
    w("")

    w("### By property class (a row belongs to every class it has)\n")
    allc = ["deterministic", "stochastic", "seasonal", "trend", "hidden driver", "obs noise", "GS", "continuous-time"]
    w("| class | configs | " + " | ".join(methods) + " |")
    w("|---|---|" + "---|" * len(methods))
    for cl in allc:
        cf = sorted({r["config"] for r in rows if cl in r["classes"]})
        w(f"| {cl} | {len(cf)} | " + " | ".join(_conf_str(confusion(rows, m, lambda r, cl=cl: cl in r["classes"])) for m in methods) + " |")
    w("")

    w("## 3. Coverage of the 95% CI for theta_true (selected L)\n")
    allcov = np.array([r["cover95"] for r in rows])
    w(f"All rows: h1 {allcov[:, 0].mean():.3f}, h2 {allcov[:, 1].mean():.3f}, h3 {allcov[:, 2].mean():.3f}.")
    for name, sub in [
        ("truth=0", lambda r: r["truth"] == 0),
        ("truth=1", lambda r: r["truth"] == 1),
        ("no obs noise", lambda r: r["obs"] == 0),
        ("obs noise", lambda r: r["obs"] > 0),
    ]:
        a = np.array([r["cover95"] for r in rows if sub(r)])
        w(f"{name}: " + ", ".join(f"h{h + 1} {a[:, h].mean():.3f}" for h in range(H)))
    w("")

    w("## 4. Generalized-synchrony check (unidirectional configs)\n")
    w("Two-copy test: copies share the driver trajectory and all noise draws, response components start apart; collapsed = max spread < 1e-8")
    w("after 2300 steps. lyap_est = spread decay rate over the first quarter (can be 0 when copies land on different attractor branches).")
    w("smooth_cle = conditional Lyapunov exponent of the driven logistic map ignoring the [1e-3, 1-1e-3] clip (mean log|df/d resp|).\n")
    w("| config | collapsed / seeds | final spreads | lyap_est | smooth_cle | GS class |")
    w("|---|---|---|---|---|---|")
    for g in gs:
        w(
            f"| {g['config']} | {g['n_collapsed']}/{len(g['final_spread'])} | {', '.join(f'{v:.1e}' for v in g['final_spread'])} | "
            f"{g['lyap_est']:.3f} | {_f(g['smooth_cle'])} | {'yes' if g['config'] in gs_configs(gs) else 'no'} |"
        )
    w("")
    w("## 5. Response detections at each fixed L (raw counts / 20), with median kappa and theta_h1 per L\n")
    w("Selected L is the smallest L within 1% of the best out-of-fold one-step full-state MSE of the effect. See toys_diag.md for the")
    w("oracle check of kappa-hat and theta-hat (true innovation as residual).\n")
    w("| config | dir | truth | L_sel counts | det L=1 | det L=2 | det L=3 | kappa L=1,2,3 | theta_h1 L=1,2,3 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for cfg in cfgs:
        for dr in ("xy", "yx"):
            R = [r for r in rows if r["config"] == cfg and r["direction"] == dr]
            n = len(R)
            Lc = " ".join(f"{Lv}:{sum(x['L_sel'] == Lv for x in R)}" for Lv in LS)
            dets = " | ".join(f"{sum(x['det_by_L'][str(Lv)] for x in R)}/{n}" for Lv in LS)
            ks = ", ".join(_f(_q([x["by_L"][str(Lv)]["kappa"] for x in R], 0.5)) for Lv in LS)
            ths = ", ".join(_f(_q([x["by_L"][str(Lv)]["theta"][0] for x in R], 0.5)) for Lv in LS)
            w(f"| {cfg} | {dr} | {R[0]['truth']} | {Lc} | {dets} | {ks} | {ths} |")
    w("")
    (RES / "toys_summary.md").write_text("\n".join(L) + "\n")


def _conf_by_L(rows, Lv):
    out = {"TP": 0, "FN": 0, "TN": 0, "FP": 0}
    for r in rows:
        dv = r["det_by_L"][str(Lv)]
        if r["truth"] == 1:
            out["TP" if dv else "FN"] += 1
        else:
            out["FP" if dv else "TN"] += 1
    return out


def figures(rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGS.mkdir(parents=True, exist_ok=True)
    col = {0: "#1f77b4", 1: "#d62728"}

    # z vs kappa
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (m, mk, getz) in zip(
        axes,
        [
            ("response (max_h |z|)", "o", lambda r: max(abs(z) for z in r["response"]["z"])),
            ("CCM (|z| equiv. of p_surr, capped)", "s", lambda r: stats.norm.isf(r["ccm"]["p_surr"] / 2) * np.sign(r["ccm"]["delta_rho"] or 1)),
            ("Granger (|z| equiv. of p)", "^", lambda r: stats.norm.isf(max(r["granger"]["p"], 1e-300) / 2)),
        ],
    ):
        for tr in (0, 1):
            R = [r for r in rows if r["truth"] == tr]
            ax.scatter(
                [max(r["response"]["kappa"], 1e-5) for r in R],
                [min(getz(r), 60) for r in R],
                s=9,
                marker=mk,
                c=col[tr],
                alpha=0.45,
                label=f"truth={tr}",
            )
        ax.set_xscale("log")
        ax.axhline(stats.norm.isf(ALPHA / 2 / H), color="k", lw=0.7, ls="--")
        ax.axvline(0.05, color="grey", lw=0.7, ls=":")
        ax.set_title(m, fontsize=10)
        ax.set_xlabel("overlap kappa (response estimator, selected L)")
    axes[0].set_ylabel("|z| (clipped at 60)")
    axes[0].legend()
    fig.suptitle("Toy configs: evidence vs overlap (dashed: Bonferroni 0.05 threshold for response)")
    fig.tight_layout()
    fig.savefig(FIGS / "toys_z_vs_kappa.png", dpi=130)
    plt.close(fig)

    # theta-hat vs theta_true
    fig, axes = plt.subplots(1, H, figsize=(15, 5))
    for h, ax in enumerate(axes):
        for tr in (0, 1):
            R = [r for r in rows if r["truth"] == tr]
            tt = np.array([r["theta_true"][h] for r in R])
            th = np.array([r["response"]["theta"][h] for r in R])
            se = np.array([r["response"]["se"][h] for r in R])
            ax.errorbar(tt, th, yerr=1.96 * se, fmt="o", ms=2.5, elinewidth=0.4, alpha=0.35, color=col[tr], label=f"truth={tr}")
        lim = np.nanquantile(np.abs([r["response"]["theta"][h] for r in rows] + [r["theta_true"][h] for r in rows]), 0.995) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.7)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel(f"theta_true (h={h + 1})")
        ax.set_ylabel("theta-hat +- 1.96 se")
    axes[0].legend()
    fig.suptitle("Response estimate vs overlap-weighted true derivative (selected L, standardized units)")
    fig.tight_layout()
    fig.savefig(FIGS / "toys_theta_vs_truth.png", dpi=130)
    plt.close(fig)

    # detection fraction per config x direction
    keys = list(dict.fromkeys((r["config"], r["direction"]) for r in rows))
    meth = [("response", "#2ca02c"), ("ccm", "#9467bd"), ("granger", "#ff7f0e")]
    fig, ax = plt.subplots(figsize=(9, 0.26 * len(keys) + 1.5))
    yy = np.arange(len(keys))
    for i, (m, c) in enumerate(meth):
        frac = [np.mean([r["det"][m] for r in rows if (r["config"], r["direction"]) == k]) for k in keys]
        ax.barh(yy + (i - 1) * 0.27, frac, height=0.27, color=c, label=m)
    truth = [next(r["truth"] for r in rows if (r["config"], r["direction"]) == k) for k in keys]
    ax.set_yticks(yy, [f"{k[0]} {k[1]}  [truth={t}]" for k, t in zip(keys, truth, strict=True)], fontsize=7)
    for lab, t in zip(ax.get_yticklabels(), truth, strict=True):
        lab.set_color(col[t])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.axvline(ALPHA, color="k", lw=0.6, ls=":")
    ax.set_xlabel("fraction of replicates detected (tick label colour = truth: red 1, blue 0; dotted = 0.05)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "toys_ccm_vs_response.png", dpi=130)
    plt.close(fig)


def cmd_summarize(args):
    rows, errors = load(RES / args.out)
    gp = RES / "toys_gs.json"
    gs = json.loads(gp.read_text()) if gp.exists() else _jsonable(gs_table())
    tot = sum(sum(r["time"].values()) for r in rows) / 2
    gsc = gs_configs(gs)
    cmap = {label: classes(label, s, obs) for label, s, obs, _, _ in configs()}
    for r in rows:
        r["classes"] = cmap[r["config"]] + (["GS"] if r["config"] in gsc else [])
    runtime = f"Total compute (sum over jobs, per config-rep): {tot / 60:.1f} worker-min."
    write_csv(rows)
    write_md(rows, errors, gs, runtime)
    figures(rows)
    print("wrote", RES / "toys.csv", RES / "toys_summary.md", FIGS)


# ---------------------------------------------------------------- oracle diagnostic


def _diag_one(job):
    ci, rep, thetas = job
    label, s, _obs, _use_u, N = configs()[ci]
    S, eps, tt = simulate(s, N, np.random.default_rng(10_000 + rep))
    x, y = S[:, s.ix], S[:, s.iy]
    D = true_derivatives(s, S, eps, tt, H)["xy"] * np.std(x) / np.std(y)
    r = response(x, y, None, H=H, Ls=(2, 3), thetas=thetas)
    ys = (y - y.mean()) / y.std()
    out = []
    for L in (2, 3):
        e = r["by_L"][L]["xy"]
        t = e["t"]
        v = s.meta["sd_x"] * eps[t - 1, 0] / np.std(x)  # true x-innovation (standardized); exact residual for L >= 2
        yt = np.stack([ys[t + h] for h in range(1, H + 1)], 1)
        out.append(
            {
                "config": label,
                "rep": rep,
                "thetas": list(thetas),
                "L": L,
                "kappa_true": float((v**2).mean()),
                "kappa_hat": e["kappa"],
                "theta_oracle": ((v[:, None] * (yt - yt.mean(0))).sum(0) / (v**2).sum()).tolist(),
                "theta_hat": list(e["theta"]),
                "se_hat": list(e["se"]),
                "theta_true_truev": ((v[:, None] ** 2 * D[t]).sum(0) / (v**2).sum()).tolist(),
                "theta_true_estv": ((e["v2"][:, None] * D[t]).sum(0) / e["v2"].sum()).tolist(),
                "corr_v_vhat_sq": float(np.corrcoef(v**2, e["v2"])[0, 1]),
                "smap_theta_v": e["smap_theta_v"],
            }
        )
    return out


def cmd_diag(args):
    """Oracle check of nuisance misfit: for 2-D Markov systems with additive x-noise and no observation noise, the true residual
    v_t = x_t - E[x_t | w_t] is the x-innovation when L >= 2. Compare kappa-hat / theta-hat with their oracle versions under the
    default S-Map theta grid and a wider one (sensitivity only; the main run uses the defaults)."""
    C = configs()
    idx = [i for i, c in enumerate(C) if c[2] == 0 and not c[3] and "sd_x" in c[1].meta and c[1].meta["sd_x"] > 0 and c[1].truth["xy"] == 1]
    grids = [(0.0, 1.0, 3.0), (0.0, 1.0, 3.0, 8.0, 20.0)]
    jobs = [(ci, rep, g) for ci in idx for rep in range(args.diag_reps) for g in grids]
    with Pool(args.workers) as pool:
        rows = [rw for out in pool.imap_unordered(_diag_one, jobs) for rw in out]
    (RES / "toys_diag.jsonl").write_text("".join(json.dumps(_jsonable(rw)) + "\n" for rw in rows))
    L = ["# Oracle check: nuisance misfit of m(w) = E[x_t | w_t] (direction xy, truth = 1)\n"]
    L.append(
        "True residual v_t = sd_x * eps_x(t-1) (exact for L >= 2 in these 2-D Markov systems, no observation noise; the logistic clip is ignored)."
    )
    L.append("kappa_true = mean v^2 (standardized), kappa_hat = estimator. theta_oracle = sum v y_{t+h} / sum v^2 with the TRUE v (no nuisance fit).")
    L.append("theta_true(v) / theta_true(v-hat) = derivative weighted by true / estimated squared residuals. Medians over replicates.\n")
    L.append(
        "| config | grid | L | kappa_true | kappa_hat | corr(v^2, v-hat^2) | theta_oracle h1,h2,h3 | theta-hat h1,h2,h3 | theta_true(v) | theta_true(v-hat) |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for ci in idx:
        for g in grids:
            for Lv in (2, 3):
                R = [rw for rw in rows if rw["config"] == C[ci][0] and tuple(rw["thetas"]) == g and rw["L"] == Lv]

                def med(k, R=R):
                    return np.median([rw[k] for rw in R], 0)

                def fmt(a):
                    return ", ".join(f"{v:.3f}" for v in np.atleast_1d(a))

                L.append(
                    f"| {C[ci][0]} | {','.join(str(int(v)) for v in g)} | {Lv} | {med('kappa_true'):.4f} | {med('kappa_hat'):.4f} | {med('corr_v_vhat_sq'):.2f} | "
                    f"{fmt(med('theta_oracle'))} | {fmt(med('theta_hat'))} | {fmt(med('theta_true_truev'))} | {fmt(med('theta_true_estv'))} |"
                )
    (RES / "toys_diag.md").write_text("\n".join(L) + "\n")
    print("wrote", RES / "toys_diag.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize", "gs", "diag"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-surr", type=int, default=49)
    ap.add_argument("--only", default="")
    ap.add_argument("--diag-reps", type=int, default=10)
    ap.add_argument("--out", default="toys.jsonl")
    args = ap.parse_args()
    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "diag":
        cmd_diag(args)
    elif args.cmd == "gs":
        RES.mkdir(parents=True, exist_ok=True)
        gs = gs_table()
        (RES / "toys_gs.json").write_text(json.dumps(_jsonable(gs), indent=1))
        for g in gs:
            print(g)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
