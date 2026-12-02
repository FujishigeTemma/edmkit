"""Loaders for the real-data arm (files in ``data/``), parsed as plain data with numpy/csv only.

Every loader returns plain numpy arrays plus calendar information (year, month, day-of-year) so
that season / trend covariates and seasonal-surrogate phases can be built from the dates.
Downloaded files are treated as untrusted data: nothing in them is evaluated.
"""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def _rows(name: str) -> list[list[str]]:
    with open(DATA / name, newline="") as f:
        return [[c.strip() for c in r] for r in csv.reader(f) if r]


def _float(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _calendar(dates: list[dt.date]) -> dict:
    return {
        "date": np.array([d.isoformat() for d in dates]),
        "year": np.array([d.year for d in dates]),
        "month": np.array([d.month for d in dates]),
        "doy": np.array([d.timetuple().tm_yday for d in dates]),
    }


def camels() -> dict:
    """CAMELS basin 01022500 (Narraguagus River, ME): daymet forcing joined with USGS streamflow on date.

    Streamflow (cfs) values < 0 (the -999 code) are missing; only dates present in both files with a
    valid flow are kept, and the result must be contiguous (checked).
    """
    forcing = {}
    with open(DATA / "01022500_lump_cida_forcing_leap.txt") as f:
        lines = f.read().splitlines()
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("Year"))
    names = lines[header_idx].split()
    for ln in lines[header_idx + 1 :]:
        p = ln.split()
        if len(p) != len(names):
            continue
        d = dt.date(int(p[0]), int(p[1]), int(p[2]))
        forcing[d] = {names[k].split("(")[0]: _float(p[k]) for k in range(4, len(names))}
    flow = {}
    with open(DATA / "01022500_streamflow_qc.txt") as f:
        for ln in f.read().splitlines():
            p = ln.split()
            if len(p) < 5:
                continue
            q = _float(p[4])
            if np.isfinite(q) and q >= 0:
                flow[dt.date(int(p[1]), int(p[2]), int(p[3]))] = q
    dates = sorted(set(forcing) & set(flow))
    gaps = np.diff([d.toordinal() for d in dates])
    if not np.all(gaps == 1):
        raise ValueError(f"CAMELS join is not contiguous: {int((gaps != 1).sum())} gaps")
    out = _calendar(dates)
    for k in ("dayl", "prcp", "srad", "swe", "tmax", "tmin", "vp"):
        out[k] = np.array([forcing[d][k] for d in dates])
    out["q"] = np.array([flow[d] for d in dates])
    return out


def camels_tmax_full() -> dict:
    """Daymet tmax for 2000-2003 (all forcing days, no streamflow join) as a semi-synthetic driver."""
    with open(DATA / "01022500_lump_cida_forcing_leap.txt") as f:
        lines = f.read().splitlines()
    header_idx = next(i for i, ln in enumerate(lines) if ln.startswith("Year"))
    names = lines[header_idx].split()
    j = next(k for k, n in enumerate(names) if n.startswith("tmax"))
    dates, vals = [], []
    for ln in lines[header_idx + 1 :]:
        p = ln.split()
        if len(p) == len(names):
            dates.append(dt.date(int(p[0]), int(p[1]), int(p[2])))
            vals.append(_float(p[j]))
    out = _calendar(dates)
    out["tmax"] = np.array(vals)
    return out


def paramecium_didinium() -> dict:
    r = _rows("paramecium_didinium.csv")
    assert r[0] == ["time", "paramecium", "didinium"], r[0]
    a = np.array([[_float(c) for c in row] for row in r[1:]])
    return {"time": a[:, 0], "paramecium": a[:, 1], "didinium": a[:, 2]}


def sardine_anchovy_sst() -> dict:
    r = _rows("sardine_anchovy_sst.csv")
    cols = r[0]
    a = np.array([[_float(c) for c in row] for row in r[1:]])
    return {c: (a[:, i].astype(int) if c == "year" else a[:, i]) for i, c in enumerate(cols)}


def _monthly(name: str, col: int, missing: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = _rows(name)[1:]
    ym = np.array([[int(row[0][:4]), int(row[0][5:7])] for row in r])
    v = np.array([_float(row[col]) for row in r])
    if missing is not None:
        v = np.where(np.isclose(v, missing), np.nan, v)
    return ym[:, 0], ym[:, 1], v


def co2() -> dict:
    """Mauna Loa monthly mean CO2 (ppm).

    The file's header has 6 names but rows have 7 fields (NOAA's newer layout: date, decimal date,
    monthly average, de-seasonalized, #days, sd, unc). The column labelled "Interpolated" is in fact
    the de-seasonalized series (its difference to "Average" is the ~+-3 ppm seasonal cycle), so we
    use "Average" (field 2), which in this release is already gap-filled; -99.99 is still mapped to NaN.
    """
    y, m, v = _monthly("co2-mm-mlo.csv", 2, missing=-99.99)
    return {"year": y, "month": m, "co2": v}


def sunspots() -> dict:
    y, m, v = _monthly("monthly-sunspots.csv", 1)
    return {"year": y, "month": m, "sunspots": v}


def airline() -> dict:
    y, m, v = _monthly("airline-passengers.csv", 1)
    return {"year": y, "month": m, "passengers": v}


def melbourne_daily() -> dict:
    r = _rows("daily-min-temperatures.csv")[1:]
    dates = [dt.date.fromisoformat(row[0]) for row in r]
    out = _calendar(dates)
    out["temp"] = np.array([_float(row[1]) for row in r])
    return out


def melbourne_monthly() -> dict:
    d = melbourne_daily()
    keys = sorted(set(zip(d["year"].tolist(), d["month"].tolist(), strict=True)))
    ym = np.array(keys)
    v = np.array([np.nanmean(d["temp"][(d["year"] == a) & (d["month"] == b)]) for a, b in keys])
    return {"year": ym[:, 0], "month": ym[:, 1], "temp": v}


def window(d: dict, start: tuple[int, int], stop: tuple[int, int]) -> dict:
    """Slice a monthly dict to [start, stop] inclusive (year, month); asserts it is gap-free."""
    k = d["year"] * 12 + d["month"] - 1
    m = (k >= start[0] * 12 + start[1] - 1) & (k <= stop[0] * 12 + stop[1] - 1)
    if not np.all(np.diff(k[m]) == 1):
        raise ValueError("monthly window has gaps")
    return {a: b[m] for a, b in d.items()}
