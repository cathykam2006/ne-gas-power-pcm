"""Hourly ISO-NE load from weather, fitted to real data.

Replaces the hand-set temperature-load curve. An ordinary least-squares model is fitted to
EIA-930 ISO-NE hourly demand (which, like ISO-NE's net energy for load, is net of behind-the-
meter solar) on ERA5 weather for the same hours:

  * temperature: piecewise-linear hinges of the hourly load-weighted temperature, each
    interacted with four times of day, plus the previous 24 h mean (buildings store heat)
  * solar: radiation in each daylight hour (behind-the-meter PV lowers metered demand)
  * calendar: hour of day x weekday/weekend/holiday, month, and a year trend

The heating part of the load (prediction at the actual temperature minus prediction with
temperatures floored at 60 F) is what the `heat_elec_mult` scenario lever scales.

    python -m negem.loadmodel        # fit on 2022-2024, test on 2025, refit on 2022-2025, save
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .history import HIST

KNOTS = [10, 25, 40, 50, 58, 65, 72, 80, 88]
TOD = [(0, 6), (6, 12), (12, 18), (18, 24)]
COEF_FILE = HIST / "load_model.json"
HEAT_FLOOR = 60.0


def features(idx: pd.DatetimeIndex, temp: np.ndarray, ghi: np.ndarray, base_year: int = 2024,
             year: float | None = None) -> np.ndarray:
    temp = np.asarray(temp, float)
    t24 = pd.Series(temp).rolling(24, min_periods=1).mean().to_numpy()
    hod, dow = idx.hour.values, idx.dayofweek.values
    hol = idx.normalize().isin(USFederalHolidayCalendar().holidays(idx.min() - pd.Timedelta(days=1),
                                                                   idx.max() + pd.Timedelta(days=1)))
    daytype = np.where(hol | (dow == 6), 2, np.where(dow == 5, 1, 0))     # weekday / Sat / Sun+holiday
    cols = []
    for dt in range(3):
        for h in range(24):
            cols.append(((daytype == dt) & (hod == h)).astype(float))
    for m in range(2, 13):
        cols.append((idx.month.values == m).astype(float))
    for a, b in TOD:
        tod = ((hod >= a) & (hod < b)).astype(float)
        cols.append(tod * temp)
        for k in KNOTS:
            cols.append(tod * np.maximum(temp - k, 0))
    for k in (40, 60, 72):
        cols.append(np.maximum(t24 - k, 0))
    cols.append(t24)
    for h in range(6, 20):
        cols.append((hod == h) * ghi / 1000.0)
    yr = idx.year.values + idx.dayofyear.values / 366.0 if year is None else np.full(len(idx), float(year))
    cols.append(yr - base_year)
    return np.column_stack(cols)


def _load_data(first: int, last: int) -> pd.DataFrame:
    wx = pd.read_csv(HIST / "weather_hourly.csv.gz", index_col=0, parse_dates=True)
    ld = pd.read_csv(HIST / "load_hourly.csv.gz", index_col=0, parse_dates=True)["load_mw"]
    df = wx.join(ld, how="inner").dropna()
    df = df[(df.index.year >= first) & (df.index.year <= last)]
    df = df[(df["load_mw"] > 7000) & (df["load_mw"] < 30000)]           # drop EIA-930 glitches
    return df[~df.index.duplicated()]


def fit(first: int = 2022, last: int = 2024) -> dict:
    df = _load_data(first, last)
    X = features(df.index, df["temp_f"].values, df["ghi_wm2"].values)
    beta, *_ = np.linalg.lstsq(X, df["load_mw"].values, rcond=None)
    return {"beta": beta.tolist(), "fit_years": [first, last], "trend_base": 2024, "n": int(len(df))}


def predict(model: dict, idx: pd.DatetimeIndex, temp, ghi, heat_mult: float = 1.0,
            year: float | None = None) -> np.ndarray:
    b = np.asarray(model["beta"])
    y = features(idx, temp, ghi, model["trend_base"], year) @ b
    if heat_mult != 1.0:
        y0 = features(idx, np.maximum(np.asarray(temp, float), HEAT_FLOOR), ghi, model["trend_base"], year) @ b
        y = y + (heat_mult - 1.0) * np.clip(y - y0, 0, None)
    return y


def score(model: dict, year: int) -> dict:
    df = _load_data(year, year)
    p = predict(model, df.index, df["temp_f"].values, df["ghi_wm2"].values)
    e = p - df["load_mw"].values
    pk = df["load_mw"].resample("D").max()
    pp = pd.Series(p, index=df.index).resample("D").max()
    return {"year": year, "hours": int(len(df)), "mape_pct": round(float(np.mean(np.abs(e) / df["load_mw"])) * 100, 2),
            "bias_pct": round(float(e.sum() / df["load_mw"].sum()) * 100, 2),
            "daily_peak_mape_pct": round(float(np.mean(np.abs(pp - pk) / pk)) * 100, 2),
            "energy_twh_actual": round(float(df["load_mw"].sum() / 1e6), 2),
            "energy_twh_model": round(float(p.sum() / 1e6), 2)}


def load_model() -> dict:
    return json.loads(COEF_FILE.read_text())


if __name__ == "__main__":
    m = fit(2022, 2024)
    test = score(m, 2025)
    final = fit(2022, 2025)
    final["holdout_2025"] = test
    final["in_sample_2025"] = score(final, 2025)
    COEF_FILE.write_text(json.dumps(final))
    print(json.dumps({k: v for k, v in final.items() if k != "beta"}, indent=1))
