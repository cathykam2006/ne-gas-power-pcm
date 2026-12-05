"""Input preparation: fleet, network, weather-driven load, renewables and the gas supply curve.

All time series are hourly for a non-leap 8,760-hour study year. Weather is a real historical
year (ERA5 reanalysis via Open-Meteo, 2005-2025, see history.py): by default the year with the
median heating degree days, the same for every scenario so differences come from the scenario
lever alone. Load comes from a model fitted to real ISO-NE demand (loadmodel.py); wind and solar
output from the same year's wind speeds and solar radiation. The original synthetic weather
year is kept as `weather_year: synthetic`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DATA = Path(__file__).resolve().parents[2] / "data"
HIST = DATA / "history"
HOURS = 8760
MMBTU_PER_BCF = 1.037e6


# --------------------------------------------------------------------------------------
# Scenario definition
# --------------------------------------------------------------------------------------
@dataclass
class Scenario:
    name: str
    label: str
    description: str = ""
    hh_monthly: list = field(default_factory=lambda: [4.9, 4.6, 3.9, 3.5, 3.4, 3.5,
                                                       3.8, 3.8, 3.6, 3.7, 4.2, 4.8])
    oil_price: float = 19.0           # $/MMBtu, ULSD delivered
    coal_price: float = 4.5           # $/MMBtu delivered (Merrimack)
    co2_price: float = 22.0           # $/short ton (RGGI-like)
    load_growth: float = 1.00         # scales annual energy
    heat_elec_mult: float = 1.00      # heat-pump electrification: scales winter heating slope
    cold_snap: bool = False           # inject a 9-day arctic event in late January
    extra_offshore_mw: float = 0.0    # added SEMA/RI offshore wind
    extra_battery_mw: float = 0.0
    pipeline_bcfd: float = 3.45       # firm interstate pipeline delivery into New England
    lng_bcfd: float = 0.70            # regasified LNG send-out (Everett/Canaport via M&N)
    lng_price: float = 15.5           # $/MMBtu delivered, global-LNG linked
    ldc_peakshave_bcfd: float = 1.10  # LDC on-system LNG/propane vaporization
    hq_mult: float = 1.00             # Quebec import availability (hydro conditions)
    ny_basis: float = 1.0             # NY Zone G gas basis over Henry Hub, $/MMBtu
    retire: list = field(default_factory=list)
    drop_ren: list = field(default_factory=list)
    weather_year: object = None       # historical year (2005-2025), None = median-HDD year, "synthetic"
    study_year: int = 2027            # calendar (weekdays, holidays) of the simulated year
    actuals: int | None = None        # use this year's actual ISO-NE load and daily fuel prices
    hydro_scale: float = 0.74         # conventional hydro energy, calibrated to EIA-930 2025 (5.1 TWh)
    solar_scale: float = 0.33         # share of EIA-860M solar that ISO-NE meters as generation
                                      # (the rest is distribution-connected and nets out of load);
                                      # calibrated to EIA-930 2025 solar generation (1.6 TWh)

    @staticmethod
    def from_yaml(path: Path) -> "Scenario":
        cfg = yaml.safe_load(Path(path).read_text())
        return Scenario(**cfg)


# --------------------------------------------------------------------------------------
# Static data
# --------------------------------------------------------------------------------------
def load_static(sc: Scenario) -> dict:
    fleet = pd.read_csv(DATA / "fleet.csv")
    fleet = fleet[~fleet["name"].isin(sc.retire)].reset_index(drop=True)
    fleet["commit"] = fleet["tech"].isin(["CC", "CT", "ST"]).astype(int)
    fleet["pmax_eff"] = fleet["pmax"] * (1 - fleet["efor"])
    fleet["pmin"] = fleet["pmax"] * fleet["pmin_frac"]
    # Heat-rate curve: no-load fuel + incremental heat rate (full-load HR preserved)
    fleet["nl_fuel"] = 0.18 * fleet["pmax"] * fleet["hr_fl"]          # MMBtu/h per unit
    fleet["ihr"] = 0.82 * fleet["hr_fl"]                              # MMBtu/MWh
    fleet["oil_capable"] = ((fleet["fuel"] == "oil") | (fleet["dual"] == 1)).astype(int)
    fleet["gas_capable"] = ((fleet["fuel"] == "gas") |
                            ((fleet["fuel"] == "oil") & (fleet["dual"] == 1))).astype(int)

    ren = pd.read_csv(DATA / "renewables.csv")
    ren = ren[~ren["name"].isin(sc.drop_ren)].reset_index(drop=True)
    ren.loc[ren["type"] == "solar", "mw"] *= sc.solar_scale
    if sc.extra_offshore_mw:
        add = pd.DataFrame([
            {"name": "New Offshore Wind SEMA", "zone": "SEMA", "type": "wind_off",
             "mw": sc.extra_offshore_mw * 0.6},
            {"name": "New Offshore Wind RI", "zone": "RI", "type": "wind_off",
             "mw": sc.extra_offshore_mw * 0.4}])
        ren = pd.concat([ren, add], ignore_index=True)
    sto = pd.read_csv(DATA / "storage.csv")
    if sc.extra_battery_mw:
        sto = pd.concat([sto, pd.DataFrame([{"name": "New Batteries", "zone": "SEMA",
                                             "mw": sc.extra_battery_mw,
                                             "mwh": 4 * sc.extra_battery_mw, "rte": 0.86}])],
                        ignore_index=True)
    zones = pd.read_csv(DATA / "zones.csv")
    lines = pd.read_csv(DATA / "transmission.csv")
    ifs = pd.read_csv(DATA / "interfaces.csv")
    ifs["terms"] = ifs["terms"].apply(
        lambda s: {k: float(v) for k, v in (t.split(":") for t in s.split(";"))})
    imports = pd.read_csv(DATA / "imports.csv")
    return dict(fleet=fleet, ren=ren, sto=sto, zones=zones, lines=lines,
                ifs=ifs, imports=imports)


# --------------------------------------------------------------------------------------
# Weather, load and renewable profiles
# --------------------------------------------------------------------------------------
_WX = {}


def _hist_weather() -> pd.DataFrame:
    if "wx" not in _WX:
        _WX["wx"] = pd.read_csv(HIST / "weather_hourly.csv.gz", index_col=0, parse_dates=True)
    return _WX["wx"]


def weather_years() -> list[int]:
    """Historical weather years with a full year of hourly data."""
    if not (HIST / "weather_hourly.csv.gz").exists():
        return []
    n = _hist_weather().groupby(_hist_weather().index.year).size()
    return sorted(int(y) for y in n[n >= 8700].index)


def typical_year() -> int:
    """The year with the median annual heating degree days (65 F base, daily means)."""
    wx = _hist_weather()
    yrs = weather_years()
    hdd = {y: float(np.clip(65 - wx.loc[str(y), "temp_f"].resample("D").mean(), 0, None).sum()) for y in yrs}
    order = sorted(yrs, key=lambda y: hdd[y])
    return order[len(order) // 2]


def wind_cf(v: np.ndarray, rated: float, losses: float) -> np.ndarray:
    """Generic turbine power curve: cut-in 3 m/s, rated speed, cut-out 25 m/s; less losses."""
    v = np.nan_to_num(np.asarray(v, float))
    cf = np.clip((v - 3.0) / (rated - 3.0), 0, 1) ** 3
    cf[v >= 25] = 0
    return cf * (1 - losses)


SNAP = np.array([18, 9, 2, -3, -1, 4, 10, 16, 22], dtype=float)   # Jan 20-28 daily means, F


def historical_weather(year: int, study_year: int = 2027, cold_snap: bool = False) -> pd.DataFrame:
    """One historical weather year laid onto the study-year calendar (Feb 29 dropped)."""
    wx = _hist_weather()
    s = wx[wx.index.year == year]
    s = s[~s.index.duplicated()]
    reg = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    s = s.reindex(reg).interpolate(limit=6).ffill().bfill()
    s = s[~((s.index.month == 2) & (s.index.day == 29))]
    idx = pd.date_range(f"{study_year}-01-01", periods=HOURS, freq="h")
    temp = s["temp_f"].to_numpy()[:HOURS].copy()
    if cold_snap:  # 9-day arctic outbreak, Jan 20-28 (cf. Winter Storm Elliott / Jan-2018)
        dm = temp.reshape(-1, 24).mean(axis=1)
        shift = np.minimum(dm[19:28], SNAP) - dm[19:28]
        temp[19 * 24:28 * 24] += np.repeat(shift, 24)
    w = pd.DataFrame({"temp": temp, "doy": idx.dayofyear.values, "hod": idx.hour.values,
                      "dow": idx.dayofweek.values, "month": idx.month.values,
                      "ghi": s["ghi_wm2"].to_numpy()[:HOURS], "ws_on": s["ws_on"].to_numpy()[:HOURS],
                      "ws_off": s["ws_off"].to_numpy()[:HOURS]}, index=idx)
    w["tmean"] = np.repeat(temp.reshape(-1, 24).mean(axis=1), 24)
    w["clear"] = 1.0
    w.attrs["weather_year"] = year
    return w


def build_weather(sc: Scenario, seed: int = 2027) -> pd.DataFrame:
    wy = sc.weather_year
    if wy != "synthetic" and weather_years():
        year = int(sc.actuals or wy or typical_year())
        return historical_weather(year, sc.study_year, sc.cold_snap)
    return synthetic_weather(sc, seed)


def synthetic_weather(sc: Scenario, seed: int = 2027) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2027-01-01", periods=HOURS, freq="h")
    doy = idx.dayofyear.values
    hod = idx.hour.values
    # daily mean temperature (F): Boston-like seasonal cycle + AR(1) synoptic noise
    nd = 365
    noise = np.zeros(nd)
    for d in range(1, nd):
        noise[d] = 0.72 * noise[d - 1] + rng.normal(0, 5.2)
    days = np.arange(1, nd + 1)
    tmean_d = 51.5 - 22.5 * np.cos(2 * np.pi * (days - 22) / 365) + noise
    if sc.cold_snap:  # 9-day arctic outbreak, Jan 20-28 (cf. Winter Storm Elliott / Jan-2018)
        snap = np.array([18, 9, 2, -3, -1, 4, 10, 16, 22], dtype=float)
        tmean_d[19:28] = np.minimum(tmean_d[19:28], snap)
    tmean = tmean_d[doy - 1]
    diurnal = 7.5 * np.cos(2 * np.pi * (hod - 15) / 24)
    temp = tmean + diurnal
    cloud = np.clip(np.repeat(rng.beta(2.2, 1.6, nd), 24), 0.05, 1)
    return pd.DataFrame({"temp": temp, "tmean": tmean, "doy": doy, "hod": hod,
                         "dow": idx.dayofweek.values, "month": idx.month.values,
                         "clear": cloud}, index=idx)


def solar_profile(w: pd.DataFrame) -> np.ndarray:
    """Normalized (0-1) PV output: from measured solar radiation when the weather is
    historical, otherwise from solar geometry at 42.4N and daily cloudiness."""
    if "ghi" in w:
        return np.clip(w["ghi"].to_numpy() / 920.0, 0, 1.05)
    lat = np.radians(42.4)
    decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + w["doy"].values) / 365)
    ha = np.radians(15 * (w["hod"].values + 0.5 - 12.5))
    elev = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    raw = np.clip(elev, 0, None) ** 1.15 * (0.35 + 0.65 * w["clear"].values)
    return raw / 0.92


def wind_profiles(w: pd.DataFrame, seed: int = 7) -> dict:
    if "ws_on" in w:   # same power curves as the live model
        return {"wind_on": wind_cf(w["ws_on"].to_numpy(), 12.0, 0.20),
                "wind_off": wind_cf(w["ws_off"].to_numpy(), 11.5, 0.10)}
    rng = np.random.default_rng(seed)
    month = w["month"].values
    seas = 1 + 0.32 * np.cos(2 * np.pi * (month - 1.3) / 12)  # windier winters
    z = np.zeros(HOURS)
    z2 = np.zeros(HOURS)
    for t in range(1, HOURS):
        z[t] = 0.965 * z[t - 1] + rng.normal(0, 0.26)
        z2[t] = 0.965 * z2[t - 1] + rng.normal(0, 0.26)
    def cf(base, zz):
        x = base * seas * np.exp(0.55 * zz - 0.15)
        return np.clip(x, 0, 0.97)
    on = cf(0.30, z)
    off = cf(0.44, 0.85 * z + 0.15 * z2)
    return {"wind_on": on, "wind_off": off}


def gross_load_shape(sc: Scenario, w: pd.DataFrame) -> np.ndarray:
    """Unscaled gross system load from temperature, hour of day and day of week."""
    t = w["temp"].values
    hod, dow = w["hod"].values, w["dow"].values
    shape = (0.80 + 0.12 * np.exp(-((hod - 18.5) ** 2) / 10) + 0.08 * np.exp(-((hod - 9) ** 2) / 8)
             - 0.14 * np.exp(-((hod - 3.5) ** 2) / 6))
    wkday = np.where(dow >= 5, 0.93, 1.0)
    heat = 155.0 * sc.heat_elec_mult * np.clip(52 - t, 0, None)
    cool = 30.0 * np.clip(t - 64, 0, None) ** 1.45
    return 11400 * shape * wkday + heat + cool


def load_scale(sc: Scenario, zones: pd.DataFrame) -> float:
    """Factor that calibrates gross_load_shape to ~118 TWh/yr of net energy for load in the
    reference weather year. Also used to drive the live model from real temperatures."""
    w = build_weather(sc)
    gross, pv = gross_load_shape(sc, w), solar_profile(w)
    btm_mwh = zones["btm_solar_mw"].sum() * pv.sum()
    return (118.0e6 * sc.load_growth + btm_mwh) / gross.sum()


def actual_load(year: int, study_year: int) -> np.ndarray | None:
    """EIA-930 ISO-NE hourly demand for `year` on the study-year calendar (gaps interpolated)."""
    p = HIST / "load_hourly.csv.gz"
    if not p.exists():
        return None
    s = pd.read_csv(p, index_col=0, parse_dates=True)["load_mw"]
    s = s[~s.index.duplicated()]
    s = s.where((s > 7000) & (s < 30000))
    reg = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    s = s.reindex(reg).interpolate(limit=12)
    if s.isna().mean() > 0.01:
        return None
    s = s.ffill().bfill()
    s = s[~((s.index.month == 2) & (s.index.day == 29))]
    return s.to_numpy()[:HOURS]


def build_load(sc: Scenario, w: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """Zonal load (MW), net of behind-the-meter solar.

    Historical weather: the actual year's ISO-NE demand if `sc.actuals`, otherwise the fitted
    load model (loadmodel.py) on the weather year, at 2025 levels x `load_growth`.
    Synthetic weather: the original temperature-shape model calibrated to ~118 TWh."""
    if "ghi" in w:
        sys_load = actual_load(sc.actuals, sc.study_year) if sc.actuals else None
        if sys_load is None:
            from . import loadmodel as LM
            sys_load = LM.predict(LM.load_model(), w.index, w["temp"].to_numpy(), w["ghi"].to_numpy(),
                                  heat_mult=sc.heat_elec_mult, year=2025.5) * sc.load_growth
        df = pd.DataFrame({z.zone: sys_load * z.load_share for _, z in zones.iterrows()}, index=w.index)
        df.attrs["gross_system"] = sys_load
        return df
    gross = gross_load_shape(sc, w)
    pv = solar_profile(w)
    # calibrate so ISO-NE net energy for load (after BTM PV) is ~118 TWh in the 2025 weather
    btm_mwh = zones["btm_solar_mw"].sum() * pv.sum()
    gross *= (118.0e6 * sc.load_growth + btm_mwh) / gross.sum()
    out = {}
    for _, z in zones.iterrows():
        out[z.zone] = gross * z.load_share - z.btm_solar_mw * pv
    df = pd.DataFrame(out, index=w.index)
    df.attrs["gross_system"] = gross
    return df


def hydro_budget(month: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Monthly conventional-hydro capacity factor (spring freshet peak)."""
    cf = np.array([0.42, 0.40, 0.52, 0.68, 0.60, 0.40, 0.30, 0.26, 0.24, 0.30, 0.40, 0.44])
    return cf[month - 1] * scale


def hq_availability(month: np.ndarray, mult: float) -> np.ndarray:
    base = np.array([0.80, 0.80, 0.70, 0.55, 0.55, 0.75, 0.85, 0.85, 0.70, 0.55, 0.60, 0.75])
    return np.clip(base[month - 1] * mult, 0, 1)


# --------------------------------------------------------------------------------------
# Gas system: New England citygate supply stack and LDC demand
# --------------------------------------------------------------------------------------
def ldc_demand_bcfd(tmean_daily: np.ndarray) -> np.ndarray:
    """Firm LDC (res/com/industrial) demand into New England, Bcf/d, from daily HDD.
    Slope calibrated so the 2025 backcast's Jan-Feb citygate price (~$14.7/MMBtu) is in line with
    the IMM's winter 2025 average ($13.58, Dec 2024-Feb 2025, December being milder)."""
    hdd = np.clip(65 - tmean_daily, 0, None)
    return 0.62 + 0.050 * hdd


def gas_supply_steps(sc: Scenario, hh: float, winter: bool) -> list[tuple[float, float]]:
    """(capacity MMBtu/d, price $/MMBtu) tranches of the Algonquin-citygate supply curve.

    Pipeline capacity is split into utilization bands priced as Henry Hub + basis; the basis
    widens convexly as pipes approach full (the New England winter 'basis blowout').
    LNG send-out and LDC peak-shaving sit at the top of the stack.
    """
    cap = sc.pipeline_bcfd * MMBTU_PER_BCF
    # The first band sits below Henry Hub: with Appalachian supply, Algonquin has traded at a
    # discount to Henry Hub outside winter (EIA, Today in Energy, Aug 2026). Calibrated to the
    # ISO-NE IMM's 2025 seasonal gas prices.
    bands = [(0.55, -0.35), (0.20, 0.30), (0.10, 1.60), (0.07, 5.00), (0.05, 11.0), (0.03, 21.0)]
    adder = 0.35 if winter else 0.0
    steps = [(cap * share, hh + b + adder) for share, b in bands]
    steps.append((sc.lng_bcfd * MMBTU_PER_BCF, max(sc.lng_price, hh + 8.0)))
    steps.append((sc.ldc_peakshave_bcfd * MMBTU_PER_BCF, max(sc.lng_price + 6.0, hh + 14)))
    return steps
