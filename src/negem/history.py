"""Historical data for the study inputs: real weather years, real load, 2025 market outcomes and
the generator inventory. Run once (or when a new year completes); outputs go to data/history/.

  * Open-Meteo archive (ERA5 reanalysis): hourly temperature, solar radiation and 100 m wind for
    the same New England cities and wind sites as the live model, 2005 onward. No key.
    Saved as four system series (load-weighted temperature, mean solar radiation, onshore and
    offshore wind speed), one row per hour: weather_hourly.csv.gz.
  * EIA-930 (EIA API): ISO-NE hourly demand 2019 onward (load_hourly.csv.gz) and hourly
    generation by fuel for 2025 (fuelmix_2025.csv.gz).
  * ISO-NE ISO Express: 2025 day-ahead hourly LMPs, Internal Hub and the 8 load zones
    (da_lmp_2025.csv.gz).
  * EIA API: daily Henry Hub spot and New York Harbor ULSD spot, 2025 (daily_prices_2025.csv).
  * EIA API: EIA-860M generator inventory for the ISO-NE balancing authority (eia860m_isne.csv)
    and EIA-923 plant fuel use and generation (eia923_isne.csv), for the fleet audit.

    python -m negem.history                 # everything
    python -m negem.history weather load    # selected jobs
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import live_data as LD

HIST = Path(__file__).resolve().parents[2] / "data" / "history"
FIRST_WX_YEAR, LAST_YEAR = 2005, 2025


def _zone_shares() -> dict:
    z = pd.read_csv(Path(__file__).resolve().parents[2] / "data" / "zones.csv")
    return dict(zip(z["zone"], z["load_share"]))


# ------------------------------------------------------------------------------------------
def fetch_weather_years(first: int = FIRST_WX_YEAR, last: int = LAST_YEAR) -> None:
    """One request per year for all 10 sites (keeps each request inside Open-Meteo's free limits)."""
    pts = LD.STATIONS + LD.WIND_SITES
    share = _zone_shares()
    out = []
    part = HIST / "weather_parts"
    part.mkdir(parents=True, exist_ok=True)
    for yr in range(first, last + 1):
        f = part / f"{yr}.csv.gz"
        if f.exists():                              # resume: years already fetched are kept
            out.append(pd.read_csv(f, index_col=0, parse_dates=True))
            continue
        params = {"latitude": ",".join(str(p[2]) for p in pts),
                  "longitude": ",".join(str(p[3]) for p in pts),
                  "start_date": f"{yr}-01-01", "end_date": f"{yr}-12-31",
                  "hourly": "temperature_2m,shortwave_radiation,wind_speed_100m",
                  "temperature_unit": "fahrenheit", "wind_speed_unit": "ms", "timezone": LD.TZ}
        for attempt in range(4):
            r = LD._request("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=180)
            if r.status_code == 429:              # minutely / hourly free-tier limit
                print(f"    {yr}: rate-limited, waiting 75 s")
                time.sleep(75)
                continue
            r.raise_for_status()
            break
        else:
            raise RuntimeError(f"Open-Meteo archive kept rate-limiting at {yr}")
        js = r.json()
        js = js if isinstance(js, list) else [js]
        frames = {}
        for (key, _name, _, _), loc in zip(pts, js):
            h = loc["hourly"]
            frames[key] = pd.DataFrame({"temp": h["temperature_2m"], "ghi": h["shortwave_radiation"],
                                        "ws": h["wind_speed_100m"]}, index=pd.to_datetime(h["time"]))
        sites = [z for z, *_ in LD.STATIONS]
        w = np.array([share[z] for z in sites])
        temp = sum(frames[z]["temp"] * share[z] for z in sites) / w.sum()
        ghi = sum(frames[z]["ghi"] for z in sites) / len(sites)
        df = pd.DataFrame({"temp_f": temp.round(2), "ghi_wm2": ghi.round(1),
                           "ws_on": frames["wind_on"]["ws"].round(2),
                           "ws_off": frames["wind_off"]["ws"].round(2)})
        out.append(df)
        df.to_csv(f, compression="gzip")
        print(f"    weather {yr}: {len(df)} hours, mean {df['temp_f'].mean():.1f} F")
        time.sleep(25)
    wx = pd.concat(out)
    wx.index.name = "time"
    HIST.mkdir(parents=True, exist_ok=True)
    wx.to_csv(HIST / "weather_hourly.csv.gz", compression="gzip")
    import shutil
    shutil.rmtree(part, ignore_errors=True)        # complete: the per-year pieces are no longer needed


# ------------------------------------------------------------------------------------------
def fetch_load(key: str, first: int = 2019, last: int = LAST_YEAR) -> None:
    d = LD._eia("electricity/rto/region-data", {"respondent": ["ISNE"], "type": ["D"]},
                f"{first}-01-01T05", key)
    d = d[d["period"] < f"{last + 1}-01-01T05"]
    d["time"] = LD._local_from_utc(d["period"] + ":00")
    d["load_mw"] = pd.to_numeric(d["value"], errors="coerce")
    s = d.drop_duplicates("time").set_index("time")["load_mw"].sort_index()
    s.to_frame().to_csv(HIST / "load_hourly.csv.gz", compression="gzip")
    print(f"    load: {len(s)} hours {s.index.min()} .. {s.index.max()}")

    f = LD._eia("electricity/rto/fuel-type-data", {"respondent": ["ISNE"]}, "2025-01-01T05", key)
    f = f[f["period"] < "2026-01-01T05"]
    f["time"] = LD._local_from_utc(f["period"] + ":00")
    f["value"] = pd.to_numeric(f["value"], errors="coerce")
    fw = f.pivot_table(index="time", columns="fueltype", values="value", aggfunc="first")
    fw.columns = [f"gen_{c}" for c in fw.columns]
    fw.to_csv(HIST / "fuelmix_2025.csv.gz", compression="gzip")
    print(f"    fuel mix 2025: {len(fw)} hours, columns {list(fw.columns)}")


def fetch_daily_prices(key: str) -> None:
    hh = LD._eia("natural-gas/pri/fut", {"series": ["RNGWHHD"]}, "2024-12-01", key, frequency="daily")
    oil = LD._eia("petroleum/pri/spt", {"series": ["EER_EPD2DXL0_PF4_Y35NY_DPG"]}, "2024-12-01", key,
                  frequency="daily")
    a = hh.rename(columns={"period": "date", "value": "hh_spot"})[["date", "hh_spot"]]
    b = oil.rename(columns={"period": "date", "value": "ulsd_gal"})[["date", "ulsd_gal"]]
    df = a.merge(b, on="date", how="outer").sort_values("date")
    for c in ("hh_spot", "ulsd_gal"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ulsd_mmbtu"] = (df["ulsd_gal"] / 0.1374).round(3)
    df[df["date"] <= "2025-12-31"].to_csv(HIST / "daily_prices_2025.csv", index=False)
    print(f"    daily prices: {len(df)} rows")


def fetch_da_lmp_year(year: int = 2025) -> None:
    frames, miss = [], []
    for d in pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D"):
        url = f"https://www.iso-ne.com/static-transform/csv/histRpts/da-lmp/WW_DALMP_ISO_{d:%Y%m%d}.csv"
        try:
            df = LD._parse_isone_csv(LD._get(url).text)
        except Exception as e:
            miss.append(f"{d:%Y-%m-%d} {type(e).__name__}")
            continue
        df = df[df["Location Name"].isin(LD.ISONE_ZONES)]
        he = df["Hour Ending"].astype(str)
        df = df[~he.str.contains("X")]
        df["time"] = pd.to_datetime(df["Date"]) + pd.to_timedelta(
            he.str.extract(r"(\d+)")[0].astype(int) - 1, unit="h")
        df["zone"] = df["Location Name"].map(LD.ISONE_ZONES)
        for col, nm in (("Locational Marginal Price", "lmp"), ("Marginal Loss Component", "loss"),
                        ("Congestion Component", "cong")):
            df[nm] = pd.to_numeric(df[col], errors="coerce")
        w = df.pivot_table(index="time", columns="zone", values=["lmp", "loss", "cong"], aggfunc="first")
        w.columns = [f"da_{a}_{b}" for a, b in w.columns]
        frames.append(w)
        time.sleep(0.3)
    out = pd.concat(frames).sort_index()
    out.to_csv(HIST / f"da_lmp_{year}.csv.gz", compression="gzip")
    print(f"    ISO-NE DA LMP {year}: {len(out)} hours, {len(miss)} days missing {miss[:5]}")


# ------------------------------------------------------------------------------------------
def _eia_meta(route: str, key: str) -> dict:
    r = LD._request(f"https://api.eia.gov/v2/{route}/", params={"api_key": key}, timeout=90)
    r.raise_for_status()
    return r.json().get("response", {})


def fetch_fleet(key: str) -> None:
    """EIA-860M operating generators in ISO-NE and EIA-923 plant fuel use / generation (2025)."""
    meta = {}
    for route in ("electricity/operating-generator-capacity", "electricity/facility-fuel"):
        m = _eia_meta(route, key)
        meta[route] = {"data": list((m.get("data") or {}).keys()),
                       "facets": [f.get("id") for f in m.get("facets", [])],
                       "frequency": [f.get("id") for f in m.get("frequency", [])],
                       "endPeriod": m.get("endPeriod")}
    (HIST / "eia_meta.json").write_text(json.dumps(meta, indent=1))
    print("    EIA metadata:", json.dumps(meta)[:1500])

    gen_route = "electricity/operating-generator-capacity"
    end = meta[gen_route]["endPeriod"]
    cols = [c for c in ("nameplate-capacity-mw", "net-summer-capacity-mw", "net-winter-capacity-mw",
                        "operating-year-month", "latitude", "longitude", "county")
            if c in meta[gen_route]["data"]]
    rows, offset = [], 0
    while True:
        q = [("api_key", key), ("frequency", "monthly"), ("start", end), ("end", end),
             ("facets[balancing_authority_code][]", "ISNE"), ("offset", offset), ("length", 5000)]
        q += [(f"data[{i}]", c) for i, c in enumerate(cols)]
        r = LD._request(f"https://api.eia.gov/v2/{gen_route}/data/", params=q, timeout=90)
        r.raise_for_status()
        resp = r.json()["response"]
        rows += resp["data"]
        offset += 5000
        if offset >= int(resp.get("total", 0)):
            break
    g = pd.DataFrame(rows)
    g.to_csv(HIST / "eia860m_isne.csv", index=False)
    print(f"    EIA-860M ({end}): {len(g)} generators, columns {list(g.columns)}")

    plants = sorted(g["plantid"].astype(str).unique()) if "plantid" in g else []
    fuel_route = "electricity/facility-fuel"
    dcols = [c for c in ("generation", "gross-generation", "total-consumption-btu",
                         "consumption-for-eg-btu", "total-consumption", "consumption-for-eg")
             if c in meta[fuel_route]["data"]]
    rows = []
    for i in range(0, len(plants), 100):
        offset = 0
        while True:
            q = [("api_key", key), ("frequency", "annual"), ("start", "2024"), ("end", "2025"),
                 ("offset", offset), ("length", 5000)]
            q += [(f"data[{j}]", c) for j, c in enumerate(dcols)]
            q += [("facets[plantCode][]", p) for p in plants[i:i + 100]]
            r = LD._request(f"https://api.eia.gov/v2/{fuel_route}/data/", params=q, timeout=90)
            r.raise_for_status()
            resp = r.json()["response"]
            rows += resp["data"]
            offset += 5000
            if offset >= int(resp.get("total", 0)):
                break
        time.sleep(0.3)
    f = pd.DataFrame(rows)
    f.to_csv(HIST / "eia923_isne.csv", index=False)
    print(f"    EIA-923: {len(f)} rows, columns {list(f.columns)}")


def probe_citygate() -> None:
    """Look for a free daily Algonquin citygate price series; record what each candidate holds."""
    cands = ["https://www.eia.gov/electricity/wholesale/xls/archive/ice_electric-2025final.xlsx",
             "https://www.eia.gov/electricity/wholesale/xls/ice_electric-2026.xlsx",
             "https://www.eia.gov/electricity/wholesale/xls/archive/ice_natgas-2025final.xlsx",
             "https://www.eia.gov/electricity/wholesale/xls/ice_natgas-2026.xlsx",
             "https://www.eia.gov/electricity/wholesale/xls/archive/ice_ng-2025final.xlsx"]
    rep = {}
    for u in cands:
        try:
            r = LD._get(u, timeout=120)
            x = pd.ExcelFile(pd.io.common.BytesIO(r.content))
            info = {}
            for s in x.sheet_names:
                df = x.parse(s, nrows=400)
                hubs = []
                for c in df.columns:
                    if df[c].dtype == object:
                        hubs += [v for v in df[c].dropna().astype(str).unique()[:40]
                                 if "algonquin" in v.lower() or "citygate" in v.lower()]
                info[s] = {"columns": [str(c) for c in df.columns][:20], "hub_values": hubs[:10],
                           "rows_seen": len(df)}
            rep[u] = {"ok": True, "sheets": info}
            if any(v["hub_values"] for v in info.values()):
                (HIST / Path(u).name).write_bytes(r.content)
        except Exception as e:
            rep[u] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
    (HIST / "citygate_probe.json").write_text(json.dumps(rep, indent=1))
    print("    citygate probe:", json.dumps(rep)[:2000])


# ------------------------------------------------------------------------------------------
def main(selected: list[str]) -> None:
    HIST.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("EIA_API_KEY", "").strip()
    jobs = {"weather": fetch_weather_years, "load": lambda: fetch_load(key),
            "prices": lambda: fetch_daily_prices(key), "lmp": fetch_da_lmp_year,
            "fleet": lambda: fetch_fleet(key), "citygate": probe_citygate}
    status = {}
    for name, fn in jobs.items():
        if selected and name not in selected:
            continue
        t = time.time()
        try:
            fn()
            status[name] = {"ok": True, "secs": round(time.time() - t)}
        except Exception as e:
            status[name] = {"ok": False, "error": LD.redact(f"{type(e).__name__}: {e}")[:400]}
            print(f"  FAIL {name}: {status[name]['error']}")
    p = HIST / "status.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update({k: {**v, "at": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")} for k, v in status.items()})
    p.write_text(json.dumps(old, indent=1))
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
