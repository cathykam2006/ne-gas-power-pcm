"""Score the 2025 backcast against what actually happened.

The backcast runs on 2025's actual weather, actual ISO-NE hourly load and actual daily Henry Hub
and heating-oil prices, so its outputs can be compared hour by hour with:

  * ISO-NE day-ahead LMPs, Internal Hub and the 8 load zones (ISO Express, data/history)
  * ISO-NE generation by fuel (EIA-930, data/history)
  * New England natural gas prices by season, from the ISO-NE Internal Market Monitor's 2025
    quarterly reports (ICE next-day index, mainly Algonquin Citygates). No free daily citygate
    series exists, so the gas price is scored by season.

    python -m negem.backcast       # writes results/backcast_2025/scorecard.json and monthly.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .history import HIST
from .report import RES, ZONES

# ISO-NE IMM Quarterly Markets Reports, 2025: average natural gas price, $/MMBtu
IMM_GAS = {"Winter (Dec 2024-Feb 2025)": 13.58, "Spring (Mar-May)": 3.40, "Summer (Jun-Aug)": 3.29,
           "Fall (Sep-Nov)": 3.07}
IMM_GAS_ANNUAL = 6.27
SEASON_MONTHS = {"Winter (Dec 2024-Feb 2025)": [1, 2], "Spring (Mar-May)": [3, 4, 5],
                 "Summer (Jun-Aug)": [6, 7, 8], "Fall (Sep-Nov)": [9, 10, 11]}
# EIA-930 fuel codes -> model fuel groups
FUEL_MAP = {"NG": "Natural gas", "NUC": "Nuclear", "OIL": "Oil", "COL": "Coal", "WAT": "Hydro",
            "WND": "Wind", "SUN": "Solar", "OTH": "Biomass/Refuse"}
MODEL_FUEL = {"Natural gas": ["gen_Gas CC", "gen_Gas CT", "gen_Gas ST"], "Nuclear": ["gen_Nuclear"],
              "Oil": ["gen_Oil"], "Coal": ["gen_Coal"], "Hydro": ["gen_Hydro"],
              "Wind": ["gen_Onshore Wind", "gen_Offshore Wind"], "Solar": ["gen_Utility Solar"],
              "Biomass/Refuse": ["gen_Biomass/Refuse"]}


def score(name: str = "backcast_2025") -> dict:
    h = pd.read_csv(RES / name / "hourly.csv.gz", index_col=0, parse_dates=True)
    d = pd.read_csv(RES / name / "daily.csv", parse_dates=["date"])
    da = pd.read_csv(HIST / "da_lmp_2025.csv.gz", index_col=0, parse_dates=True)
    L = h[[f"load_{z}" for z in ZONES]]
    hub_model = (L.to_numpy() * h[[f"lmp_{z}" for z in ZONES]].to_numpy()).sum(1) / L.sum(1).to_numpy()
    df = pd.DataFrame({"model": hub_model, "load": L.sum(1).to_numpy()}, index=h.index).join(
        da[["da_lmp_HUB"]].rename(columns={"da_lmp_HUB": "actual"}), how="inner").dropna()
    e = df["model"] - df["actual"]
    out = {"hours_scored": int(len(df)),
           "hub_simple_avg_model": round(float(df["model"].mean()), 2),
           "hub_simple_avg_actual": round(float(df["actual"].mean()), 2),
           "hub_load_wtd_model": round(float((df["model"] * df["load"]).sum() / df["load"].sum()), 2),
           "hub_load_wtd_actual": round(float((df["actual"] * df["load"]).sum() / df["load"].sum()), 2),
           "hourly_mae": round(float(e.abs().mean()), 2), "hourly_bias": round(float(e.mean()), 2),
           "hourly_corr": round(float(df[["model", "actual"]].corr().iloc[0, 1]), 3)}
    dd = df.resample("D").mean()
    out["daily_mae"] = round(float((dd["model"] - dd["actual"]).abs().mean()), 2)
    out["daily_corr"] = round(float(dd[["model", "actual"]].corr().iloc[0, 1]), 3)

    # monthly hub prices and gas
    m = df.resample("MS")[["model", "actual"]].mean().round(2)
    m["gas_model"] = d.set_index("date")["gas_price"].resample("MS").mean().round(2)
    m["hh"] = d.set_index("date")["hh"].resample("MS").mean().round(2)
    m.index = m.index.strftime("%Y-%m")
    m.rename(columns={"model": "hub_model", "actual": "hub_actual"}).to_csv(RES / name / "monthly.csv")

    # gas price by season vs. the IMM
    dg = d.set_index("date")["gas_price"]
    out["gas_by_season"] = [{"season": s, "model": round(float(dg[dg.index.month.isin(mm)].mean()), 2),
                             "imm_reported": IMM_GAS[s]} for s, mm in SEASON_MONTHS.items()]
    out["gas_annual_model"] = round(float(dg.mean()), 2)
    out["gas_annual_imm"] = IMM_GAS_ANNUAL

    # zonal spreads to the hub (congestion + losses)
    spread = []
    for z in ZONES:
        col = f"da_lmp_{z}"
        if col in da:
            j = h[[f"lmp_{z}"]].join(da[[col, "da_lmp_HUB"]], how="inner").dropna()
            a = j[col] - j["da_lmp_HUB"]
            mz = j[f"lmp_{z}"] - pd.Series(hub_model, index=h.index).reindex(j.index)
            spread.append({"zone": z, "model": round(float(mz.mean()), 2), "actual": round(float(a.mean()), 2)})
    out["zone_minus_hub"] = spread

    # generation by fuel
    fm = pd.read_csv(HIST / "fuelmix_2025.csv.gz", index_col=0, parse_dates=True)
    mix = []
    for code, grp in FUEL_MAP.items():
        a = fm.get(f"gen_{code}")
        mval = sum(h[c].sum() for c in MODEL_FUEL[grp] if c in h) / 1e6
        mix.append({"fuel": grp, "model_twh": round(float(mval), 2),
                    "actual_twh": round(float(a.sum() / 1e6), 2) if a is not None else None})
    imp = sum(h[c].sum() for c in h.columns if c.startswith("gen_Imports")) / 1e6
    mix.append({"fuel": "Net imports", "model_twh": round(float(imp), 2),
                "actual_twh": round(float((L.sum(1).sum() - sum(fm[f"gen_{c}"].sum() for c in FUEL_MAP
                                                                 if f"gen_{c}" in fm)) / 1e6), 2)})
    out["generation_by_fuel"] = mix
    out["load_twh"] = round(float(L.to_numpy().sum() / 1e6), 2)
    (RES / name / "scorecard.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    print(json.dumps(score(), indent=1))
