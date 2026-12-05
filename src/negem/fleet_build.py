"""Build the model fleet from EIA-860M (generator inventory) and EIA-923 (fuel use), replacing
the hand-built approximation. Run after `python -m negem.history fleet`.

  * Capacity: EIA-860M net winter capacity of every generator in the ISO-NE balancing area
    with status operating (OP) or standby (SB). Out-of-service units (OS) are left out.
  * Zone: state, and for Massachusetts the county, mapped to ISO-NE's eight load zones.
  * Heat rate: EIA-923 2025 fuel burned for electricity / net generation, per plant
    (2024 if 2025 is missing), converted to a full-load heat rate and kept inside a plausible
    band for the technology. Plants that burned oil in 2024-25 as well as gas are dual-fuel.
  * Grouping: combined cycles and steam units of 100 MW or more are modeled plant by plant;
    smaller ones, and all peakers, are clustered by zone and fuel.
  * Operating parameters (minimum load, start cost per MW, minimum up/down, ramp, EFOR, on-site
    oil hours) are technology defaults, as before.

    python -m negem.fleet_build          # writes data/fleet.csv, renewables.csv, storage.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .inputs import HIST
from .inputs import DATA

MA_COUNTY_ZONE = {"Essex": "NEMA", "Suffolk": "NEMA", "Middlesex": "NEMA",
                  "Norfolk": "SEMA", "Plymouth": "SEMA", "Bristol": "SEMA", "Barnstable": "SEMA",
                  "Dukes": "SEMA", "Nantucket": "SEMA",
                  "Worcester": "WCMA", "Hampden": "WCMA", "Hampshire": "WCMA", "Franklin": "WCMA",
                  "Berkshire": "WCMA"}
STATE_ZONE = {"CT": "CT", "RI": "RI", "ME": "ME", "NH": "NH", "VT": "VT"}
# Defaults by (tech, dual): pmin share, VOM $/MWh, start $/MW, min up h, min down h, ramp share/h,
# EFOR, on-site oil (hours at full load)
DEFAULTS = {("CC", 0): (0.45, 2.5, 45, 6, 4, 0.6, 0.05, 0), ("CC", 1): (0.45, 2.5, 45, 6, 4, 0.6, 0.04, 48),
            ("CT", 0): (0.40, 6.0, 30, 1, 1, 1.0, 0.08, 16), ("CT", 1): (0.40, 5.0, 30, 1, 1, 1.0, 0.06, 16),
            ("ST", 0): (0.30, 4.0, 60, 12, 8, 0.3, 0.10, 96), ("ST", 1): (0.30, 4.0, 60, 12, 8, 0.3, 0.10, 84),
            ("NUC", 0): (1.00, 2.5, 0, 1, 1, 0.0, 0.03, 0), ("BIO", 0): (0.70, 8.0, 0, 1, 1, 0.0, 0.10, 0),
            ("COAL", 0): (0.40, 4.5, 0, 1, 1, 0.0, 0.10, 0)}
HR_BAND = {"CC": (6.3, 8.6), "CT": (10.0, 14.0), "ST": (10.0, 13.5), "NUC": (10.4, 10.4),
           "BIO": (12.0, 16.0), "COAL": (10.0, 12.5)}
HR_DEFAULT = {"CC": 7.2, "CT": 11.0, "ST": 11.0, "NUC": 10.4, "BIO": 13.5, "COAL": 11.0}
OIL_FUELS = {"DFO", "RFO", "KER", "JF"}
GAS_FUELS = {"NG"}
PLANNED = [("Revolution Wind", "RI", "wind_off", 704.0)]
PLANT_SIZE_MIN = 100.0          # MW: CC and steam plants at least this big are modeled one by one


def _zone(state: str, county: str, plant: str) -> str:
    if state == "MA":
        return MA_COUNTY_ZONE.get(str(county).replace(" County", "").strip(), "WCMA")
    return STATE_ZONE.get(state, "CT")


def _klass(r) -> str | None:
    t, pm = r["technology"], r["prime_mover_code"]
    if t == "Nuclear":
        return "NUC"
    if t in ("Natural Gas Fired Combined Cycle", "Other Natural Gas") or pm in ("CA", "CS"):
        return "CC"
    if t in ("Natural Gas Fired Combustion Turbine", "Natural Gas Internal Combustion Engine") or \
            (t == "Petroleum Liquids" and pm in ("GT", "IC", "CT")):
        return "CT"
    if t in ("Natural Gas Steam Turbine",) or (t == "Petroleum Liquids" and pm == "ST"):
        return "ST"
    if t == "Conventional Steam Coal":
        return "COAL"
    if t in ("Wood/Wood Waste Biomass", "Municipal Solid Waste", "Landfill Gas", "Other Waste Biomass"):
        return "BIO"
    return None


def plant_fuel_stats() -> pd.DataFrame:
    f = pd.read_csv(HIST / "eia923_isne.csv")
    for c in ("generation", "consumption-for-eg-btu"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    tot = f[(f["fuel2002"] == "ALL") & (f["primeMover"] == "ALL")]
    hr = {}
    for yr in (2024, 2025):                        # 2025 overwrites 2024 where present
        t = tot[tot["period"] == yr]
        t = t[t["generation"] > 2000]
        hr.update(dict(zip(t["plantCode"], t["consumption-for-eg-btu"] / t["generation"])))
    burn = f[(f["fuel2002"] != "ALL") & (f["primeMover"] != "ALL")]
    burn = burn.groupby(["plantCode", "fuel2002"])["consumption-for-eg-btu"].sum().unstack(fill_value=0)
    oil = burn.reindex(columns=sorted(OIL_FUELS & set(burn.columns))).sum(axis=1)
    gas = burn.reindex(columns=sorted(GAS_FUELS & set(burn.columns))).sum(axis=1)
    out = pd.DataFrame({"hr_avg": pd.Series(hr), "oil_mmbtu": oil, "gas_mmbtu": gas})
    out.index.name = "plantid"
    return out.fillna({"oil_mmbtu": 0, "gas_mmbtu": 0})


def build() -> dict:
    g = pd.read_csv(HIST / "eia860m_isne.csv")
    g = g[g["status"].isin(["OP", "SB"])].copy()
    g["mw"] = pd.to_numeric(g["net-winter-capacity-mw"], errors="coerce").fillna(
        pd.to_numeric(g["net-summer-capacity-mw"], errors="coerce")).fillna(0)
    g["mw_summer"] = pd.to_numeric(g["net-summer-capacity-mw"], errors="coerce").fillna(g["mw"])
    g["zone"] = [_zone(s, c, p) for s, c, p in zip(g["stateid"], g["county"], g["plantName"])]
    g["klass"] = g.apply(_klass, axis=1)
    fs = plant_fuel_stats()
    g = g.merge(fs, left_on="plantid", right_index=True, how="left")
    g["fuel"] = np.where(g["technology"].eq("Petroleum Liquids"), "oil", "gas")
    g.loc[g["klass"] == "NUC", "fuel"] = "uranium"
    g.loc[g["klass"] == "BIO", "fuel"] = "bio"
    g.loc[g["klass"] == "COAL", "fuel"] = "coal"
    burns_oil = g["oil_mmbtu"].fillna(0) > 1000
    burns_gas = g["gas_mmbtu"].fillna(0) > 1000
    g["dual"] = (((g["fuel"] == "gas") & burns_oil) | ((g["fuel"] == "oil") & burns_gas)).astype(int)

    rows = []

    def add(name, zone, tech, fuel, dual, mw_total, count, hr_avg, mw_summer=None):
        key = (tech, int(dual) if (tech, int(dual)) in DEFAULTS else 0)
        pmin, vom, st_mw, mu, md, ramp, efor, oilh = DEFAULTS[key]
        lo, hi = HR_BAND[tech]
        hr = HR_DEFAULT[tech] if not np.isfinite(hr_avg or np.nan) else hr_avg / (1.05 if tech == "CC" else 1.03)
        pmax = mw_total / count
        oil_inv = oilh if (fuel == "oil" or dual) else 0
        rows.append(dict(name=name, zone=zone, tech=tech, fuel=fuel, dual=int(dual), count=int(count),
                         pmax=round(pmax, 1), pmin_frac=pmin, hr_fl=round(float(np.clip(hr, lo, hi)), 2),
                         vom=vom, start_cost=round(st_mw * pmax, -2), min_up=mu, min_down=md,
                         ramp_frac=ramp, efor=efor, oil_inv_hours=oil_inv,
                         summer_mult=round(float(np.clip((mw_summer or mw_total) / mw_total, 0.7, 1.0)), 3)))

    # nuclear: generator by generator
    for _, r in g[g["klass"] == "NUC"].iterrows():
        nm = r["plantName"] if r["plantName"] != "Millstone" else f"Millstone {r['generatorid']}"
        add(nm, r["zone"], "NUC", "uranium", 0, r["mw"], 1, 10.4 * 1.03, r["mw_summer"])

    # combined cycles and steam: plant by plant when large, else clustered by zone
    for tech in ("CC", "ST"):
        sub = g[g["klass"] == tech]
        by_plant = sub.groupby(["plantid", "plantName", "zone"]).agg(
            mw=("mw", "sum"), mw_summer=("mw_summer", "sum"), dual=("dual", "max"), fuel=("fuel", lambda s: s.mode().iat[0]),
            hr=("hr_avg", "first"),
            gts=("prime_mover_code", lambda s: int(s.isin(["CT", "CS", "ST"]).sum()))).reset_index()
        big = by_plant[by_plant["mw"] >= PLANT_SIZE_MIN]
        for _, p in big.iterrows():
            count = max(1, p["gts"]) if tech == "CC" else max(1, int(round(p["mw"] / 450)))
            add(p["plantName"], p["zone"], tech, p["fuel"], p["dual"], p["mw"], count, p["hr"], p["mw_summer"])
        small = by_plant[by_plant["mw"] < PLANT_SIZE_MIN]
        for (zone, fuel), s in small.groupby(["zone", "fuel"]):
            mw = s["mw"].sum()
            if mw < 5:
                continue
            hr = np.average(s["hr"].fillna(HR_DEFAULT[tech] * 1.05), weights=s["mw"])
            add(f"{zone} small {tech} {fuel}", zone, tech, fuel, int((s["dual"] * s["mw"]).sum() > mw / 2),
                mw, max(1, int(round(mw / 60))), hr, s["mw_summer"].sum())

    # peakers, biomass/refuse, coal: clustered by zone and fuel
    for tech, unit_mw in (("CT", 75.0), ("BIO", 60.0), ("COAL", 110.0)):
        sub = g[g["klass"] == tech]
        for (zone, fuel), s in sub.groupby(["zone", "fuel"]):
            mw = s["mw"].sum()
            if mw < 5:
                continue
            w = s["mw"].where(s["hr_avg"].notna(), 0)
            hr = np.average(s["hr_avg"].fillna(0), weights=w) if w.sum() > 0 else np.nan
            dual = int((s["dual"] * s["mw"]).sum() > mw / 2)
            label = {"CT": "peakers", "BIO": "biomass/refuse", "COAL": "coal"}[tech]
            add(f"{zone} {label} {fuel}" if tech != "BIO" else f"{zone} {label}", zone, tech, fuel, dual,
                mw, max(1, int(round(mw / unit_mw))), hr, s["mw_summer"].sum())

    fleet = pd.DataFrame(rows).sort_values(["tech", "zone", "name"]).reset_index(drop=True)

    # renewables, hydro and storage from the same inventory
    ren = []
    for (zone, typ), s in g.assign(typ=g["technology"].map({
            "Onshore Wind Turbine": "wind_on", "Offshore Wind Turbine": "wind_off",
            "Conventional Hydroelectric": "hydro"})).dropna(subset=["typ"]).groupby(["zone", "typ"]):
        if typ == "wind_off":
            for p, sp in s.groupby("plantName"):
                ren.append(dict(name=p, zone=zone, type=typ, mw=round(sp["mw"].sum(), 1)))
        else:
            ren.append(dict(name=f"{typ.replace('_on', '').title()} {zone}", zone=zone, type=typ,
                            mw=round(s["mw"].sum(), 1)))
    sol = g[g["technology"] == "Solar Photovoltaic"].groupby("zone")["mw"].sum()
    for zone, mw in sol.items():
        ren.append(dict(name=f"Solar {zone}", zone=zone, type="solar", mw=round(mw, 1)))
    # under construction in EIA-860M, in service in the 2027 study year (dropped in the backcast)
    for name, zone, typ, mw in PLANNED:
        if name not in {r["name"] for r in ren}:
            ren.append(dict(name=name, zone=zone, type=typ, mw=mw))
    ren = pd.DataFrame(ren)
    sto = []
    for p, s in g[g["technology"] == "Hydroelectric Pumped Storage"].groupby(["plantName", "zone"]):
        hours = {"Northfield Mountain": 7.3, "Bear Swamp": 6.0}.get(p[0], 6.0)
        mw = s["mw"].sum()
        sto.append(dict(name=p[0], zone=p[1], mw=round(mw, 1), mwh=round(mw * hours, 0), rte=0.75))
    for zone, mw in g[g["technology"] == "Batteries"].groupby("zone")["mw"].sum().items():
        if mw >= 5:
            sto.append(dict(name=f"Batteries {zone}", zone=zone, mw=round(mw, 1), mwh=round(2 * mw, 0), rte=0.86))
    sto = pd.DataFrame(sto)
    return dict(fleet=fleet, ren=ren, sto=sto, gen=g)


def audit(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    a = (old["pmax"] * old["count"]).groupby([old["tech"], old["zone"]]).sum().rename("old_mw")
    b = (new["pmax"] * new["count"]).groupby([new["tech"], new["zone"]]).sum().rename("eia860m_mw")
    out = pd.concat([a, b], axis=1).fillna(0).round(0)
    out["change_mw"] = out["eia860m_mw"] - out["old_mw"]
    return out.reset_index()


if __name__ == "__main__":
    import subprocess
    try:   # audit against the original hand-built fleet (first committed version of fleet.csv)
        first = subprocess.run(["git", "rev-list", "--max-parents=0", "HEAD"], capture_output=True, text=True,
                               cwd=DATA.parent).stdout.split()[0]
        old = pd.read_csv(__import__("io").StringIO(subprocess.run(
            ["git", "show", f"{first}:data/fleet.csv"], capture_output=True, text=True, cwd=DATA.parent).stdout))
    except Exception:
        old = pd.read_csv(DATA / "fleet.csv")
    B = build()
    aud = audit(old, B["fleet"])
    aud.to_csv(DATA / "fleet_audit.csv", index=False)
    print(aud.groupby("tech")[["old_mw", "eia860m_mw", "change_mw"]].sum())
    B["fleet"].to_csv(DATA / "fleet.csv", index=False)
    B["ren"].to_csv(DATA / "renewables.csv", index=False)
    B["sto"].to_csv(DATA / "storage.csv", index=False)
    print(B["fleet"].to_string())
    print(B["ren"].to_string())
    print(B["sto"].to_string())
