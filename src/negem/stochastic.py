"""Monte Carlo: random forced outages and historical weather years.

The deterministic studies treat forced outages as an expected derate (each unit runs at
Pmax x (1 - EFOR)). Here each unit instead fails and is repaired at random, as a two-state
Markov chain with the unit's EFOR and a mean time to repair by technology, and each draw also
takes a different historical weather year (2005-2025, ERA5). Summarizing many draws gives the
spread of prices, fuel use and reliability, not only the expected case.

    python -m negem.stochastic base_2027 --draws 21 --window winter
"""
from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import inputs as I
from . import simulate as S

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "monte_carlo"
ZONES = ["ME", "NH", "VT", "CT", "RI", "SEMA", "WCMA", "NEMA"]
# Mean time to repair, hours, by technology (typical NERC GADS magnitudes; an assumption)
MTTR = {"NUC": 168.0, "CC": 48.0, "CT": 24.0, "ST": 72.0, "BIO": 48.0}
WINDOWS = {"winter": (0, 90), "year": (0, 365)}       # day ranges of the study year


def outage_draws(fleet: pd.DataFrame, hours: int, rng: np.random.Generator) -> dict:
    """Units available each hour (0..N) for every unit group, from a two-state Markov chain.

    Failure rate lam and repair rate mu satisfy lam / (lam + mu) = EFOR, mu = 1 / MTTR, so the
    long-run unavailable share equals EFOR. The first hour starts from the stationary
    distribution."""
    out = {}
    for _, u in fleet.iterrows():
        N, efor = int(u["count"]), float(u["efor"])
        mu = 1.0 / MTTR.get(u["tech"], 48.0)
        lam = mu * efor / max(1 - efor, 1e-9)
        up = rng.random(N) >= efor
        avail = np.empty(hours)
        draws = rng.random((hours, N))
        for t in range(hours):
            fail = up & (draws[t] < lam)
            fix = ~up & (draws[t] < mu)
            up = (up & ~fail) | fix
            avail[t] = up.sum()
        out[u["name"]] = avail
    return out


def prepare_draw(sc: I.Scenario, weather_year: int | None, seed: int) -> dict:
    """Inputs for one Monte Carlo draw: the scenario on a historical weather year (or the
    reference year if None), with explicit random outages in place of the EFOR derate."""
    D = S.prepare(sc, weather_year=weather_year)
    rng = np.random.default_rng(seed)
    fleet = D["st"]["fleet"]
    fleet["pmax_eff"] = fleet["pmax"]                 # outages are now explicit
    D["unit_avail"] = outage_draws(fleet, len(D["w"]), rng)
    return D


def metrics(out: dict, sc_name: str, wy, seed: int) -> dict:
    h, d = out["hourly"], out["daily"]
    L = h[[f"load_{z}" for z in ZONES]].to_numpy()
    P = h[[f"lmp_{z}" for z in ZONES]].to_numpy()
    uns = h[[f"uns_{z}" for z in ZONES]].sum(axis=1)
    return dict(scenario=sc_name, weather_year=wy, seed=seed,
                load_weighted_lmp=round(float((L * P).sum() / L.sum()), 2),
                energy_cost_musd=round(float((L * P).sum() / 1e6), 1),
                peak_load_mw=round(float(L.sum(1).max()), 0),
                avg_gas_price=round(float(d["gas_price"].mean()), 2),
                max_gas_price=round(float(d["gas_price"].max()), 2),
                oil_gen_gwh=round(float(h["gen_Oil"].sum() / 1e3), 1),
                min_oil_inventory_pct=round(float(100 * d["oil_inventory_pct"].min()), 1),
                co2_mtons=round(float(h["co2_tons"].sum() / 1e6), 3),
                unserved_mwh=round(float(uns.sum()), 1),
                loss_of_load_hours=int((uns > 1).sum()),
                reserve_short_hours=int((h["res_short"] > 1).sum()),
                hours_lmp_over_200=int((P.max(axis=1) > 200).sum()))


def _one(args):
    path, wy, seed, d0, nd = args
    sc = I.Scenario.from_yaml(path)
    D = prepare_draw(sc, wy, seed)
    out = S.run(sc, days=nd, start_day=d0, verbose=False, D=D)
    return metrics(out, sc.name, wy, seed)


def run_mc(names: list[str], draws: int, window: str, workers: int = 2, base_seed: int = 11) -> pd.DataFrame:
    years = I.weather_years()
    d0, d1 = WINDOWS[window]
    files = {I.Scenario.from_yaml(f).name: f for f in sorted((ROOT / "scenarios").glob("*.yaml"))}
    # fewer draws than weather years: spread them evenly over the record
    pick = ([years[int(round(i))] for i in np.linspace(0, len(years) - 1, draws)] if years and draws < len(years)
            else [years[k % len(years)] for k in range(draws)] if years else [None] * draws)
    jobs = []
    for nm in names:
        for k in range(draws):
            wy = pick[k]
            jobs.append((files[nm], wy, base_seed + k, d0, d1 - d0))
    rows, t0 = [], time.time()
    with Pool(workers) as pool:
        for r in pool.imap_unordered(_one, jobs):
            rows.append(r)
            print(f"  {r['scenario']} wy={r['weather_year']} seed={r['seed']}: LMP {r['load_weighted_lmp']}, "
                  f"oil {r['oil_gen_gwh']} GWh, unserved {r['unserved_mwh']} MWh  ({time.time()-t0:.0f}s)",
                  flush=True)
    df = pd.DataFrame(rows).sort_values(["scenario", "weather_year", "seed"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"draws_{window}.csv", index=False)
    summarize(df, window)
    return df


def summarize(df: pd.DataFrame, window: str) -> pd.DataFrame:
    num = [c for c in df.columns if c not in ("scenario", "weather_year", "seed")]
    q = df.groupby("scenario")[num].quantile([0.1, 0.5, 0.9]).unstack()
    q.columns = [f"{a}_p{int(b*100)}" for a, b in q.columns]
    m = df.groupby("scenario")[num].mean().add_suffix("_mean")
    s = pd.concat([m, q], axis=1).round(2)
    s["draws"] = df.groupby("scenario").size()
    s["share_draws_with_shortfall"] = df.groupby("scenario")["unserved_mwh"].apply(lambda x: (x > 1).mean()).round(3)
    s.reset_index().to_csv(OUT / f"summary_{window}.csv", index=False)
    (OUT / f"meta_{window}.json").write_text(json.dumps(
        {"window_days": WINDOWS[window], "mttr_hours": MTTR,
         "weather_years": sorted(df["weather_year"].dropna().unique().tolist())}, indent=1, default=int))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--draws", type=int, default=21)
    ap.add_argument("--window", choices=list(WINDOWS), default="winter")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run_mc(a.names, a.draws, a.window, a.workers)
