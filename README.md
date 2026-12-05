# New England Gas-Electric Production Cost Model

**A chronological unit-commitment and economic-dispatch model of ISO New England, co-optimized with the New England natural gas system.**
Built from first principles in Python with the open-source HiGHS MIP solver to reproduce the simulation logic of commercial power-market tools such as **PLEXOS, PROMOD and AURORA**, with an integrated gas layer in the spirit of PLEXOS gas-electric co-optimization.

*Author: Cathy Kam* · **[Live app](https://cathykam2006.github.io/ne-gas-power-pcm/)** · [Streamlit version](https://ne-gas-power-pcm.streamlit.app)

---

## Why this model

New England's power prices are set by natural gas, and in winter the gas price is set by
**pipeline scarcity**: firm heating (LDC) customers fill the interstate pipes first, and
generators bid for what is left, switch to oil, or rely on LNG. Most power models treat gas as an
exogenous price. This model makes the citygate gas price **endogenous**, so the same optimization
that commits and dispatches the fleet also clears the gas market each day.

## What it does

* **365-day rolling-horizon simulation**: each day is a 36-hour MIP (24 h committed + 12 h look-ahead), with unit status, ramp state, storage state of charge and oil inventory carried forward.
* **Fleet from EIA-860M and EIA-923**: every operating ISO-NE generator, combined cycles and steam plants modeled plant by plant, peakers clustered by zone and fuel; heat rates from 2025 fuel use; summer derates from EIA-860M summer capacity.
* **Unit commitment**: integer commitment for combined cycles, steam and nuclear, start costs, min up/down, ramp limits and no-load + incremental heat-rate curves.
* **Dual-fuel operation**: gas or oil mode per hour, oil derate, on-site oil inventory with refill.
* **Integrated gas market**: daily gas balance (firm LDC demand + power burn) against a stepwise Algonquin-citygate supply stack: pipeline basis bands, LNG send-out, LDC peak-shaving. The shadow price is the daily citygate gas price.
* **8 ISO-NE load zones** with transmission limits, piecewise-linear **transmission losses** (zonal LMPs carry a loss component), and the North-South, Boston Import, SEMA/RI Export and CT Import interfaces.
* **Real weather and load**: 21 historical weather years (ERA5, 2005-2025) and a load model fitted to ISO-NE hourly demand.
* **Monte Carlo**: random forced outages (two-state Markov per unit) across historical weather years.
* **Market prices** from an LP re-solve with commitment fixed (standard PCM practice), with **fast-start pricing** for quick-start peakers as ISO-NE does.
* **Unit net revenues**: energy margin, reserve revenue and Forward Capacity Auction revenue.
* 30-minute operating reserves with an RCPF-style shortage price; pumped hydro, batteries, hydro energy budgets; Quebec, New Brunswick and New York interchange.

See [docs/methodology.md](docs/methodology.md) for the full formulation and a **PLEXOS/PROMOD crosswalk**.

## 2025 backcast, scored hour by hour

The backcast runs on 2025's **actual** weather, ISO-NE hourly load (EIA-930) and daily Henry Hub and
heating-oil prices (EIA), then `python -m negem.backcast` compares it with what happened.

| Metric | Model | Actual | Source |
|---|--:|--:|---|
| Internal Hub price, simple average ($/MWh) | 59.80 | 67.86 | ISO-NE day-ahead LMPs, all 8,759 hours |
| Internal Hub price, load-weighted ($/MWh) | 63.92 | 75.10 | same |
| Hourly error (MAE / bias, $/MWh) | 17.6 / -8.1 | | |
| Correlation with ISO-NE, hourly / daily | 0.80 / 0.87 | | |
| New England gas price ($/MMBtu) | 6.54 | 6.27 | ISO-NE IMM 2025 |
| Gas: winter / spring / summer / fall | 14.68 / 4.40 / 3.20 / 4.11 | 13.58 / 3.40 / 3.29 / 3.07 | IMM quarterly reports |
| Natural gas generation (TWh) | 59.8 | 60.1 | EIA-930 |
| Nuclear generation (TWh) | 26.3 | 27.5 | EIA-930 |
| Oil generation (TWh) | 0.3 | 1.2 | EIA-930 |
| Wind generation (TWh) | 5.2 | 4.5 | EIA-930 |
| Net imports (TWh) | 11.8 | 10.3 | EIA-930 |

**What it shows.** Gas burn, imports and the seasonal gas price track 2025 closely, and off-peak and
median prices match (median hub price within $1/MWh). The model prices **evening peaks and the
coldest and hottest weeks too low**, which pulls the annual average about
$8/MWh below ISO-NE. That is the expected gap for a cost-based model: real offers
carry markups and intraday gas premiums, and since March 2025 ISO-NE's day-ahead market also clears
ancillary services. Oil generation is underestimated for the same reason. IMM winter covers
Dec 2024-Feb 2025; the model's covers Jan-Feb 2025.

*An earlier version of this README compared the model's load-weighted price with ISO-NE's simple
average on a synthetic weather year; the table above replaces that comparison.*

## Scenario results (2027 study year, same weather year in every case)

All 2027 cases use the median-heating-degree-day weather year (2011) on the 2027 calendar, so
differences come from the scenario lever alone.

| Scenario | Load-wtd LMP ($/MWh) | Avg gas ($/MMBtu) | Winter gas | Energy cost ($B) | CO2 (Mt) | Oil gen (GWh) | Lowest oil inventory | Cold-week LMP | Cold-week oil share |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 2025 backcast (calibration) | 63.92 | 6.54 | 14.60 | 7.37 | 24.66 | 344 | 89% | – | – |
| **2027 Base** | 63.73 | 6.41 | 12.73 | 7.59 | 23.40 | 616 | 83% | 158.7 | 8.1% |
| Arctic cold snap | 64.54 | 6.49 | 13.08 | 7.70 | 23.55 | 760 | 82% | 185.5 | 10.9% |
| Cold snap + LNG import loss | 67.25 | 6.85 | 14.45 | 8.03 | 23.74 | 1,740 | 67% | 202.4 | 16.3% |
| Offshore wind + storage build | 59.99 | 6.00 | 11.77 | 7.14 | 20.76 | 480 | 87% | 173.8 | 6.9% |
| Pipeline +0.5 Bcf/d | 55.47 | 5.47 | 10.35 | 6.60 | 24.63 | 150 | 94% | 132.9 | 3.1% |
| High carbon price | 74.49 | 6.33 | 12.83 | 8.87 | 21.80 | 611 | 84% | 174.6 | 7.6% |

"Cold week" = Jan 20-28, the window of the arctic event. Energy cost = sum of zonal LMP x load. The
backcast row runs on 2025 actuals and is not comparable with the 2027 rows.

## Key findings

1. **The binding constraint is the gas pipe, not the wires.** The electric interfaces do not bind in any 2027 case; on cold days firm LDC demand fills the pipelines and power generators become the marginal gas buyer.
2. **A 9-day arctic outbreak raises that week's energy cost by 26%** ($0.74B vs $0.58B, in a week that is already cold in the base weather year), with LMPs near $186/MWh and oil at 11% of generation.
3. **Losing LNG send-out moves price modestly but more than doubles oil burn.** Annual oil generation rises 129% and the fleet's lowest oil inventory falls to 67%: a fuel-security risk more than a price signal.
4. **Gas infrastructure and offshore wind both cut costs, through different channels.** +0.5 Bcf/d of pipeline lowers the load-weighted LMP by $8.26/MWh, mainly by flattening the winter basis; 2.4 GW of offshore wind with 1 GW of storage lowers it by $3.74/MWh and cuts CO2 by 11%.
5. **Capacity payments are most of a typical gas plant's net revenue.** The median combined cycle earns about $10/kW-yr of energy margin against about $36/kW-yr from the capacity market; the most efficient units earn $60-75/kW-yr of energy margin, peakers close to zero (`results/*/unit_margins.csv`).

## Uncertainty: Monte Carlo over outages and weather

`python -m negem.stochastic` re-runs January-March 11 times per scenario, each on a different
historical weather year (2005, 2007, 2009, 2011, 2013, 2015, 2017, 2019, 2021, 2023, 2025), with every unit failing and being repaired at
random (two-state Markov chain with its EFOR and a mean repair time by technology) instead of an
expected derate. P10 / median / P90:

| January-March | 2027 Base | Cold snap + LNG loss |
|:--|--:|--:|
| Load-weighted LMP ($/MWh) | 87.9 / 100.0 / 108.7 | 101.9 / 114.8 / 124.7 |
| Oil generation (GWh) | 152.3 / 375.2 / 779.8 | 932.5 / 1,269.7 / 1,801.9 |
| Lowest oil inventory (% full) | 83.2 / 87.9 / 93.8 | 70.1 / 71.9 / 77.1 |
| Highest daily gas price ($/MMBtu) | 21.5 / 21.5 / 21.5 | 27.2 / 34.8 / 35.5 |
| Reserve shortage hours | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| Unserved energy (MWh) | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |

Draws with any unserved energy: 0% (base), 0% (cold snap + LNG loss).

## Live mode: the model on real data, refreshed daily

Every morning a GitHub Actions job (`.github/workflows/live-daily.yml`) pulls real data, re-solves the
model for the **past 7 days** and the **next 7 days**, and commits the results that the app's
**Live (real data)** tab shows.

| Source | What it supplies | Key |
|---|---|---|
| [Open-Meteo](https://open-meteo.com/) | Hourly temperature, solar radiation and 100 m wind speed for 8 New England cities and 2 wind sites, actual (31 days) and forecast (10 days) | none |
| [EIA-930](https://www.eia.gov/electricity/gridmonitor/) via the EIA API | ISO-NE hourly demand, EIA's demand forecast, generation by fuel | `EIA_API_KEY` |
| [ISO-NE ISO Express](https://www.iso-ne.com/isoexpress/) | Day-ahead hourly LMPs for the Internal Hub and the 8 load zones | none |
| NYMEX via Yahoo Finance | Henry Hub front month and the next 12 monthly contracts | none |
| EIA API | Daily Henry Hub spot and New York Harbor ULSD spot (oil-unit fuel cost) | `EIA_API_KEY` |

How the inputs are used (`src/negem/live.py`): temperature is weighted by zone load share and drives
load, LDC gas demand and the gas supply curve; past hours use actual ISO-NE demand, future hours use
the model's temperature-driven load scaled to the last 30 days of actual demand; wind and solar
capacity factors come from the forecast wind speeds and solar radiation; Henry Hub is the EIA spot
price for past days and the NYMEX front month for future days.

Each run is scored against ISO-NE's published day-ahead Internal Hub price, and its day-ahead
forecasts are saved to `results/live/track_record.csv` and scored as the actual prices are posted,
building an out-of-sample record. Every source is fetched independently; one outage keeps the previous
data and is flagged on the Live tab instead of stopping the run.

```bash
export EIA_API_KEY=...                  # optional locally; set as a repository secret for the daily job
PYTHONPATH=src python -m negem.live_data
PYTHONPATH=src python -m negem.live
```

## Interactive app

`streamlit run app.py` opens an explorer with nine tabs (also on [GitHub Pages](https://cathykam2006.github.io/ne-gas-power-pcm/), no sleep):

* **Overview**: headline results, key findings and the 2025 backcast scorecard
* **Live (real data)**: the model re-solved each morning on real weather, load and prices; model vs. ISO-NE day-ahead prices, a 7-day forecast, and the day-ahead track record
* **Scenarios**: any metric across scenarios, generation mix, change vs. base, downloadable results
* **Cold snap**: hourly dispatch stack, LMP and gas price, and the daily gas balance for any window
* **Prices & network**: monthly prices, price duration curves, zonal LMPs, interface congestion and flows
* **Asset economics**: unit net revenues (energy, reserves, capacity) and how each scenario moves a given plant
* **Run a scenario**: set Henry Hub, oil, CO2, pipeline and LNG capacity, offshore wind, storage, load growth and Quebec imports, then re-solve the model live for a 1-10 day window and compare it with the base
* **Uncertainty**: Monte Carlo distributions over weather years and forced outages
* **Methodology**: the full formulation, PLEXOS/PROMOD crosswalk and fleet audit

## Repository layout

```
data/            fleet (from EIA-860M), renewables, storage, zones, transmission (with losses), interfaces, imports
data/history/    weather years, ISO-NE load, 2025 prices and generation, EIA-860M/923, fitted load model
scenarios/       one YAML per scenario: levers only, everything else inherits the base
src/negem/
  inputs.py      weather years, load, renewables, hydro, gas supply stack
  loadmodel.py   hourly load model fitted to ISO-NE demand
  fleet_build.py fleet from EIA-860M / EIA-923, with an audit against the earlier fleet
  history.py     historical data connectors (Open-Meteo archive, EIA, ISO-NE)
  lp.py          sparse MIP/LP builder on SciPy-HiGHS; MIP then LP pricing with fast-start relaxation
  model.py       36-hour SCUC/ED + losses + gas-balance formulation
  simulate.py    rolling-horizon driver and state carry-over
  stochastic.py  Monte Carlo: forced-outage draws x weather years
  backcast.py    scores the 2025 backcast against ISO-NE, EIA-930 and IMM data
  report.py      KPIs, event-window metrics, unit net revenues, figures
  live_data.py   connectors: Open-Meteo, EIA-930, ISO-NE day-ahead LMPs, NYMEX, EIA spot prices
  live.py        live run: past 7 + next 7 days on real inputs, scoring and track record
data/live/       daily-refreshed real data (written by the live job)
results/         hourly, daily and unit-level outputs per scenario; summary.csv; monte_carlo/
figures/         publication charts
app.py           Streamlit explorer
tests/           energy balance, losses, prices, flow limits, outage draws
```

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m negem.history        # historical inputs (needs EIA_API_KEY; also a GitHub Action)
PYTHONPATH=src python -m negem.fleet_build    # fleet from EIA-860M / EIA-923
PYTHONPATH=src python -m negem.loadmodel      # fit and test the load model
python run_scenarios.py                       # all scenarios (~9 min each)
PYTHONPATH=src python -m negem.backcast       # score the 2025 backcast
PYTHONPATH=src python -m negem.stochastic base_2027 cold_snap_lng_loss --draws 11
PYTHONPATH=src python -m negem.report         # summary table + figures
pytest -q
streamlit run app.py
```

Add a scenario by dropping a YAML file in `scenarios/` that overrides any field of `Scenario`
in `src/negem/inputs.py` (gas strip, carbon price, pipeline/LNG capacity, offshore wind, retirements,
load growth, hydrology, weather year).

## Limitations

Addressed in this version: the fleet is now built from EIA-860M and EIA-923; the scenarios run on
real historical weather and a load model fitted to ISO-NE demand; the 2025 backcast runs on actual
inputs and is scored hour by hour, with the gas price scored against the IMM's seasonal averages;
transmission losses are modeled; forced outages and weather are sampled by Monte Carlo; and unit
economics include reserve and capacity revenue. What remains:

* **Zonal, not nodal.** A nodal DC-OPF needs ISO-NE's network model, which is Critical Energy
  Infrastructure Information and not public; interface limits stand in for contingency constraints.
* **Cost-based offers** price evening peaks and extreme weeks too low (see the backcast).
* **No free daily citygate price**, so the gas price is scored by season, and not in live mode.
* **Operating parameters are technology defaults**; capacity obligations are approximated from Pmax and EFOR.

