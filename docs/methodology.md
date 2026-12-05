# Methodology

## 1. What the model is

A chronological **production cost model (PCM)** for ISO New England, co-optimized with the
**New England natural gas system**, written from first principles in Python and solved with the
open-source HiGHS MIP solver. It reproduces the core simulation logic of commercial tools such as
PLEXOS, PROMOD and AURORA, and adds an explicit gas-electric interdependency layer comparable to
PLEXOS integrated gas-electric or Encompass-style fuel modeling.

It simulates 8,760 hours as 365 rolling daily steps. Each step optimizes **36 hours** (24 committed
hours + 12-hour look-ahead), carries unit status, ramp state, storage state of charge and oil
inventory into the next day, and reports only the committed 24 hours. That mirrors the standard
"step size / look-ahead" setting in PLEXOS ST Schedule and PROMOD's daily commitment.

## 2. PLEXOS / PROMOD crosswalk

| Concept | PLEXOS / PROMOD | This model |
|---|---|---|
| Chronological simulation | ST Schedule, step = 1 day, look-ahead | 365 daily MIP steps, 24 h + 12 h look-ahead |
| Unit commitment | MIP with integer units (Units, Min Up/Down, Start Cost) | Clustered integer commitment per unit group (0..N online) |
| Heat-rate curves | Heat Rate Base + Heat Rate Incr | No-load fuel + incremental heat rate |
| Dual fuel | Fuel transition / multiple Fuels per Generator | Separate gas and oil modes with own commitment, oil derate |
| Fuel constraints | Fuel Offtake Max, Fuel Storage | Daily oil inventory with refill rate |
| Gas network | Gas Node, Gas Pipeline, Gas Demand, Gas Field | Daily gas node: firm LDC demand + power burn vs. stepwise supply stack |
| Gas price | Input or Gas Node shadow price (integrated) | Gas-balance shadow price (endogenous) |
| Transmission | Zonal pipeline / Interface constraints, Loss Allocation | Zonal transport with ISO-NE interface limits and piecewise quadratic losses |
| Prices | LP re-solve with integers fixed | Same: MIP, then LP with commitment fixed for duals |
| Reserves | Reserve class with Min Provision, VoRS | 30-min operating reserve with $1,000 RCPF-style shortage |
| Storage | Storage / Battery objects | Pumped hydro and batteries with SoC and round-trip losses |
| Hydro | Max Energy Month / Day | Monthly CF-based energy budget with minimum flow |
| Interchange | Purchasers / Physical contracts | Quebec, New Brunswick fixed/gas-linked offers; NYISO bidirectional |
| Forced outages | Monte Carlo outage patterns (FOR, Mean Time to Repair) | Two-state Markov draws per unit, with historical weather years |
| Weather / load | Historical load and weather profiles | ERA5 weather 2005-2025; load model fitted to EIA-930 demand |

## 3. Formulation (one horizon)

**Sets.** Zones z, hours t, unit groups g with N_g identical units, fuel modes m in {gas, oil},
gas days k, supply tranches j, transmission links l, interfaces i.

**Objective.** Minimize

  Sum_j price_jk * y_jk (gas purchases at the citygate)
+ Sum oil fuel * (oil price + CO2 price * 0.0805)
+ Sum gas fuel * CO2 price * 0.0585
+ VOM * generation + start cost * starts
+ import offers - export bids
+ 5,000 * unserved energy + 1,000 * reserve shortfall

**Unit constraints** (per g, t)

* Sum_m u_gmt <= N_g; u integer
* Sum_m u_gmt - Sum_m u_gm,t-1 = s_gt - sd_gt (start-ups / shut-downs)
* Pmin_g * u_gmt <= p_gmt <= Pmax_gm * u_gmt
* Sum_m p_gmt + r_gt <= Sum_m Pmax_gm u_gmt (energy + reserve headroom)
* Ramp: |Delta P| <= ramp_g * u + Pmax * (start-ups or shut-downs)
* Min up: Sum over last MU hours of s <= u; min down: Sum over last MD hours of sd <= N - u
* Fuel_gmt = no-load_g * u_gmt + IHR_g * p_gmt
* Oil inventory: Sum_t Fuel_g,oil,t <= inventory_g (day 1), plus refill for look-ahead

**Gas node** (per gas day k)

  Sum_j y_jk  >=  LDC_k + Sum_{g,t in k} Fuel_g,gas,t,  with 0 <= y_jk <= Cap_j

The supply stack prices pipeline capacity in utilization bands (Henry Hub + basis of
$0.45 -> $21/MMBtu as the pipes approach 100%), then LNG send-out (global-LNG linked), then LDC
on-system peak-shaving. LDC demand is inelastic (firm customers have priority), so on cold days
power generators are the marginal gas buyers - the defining feature of New England winter markets.
The dual of this constraint is the **daily citygate gas price**.

**Network, balance, reserves**

* Zonal balance: generation + storage discharge - charge + imports - exports + inflows - outflows
  + unserved - dump = load (net of behind-the-meter PV). Dual = **zonal LMP**.
* Link limits and interface limits (North-South, Boston Import, SEMA/RI Export, CT Import).
* Sum of online headroom (30-min ramp-limited), offline quick-start CTs and storage >= 2,300 MW.

**Transmission losses.** Each link's flow is split into forward and reverse parts, each in three
equal segments. Losses are quadratic in flow (loss = a x f^2 / limit, where `a` is the loss share
at the limit, `loss_at_limit` in `data/transmission.csv`), linearized piecewise; half of each
link's loss is charged to each end, so zonal LMPs carry a marginal-loss component the way ISO-NE's
do. A $0.01/MWh charge on flow rules out loops that only burn losses.

**Commitment.** Combined cycles, steam units and nuclear are committed with integers. Quick-start
peakers and groups under 50 MW are committed continuously (the usual linearization), which keeps
each daily MIP to a few seconds.

**Hot weather.** From June to September each group's capacity is cut to its EIA-860M net summer
capacity (combined cycles lose about 9%, peakers about 16%).

## 4. Inputs

* **Fleet (`python -m negem.fleet_build`):** every generator in the ISO-NE balancing area that
  EIA-860M lists as operating or standby, at net winter capacity. Massachusetts counties are
  mapped to NEMA, SEMA and WCMA. Combined cycles and steam plants of 100 MW or more are modeled
  plant by plant; smaller ones and all peakers are clustered by zone and fuel. Heat rates come
  from EIA-923 2025 fuel burned for electricity / net generation per plant, converted to a
  full-load heat rate; plants that burned both gas and oil in 2024-25 are dual-fuel. Operating
  parameters (minimum load, start cost per MW, minimum up/down, ramp, EFOR) are technology
  defaults. `data/fleet_audit.csv` compares the result with the earlier hand-built fleet: the
  rebuild added about 3.2 GW of combined cycles (ANP Bellingham, Bellingham Cogen, Bridgeport
  Energy, Masspower, Dighton, Pittsfield and others) and 0.9 GW of oil and gas steam (New Haven
  Harbor, Newington). Revolution Wind (704 MW, under construction in EIA-860M) is added for 2027.
* **Weather (`python -m negem.history weather`):** ERA5 reanalysis via the Open-Meteo archive,
  hourly 2005-2025: temperature for eight cities weighted by zone load share, mean solar
  radiation, and 100 m wind speed at an onshore (western Maine) and an offshore (southern New
  England lease area) site. The scenarios use the year with the median heating degree days
  (2011), laid onto the 2027 calendar, the same for every scenario.
* **Load (`python -m negem.loadmodel`):** an ordinary least-squares model of EIA-930 ISO-NE hourly
  demand (net of behind-the-meter solar, like ISO-NE's net energy for load) on hourly
  temperature hinges by time of day, the previous 24 h mean temperature, solar radiation by
  hour, hour x day type (weekday, Saturday, Sunday/holiday), month and a trend. Fitted on
  2022-2024 and tested on 2025: 4.8% hourly MAPE, 3.8% daily-peak MAPE, -0.4% energy bias.
  The final model is refitted on 2022-2025. `heat_elec_mult` scales the heating part of the load
  (prediction minus prediction with temperatures floored at 60 F).
* **Wind and solar:** the same turbine power curves and radiation scaling as the live model.
  Only about a third of EIA-860M solar is metered by ISO-NE as generation (the rest is on
  distribution systems and nets out of load), so solar is scaled to EIA-930's 2025 solar output;
  hydro energy budgets are scaled to EIA-930's 2025 hydro output.
* **Gas:** LDC demand = 0.62 + 0.050 x HDD (Bcf/d), the slope calibrated to the IMM's winter 2025 gas price; 3.45 Bcf/d firm pipeline, 0.70 Bcf/d LNG,
  1.1 Bcf/d LDC peak-shaving. The first pipeline band sits $0.35 below Henry Hub, since Algonquin
  has traded at a discount outside winter with Appalachian supply.
* **Imports:** New York offers and bids carry the RGGI CO2 cost of a New York gas unit.

## 5. 2025 backcast and how it is scored

The backcast runs on 2025's actual weather, actual EIA-930 hourly load, and actual daily Henry Hub
spot and New York Harbor ULSD prices (EIA). `python -m negem.backcast` then compares it with:

* ISO-NE day-ahead LMPs for every hour of 2025, Internal Hub and the eight load zones;
* ISO-NE generation by fuel (EIA-930);
* New England gas prices by season from the IMM's 2025 Quarterly Markets Reports (Winter $13.58,
  Spring $3.40, Summer $3.29, Fall $3.07/MMBtu; annual $6.27). No free daily citygate series
  exists (EIA's republished ICE gas files stop in 2017), so gas is scored by season.

Results are in `results/backcast_2025/scorecard.json` and on the app's Overview tab.

## 6. Monte Carlo (`python -m negem.stochastic`)

The deterministic runs treat forced outages as an expected derate. The Monte Carlo instead lets
every unit fail and be repaired at random, as a two-state Markov chain whose long-run unavailable
share equals its EFOR, with a mean time to repair by technology (nuclear 168 h, steam 72 h,
combined cycle 48 h, peaker 24 h). Each draw also uses a different historical weather year
(2005-2025) with load from the fitted load model. The January-March window is run once per
weather year and summarized as P10 / median / P90, with loss-of-load hours, unserved energy,
reserve shortage hours and the lowest oil inventory.

## 7. Unit net revenues

`results/*/unit_margins.csv` reports, per unit and in $/kW-yr: the energy margin (revenue at zonal
LMPs minus fuel, CO2 and VOM), reserve revenue (reserves held x the reserve shadow price) and
capacity revenue (Forward Capacity Auction clearing price x an approximate obligation of
Pmax x (1 - EFOR)). Calendar-year capacity prices blend the two commitment periods: 2025 uses
FCA 15 ($2.611/kW-month) and FCA 16 ($2.591); 2027 uses FCA 17 ($2.590) and FCA 18 ($3.580).

## 8. Remaining limitations

* **Zonal, not nodal.** The eight zones now carry losses, and ISO-NE's interface limits stand in
  for contingency-constrained transfers, but a nodal DC-OPF needs ISO-NE's network model, which
  is Critical Energy Infrastructure Information and not public.
* **Cost-based offers.** Units offer at fuel + CO2 + VOM; real offers add markups, intraday gas
  premiums and opportunity costs, and since March 2025 the day-ahead market also clears ancillary
  services. The backcast shows the result: off-peak and median hours match closely, but evening
  peaks and the coldest months are priced too low (see the scorecard).
* **Gas price scored by season only**, because no free daily citygate price is published.
* **Operating parameters are technology defaults**, not unit-specific bids; capacity obligations
  are approximated from Pmax and EFOR rather than actual capacity supply obligations.
