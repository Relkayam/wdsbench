# From demand pattern to pump schedule

Code and data for: Elkayam R. *Demand-Shape-Based Storage Sizing and Peak-Ready Level Control for Pumping
under Time-of-Use Tariffs* (submitted to Water Resources Management).

Repository: https://github.com/Relkayam/[repository-name]   <!-- to be completed -->

## What is in here
* **SGD demand description** – skewed Gaussian decomposition of hourly demand (Elkayam 2026,
  *Water Resources Management* 40:42) and a fitting routine for your own data (`wdsbench/sgd_fit.py`).
* **Closed-form storage requirement** – storage needed to avoid pumping in peak-tariff hours, from the
  SGD parameters (`storage_theory.analytic_peak_volumes`), and the sequent-peak storage S* for stations
  with limited capacity (`storage_theory.sequent_peak`).
* **Peak-Ready Level (PRL) rule** – level control with a time-varying minimum level computed off-line
  from the expected pattern, the tariff and the most efficient pump (`controllers.PeakReadyLevel`).
* **Benchmark** – simple, staged and time-of-use level control (LC, SLC, TLC), PRL, a grid-based DP
  optimum with 15-min decisions (OPT; MILP formulation checked against HiGHS) and rolling-horizon
  optimisation re-planned every 15 min (MPC15), all run through one mass-balance simulator with the same
  level protection. Unmet demand is reported as a failure (volume and hours), never as cost.
* **EPANET check** – co-simulation of the EPANET Net1 network with three parallel pumps through EPyT.

## Apply it to your own system
```
python apply_to_your_system.py --demand my_pattern.csv --column flow ^
       --pumps "500:183,950:385,1400:650" --usable 2000 --season summer --out my_results
```
* `--demand`  CSV/XLSX with 24 hourly demand values (m3/h) of a typical day; `--column` names the column.
* `--pumps`   flow (m3/h) and power (kW) with 1, 2, 3 ... pumps running, as `flow:power` pairs.
* `--usable`  present usable storage (m3) between the minimum and maximum operating levels.
* Tariff: `--season summer|winter|transition` (IEC 2023 calendar) or your own:
  `--peak 17-23 --days 0,1,2,3,4 --price 1.30:0.33` (peak:off-peak price per kWh; day 0 = Sunday).

Outputs in `my_results/`: SGD parameters and fit plot, the storage requirement (closed form and S*),
the PRL curve as a 15-min table for one week (load it into the station controller as the minimum
level), and a cost comparison of staged and TOU level control, PRL and the optimum over a range of storage sizes.
Run without arguments to process an example (pattern P3a).

## Reproduce the paper
```
pip install -r requirements.txt
python run_all.py              # about 1 h on 2 CPU cores (Windows, Linux, macOS)
python run_all.py --from 08    # figures and key numbers only
```
Stages: 00 verification, 01 storage sweep, 02 demand shape, 03 real patterns, 04 pumping capacity,
05 tariff, 06 robustness, 07 EPANET, 08 analysis. Every number quoted in the paper is in
`results/key_numbers.json`. Tests: `python -m pytest tests`.

## Data
* Pumping station: EPANET Net1 (US EPA, public domain) with three parallel pumps (`data/Net1_threepump_SI.inp`).
* Tariff: Israel Electric Corporation time-of-use tariff from 1 April 2023 (high voltage, excl. VAT).
* Real demand patterns: six published patterns as tabulated in Elkayam (2026) (`data/published_patterns.xlsx`).
* SGD function: water-demand-decomposition-sgd (MIT licence, `data/SGD_LICENSE.txt`).
