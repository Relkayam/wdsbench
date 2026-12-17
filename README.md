# Demand-shape-based storage sizing and two level-control rules for pumping

Code and data for: Elkayam R, Gendalman Y. *Demand-Shape-Based Storage Sizing and Two Level-Control
Rules for Pumping under Time-of-Use Tariffs* (submitted to Water Resources Management).

Repository: https://github.com/Relkayam/wdsbench

## What is in here
* **SGD demand description** – skewed Gaussian decomposition of hourly demand (Elkayam 2026,
  *Water Resources Management* 40:42) and a fitting routine for your own data (`wdsbench/sgd_fit.py`).
* **Closed-form storage requirement** – storage needed to avoid pumping in peak-tariff hours, from the
  SGD parameters (`storage_theory.analytic_peak_volumes`), and the sequent-peak storage S* for stations
  with limited capacity (`storage_theory.sequent_peak`).
* **TRI – triangle control with converging thresholds** (`controllers.TriangleControl`), a forecast-free
  rule formalised from the practical rule set of Y. Gendalman. Start and stop levels change within each
  tariff period and converge on the level wanted at its end (full when a peak window opens, low when it
  closes). Pumps are added and removed one at a time with delays, after a check of the measured level
  trend ("consumption sense"); a fast fall of the level adds a pump earlier; each tariff period has its
  own maximum number of pumps, which applies at once when the period begins. It needs the tank level,
  a clock, the lead pump's flow and the mean outflow.
* **PRL – Peak-Ready Level rule** (`controllers.PeakReadyLevel`) – level control with a time-varying
  minimum level (672 values per week) computed off-line from the expected demand pattern, the tariff
  and the most efficient pump. Switching rules keep pump starts low: each start fills the tank, lag
  pumps wait until one pump really cannot keep up, and a peak-hour rescue runs once.
* **Benchmark** – simple level control (`LC`), TRI, PRL, a dynamic-programming optimum with 15-min
  decisions (`OPT`; MILP formulation checked against HiGHS) and rolling-horizon optimisation re-planned
  every 15 min (`MPC15`). TRI and PRL keep the lead pump on for at least 2 h after an off-peak start.
  All methods run through one mass-balance simulator with the same level protection. Unmet demand is
  reported as a failure (volume and hours), never as cost.
* **EPANET** – co-simulation of the EPANET Net1 network with three parallel pumps through EPyT, and two
  stand-alone tools that run TRI or PRL in any EPANET network (`tri_epanet.py`, `prl_epanet.py`), with a
  bundled example network so that they run out of the box.

## Try it on the bundled example network
```
python examples/run_example.py     # baseline, TRI and PRL in one summer week -> examples/output/
python tri_epanet.py               # TRI only
python prl_epanet.py               # PRL only
```
`examples/example_network.inp`: three equal pumps lift water from a source reservoir through a 2 km
rising main into an elevated tank (usable volume about 1,270 m3, about 10 h of mean demand) that
supplies six junctions with a residential daily pattern; its own controls are simple level controls.

## Run TRI or PRL in your own EPANET network
```
python tri_epanet.py --inp my_network.inp --tank T1 --pumps PU1 PU2 PU3 --season summer --out my_tri
python prl_epanet.py --inp my_network.inp --tank T1 --pumps PU1 PU2 PU3 --season summer --out my_prl
```
Each tool runs your network for one week with its own controls, derives the outflow of the tank zone,
measures the pump flows, writes the rule's 672-row table for a PLC (TRI: `tri_thresholds.csv`, start
and stop levels; PRL: `peak_ready_curve.csv`, the minimum level), removes the controls of the selected
pumps and runs the same week with the rule. It prints a comparison (energy, cost, peak-hour energy,
pump starts, lowest level and pressure) and saves a figure.
* Your own tariff: `--tariff-csv tariff.csv` (168 hourly or 672 15-min rows, columns `price`, `peak`).
* No controls of its own in the network: `--baseline-level 0.35 0.97` (start/stop fractions).
* TRI settings: `--start-off`, `--stop-off`, `--start-peak`, `--stop-peak`, `--ramp-factor`,
  `--delay-up`, `--delay-down`, `--crit-rate`, `--max-units-peak` (see `python tri_epanet.py --help`).
* PRL: expected outflow smoothed with an SGD fit (`--sgd`) or given (`--outflow-csv`).
* Assumptions: one tank fed by the selected pumps, pumps switched in the order given, cylindrical tank.

## Apply it to your own system without a network model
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
the PRL curve as a 15-min table for one week, and a cost comparison of simple level control, TRI, PRL
and the optimum over a range of storage sizes. Run without arguments to process an example (pattern P3a).

## Reproduce the paper
```
pip install -r requirements.txt
python run_all.py              # about 2 h on 2 CPU cores (Windows, Linux, macOS)
python run_all.py --from 08    # figures and key numbers only
```
Stages: 00 verification, 01 storage sweep, 02 demand shape, 03 real patterns, 04 pumping capacity,
05 tariff, 06 robustness and settings, 07 EPANET, 08 analysis (figures, key numbers), 09 graphical
abstract, 10 EPANET example (Online Resource 1, Section S5). Figures are written as PNG, PDF and TIFF
(600 dpi, for submission). Every number quoted in the paper is in `results/key_numbers.json`.
Tests: `python -m pytest tests`.

## Repository layout
```
wdsbench/            the library
  system.py          pumping station, tariff (IEC 2023), reservoir, scenario, time grid
  demand.py          SGD demand components, archetypes, random and one-property variants
  sgd_fit.py         fit SGD components to an hourly pattern
  storage_theory.py  closed-form peak-window volume (Eqs. 3-4) and sequent-peak storage (Eq. 5)
  scenarios.py       demand noise, scenario construction, reference costs
  simulator.py       mass-balance simulator with the shared protection layer
  controllers.py     all control methods (LC, TRI, PRL, OPT, MPC) and the MILP formulation
  dp.py              dynamic-programming optimum
  epanet_cosim.py    EPANET co-simulation of the Net1 three-pump network (EPyT)
  epanet_tool.py     shared machinery of tri_epanet.py and prl_epanet.py
  runner.py          method codes and parallel scenario runs
experiments/         one script per stage (see above) plus smoke_fill_levels.py (level checks)
examples/            example EPANET network and run_example.py (outputs in examples/output/)
tests/               unit tests
data/                network, published demand patterns, SGD licence
results/, figures/   outputs of run_all.py (CSV, JSON; PNG, PDF, TIFF)
apply_to_your_system.py, tri_epanet.py, prl_epanet.py   tools for utilities
```

## Data
* Pumping station: EPANET Net1 (US EPA, public domain) with three parallel pumps (`data/Net1_threepump_SI.inp`).
* Example network: written for this repository (`examples/example_network.inp`).
* Tariff: Israel Electric Corporation time-of-use tariff from 1 April 2023 (high voltage, excl. VAT).
* Real demand patterns: six published patterns as tabulated in Elkayam (2026) (`data/published_patterns.xlsx`).
* SGD function: water-demand-decomposition-sgd (MIT licence, `data/SGD_LICENSE.txt`).
* No utility data are used.

## Licence and citation

This code is dual-licensed:

* **Open Source:** Licensed under the [GNU Affero General Public License v3.0 (AGPLv3)](https://www.gnu.org/licenses/agpl-3.0.html). You are free to use, modify, and share it in open-source projects, provided that any derivative work—including network/cloud deployments—is also made available under the same licence.
* **Commercial:** For use in closed-source, proprietary software or commercial products without AGPLv3 obligations, please contact the author to arrange a commercial licence.

If you use this code, please cite the paper above.
