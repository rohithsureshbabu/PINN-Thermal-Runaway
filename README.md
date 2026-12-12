# PINN for battery thermal runaway

PINN (PyTorch) for 2D heat conduction in a layered Li-ion cell cross-section with an
internal short circuit (ISC) hot edge and four decomposition reactions. It is trained
from the PDE, boundary/initial conditions and kinetics only, no measured data.

> work in progress: a learning project, not a validated cell model. See
> [what works and what doesn't yet](#what-works-and-what-doesnt-yet) first.

## Model

rho cp dT/dt = div(k grad T) + q_exo

- domain 0.1 m (x) by 0.02 m (y); along y: 10 % collector, 70 % electrode, 20 % separator
- rho cp = 2e6 J/(m3 K), start 298 K
- x = 0: hot edge, 500 K, ramped over ~1 s; x = L: convection, h = 50 W/(m2 K) to 298 K;
  top and bottom insulated
- heat source: SEI decomposition, SEI regrowth, electrolyte and cathode, all first order,
  r = A exp(-E/RT) y and q = sum H_i r_i (the same r depletes y)

Parameters are in `kinetics.py`: the Hatchard/Kim set as tabulated in Ostanek et al.,
J. Electrochem. Soc. 170, 090512 (2023), Tables I and II, for an 18650. Simplifications:
all reactions first order (the original has an SEI thickness term and an autocatalytic
cathode term). Not fitted to any cell, so timings are indicative only. Adiabatic from
400 K this gives a rise of ~500 K and runaway after ~5.5 min.

Network: (x, y, t) -> [T, y1..y4], MLP 3-60-60-60-5 with sigmoid, trained in time
windows (Adam, then L-BFGS, causal weighting). Start state and the hot edge are built
into the formula, each loss term is divided by its natural scale.

## Running it

Needs Python 3.9+, torch, numpy, scipy, pandas, matplotlib, pyyaml (Nix + direnv or
pip, see [docs/environment_setup.md](docs/environment_setup.md)).

```bash
python reference_fd.py            # finite-volume reference, cached in data/reference_fd.npz
python pinn.py [seed]             # trains, prints the error against the reference, plots
python train_pinn_experiment.py default   # same from config/experiments.yaml, writes results/<name>_<time>/
python reference_fd.py --verify   # checks of the solver itself
python -m unittest discover tests   # small checks, about a minute
python synthetic_data_generator.py   # adiabatic ARC-like curve, data/arc_synthetic_nmc_100.csv
```

## What works and what doesn't yet

- `reference_fd.py`: finite-volume solution of the same model. Checked against the erfc
  conduction solution (0.04 K), the lumped reaction ODE (same as LSODA), a BDF solver
  before ignition (0.16 K), and grid/time-step refinement (~6 K and ~1 K at 30 s). Heat
  conducts in for ~10 s, ignites at x = 2 mm at 14 s and the front has swept the cell by
  17 s (500 to 900 K, all reactants used up at 30 s).
- `pinn.py`: **does not capture the runaway.** One 30 min CPU run: whole-cell T RMSE of
  6 K at 1 s, 11 K at 3 s, 17 K at 7 s, 21 K at 10 s, 26 K at 13 s, then 91 K at 14 s and
  ~450 K from 17 s. At 13 s the PINN is 50-60 K too cold near the edge (417 K vs 471 K at
  x = 2 mm), so it never ignites and settles into a nearly static state. Shorter windows
  and causal weighting did not fix this.
- seed spread (whole-cell T RMSE in K, seeds 0/1/2 of `python pinn.py <seed>`):

  | t [s] | 1 | 7 | 13 | 14 | 17 | 30 |
  |---|---|---|---|---|---|---|
  | seed 0 | 18 | 59 | 35 | 81 | 395 | 446 |
  | seed 1 | 8 | 19 | 17 | 85 | 413 | 465 |
  | seed 2 | 6 | 22 | 31 | 98 | 424 | 471 |

  The pre-ignition error varies a lot with the seed (in seed 0 two early L-BFGS rounds
  went to NaN and were rejected), the runaway is missed in all three.
- also tried on seed 0, same result as the plain run within ~2 K at every time: adding
  residual-based points near the edge (x < 8 mm) in the windows after 11 s, and on top of
  that a data term on the reference T for x < 10 mm. Both left out of the code since they
  change nothing.
- tried, not merged: learning only a correction to the erfc conduction solution. Near-edge
  T got within 6-12 K at 13 s, but whole-cell error got worse (36 K vs 26 K at 13 s) and
  the runaway was still missed. Not tried: much more training, a bigger network, a baseline
  that includes the layers.
- use `reference_fd.py` for any quantitative result.
- `isc_heat_ramp()` in `pinn.py` is not in the loss yet.
- `train_pinn_experiment.py` trains with the settings of one block of the yaml (`default` is
  what `pinn.py` does, `quick` is a 1 minute wiring check) and saves config, model, loss
  plot and the error table.
- `eval_pinn_on_arc.py` (MAE/RMSE vs a T(t) csv) and `load_experimental_data.py` (ARC csv
  loader, onset and peak) work on csv files, see [docs/real_data.md](docs/real_data.md).
  A 2D slab is not a whole-cell ARC measurement, so compare onset/peak only roughly.

## Contributing

Issues and PRs welcome, especially from people with real cell data.
