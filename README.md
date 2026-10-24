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

Network: (x, y, t) -> [T, y1..y4], MLP 3-60-60-60-5 with sigmoid, trained window by
window in time (Adam, then L-BFGS). Start state and hot edge are built into the formula,
each loss term is divided by its natural scale.

## Running it

Needs Python 3.9+, torch, numpy, scipy, pandas, matplotlib, pyyaml (Nix + direnv or
pip, see [docs/environment_setup.md](docs/environment_setup.md)).

```bash
python reference_fd.py            # finite-volume reference, cached in data/reference_fd.npz
python pinn.py                    # trains, prints the error against the reference, plots
python reference_fd.py --verify   # checks of the solver itself
python synthetic_data_generator.py   # adiabatic ARC-like curve, data/arc_synthetic_nmc_100.csv
```

## What works and what doesn't yet

- `reference_fd.py`: finite-volume solution of the same model. Checked against the erfc
  conduction solution (0.04 K), the lumped reaction ODE (same as LSODA), a BDF solver
  before ignition (0.16 K), and grid/time-step refinement (~6 K and ~1 K at 30 s). Heat
  conducts in for ~10 s, ignites at x = 2 mm at 14 s and the front has swept the cell by
  17 s (500 to 900 K, all reactants used up at 30 s).
- `pinn.py`: windows with Adam, then L-BFGS with frozen residual scales. One 20 min CPU
  run: whole-cell T RMSE 6 K at 1 s, 11 K at 3 s, 20 K at 7 s, 25 K at 10 s, 30 K at 13 s
  (max error 60 to 115 K, mostly in the hot-edge layer). **It does not capture the runaway
  yet:** over 400 K error at 21 and 30 s. It is still ~30 K behind the reference at 13 s,
  ignition is very sensitive to that, and the unburnt state also has a small loss. Not
  tried: more epochs, a wider network, adaptive collocation points, causal weighting,
  shorter windows around the runaway.
- `synthetic_data_generator.py`: lumped ODE ground truth (adiabatic, no convection), same parameters as the PINN.
- `isc_heat_ramp()` in `pinn.py` is not in the loss yet.
- `train_pinn_experiment.py` only reads the yaml and makes a results folder, training is
  still a placeholder (use `pinn.py`).
- `eval_pinn_on_arc.py` (MAE/RMSE vs a T(t) csv) and `load_experimental_data.py` (ARC csv
  loader, onset and peak) work on csv files, see [docs/real_data.md](docs/real_data.md).
  A 2D slab is not a whole-cell ARC measurement, so compare onset/peak only roughly.

## Contributing

Issues and PRs welcome, especially from people with real cell data.
