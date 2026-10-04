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

Network: (x, y, t) -> [T, y1..y4], MLP 3-60-60-60-5 with sigmoid, Adam (lr 1e-3 decaying,
10 000 epochs, 2000 collocation points), t in [0, 30] s. The initial condition is built into
the formula, each loss term is divided by its natural scale.

## Running it

Needs Python 3.9+, torch, numpy, scipy, pandas, matplotlib, pyyaml (Nix + direnv or
pip, see [docs/environment_setup.md](docs/environment_setup.md)).

```bash
python pinn.py                       # trains, shows loss curves and plots
python synthetic_data_generator.py   # lumped ODE curve, data/arc_synthetic_nmc_100.csv
```

## What works and what doesn't yet

- `pinn.py`: runs end to end and the initial condition holds exactly, but **training does
  not converge to a physically consistent solution yet**: after 10 000 epochs the PDE loss
  stays around 1 to 2 (dimensionless, so a converged run would be far below 1), reactions
  are still partly active in the cold far field and the reaction heat is not fully
  reflected in the temperature. Stiff reaction fronts are a known hard case for PINNs.
  Ideas: time-marching or causal training, more epochs, L-BFGS, smaller time windows.
  Compare against a finite-difference solution before trusting any number.
- `synthetic_data_generator.py`: lumped ODE ground truth (adiabatic, no convection), same parameters as the PINN.
- `isc_heat_ramp()` in `pinn.py` is not in the loss yet.
- `train_pinn_experiment.py` only reads the yaml and makes a results folder, training is
  still a placeholder (use `pinn.py`).
- `eval_pinn_on_arc.py` (MAE/RMSE vs a T(t) csv) and `load_experimental_data.py` (ARC csv
  loader, onset and peak) work on csv files, see [docs/real_data.md](docs/real_data.md).
  A 2D slab is not a whole-cell ARC measurement, so compare onset/peak only roughly.

## Contributing

Issues and PRs welcome, especially from people with real cell data.
