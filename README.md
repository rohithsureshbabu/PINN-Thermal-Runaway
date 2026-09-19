# PINN for battery thermal runaway

PINN (PyTorch) for 2D heat conduction in a layered Li-ion cell cross-section with an
internal short circuit (ISC) hot edge and four Arrhenius decomposition stages. It is trained
from the PDE, boundary/initial conditions and kinetics only, no measured data.

> work in progress: a learning project, not a validated cell model. See
> [what works and what doesn't yet](#what-works-and-what-doesnt-yet) first.

## Model

rho cp dT/dt = div(k grad T) + q_exo

- domain 0.1 m (x) by 0.02 m (y); along y: 10 % collector, 70 % electrode, 20 % separator
- rho cp = 2e6 J/(m3 K), start 298 K
- x = 0: fixed at 500 K (built into the network, T = T_surface + x*NN); x = L: convection,
  h = 50 W/(m2 K) to 298 K; top and bottom insulated
- heat source: four-stage Arrhenius decomposition (cathode, electrolyte, SEI, propagation),
  q = A exp(-E/RT) y^m, each stage's mass y depletes. Parameters are illustrative, of the
  right order of magnitude, not fitted to any cell.

Network: (x, y, t) -> [T, y1..y4], MLP 3-60-60-60-5 with sigmoid, Adam (lr 1e-3,
10 000 epochs, 2000 collocation points), t in [0, 1]. Loss: heat equation, reaction ODEs,
initial and boundary conditions.

## Running it

Needs Python 3.9+, torch, numpy, scipy, pandas, matplotlib, pyyaml (Nix + direnv or
pip, see [docs/environment_setup.md](docs/environment_setup.md)).

```bash
python pinn.py                       # trains, shows loss curves and plots
python synthetic_data_generator.py   # lumped ODE curve, data/arc_synthetic_nmc_100.csv
```

## What works and what doesn't yet

- `pinn.py`: PDE, kinetics, boundary and initial conditions, plots. No comparison with a
  reference yet, so I do not know how accurate it is.
- `synthetic_data_generator.py`: lumped ODE ground truth (adiabatic, no convection).
- `isc_heat_ramp()` in `pinn.py` is not in the loss yet.
- `train_pinn_experiment.py` only reads the yaml and makes a results folder, training is
  still a placeholder (use `pinn.py`).
- `eval_pinn_on_arc.py` (MAE/RMSE vs a T(t) csv) and `load_experimental_data.py` (ARC csv
  loader, onset and peak) work on csv files, see [docs/real_data.md](docs/real_data.md).
  A 2D slab is not a whole-cell ARC measurement, so compare onset/peak only roughly.

## Contributing

Issues and PRs welcome, especially from people with real cell data.
