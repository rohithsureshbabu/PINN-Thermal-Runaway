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
into the formula, each loss term is divided by its natural scale. y goes into the net as
the thermal resistance from the bottom, r(y) = int dy/ky, so the heat flux ky dT/dy is
continuous across the layers for any weights. The reaction fractions are
y = y_start exp(-k(T) tau c) with a learned correction c (c = 1 is exact for constant T).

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
python ignition_0d.py             # why the runaway is missed, 0d version, ~20 min
```

## What works and what doesn't yet

- `reference_fd.py`: finite-volume solution of the same model. Checked against the erfc
  conduction solution (0.04 K), the lumped reaction ODE (same as LSODA), a BDF solver
  before ignition (0.16 K), and grid/time-step refinement (~6 K and ~1 K at 30 s). Heat
  conducts in for ~10 s, ignites at x = 2 mm at 14 s and the front has swept the cell by
  17 s (500 to 900 K, all reactants used up at 30 s).
- `pinn.py`: follows the reference up to ignition, **does not capture the runaway.**
  T RMSE in K, seeds 0/1/2 of `python pinn.py <seed>` (~35 min each on a laptop CPU):

  | t [s] | 1 | 3 | 7 | 10 | 13 | 14 | 17 | 30 |
  |---|---|---|---|---|---|---|---|---|
  | whole cell | 4/3/6 | 9/7/15 | 20/17/33 | 23/23/34 | 22/29/30 | 88/88/87 | 399/390/392 | 444/428/439 |
  | x < 15 mm | 8/8/11 | 13/11/24 | 24/20/27 | 32/25/23 | 33/29/22 | 221/215/213 | 357/357/363 | 290/280/299 |

  Before the fixes below the same seeds gave 15-30 K (x < 15 mm) at 1 s and 34-70 K at
  13 s. The whole-cell number did not improve as much: in some seeds the far field drifts
  20-80 K too hot (mostly the collector at x > 30 mm), window by window.
- three things were wrong in the PINN and are fixed:
  1. y went in as plain y, so autograd drops the jump of ky at the layer interfaces and
     there is no flux continuity (heat gets lost at the collector/electrode interface).
     A finite-volume solve of exactly that equation ignites at ~26 s instead of 14 s.
  2. the reaction rate was a free softplus output. It went to ~0 everywhere in the first
     windows (most of the cell is cold) and never came back, so the SEI regrowth, the main
     heat source near 500 K, never burned.
  3. the kinetics residual was divided by 1/dt + r, so skipping a reaction cost at most 1
     per point. Now 1/dt + sqrt(r/dt).
- why the runaway is still missed: at 520 K the cell self-heats at ~600 K/s and the step
  from 600 to 900 K takes 2-3 ms. `ignition_0d.py` runs the same window PINN on an adiabatic 0d
  cell from 480 K: with 0.1 s windows it is at 557 K at 0.7 s (LSODA: runaway at 0.65 s,
  977 K), with 1 ms windows it does ignite but loses heat (855 K). The 2d run uses 1 s
  windows around 14 s, and its maximum T stays at about the 500 K edge temperature, while the
  reference already has a 520 K self-heating bump at x = 2 mm at 13 s.
- tried, did not help (none of them ignites): residual-based extra points near the edge and
  a data term on the reference T for x < 10 mm (both within ~2 K of the plain run, before the
  fixes), an energy (enthalpy) form of the heat residual, a heat-weighted kinetics residual and
  a 4x tighter heat residual scale (all three worse before ignition). Not merged: learning
  only a correction to the erfc conduction solution (whole-cell error 36 K vs 26 K at 13 s).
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
