# Using real calorimetry data

The model needs no measured data to train, but you may want to compare its
output with real thermal-runaway measurements. Two public datasets are relevant.
Check their licences on the Zenodo pages before reusing the data.

## Datasets

### ARC curves for 18650 cells (raw time series)

Ohneseit, Schöberl, Lienkamp, Seifert, Ziebert: *Exothermal data from thermal
safety assessment of type 18650 lithium-ion batteries with NMC and LFP cathodes
and sodium-ion batteries by means of Accelerating Rate Calorimetry (ARC)*.
Zenodo, 2025, <https://doi.org/10.5281/zenodo.14956641>. Supports Schöberl et
al., *Thermal runaway characterization of cylindrical lithium-ion and
sodium-ion batteries with various sizes and energy contents*, J. Power
Sources, 2025, <https://doi.org/10.1016/j.jpowsour.2025.237240>.

- Six small `.EXO` files: `LIB_NMC811_18650_cell1/2`, `LIB_LFP_18650_cell1/2`,
  `SIB_18650_cell1/2`.
- Columns: time in **minutes**, surface temperature at the cell centre in
  **°C**, temperature rate in **°C/min**.
- Heat-wait-seek test at 100 % state of charge. Data is only recorded while the
  cell self-heats faster than 0.02 °C/min, so there is no long pre-heating baseline.
- The same group published two sibling datasets with the same columns and units:
  4680 cells, `.EXO` files (<https://doi.org/10.5281/zenodo.14956635>), and
  21700 cells, `.txt` files, NMC, NCA and LFP at 0 to 100 % state of charge
  (<https://doi.org/10.5281/zenodo.7707929>, supports
  <https://doi.org/10.3390/batteries9050237>). The 21700 set is the one to use
  if you want to compare different states of charge.

### Literature database of thermal-runaway experiments

Elsner and Pischinger: *Thermal Runaway in Batteries: A Database-Driven
Literature Review and Exploratory Statistical Analysis*, Batteries, 2026,
<https://doi.org/10.3390/batteries12070240>. The database itself is on Zenodo
(Elsner, 2026, <https://doi.org/10.5281/zenodo.18232447>, `.xlsx` and `.csv`).
According to the paper it collects 1 703 tests from 257 publications with 203
variables each (cell properties, test conditions, runaway outcomes). Look at the
columns first: it is useful for typical onset and peak temperatures, but do not
assume it contains time series.

## Converting a file for the loader

`load_experimental_data.py` reads CSV. Open an `.EXO` file in a text editor,
check how it is laid out, and save it as CSV with a header such as:

```
time_min,T_C,dTdt_C_per_min
```

Then:

```python
from load_experimental_data import (
    load_arc_csv, detect_runaway_onset, find_peak_temp)

arc = load_arc_csv("data/lib_nmc811_cell1.csv",
                   unit_time="minutes", unit_temp="celsius")
onset = detect_runaway_onset(arc["T_K"], arc["t_s"])
peak = find_peak_temp(arc["T_K"], arc["t_s"])
print(onset, peak)
```

`detect_runaway_onset` uses dT/dt > 1 K/s (the usual runaway criterion in abuse tests).
For the start of self-heating use `detect_self_heating_onset` (0.02 K/min), but note that
the KIT files only record above that rate, so it is just the first sample there.

The loader reads the units from the column headers (`_min`, `[s]`, `_C`, `[K]`,
`°C` and similar), which is why the header above spells them out. Only when a
header gives no hint does it fall back to guessing from the values, and that
guess can be wrong for a runaway curve that peaks above 200 °C. In that case
pass `unit_time` and `unit_temp` explicitly as in the example. The heating-rate
column is taken to be per unit of the time column.

## Comparing with the PINN

`eval_pinn_on_arc.py` expects a CSV with `time_s` and `T_K` columns, which you
can write from the loader's output (`arc["t_s"]`, `arc["T_K"]`). Keep in mind
that the PINN simulates a 2D slab with a fixed-temperature hot edge, while ARC
measures a whole cell under near-adiabatic conditions. Compare characteristic
quantities (onset temperature, peak temperature, rough timing) rather than
expecting the curves to overlay.
