"""Read and analyse ARC (accelerating rate calorimetry) data from csv files.

Needs a time column, a temperature column and optionally a heating rate column.
Units (s/min, degC/K) are taken from the column headers if possible. Public datasets
that can be converted are listed in docs/real_data.md.

    arc = load_arc_csv('data/some_cell.csv')
    onset = detect_runaway_onset(arc['T_K'], arc['t_s'])
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path


def standardize_columns(df):
    """rename columns to time / temp / dT_dt"""
    # Variants per standard name. Short names (t, T, ...) must match the whole
    # column name; longer ones may also appear inside it ("Time [min]", "time_s").
    column_patterns = {
        'dT_dt': [
            'dT/dt', 'dT_dt', 'dTdt', 'heating_rate', 'heat_rate', 'Heat Rate',
            'Heating Rate', 'rate'
        ],
        'time': [
            'Time', 't', 't_s', 't_min', 't (min)', 't (s)', 'timestamp'
        ],
        'temp': [
            'Temperature', 'Temp', 'T', 'T_K', 'T_C', 'T [K]', 'T [C]', 'T [°C]',
            'T_sample', 'T_cell', 'Sample_T'
        ],
    }

    # dT/dt first, otherwise "dT/dt [°C/min]" gets taken as time or temperature
    # (each column only once)
    renames = {}
    for std_name, variants in column_patterns.items():
        lowered = [v.lower() for v in variants]
        candidates = [c for c in df.columns if c not in renames]
        match = next((c for c in candidates if c.lower().strip() in lowered), None)
        if match is None:
            match = next((c for c in candidates
                          if any(len(v) >= 4 and v in c.lower() for v in lowered)), None)
        if match is not None:
            renames[match] = std_name

    return df.rename(columns=renames)


def load_arc_csv(csv_path, unit_time='auto', unit_temp='auto'):
    """ARC csv -> dict with t_s, T_K, dT_dt_K_s (SI) plus chemistry and SOC from the file name.

    unit_time 'seconds'/'minutes', unit_temp 'kelvin'/'celsius'. 'auto' looks at the column
    header and only guesses from the values if the header says nothing.
    """
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    # read csv
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        raise ValueError(f"Could not read CSV: {e}")

    # Standardize column names, remembering the original headers for unit detection
    original_headers = list(df.columns)
    df = standardize_columns(df)
    header_of = dict(zip(df.columns, original_headers))

    # need at least time and temperature
    required_cols = ['time', 'temp']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        available = list(df.columns)
        raise ValueError(f"Missing columns: {missing}. Available: {available}")

    t = df['time'].values
    T = df['temp'].values

    def unit_from_header(header, options):
        h = header.lower()
        for unit, tokens in options.items():
            if any(tok in h for tok in tokens):
                return unit
        return None

    # Units: explicit argument first, then the column header ("Time [min]", "T_K"),
    # and only as a last resort a guess from the values (unreliable).
    if unit_time == 'auto':
        unit_time = unit_from_header(header_of['time'], {
            'minutes': ('min',), 'seconds': ('[s]', '(s)', '_s', 'sec')})
        if unit_time is None:
            unit_time = 'minutes' if t[-1] > 3000 else 'seconds'

    if unit_temp == 'auto':
        unit_temp = unit_from_header(header_of['temp'], {
            'celsius': ('°c', '[c]', '(c)', '_c', 'celsius'),
            'kelvin': ('[k]', '(k)', '_k', 'kelvin')})
        if unit_temp is None:
            unit_temp = 'celsius' if T.max() < 200 else 'kelvin'

    # to seconds and Kelvin
    if unit_time == 'minutes':
        t = t * 60

    if unit_temp == 'celsius':
        T = T + 273.15

    # heating rate: use the column if there is one, else differentiate T
    if 'dT_dt' in df.columns:
        dT_dt = df['dT_dt'].values
        # The rate is per unit of the time column; a temperature difference is the
        # same in degC and K, so only the time unit matters for the conversion.
        if unit_time == 'minutes':
            dT_dt = dT_dt / 60.0
    else:
        # numerical dT/dt
        dT_dt = np.gradient(T, t)
        # moving average, the raw gradient is noisy
        window = max(3, len(dT_dt) // 100)
        dT_dt_smooth = pd.Series(dT_dt).rolling(window=window, center=True,
                                                min_periods=1).mean().values
        dT_dt = dT_dt_smooth

    # chemistry and SOC from the file name, e.g. nmc_100soc.csv
    filename = Path(csv_path).stem.lower()

    chemistry = 'unknown'
    for chem in ['nmc', 'lfp', 'lco', 'nca', 'lmo']:
        if chem in filename:
            chemistry = chem.upper()
            break

    soc = 100
    for s in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
        if f'{s}soc' in filename or f'{s}%' in filename:
            soc = s
            break

    return {
        't_s': t,
        'T_K': T,
        'dT_dt_K_s': dT_dt,
        'T_ambient_K': 298.15,  # 25 degC
        'cell_chemistry': chemistry,
        'SOC_percent': soc,
        'metadata': {
            'columns': list(df.columns),
            'units_time': unit_time,
            'units_temp': unit_temp,
            'rows': len(df),
        }
    }


def detect_runaway_onset(T_K, t_s, rate_K_s=1.0):
    """runaway onset: first time dT/dt > rate_K_s (default 1 K/s, the usual T2 criterion in
    abuse tests). dict with t_onset, T_onset, dT_dt_at_onset, idx_onset, all None if the
    rate is never reached. For the start of self-heating use detect_self_heating_onset().
    """
    dT_dt = np.gradient(T_K, t_s)
    above = np.nonzero(dT_dt > rate_K_s)[0]
    if len(above) == 0:
        return {
            't_onset': None,
            'T_onset': None,
            'dT_dt_at_onset': None,
            'idx_onset': None,
            'notes': f'dT/dt never above {rate_K_s} K/s',
        }
    i = above[0]
    return {'t_onset': t_s[i], 'T_onset': T_K[i], 'dT_dt_at_onset': dT_dt[i], 'idx_onset': i}


def detect_self_heating_onset(T_K, t_s, rate_K_min=0.02):
    """first time dT/dt > rate_K_min (0.02 K/min, the usual ARC detection limit), same dict as
    detect_runaway_onset. Careful: heat-wait-seek files only record above this rate, so it
    is simply the first sample there.
    """
    out = detect_runaway_onset(T_K, t_s, rate_K_min / 60.0)
    if out['t_onset'] is None:
        out['notes'] = f'dT/dt never above {rate_K_min} K/min'
    return out


def find_peak_temp(T_K, t_s):
    """max temperature, when it happens and the heating rate there"""
    idx_peak = np.argmax(T_K)
    dT_dt = np.gradient(T_K, t_s)

    return {
        'T_peak': T_K[idx_peak],
        't_peak': t_s[idx_peak],
        'idx_peak': idx_peak,
        'dT_dt_at_peak': dT_dt[idx_peak],
    }


def compute_arc_characteristics(arc_data):
    """summary numbers of an ARC curve (start/max T, duration, onset, max heating rate, T rise)"""
    t = arc_data['t_s']
    T = arc_data['T_K']
    dT_dt = arc_data['dT_dt_K_s']

    runaway = detect_runaway_onset(T, t)
    peak = find_peak_temp(T, t)

    return {
        'T_initial': T[0],
        'T_ambient': arc_data['T_ambient_K'],
        'T_max': peak['T_peak'],
        't_total': t[-1],
        't_onset': runaway['t_onset'],
        'dT_dt_max': np.max(dT_dt),
        'ΔT_runaway': peak['T_peak'] - T[0],
        'ΔT_from_ambient': peak['T_peak'] - arc_data['T_ambient_K'],
        'mean_heating_rate': (peak['T_peak'] - T[0]) / (peak['t_peak'] - t[0]),
    }


def compute_validation_metrics(T_pred, T_true, t, onset_rate_K_s=1.0):
    """MAE/RMSE of T_pred vs T_true, onset and peak errors, heating rate correlation and pass/fail
    flags (MAE < 10 K, onset within 10 s, correlation > 0.85)"""
    # 1. temperature error
    error = T_pred - T_true
    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error**2))
    mape = np.mean(np.abs(error / T_true)) * 100

    # 2. onset error, this is the one that matters for safety
    onset_pred = detect_runaway_onset(T_pred, t, onset_rate_K_s)
    onset_true = detect_runaway_onset(T_true, t, onset_rate_K_s)

    if onset_pred['t_onset'] is not None and onset_true['t_onset'] is not None:
        t_onset_pred = onset_pred['t_onset']
        t_onset_true = onset_true['t_onset']
        t_onset_error = abs(t_onset_pred - t_onset_true)
    else:
        t_onset_pred = None
        t_onset_true = None
        t_onset_error = np.inf

    # 3. peak temperature
    idx_peak_pred = np.argmax(T_pred)
    idx_peak_true = np.argmax(T_true)

    T_peak_pred = T_pred[idx_peak_pred]
    T_peak_true = T_true[idx_peak_true]
    T_peak_error = abs(T_peak_pred - T_peak_true)

    # 4. time to peak
    t_peak_pred = t[idx_peak_pred]
    t_peak_true = t[idx_peak_true]
    t_peak_error = abs(t_peak_pred - t_peak_true)

    # 5. heating rate correlation (dynamics)
    dT_dt_pred = np.gradient(T_pred, t)
    dT_dt_true = np.gradient(T_true, t)

    # only where the heating rate is above the noise (0.1 K/s)
    mask = np.abs(dT_dt_true) > 0.1  # K/s
    if np.sum(mask) > 10:
        heating_rate_corr = np.corrcoef(
            dT_dt_pred[mask], dT_dt_true[mask]
        )[0, 1]
    else:
        heating_rate_corr = np.nan

    # 6. early detection, the onset has to be predicted within +-10 s
    early_detection_window = 10  # s
    early_enough = t_onset_error <= early_detection_window if t_onset_error != np.inf else False

    return {
        'mae_T': mae,
        'rmse_T': rmse,
        'mape_T': mape,
        'max_error': np.max(np.abs(error)),

        'T_peak_error': T_peak_error,
        't_peak_error': t_peak_error,
        'T_peak_pred': T_peak_pred,
        'T_peak_true': T_peak_true,

        't_onset_error': t_onset_error,
        't_onset_pred': t_onset_pred,
        't_onset_true': t_onset_true,
        'early_detection': early_enough,
        'early_detection_window_s': early_detection_window,

        'heating_rate_correlation': heating_rate_corr,

        # pass / fail flags
        'passes_temperature_accuracy': mae < 10.0,  # 10 K
        'passes_onset_prediction': early_enough,  # 10 s
        'passes_dynamics': heating_rate_corr > 0.85 if not np.isnan(heating_rate_corr) else False,
    }


if __name__ == '__main__':
    # quick try: python load_experimental_data.py some_file.csv
    print("Example: Load and analyze ARC data\n")

    # Pass a CSV path of your own; see docs/real_data.md for where to get data.
    csv_file = sys.argv[1] if len(sys.argv) > 1 else 'data/arc_example.csv'

    try:
        arc_data = load_arc_csv(csv_file)
        print(f"loaded {csv_file}")
        print(f"  Chemistry: {arc_data['cell_chemistry']}, SOC: {arc_data['SOC_percent']}%")

        chars = compute_arc_characteristics(arc_data)
        runaway = detect_runaway_onset(arc_data['T_K'], arc_data['t_s'])
        peak = find_peak_temp(arc_data['T_K'], arc_data['t_s'])

        print("\nthermal runaway:")
        print(f"  Initial temperature: {chars['T_initial']:.1f} K")
        if runaway['t_onset'] is None:
            print(f"  Runaway onset: none ({runaway['notes']})")
        else:
            print(f"  Runaway onset: {runaway['t_onset']:.1f} s @ {runaway['T_onset']:.0f} K")
        print(f"  Peak temperature: {peak['T_peak']:.0f} K @ {peak['t_peak']:.0f} s")
        print(f"  Max heating rate: {chars['dT_dt_max']:.1f} K/s")
        print(f"  Total ΔT: {chars['ΔT_runaway']:.0f} K")

    except FileNotFoundError:
        print(f"Note: {csv_file} not found.")
        print("See docs/real_data.md for public ARC datasets and how to convert them.")
