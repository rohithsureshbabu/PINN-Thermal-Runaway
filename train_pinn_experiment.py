"""Run one experiment from config/experiments.yaml:

    python train_pinn_experiment.py <experiment_name> [config.yaml]

Trains with pinn.train() and the settings of that experiment, compares with the finite-volume
reference (python reference_fd.py first) and writes everything to results/<name>_<timestamp>/:
config.yaml, model.pt, loss.png and errors.csv.
"""
import os
import sys
import csv
import yaml
from pathlib import Path
from datetime import datetime

os.environ.setdefault("MPLBACKEND", "Agg")
import torch
import matplotlib.pyplot as plt

import pinn

TRAIN_KEYS = ('seed', 'layers', 'windows', 'epochs', 'lbfgs_iters', 'causal_eps')


def load_config(config_file, experiment_name):
    """Load one experiment from the yaml file, ValueError if the name is not in it."""
    with open(config_file, 'r') as f:
        all_configs = yaml.safe_load(f)
    if experiment_name not in all_configs:
        available = ', '.join(all_configs.keys())
        raise ValueError(f"Experiment '{experiment_name}' not found. Available: {available}")
    return all_configs[experiment_name]


def run_experiment(config_file, experiment_name):
    """train, compare with the reference, write the results folder and return it"""
    config = load_config(config_file, experiment_name)
    print(f"Running: {experiment_name} - {config.get('description', '')}")
    if len(config['epochs']) != len(config['windows']) - 1:
        raise ValueError("epochs needs one entry per window (len(windows) - 1)")

    results_dir = Path(f"results/{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / 'config.yaml', 'w') as f:
        yaml.safe_dump({experiment_name: config}, f)

    model, history = pinn.train(**{k: config[k] for k in TRAIN_KEYS})
    torch.save(model.state_dict(), results_dir / 'model.pt')

    plt.figure(figsize=(6, 4))
    plt.plot(history['pde'], label='PDE')
    plt.plot(history['bc'], label='BC')
    plt.yscale('log')
    plt.xlabel('epoch (all windows in a row)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(results_dir / 'loss.png')

    _, rows = pinn.compare_with_reference(model)
    if rows:
        with open(results_dir / 'errors.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t_s', 'T_rmse', 'T_max', 'T_rmse_near', 'y1_rmse_near', 'y2_rmse_near',
                        'y3_rmse_near', 'y4_rmse_near'])
            w.writerows(rows)
    return results_dir


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python train_pinn_experiment.py <experiment_name> [config_file]")
        print("\nExperiments in config/experiments.yaml:")
        try:
            with open('config/experiments.yaml', 'r') as f:
                for exp_name in yaml.safe_load(f).keys():
                    print(f"  - {exp_name}")
        except FileNotFoundError:
            print("  (config/experiments.yaml not found)")
        sys.exit(1)

    exp_name = sys.argv[1]
    config_file = sys.argv[2] if len(sys.argv) > 2 else 'config/experiments.yaml'
    try:
        results_dir = run_experiment(config_file, exp_name)
        print(f"\nresults folder: {results_dir}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
