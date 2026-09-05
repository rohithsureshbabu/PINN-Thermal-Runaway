"""Run one experiment from config/experiments.yaml:

    python train_pinn_experiment.py <experiment_name> [config.yaml]

So far this only reads the config and sets up a results folder, the training loop is
not written yet (pinn.py is the script that really trains).
"""
import sys
import yaml
import torch
from pathlib import Path
from datetime import datetime

def load_config(config_file, experiment_name):
    """Load one experiment from the yaml file, ValueError if the name is not in it."""
    with open(config_file, 'r') as f:
        all_configs = yaml.safe_load(f)
    if experiment_name not in all_configs:
        available = ', '.join(all_configs.keys())
        raise ValueError(f"Experiment '{experiment_name}' not found. Available: {available}")
    return all_configs[experiment_name]

def run_experiment(config_file, experiment_name):
    """print the config, make results/<name>_<timestamp>/ and return it (no training yet)"""
    config = load_config(config_file, experiment_name)
    desc = config.get('description', 'Unknown')
    print(f"\n{'='*70}")
    print(f"Running: {experiment_name}")
    print(f"Description: {desc}")
    print(f"{'='*70}\n")

    # results folder with a timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_dir = f"results/{experiment_name}_{timestamp}"
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    print(f"Results will be saved to: {results_dir}/")
    print(f"Network layers: {config['network_layers']}")
    print(f"Training epochs: {config['training']['epochs']}")
    print(f"Physics params:")
    for key, val in config['physics'].items():
        if key not in ['arrhenius', 'isc_params']:
            print(f"  {key}: {val}")
    print("\n(Training starts here...)\n")

    # TODO: build the model from the config, train it, compare with the synthetic curve
    # and save plots + metrics. pinn.py has the working training loop for now.

    return results_dir

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python train_pinn_experiment.py <experiment_name> [config_file]")
        print("\nExample experiments (from config/experiments.yaml):")
        try:
            with open('config/experiments.yaml', 'r') as f:
                configs = yaml.safe_load(f)
                for exp_name in configs.keys():
                    print(f"  - {exp_name}")
        except:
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
