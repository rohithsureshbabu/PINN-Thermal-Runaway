"""Compare the PINN with an ARC curve (time vs temperature), gives MAE and RMSE."""
import torch
import pandas as pd
import numpy as np

def load_arc_data(csv_path):
    """csv with columns time_s and T_K -> dict with t and T"""
    df = pd.read_csv(csv_path)
    return {'t': df['time_s'].values, 'T': df['T_K'].values}

def evaluate_pinn_on_arc(model, arc_data, t_max=100.0, device='cpu'):
    """model at the cell centre for 0..t_max vs the interpolated ARC curve -> mae, rmse, t, T_pred, T_true"""
    # time grid
    t_eval = np.linspace(0, t_max, 201)
    x_center, y_center = 0.05, 0.01  # centre of the cell

    t_torch = torch.tensor(t_eval, dtype=torch.float32).reshape(-1, 1).to(device)
    x_torch = torch.full_like(t_torch, x_center)
    y_torch = torch.full_like(t_torch, y_center)

    # model prediction
    model.eval()
    with torch.no_grad():
        try:
            # models with reaction states return (T, y_i)
            T_pred, _ = model(x_torch, y_torch, t_torch)
        except:
            # old single-output model
            T_pred = model(x_torch, y_torch, t_torch)

    T_pred = T_pred.cpu().numpy().flatten()
    # ARC data on the same times
    T_true = np.interp(t_eval, arc_data['t'], arc_data['T'])

    # errors
    mae = np.mean(np.abs(T_pred - T_true))
    rmse = np.sqrt(np.mean((T_pred - T_true)**2))

    return {'mae': mae, 'rmse': rmse, 't': t_eval, 'T_pred': T_pred, 'T_true': T_true}
