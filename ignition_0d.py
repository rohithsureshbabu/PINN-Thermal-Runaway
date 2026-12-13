"""0d check of why the pinn misses the runaway: adiabatic cell from 480 K, same time-window
idea as pinn.py (y = y_start exp(-k(T) tau c), same residual scales), with 0.1 s windows and with
5 ms then 1 ms windows around the runaway. compared with LSODA. ~10 min on a laptop cpu.
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

import kinetics
import pinn

torch.set_default_dtype(torch.float64)
A, E, H, Y0 = (torch.tensor(v) for v in (kinetics.K0, kinetics.E_ACT, kinetics.H_VOL, kinetics.Y0))
rho_cp, T_start, t_end = pinn.rho_cp, 480.0, 0.7


def k_arr(T):
    return A * torch.exp(-E / (kinetics.R_GAS * torch.clamp(T, 250.0, 1300.0)))


def reference():
    def ode(t, s):
        r = kinetics.K0 * np.exp(-np.array(kinetics.E_ACT) / (kinetics.R_GAS * s[0])) * np.maximum(s[1:], 0)
        return np.concatenate([[np.dot(kinetics.H_VOL, r) / rho_cp], -r])
    return solve_ivp(ode, (0, t_end), np.concatenate([[T_start], kinetics.Y0]), method='LSODA',
                     rtol=1e-9, atol=1e-12, dense_output=True)


def march(windows, seed=0):
    """train one small net per window, returns T at the window ends"""
    torch.manual_seed(seed)
    T_a, Y_a = torch.tensor([[T_start]]), Y0[None, :]
    out = {0.0: T_start}
    for a, b in zip(windows[:-1], windows[1:]):
        dt = b - a
        net = nn.Sequential(nn.Linear(1, 30), nn.Sigmoid(), nn.Linear(30, 30), nn.Sigmoid(),
                            nn.Linear(30, 5))

        def f(t):
            tau = t - a
            o = net(tau / dt)
            T = T_a + tau / dt * pinn.dT_ref * o[:, :1]
            return T, Y_a * torch.exp(-tau * k_arr(T) * torch.exp(5.0 * torch.tanh(o[:, 1:] / 5.0)))

        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for _ in range(1500 if dt > 0.02 else 600):
            t = (a + torch.rand(200, 1) * dt).requires_grad_()
            T, Y = f(t)
            T_t = torch.autograd.grad(T.sum(), t, create_graph=True)[0]
            Y_t = torch.cat([torch.autograd.grad(Y[:, i].sum(), t, create_graph=True)[0]
                             for i in range(4)], dim=1)
            r = k_arr(T) * Y
            q = (H * r).sum(dim=1, keepdim=True)
            s_heat, s_kin = pinn.residual_scales(dt, q.detach(), r.detach())
            loss = (((rho_cp * T_t - q) / s_heat) ** 2).mean() + (((Y_t + r) / s_kin) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            T_a, Y_a = f(torch.tensor([[b]]))
        out[round(b, 4)] = T_a.item()
    return out


if __name__ == '__main__':
    ref = reference()
    coarse = march(np.linspace(0, t_end, 8))                    # 0.1 s windows
    fine = march(np.concatenate([np.linspace(0, 0.5, 6), np.arange(0.505, 0.6 + 1e-9, 0.005),
                                 np.arange(0.601, t_end + 1e-9, 0.001)]))   # 5 ms, then 1 ms
    print(f"{'t [s]':>6} {'LSODA':>8} {'0.1 s':>8} {'5/1 ms':>8}   (T [K], adiabatic from {T_start:g} K)")
    for tv in (0.5, 0.6, 0.62, 0.64, 0.65, 0.66, 0.7):
        c = coarse.get(round(tv, 4))
        print(f"{tv:6.2f} {ref.sol(tv)[0]:8.1f} {c if c is None else round(c, 1)!s:>8} {fine[round(tv, 4)]:8.1f}")
