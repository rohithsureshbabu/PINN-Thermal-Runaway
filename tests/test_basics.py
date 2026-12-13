"""quick checks, run from the project folder with: python -m unittest discover tests

Same idea as reference_fd.py --verify but small enough to run in about a minute.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erfc

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import kinetics
import reference_fd as rf
import load_experimental_data as loader


class TestKinetics(unittest.TestCase):
    def test_adiabatic_rise(self):
        # total heat of the four reactions over rho*cp, about 500 K
        dT = sum(h * y for h, y in zip(kinetics.H_VOL, kinetics.Y0)) / 2e6
        self.assertGreater(dT, 450)
        self.assertLess(dT, 550)


class TestReference(unittest.TestCase):
    def test_conduction_against_erfc(self):
        k = 5.0
        x, _, _, T, _ = rf.solve(200, 4, (0, 10), dt=0.02, reactions=False, convection=False,
                                 k_uniform=(k, k), edge=lambda t: rf.T_edge_final)
        exact = rf.T0 + (rf.T_edge_final - rf.T0) * erfc(x / (2 * np.sqrt(k / rf.rho_cp * 10)))
        self.assertLess(np.max(np.abs(T[-1][:, 1] - exact)), 3.0)    # span is 202 K

    def test_lumped_reactions_against_lsoda(self):
        T, Y = np.array([400.0]), rf.Y0[:, None].copy()
        for _ in range(int(400 / 0.05)):
            T, Y = rf.react(T, Y, 0.05)

        def ode(t, s):
            r = rf.A * np.exp(-rf.E / (kinetics.R_GAS * s[0])) * np.maximum(s[1:], 0)
            return np.concatenate([[np.dot(rf.H, r) / rf.rho_cp], -r])
        ref = solve_ivp(ode, (0, 400), np.concatenate([[400.0], rf.Y0]), method='LSODA',
                        rtol=1e-9, atol=1e-12)
        self.assertLess(abs(T[0] - ref.y[0, -1]), 5.0)


class TestOnset(unittest.TestCase):
    def test_onset_not_zero_for_hot_start(self):
        t = np.linspace(0, 100, 1001)
        T = 400 + 0.01 * t + 300 / (1 + np.exp(-(t - 70) / 1.5))     # starts above 350 K
        onset = loader.detect_runaway_onset(T, t)
        self.assertGreater(onset['t_onset'], 60)
        self.assertLess(onset['t_onset'], 72)

    def test_no_onset_for_flat_curve(self):
        t = np.linspace(0, 100, 101)
        self.assertIsNone(loader.detect_runaway_onset(np.full(101, 400.0), t)['t_onset'])


class TestPinnConstraints(unittest.TestCase):
    """the start state and the hot edge are built into the formula, no training needed"""

    def test_initial_state_and_edge(self):
        import torch
        import pinn
        net = pinn.ThermalPINN([3, 8, 8, 5], t_start=0.0, dt=2.0)
        x = torch.tensor([[0.0], [0.01], [0.05]])
        y = torch.full_like(x, 0.01)
        T, Y = net(x, y, torch.zeros_like(x))
        self.assertTrue(torch.allclose(T, torch.full_like(T, pinn.T0), atol=1e-4))
        self.assertTrue(torch.allclose(Y, torch.tensor(kinetics.Y0).expand(3, 4), atol=1e-6))
        t = torch.full_like(x[:1], 1.0)
        T_edge, _ = net(torch.zeros(1, 1), y[:1], t)
        self.assertAlmostEqual(T_edge.item(), pinn.edge_temperature(t).item(), places=3)

    def test_flux_continuous_across_layers(self):
        # ky dT/dy must be the same on both sides of each layer interface, for any weights
        import torch
        import pinn
        torch.manual_seed(0)
        net = pinn.ThermalPINN([3, 8, 8, 5], t_start=0.0, dt=2.0)
        x = torch.linspace(0.001, 0.05, 6)[:, None]
        t = torch.full_like(x, 1.0)
        for y_if in pinn.Y_IF:
            flux = []
            for side in (-1e-7, 1e-7):
                y = torch.full_like(x, y_if + side).requires_grad_()
                T, _ = net(x, y, t)
                T_y = torch.autograd.grad(T.sum(), y)[0]
                flux.append(pinn.select_conductivity(x, y)[1] * T_y)
            self.assertTrue(torch.allclose(flux[0], flux[1], rtol=1e-2, atol=1e-3))


if __name__ == '__main__':
    unittest.main()
