# %%
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad
import matplotlib.pyplot as plt

import kinetics


# Physical and geometric parameters
Lx, Ly       = 0.1, 0.02
T0           = 298.0
T_surface    = 500.0
T_inf        = 298.0
k_regions    = {  # Don't change
    'collector': (200, 200),
    'separator': (0.5, 0.2),
    'electrode': (5, 3)
}
rho_cp       = 2e6
h_conv       = 50.0
device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# kinetics (numbers are in kinetics.py, shared with the data generator)
R_gas = kinetics.R_GAS
E_act = torch.tensor(kinetics.E_ACT)          # activation energies [J/mol]
k0_coef = torch.tensor(kinetics.K0)            # pre-exponential factors [1/s]
H_vol = torch.tensor(kinetics.H_VOL)           # heat per unit mass fraction [J/m^3]
initial_mass = torch.tensor(kinetics.Y0)       # initial mass fractions [-]

# time marching: fitting 0..30 s in one go does not work (stiff reactions), so I train
# window by window and each window starts from the frozen end state of the one before
t_ramp   = 1.0                                 # s, time constant of the hot-edge ramp-up
WINDOWS  = [0.0, 2.0, 6.0, 11.0, 13.0, 14.0, 15.0, 16.0, 17.0, 20.0, 30.0]  # s, boundaries
EPOCHS   = [1200, 800, 800, 800, 700, 700, 700, 700, 700, 700]   # Adam epochs per window
LAYERS   = [3, 60, 60, 60, 5]                       # network: inputs, hidden layers, outputs
LBFGS_ITERS = 400                                   # L-BFGS iterations after Adam, per window
CAUSAL_EPS  = 2.0                                   # causal weighting strength (0 = off)
CAUSAL_BINS = 8                                     # time bins per window for causal weighting
CAUSAL_FLOOR = 0.02                                 # smallest allowed causal weight
t_end    = WINDOWS[-1]

# scales that bring every loss term to order 1, so no hand-tuned weights
dT_ref   = T_surface - T0                      # K, temperature scale
flux_ref = h_conv * (T_surface - T_inf)        # W/m^2, boundary heat flux scale
grad_ref = dT_ref / Ly                         # K/m, temperature gradient scale

# residual tolerances: a residual of size 1 means T is off by T_TOL within a window (Y_TOL for
# the fractions). With the full temperature scale a missing ignition or a 20 K error only gave
# a loss of ~0.004, so the optimiser never saw it. 5 K / 0.05 was worse, the net cannot meet that.
T_TOL = 20.0                                   # K
Y_TOL = 0.1                                    # reaction fraction

# the heat comes in through a layer of only ~1-2 mm in a 100 mm cell, so x is stretched
# (log) at the network input; x_b is the width of the edge terms in the formula
x_stretch = 0.001                              # m, stretching length of the x input
x_b       = 0.003                              # m, width of the edge-layer terms


def edge_temperature(t):
    """hot edge temperature, ramps from T0 to T_surface with time constant t_ramp"""
    return T0 + dT_ref * (1.0 - torch.exp(-t / t_ramp))


# analytic conduction baseline: before the reactions matter the heat just diffuses in from the
# hot edge (erfc profile, electrode diffusivity). The net only learns the difference, which is
# small, instead of the whole edge layer (it was 50 K off there).
ALPHA_BASE = k_regions['electrode'][0] / rho_cp   # m^2/s
T_SHIFT    = 0.02                                 # s, so the profile stays finite at t = 0


def conduction_baseline(x, t):
    """T0 + (T_edge(t) - T0)*erfc(x / (2 sqrt(alpha t))), exact at t = 0 and at x = 0"""
    z = x / (2.0 * torch.sqrt(ALPHA_BASE * (t + T_SHIFT)))
    return T0 + (edge_temperature(t) - T0) * torch.erfc(z)


# network
class ThermalPINN(nn.Module):
    """One time window [t_start, t_start + dt]. prev is the trained network of the window before
    (None for the first one). The start state and the hot edge BC are built into the formula so
    they hold exactly, the net only learns the rest.
    """

    def __init__(self, layers, prev=None, t_start=0.0, dt=1.0):
        super().__init__()
        self.prev, self.t_start, self.dt = prev, t_start, dt
        net = []
        for i in range(len(layers) - 2):
            net += [nn.Linear(layers[i], layers[i + 1]), nn.Sigmoid()]
        net += [nn.Linear(layers[-2], layers[-1])]
        self.net = nn.Sequential(*net)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def start_state(self, x, y):
        """T and reaction fractions at the start of this window"""
        if self.prev is None:
            return torch.full_like(x, T0), initial_mass.to(x.device).expand(x.shape[0], 4)
        t_s = torch.full_like(x, self.t_start)
        return self.prev(x, y, t_s)

    def forward(self, x, y, t):
        tau = t - self.t_start
        # inputs scaled to [0, 1], x stretched (log) to resolve the edge layer.
        # derivatives are still taken w.r.t. the real x, y, t
        xs = torch.log1p(x / x_stretch) / np.log1p(Lx / x_stretch)
        raw_out = self.net(torch.cat([xs, y / Ly, tau / self.dt], dim=1))

        T_a, Y_a = self.start_state(x, y)
        s = tau / self.dt
        edge = torch.exp(-x / x_b)             # 1 at the hot edge, 0 away from it

        # T = start state + change of the baseline + learned correction. At tau = 0 both extra
        # terms are zero; at x = 0 the baseline change is the edge temperature change and the
        # correction is zero (IC and Dirichlet BC exact)
        t_s = torch.full_like(t, self.t_start)
        T = (T_a + conduction_baseline(x, t) - conduction_baseline(x, t_s)
             + s * (1.0 - edge) * dT_ref * raw_out[:, 0:1])

        # reaction fractions: depletion at the local temperature, y = y_start*exp(-tau*k(T)*exp(c)),
        # c learned. With c = 0 this is the kinetics itself, so cold regions cannot deplete (k is
        # tiny there) and the net only corrects for T changing during the window
        scale = torch.exp(torch.clamp(raw_out[:, 1:5], -4.0, 4.0))
        y_state = Y_a * torch.exp(-tau * rate_constants(T) * scale)

        return T, y_state


class MarchingPINN(nn.Module):
    """All windows together, works for any t in [0, t_end]"""

    def __init__(self, windows):
        super().__init__()
        self.windows = nn.ModuleList(windows)

    def forward(self, x, y, t):
        T = torch.empty_like(x)
        Y = torch.empty(x.shape[0], 4, device=x.device)
        todo = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
        for w in self.windows:
            sel = todo & (t[:, 0] <= w.t_start + w.dt + 1e-9)
            if sel.any():
                T[sel], Y[sel] = w(x[sel], y[sel], t[sel])
                todo &= ~sel
        return T, Y


# conductivity of the layer at this y
def select_conductivity(x, y):
    kx = torch.zeros_like(x)
    ky = torch.zeros_like(x)
    # layers along y: collector / electrode / separator
    mask1 = (y < Ly / 10)
    mask2 = (y >= Ly / 10) & (y < 8 * Ly / 10)
    mask3 = (y >= 8 * Ly / 10)
    kx[mask1], ky[mask1] = k_regions['collector']
    kx[mask2], ky[mask2] = k_regions['electrode']
    kx[mask3], ky[mask3] = k_regions['separator']
    return kx, ky


def rate_constants(T):
    """Arrhenius rate constants k_i(T) of the 4 stages [1/s], shape (N, 4)"""
    # clamp T so exp(-E/RT) cannot blow up when L-BFGS tries a crazy step
    # (nothing physical is outside 250-1300 K, the adiabatic limit is ~1000 K)
    T_phys = torch.clamp(T, 250.0, 1300.0)
    return k0_coef.to(device) * torch.exp(-E_act.to(device) / (R_gas * T_phys))


def reaction_rates(T, y_state):
    """Reaction rate of each stage, r_i = k_i(T) * y_i [1/s]"""
    return rate_constants(T) * y_state


def compute_exothermic_heat(T, y_state):
    """Volumetric heat release q = sum_i H_i * r_i [W/m^3]. The same r_i also consumes y_i."""
    return torch.sum(H_vol.to(device) * reaction_rates(T, y_state), dim=1, keepdim=True)


def pde_scales(model, x, y, t):
    """Size of the heat and kinetics residuals at these points (no gradient).

    Used as fixed divisors in the L-BFGS stage. With scales that move with the parameters the
    gradient is not the gradient of the loss any more and the line search stalls.
    """
    with torch.no_grad():
        T, y_state = model(x, y, t)
        r = reaction_rates(T, y_state)
        q_exo = torch.sum(H_vol.to(device) * r, dim=1, keepdim=True)
    return rho_cp * T_TOL / model.dt + q_exo.abs(), Y_TOL / model.dt + r


# losses
def loss_pde(model, x, y, t, scales=None, weights=None, per_point=False):
    x.requires_grad_(True)
    y.requires_grad_(True)
    t.requires_grad_(True)

    T, y_state = model(x, y, t)
    kx, ky = select_conductivity(x, y)
    ones = torch.ones_like(T)

    T_t = grad(T, t, grad_outputs=ones, create_graph=True)[0]
    T_x = grad(T, x, grad_outputs=ones, create_graph=True)[0]
    T_y = grad(T, y, grad_outputs=ones, create_graph=True)[0]

    q_exo = compute_exothermic_heat(T, y_state)

    # Heat equation: rho*cp*dT/dt = div(k grad T) + q_exo
    res_thermal = rho_cp * T_t \
                  - grad(kx * T_x, x, grad_outputs=ones, create_graph=True)[0] \
                  - grad(ky * T_y, y, grad_outputs=ones, create_graph=True)[0] \
                  - q_exo

    # Kinetics: dy_i/dt + r_i = 0
    dy_dt = torch.cat(
        [grad(y_state[:, i:i+1], t, grad_outputs=ones, create_graph=True)[0] for i in range(4)],
        dim=1)
    r = reaction_rates(T, y_state)
    res_kinetics = dy_dt + r

    # relative residuals: divide by a natural scale (window length) plus the local reaction
    # size, so the loss stays order 1 where the reactions are stiff. The scales follow the
    # prediction (no gradient through them) unless `scales` from pde_scales() is given.
    if scales is None:
        scales = (rho_cp * T_TOL / model.dt + q_exo.detach().abs(), Y_TOL / model.dt + r.detach())
    scale_thermal, scale_kin = scales
    # per point: heat residual + mean kinetics residual of the 4 reactions
    point = (res_thermal / scale_thermal) ** 2 + torch.mean((res_kinetics / scale_kin) ** 2,
                                                          dim=1, keepdim=True)
    if per_point:
        return point
    if weights is not None:
        return torch.mean(weights * point)
    return torch.mean(point)


def loss_bc(model, x_bc, y_bc, t_bc):
    x_bc = x_bc.clone().detach().requires_grad_()
    y_bc = y_bc.clone().detach().requires_grad_()
    t_bc = t_bc.clone().detach().requires_grad_()

    # Left edge (x=0): Dirichlet BC enforced by the network structure

    # Right edge (x=Lx): convective heat loss, -k dT/dx = h (T - T_inf)
    xR = (Lx * torch.ones_like(y_bc)).clone().detach().requires_grad_()
    TR, _ = model(xR, y_bc, t_bc)
    TR_x = grad(TR, xR, grad_outputs=torch.ones_like(TR), create_graph=True)[0]
    kxR, _ = select_conductivity(xR, y_bc)
    bc_right = torch.mean(((-kxR * TR_x - h_conv * (TR - T_inf)) / flux_ref) ** 2)

    # Bottom edge (y=0): insulated
    y0 = torch.zeros_like(x_bc).clone().detach().requires_grad_()
    Tb, _ = model(x_bc, y0, t_bc)
    Tb_y = grad(Tb, y0, grad_outputs=torch.ones_like(Tb), create_graph=True)[0]
    bc_bottom = torch.mean((Tb_y / grad_ref) ** 2)

    # Top edge (y=Ly): insulated
    yT = (Ly * torch.ones_like(x_bc)).clone().detach().requires_grad_()
    Tt, _ = model(x_bc, yT, t_bc)
    Tt_y = grad(Tt, yT, grad_outputs=torch.ones_like(Tt), create_graph=True)[0]
    bc_top = torch.mean((Tt_y / grad_ref) ** 2)

    return bc_right + bc_bottom + bc_top


def sample_x(n):
    """Half uniform, half clustered at the hot edge where the reactions happen"""
    uniform = torch.rand(n // 2, 1) * Lx
    clustered = torch.rand(n - n // 2, 1) ** 3 * Lx
    return torch.cat([uniform, clustered]).to(device)


def causal_weights(point_loss, t, t0, dt):
    """causal weights, Wang/Sankaran/Perdikaris 2022: a time bin gets exp(-eps * summed mean loss of
    the earlier bins), so late times count once early ones are fitted. no gradient, with a floor
    so late times never switch off completely
    """
    if CAUSAL_EPS <= 0:
        return torch.ones_like(point_loss)
    idx = ((t - t0) / dt * CAUSAL_BINS).long().clamp(0, CAUSAL_BINS - 1)[:, 0]
    loss = point_loss.detach()[:, 0]
    sums = torch.zeros(CAUSAL_BINS, device=loss.device).scatter_add_(0, idx, loss)
    counts = torch.zeros(CAUSAL_BINS, device=loss.device).scatter_add_(0, idx, torch.ones_like(loss))
    mean = sums / counts.clamp(min=1)
    earlier = torch.cumsum(mean, 0) - mean
    return torch.clamp(torch.exp(-CAUSAL_EPS * earlier), min=CAUSAL_FLOOR)[idx].unsqueeze(1)


def train_window(model, epochs, Nf=2000, Nb=500, lbfgs_iters=0):
    """One window: Adam (lr 1e-3 down to 1e-5), then optionally L-BFGS on fixed points"""
    opt = torch.optim.Adam(model.net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1.0 / epochs))
    t0, t1 = model.t_start, model.t_start + model.dt
    history = {'pde': [], 'bc': []}

    def batch(nf, nb):
        return (sample_x(nf), (torch.rand(nf, 1) * Ly).to(device),
                (t0 + torch.rand(nf, 1) * (t1 - t0)).to(device),
                sample_x(nb), (torch.rand(nb, 1) * Ly).to(device),
                (t0 + torch.rand(nb, 1) * (t1 - t0)).to(device))

    for epoch in range(epochs):
        x_f, y_f, t_f, x_bc, y_bc, t_bc = batch(Nf, Nb)

        pt = loss_pde(model, x_f, y_f, t_f, per_point=True)
        w_c = causal_weights(pt, t_f, t0, model.dt)
        L_pde = torch.mean(w_c * pt)
        L_bc = loss_bc(model, x_bc, y_bc, t_bc)
        loss = L_pde + L_bc

        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        history['pde'].append(L_pde.item())
        history['bc'].append(L_bc.item())
        if epoch % 250 == 0 or epoch == epochs - 1:
            print(f"  [{epoch}] Loss: {loss.item():.2e} | PDE: {L_pde:.2e} | BC: {L_bc:.2e}")

    if lbfgs_iters > 0:
        x_f, y_f, t_f, x_bc, y_bc, t_bc = batch(2 * Nf, 2 * Nb)
        rounds = 2          # scales are refreshed between the rounds
        for rnd in range(rounds):
            scales = pde_scales(model, x_f, y_f, t_f)
            weights = causal_weights(
                loss_pde(model, x_f, y_f, t_f, scales=scales, per_point=True), t_f, t0, model.dt)
            lbfgs = torch.optim.LBFGS(model.net.parameters(), lr=1.0,
                                      max_iter=lbfgs_iters // rounds, history_size=50,
                                      line_search_fn='strong_wolfe',
                                      tolerance_grad=1e-10, tolerance_change=1e-14)

            def closure():
                lbfgs.zero_grad()
                total = (loss_pde(model, x_f, y_f, t_f, scales=scales, weights=weights)
                         + loss_bc(model, x_bc, y_bc, t_bc))
                total.backward()
                return total

            snapshot = {name: v.clone() for name, v in model.net.state_dict().items()}
            before = closure().item()
            try:
                lbfgs.step(closure)
                after = closure().item()
            except RuntimeError:
                after = float('nan')
            # the line search sometimes jumps somewhere unphysical (NaN or a worse loss),
            # then just go back to the weights from before this round
            if not np.isfinite(after) or after > before:
                model.net.load_state_dict(snapshot)
                print(f"  L-BFGS round {rnd + 1}/{rounds}: rejected "
                      f"({before:.2e} -> {after:.2e}), weights restored")
                break
            print(f"  L-BFGS round {rnd + 1}/{rounds} ({lbfgs_iters // rounds} it, fixed scales): "
                  f"{before:.2e} -> {after:.2e}")
    return history


# Training: one window after the other
windows, history = [], {'pde': [], 'bc': []}
prev = None
for k, epochs in enumerate(EPOCHS):
    t_a, t_b = WINDOWS[k], WINDOWS[k + 1]
    print(f"Window {k + 1}/{len(EPOCHS)}: t in [{t_a:g}, {t_b:g}] s")
    w = ThermalPINN(LAYERS, prev=prev, t_start=t_a, dt=t_b - t_a).to(device)
    h = train_window(w, epochs, lbfgs_iters=LBFGS_ITERS)
    for p in w.parameters():          # frozen, it is only the start state for the next window
        p.requires_grad_(False)
    windows.append(w)
    prev = w
    history['pde'] += h['pde']
    history['bc'] += h['bc']

model = MarchingPINN(windows)
model.eval()

epochs_axis = range(len(history['pde']))
bounds = np.cumsum(EPOCHS)[:-1]
for key, color, title in (('pde', 'b', 'PDE Residual Loss'), ('bc', 'r', 'Boundary Condition Loss')):
    plt.figure(figsize=(6, 4))
    plt.plot(epochs_axis, history[key], color + '-', linewidth=0.6)
    for b in bounds:
        plt.axvline(b, color='gray', linestyle=':')
    plt.yscale('log')
    plt.xlabel('Epoch (dotted lines: next time window)')
    plt.ylabel(f'{title} (log scale)')
    plt.title(f'{title} during Training')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

print("Training complete.")


# %%
# Evaluation
def predict_grid(t_value, x_np, y_np):
    """Model on a regular (x, y) grid at one time: T [nx, ny] and y [4, nx, ny]"""
    X, Y = np.meshgrid(x_np, y_np, indexing='ij')
    xt = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
    yt = torch.tensor(Y.reshape(-1, 1), dtype=torch.float32, device=device)
    tt = torch.full_like(xt, float(t_value))
    with torch.no_grad():
        T, ys = model(xt, yt, tt)
    return (T.cpu().numpy().reshape(len(x_np), len(y_np)),
            ys.cpu().numpy().T.reshape(4, len(x_np), len(y_np)))


def compare_with_reference(path='data/reference_fd.npz', active_x=0.015):
    """Error of the PINN against the finite-volume solution from reference_fd.py"""
    if not os.path.exists(path):
        print(f"No reference found. Run `python reference_fd.py` first to create {path}.")
        return None
    ref = np.load(path)
    x, y, t_ref, T_ref, Y_ref = ref['x'], ref['y'], ref['t'], ref['T'], ref['Y']
    near = x < active_x                    # region where the heating and reactions happen
    print(f"\nPINN vs finite-volume reference (rows: time; 'near' = x < {active_x * 1e3:.0f} mm)")
    print(f"{'t [s]':>6} {'T rmse':>8} {'T max':>8} {'T rmse near':>12} "
          f"{'y rmse near (4 reactions)':>34}")
    for ti, tv in enumerate(t_ref):
        if tv > t_end:
            continue                       # beyond the trained windows
        T_p, Y_p = predict_grid(tv, x, y)
        dT = T_p - T_ref[ti]
        dY = Y_p - Y_ref[ti]
        y_rmse = np.sqrt((dY[:, near, :] ** 2).mean(axis=(1, 2)))
        print(f"{tv:6.0f} {np.sqrt((dT ** 2).mean()):8.2f} {np.abs(dT).max():8.1f} "
              f"{np.sqrt((dT[near] ** 2).mean()):12.2f}   " + " ".join(f"{v:6.3f}" for v in y_rmse))
    return ref


ref = compare_with_reference()

x_plot = np.linspace(0, Lx, 1000)
y_plot = np.linspace(0, Ly, 500)
T_grid, _ = predict_grid(t_end, x_plot, y_plot)
X, Y = np.meshgrid(x_plot, y_plot, indexing='ij')

plt.figure(figsize=(8, 4))
cp = plt.contourf(X, Y, T_grid, 50, cmap='hot_r')
plt.colorbar(cp, label='Temperature [K]')
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.title(f'Temperature Distribution at t = {t_end:g} s')
plt.tight_layout()
plt.show()

if ref is not None:
    jm = len(ref['y']) // 2
    plt.figure(figsize=(7, 4))
    for tv, color in ((10.0, 'tab:blue'), (30.0, 'tab:red')):
        if tv > t_end:
            continue
        ti = int(np.argmin(np.abs(ref['t'] - tv)))
        T_p, _ = predict_grid(tv, ref['x'], ref['y'])
        plt.plot(ref['x'] * 1e3, ref['T'][ti][:, jm], color=color, linestyle='-',
                 label=f'reference, t={tv:g} s')
        plt.plot(ref['x'] * 1e3, T_p[:, jm], color=color, linestyle='--',
                 label=f'PINN, t={tv:g} s')
    plt.xlim(0, 30)
    plt.xlabel('x [mm]')
    plt.ylabel('T [K] at mid-height')
    plt.title('PINN vs finite-volume reference')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# %%


# ISC initiation (nail penetration): heating ramps up while the separator is damaged and stops
# once it is fully shorted, then the reactions have to carry on. Not in loss_pde yet,
# ISC_ENABLED is not used anywhere.

def isc_heat_ramp(x, t, Q_max=1e7, tau_ISC=5.0, t_isc_end=15.0):
    """ISC joule heat [W/m^3] in the nail zone, Q_max*(1 - exp(-t/tau)) until t_isc_end, then 0. x, t: (N, 1)"""
    # nail zone, x < 5 mm
    isc_zone = (x < 0.005).float()

    # exponential ramp: 0 at t=0, 63% of Q_max at t=tau, 99% at 5*tau
    ramp = 1.0 - torch.exp(-t / tau_ISC)

    # after t_isc_end the separator is fully shorted and the heating stops
    active = (t <= t_isc_end).float()

    return Q_max * ramp * active * isc_zone

# parameters of the ISC heat; the flag is for later, when it goes into loss_pde
ISC_ENABLED = False
ISC_PARAMS = {
    'Q_max': 1e7,      # Maximum resistive heat [W/m³]
    'tau': 5.0,        # Time constant for resistance growth [s]
    't_end': 15.0      # Time when separator is fully breached [s]
}
