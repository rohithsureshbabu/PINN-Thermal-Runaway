# %%
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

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

# Time horizon and reference scales. Each loss term is divided by the natural
# size of its quantity, so all terms are O(1) and need no hand-tuned weights.
t_end    = 30.0                                # s, training covers t in [0, t_end]
t_ramp   = 1.0                                 # s, time constant of the hot-edge ramp-up
dT_ref   = T_surface - T0                      # K, temperature scale
q_ref    = rho_cp * dT_ref / t_end             # W/m^3, volumetric heat scale
flux_ref = h_conv * (T_surface - T_inf)        # W/m^2, boundary heat flux scale
grad_ref = dT_ref / Ly                         # K/m, temperature gradient scale



# network
class ThermalPINN(nn.Module):
    def __init__(self, layers):
        super().__init__()
        net = []
        for i in range(len(layers) - 2):
            net += [nn.Linear(layers[i], layers[i + 1]), nn.Sigmoid()] # Linear and Sigmoid
        net += [nn.Linear(layers[-2], layers[-1])] # Final linear layer for output
        self.net = nn.Sequential(*net)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, y, t):
        # Inputs are scaled to [0, 1] so the sigmoid layers see comparable ranges.
        # Gradients are still taken with respect to the physical x, y, t.
        inp = torch.cat([x / Lx, y / Ly, t / t_end], dim=1)
        raw_out = self.net(inp)

        # Temperature. Built so that both conditions hold exactly:
        #   t = 0  ->  T = T0                      (initial condition)
        #   x = 0  ->  T = T0 + dT_ref*w(t)        (hot edge, ramps to T_surface)
        # w(t) rises from 0 to 1 within a few t_ramp, so the corner jump between the
        # 298 K cell and the 500 K edge is spread over about a second instead of
        # being a discontinuity the network cannot represent.
        w = 1.0 - torch.exp(-t / t_ramp)
        xn = x / Lx
        T = T0 + w * dT_ref * ((1.0 - xn) + xn * raw_out[:, 0:1])

        # Reaction state (remaining mass fraction of the 4 stages). Starts exactly at
        # the initial mass fraction, stays positive and can only deplete.
        rate = torch.nn.functional.softplus(raw_out[:, 1:5])
        y_state = initial_mass.to(x.device) * torch.exp(-(t / t_end) * rate)

        return T, y_state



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

def reaction_rates(T, y_state):
    """Reaction rate of each stage, r_i = k_i(T) * y_i [1/s]"""
    k = k0_coef.to(device) * torch.exp(-E_act.to(device) / (R_gas * T))
    return k * y_state


def compute_exothermic_heat(T, y_state):
    """Volumetric heat release q = sum_i H_i * r_i [W/m^3]. The same r_i also consumes y_i."""
    return torch.sum(H_vol.to(device) * reaction_rates(T, y_state), dim=1, keepdim=True)


# losses
def loss_pde(model, x, y, t):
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
    res_kinetics = dy_dt + reaction_rates(T, y_state)

    # Relative residuals: each is divided by its natural scale plus the local
    # reaction magnitude. That keeps the loss O(1) even where the reaction terms
    # are stiff (hot, fast-reacting regions), and the exact solution still has zero loss.
    scale_thermal = q_ref + q_exo.detach().abs()
    scale_kin = 1.0 / t_end + reaction_rates(T, y_state).detach()
    loss_thermal = torch.mean((res_thermal / scale_thermal) ** 2)
    loss_kin = torch.mean((res_kinetics / scale_kin) ** 2)

    return loss_thermal + loss_kin


def loss_ic(model, x, y):
    t0 = torch.zeros_like(x)
    T_pred, y_pred = model(x, y, t0)

    loss_T = torch.mean(((T_pred - T0) / dT_ref) ** 2)
    loss_y = torch.mean((y_pred - initial_mass.to(device)) ** 2)

    return loss_T + loss_y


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


# training
model = ThermalPINN([3, 60, 60, 60, 5]).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
# Decay the learning rate smoothly (1e-3 -> about 1e-5 over 10 000 epochs); the
# stiff reaction terms make a constant step size jitter around the minimum.
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99954)
loss_history, loss_pde_history, loss_ic_history, loss_bc_history = [], [], [], []

for epoch in range(10000):
    Nf, Nb = 2000, 500
    x_f = torch.rand(Nf, 1) * Lx
    y_f = torch.rand(Nf, 1) * Ly
    t_f = torch.rand(Nf, 1) * t_end
    x_f, y_f, t_f = [v.to(device) for v in (x_f, y_f, t_f)]

    x_bc = torch.rand(Nb, 1) * Lx
    y_bc = torch.rand(Nb, 1) * Ly
    t_bc = torch.rand(Nb, 1) * t_end
    x_bc, y_bc, t_bc = [v.to(device) for v in (x_bc, y_bc, t_bc)]

    L_pde = loss_pde(model, x_f, y_f, t_f)
    L_ic = loss_ic(model, torch.rand(Nb, 1).to(device) * Lx,
                   torch.rand(Nb, 1).to(device) * Ly)
    L_bc = loss_bc(model, x_bc, y_bc, t_bc)

    loss = L_pde + L_ic + L_bc

    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()

    loss_history.append(loss.item())
    loss_pde_history.append(L_pde.item())
    loss_ic_history.append(L_ic.item())
    loss_bc_history.append(L_bc.item())

    if epoch % 100 == 0:
        print(f"[{epoch}] Loss: {loss.item():.2e} | PDE: {L_pde:.2e} | IC: {L_ic:.2e} | BC: {L_bc:.2e}")

epochs = range(len(loss_pde_history))

# PDE Residual Loss
plt.figure(figsize=(6,4))
plt.plot(epochs, loss_pde_history, 'b-')
plt.yscale('log')
plt.xlabel('Epoch')
plt.ylabel('PDE Residual Loss (log scale)')
plt.title('PDE Residual Loss during Training')
plt.grid(True)
plt.tight_layout()
plt.show()

# Initial Condition Loss
plt.figure(figsize=(6,4))
plt.plot(epochs, loss_ic_history, 'g-')
plt.yscale('log')
plt.xlabel('Epoch')
plt.ylabel('Initial Condition Loss (log scale)')
plt.title('Initial Condition Loss during Training')
plt.grid(True)
plt.tight_layout()
plt.show()

# Boundary Condition Loss
plt.figure(figsize=(6,4))
plt.plot(epochs, loss_bc_history, 'r-')
plt.yscale('log')
plt.xlabel('Epoch')
plt.ylabel('Boundary Condition Loss (log scale)')
plt.title('Boundary Condition Loss during Training')
plt.grid(True)
plt.tight_layout()
plt.show()

print("Training complete.")

# %%
# Evaluation time
t_eval = t_end

# Grid resolution
nx, ny = 1000, 500
x = torch.linspace(0, Lx, nx)
y = torch.linspace(0, Ly, ny)
X, Y = torch.meshgrid(x, y, indexing='ij')  # Shape: (nx, ny)

# Flatten for model input
x_flat = X.reshape(-1, 1).to(device)
y_flat = Y.reshape(-1, 1).to(device)
t_flat = torch.full_like(x_flat, t_eval).to(device)

# Predict
model.eval()
with torch.no_grad():
    T_pred, y_pred = model(x_flat, y_flat, t_flat)

# Reshape to grid
T_grid = T_pred.cpu().numpy().reshape(nx, ny)

plt.figure(figsize=(8, 4))
cp = plt.contourf(X.cpu(), Y.cpu(), T_grid, 50, cmap='hot_r')
plt.colorbar(cp, label='Temperature [K]')
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.title(f'Temperature Distribution at t = {t_eval}s')
plt.tight_layout()
plt.show()


'''# Temperature along y at x = 0.001 m
x_val = 0.001
y_vals = torch.linspace(0, Ly, 100).reshape(-1, 1).to(device)
x_vals = torch.full_like(y_vals, x_val)
t_vals = torch.full_like(y_vals, t_eval)

with torch.no_grad():
    T_slice = model(x_vals, y_vals, t_vals).cpu().numpy()

plt.plot(y_vals.cpu().numpy(), T_slice)
plt.xlabel('y [m]')
plt.ylabel('T [K]')
plt.title(f'Temperature Profile at x = {x_val} m, t = {t_eval}s')
plt.grid(True)
plt.show()

fig = plt.figure(figsize=(10,5))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(X.cpu(), Y.cpu(), T_grid, cmap='hot')
ax.set_xlabel('x [m]')
ax.set_ylabel('y [m]')
ax.set_zlabel('T [K]')
ax.set_title(f'Temperature Surface at t = {t_eval}s')
plt.tight_layout()
plt.show()
'''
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
