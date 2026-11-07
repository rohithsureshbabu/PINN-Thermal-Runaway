"""Finite-volume reference solution of the same model as pinn.py, to judge the PINN against.

    rho*cp dT/dt = d/dx(kx dT/dx) + d/dy(ky dT/dy) + sum(H_i r_i),   dy_i/dt = -r_i

Same domain, layers, boundary conditions (hot edge ramped up to 500 K, convection at the
right end, insulated top and bottom) and initial state as the PINN.

Strang splitting: half reaction step, one implicit conduction step (sparse LU, factorised
once), half reaction step. The reaction step is done cell by cell and conserves energy.
A stiff BDF integrator stalled at the ignition, that is why it is done this way.

    python reference_fd.py            writes data/reference_fd.npz
    python reference_fd.py --verify   checks (analytic conduction, lumped ODE, BDF before
                                      ignition, time step and grid)
"""
import os
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix, identity
from scipy.sparse.linalg import splu

import kinetics

# Physical setup. Keep in sync with pinn.py.
Lx, Ly = 0.1, 0.02
T0, T_edge_final, T_inf = 298.0, 500.0, 298.0
rho_cp, h_conv = 2e6, 50.0
t_ramp = 1.0
K_REGIONS = {'collector': (200.0, 200.0), 'electrode': (5.0, 3.0), 'separator': (0.5, 0.2)}

A = np.array(kinetics.K0)
E = np.array(kinetics.E_ACT)
H = np.array(kinetics.H_VOL)
Y0 = np.array(kinetics.Y0)


def conductivities(yc):
    """kx, ky per row of cells, same layer rule as pinn.select_conductivity"""
    kx = np.where(yc < Ly / 10, K_REGIONS['collector'][0],
                  np.where(yc < 8 * Ly / 10, K_REGIONS['electrode'][0], K_REGIONS['separator'][0]))
    ky = np.where(yc < Ly / 10, K_REGIONS['collector'][1],
                  np.where(yc < 8 * Ly / 10, K_REGIONS['electrode'][1], K_REGIONS['separator'][1]))
    return kx.astype(float), ky.astype(float)


def edge_temperature(t):
    return T0 + (T_edge_final - T0) * (1.0 - np.exp(-t / t_ramp))


def conduction_operator(nx, ny, convection=True, k_uniform=None):
    """Returns sparse L and vectors f, c such that rho*cp dT/dt = L@T + f*T_edge(t) + c
    (cells are flattened as i*ny + j)
    """
    dx, dy = Lx / nx, Ly / ny
    yc = (np.arange(ny) + 0.5) * dy
    kx, ky = conductivities(yc)
    if k_uniform is not None:
        kx[:], ky[:] = k_uniform
    ky_face = 2 * ky[:-1] * ky[1:] / (ky[:-1] + ky[1:])      # harmonic mean between rows
    n = nx * ny
    idx = np.arange(n).reshape(nx, ny)
    rows, cols, vals = [], [], []
    diag = np.zeros((nx, ny))
    f = np.zeros((nx, ny))
    c = np.zeros((nx, ny))

    def couple(a, b, coeff):
        """Symmetric exchange between cell sets a and b with coefficient coeff."""
        rows.extend([a.ravel(), b.ravel()])
        cols.extend([b.ravel(), a.ravel()])
        vals.extend([coeff.ravel(), coeff.ravel()])

    cx = np.broadcast_to(kx / dx ** 2, (nx - 1, ny))
    couple(idx[:-1], idx[1:], cx)
    diag[:-1] -= cx
    diag[1:] -= cx
    cy = np.broadcast_to(ky_face / dy ** 2, (nx, ny - 1))
    couple(idx[:, :-1], idx[:, 1:], cy)
    diag[:, :-1] -= cy
    diag[:, 1:] -= cy

    diag[0] -= 2 * kx / dx ** 2          # Dirichlet face at x = 0
    f[0] += 2 * kx / dx ** 2
    if convection:                         # outflow at x = Lx through half a cell plus film
        g = 1.0 / (dx / (2 * kx) + 1.0 / h_conv)
        diag[-1] -= g / dx
        c[-1] += g / dx * T_inf

    rows.append(idx.ravel())
    cols.append(idx.ravel())
    vals.append(diag.ravel())
    L = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n, n)).tocsc()
    return L, f.ravel(), c.ravel()


def react(T, Y, h):
    """Implicit Euler step of the reactions in every cell, conserves energy exactly.

    Solve dT = sum_i H_i/rho_cp * Y_i * k_i(T+dT) h / (1 + k_i(T+dT) h). For explosive kinetics
    this has several roots: besides the physical one near dT=0 there is a fake "fully burnt"
    root that backward Euler allows once k*h is large. I take the lowest root (scan up from 0
    for the first sign change, then bisect inside that bracket).
    """
    cap = (H[:, None] * Y).sum(axis=0) / rho_cp
    HY = H[:, None] * Y / rho_cp

    def resid(dT):
        kh = A[:, None] * np.exp(-E[:, None] / (kinetics.R_GAS * (T + dT))) * h
        return dT - (HY * kh / (1.0 + kh)).sum(axis=0)

    offsets = np.concatenate([[0.0], np.logspace(-9, 0, 28)])
    first = np.full(T.shape, len(offsets) - 1)
    found = np.zeros(T.shape, dtype=bool)
    for m in range(1, len(offsets)):
        new = (resid(cap * offsets[m]) > 0) & ~found
        first[new] = m
        found |= new
    lo, hi = cap * offsets[first - 1], cap * offsets[first]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        above = resid(mid) > 0
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    T_new = T + 0.5 * (lo + hi)
    kh = A[:, None] * np.exp(-E[:, None] / (kinetics.R_GAS * T_new)) * h
    return T_new, Y / (1.0 + kh)


REFERENCE_TIMES = (0, 1, 3, 7, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 25, 27, 30)


def solve(nx=200, ny=40, t_eval=REFERENCE_TIMES, dt=0.005, reactions=True,
          convection=True, k_uniform=None, edge=edge_temperature):
    """Returns x, y, t, T[nt, nx, ny], Y[nt, 4, nx, ny]"""
    n = nx * ny
    L, f, c = conduction_operator(nx, ny, convection, k_uniform)
    lu = splu((identity(n, format='csc') - (dt / rho_cp) * L).tocsc())
    T = np.full(n, T0)
    Y = np.repeat(Y0[:, None], n, axis=1)

    t_eval = np.array(t_eval, dtype=float)
    out_T, out_Y = [], []
    t = 0.0
    for t_target in t_eval:
        steps = int(round((t_target - t) / dt))
        if abs(t + steps * dt - t_target) > 1e-9:
            raise ValueError("t_eval values must be multiples of dt")
        for _ in range(steps):
            if reactions:
                T, Y = react(T, Y, dt / 2)
            T = lu.solve(T + (dt / rho_cp) * (f * edge(t + dt) + c))
            if reactions:
                T, Y = react(T, Y, dt / 2)
            t += dt
        out_T.append(T.reshape(nx, ny).copy())
        out_Y.append(Y.reshape(4, nx, ny).copy())
    x = (np.arange(nx) + 0.5) * Lx / nx
    y = (np.arange(ny) + 0.5) * Ly / ny
    return x, y, t_eval, np.array(out_T), np.array(out_Y)


def solve_bdf(nx, ny, t_end):
    """Independent BDF solution (only good until the ignition), to cross-check solve()"""
    from scipy.integrate import solve_ivp
    n = nx * ny
    L, f, c = conduction_operator(nx, ny)
    from scipy.sparse import block_diag, csr_matrix, vstack, hstack  # noqa: F401

    def rhs(t, s):
        T, Y = s[:n], s[n:].reshape(4, n)
        r = A[:, None] * np.exp(-E[:, None] / (kinetics.R_GAS * np.maximum(T, 250.0))) * Y
        dT = (L @ T + f * edge_temperature(t) + c + H @ r) / rho_cp
        return np.concatenate([dT, (-r).ravel()])

    idx = np.arange(n)
    rows = [L.tocoo().row, idx, idx]
    cols = [L.tocoo().col, idx, idx]
    for k in range(4):
        yk = n * (k + 1) + idx
        rows += [idx, yk, yk]
        cols += [yk, idx, yk]
    r_, c_ = np.concatenate(rows), np.concatenate(cols)
    sp = coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(5 * n, 5 * n)).tocsr()
    s0 = np.concatenate([np.full(n, T0), np.repeat(Y0, n)])
    atol = np.concatenate([np.full(n, 1e-4), np.full(4 * n, 1e-9)])
    sol = solve_ivp(rhs, (0, t_end), s0, method='BDF', jac_sparsity=sp, rtol=1e-7, atol=atol)
    return sol.y[:n, -1].reshape(nx, ny), sol.y[n:, -1].reshape(4, nx, ny)


def verify():
    """Checks of the solver itself"""
    from scipy.special import erfc
    ok = True

    # 1. Conduction only, homogeneous slab, step edge: analytic erfc solution
    k = 5.0
    nx = 400
    x, _, _, T, _ = solve(nx, 4, (0, 10), dt=0.01, reactions=False, convection=False,
                          k_uniform=(k, k), edge=lambda t: T_edge_final)
    exact = T0 + (T_edge_final - T0) * erfc(x / (2 * np.sqrt(k / rho_cp * 10)))
    err = np.max(np.abs(T[-1][:, 1] - exact))
    print(f"1. conduction vs analytic erfc: max error {err:.2f} K (span 202 K)")
    ok &= err < 1.5

    # 2. Reactions only (adiabatic, no conduction): must match the lumped ODE of
    #    synthetic_data_generator.py (same kinetics), including the energy limit.
    from scipy.integrate import solve_ivp
    T_s, Y_s = np.array([400.0]), Y0[:, None].copy()
    for _ in range(int(400 / 0.02)):
        T_s, Y_s = react(T_s, Y_s, 0.02)
    def ode(t, s):
        r = A * np.exp(-E / (kinetics.R_GAS * s[0])) * np.maximum(s[1:], 0)
        return np.concatenate([[np.dot(H, r) / rho_cp], -r])
    ref = solve_ivp(ode, (0, 400), np.concatenate([[400.0], Y0]), method='LSODA', rtol=1e-9, atol=1e-12)
    err = abs(T_s[0] - ref.y[0, -1])
    print(f"2. lumped reactions at 400 s: splitting {T_s[0]:.1f} K vs LSODA {ref.y[0, -1]:.1f} K")
    ok &= err < 3.0

    # 3. Time-step and grid refinement of the full problem at t = 10 s and 30 s
    probes = [(0.001, 0.01), (0.002, 0.01), (0.005, 0.01), (0.01, 0.01), (0.03, 0.01)]

    def sample(res, nx_, ny_, ti):
        return np.array([res[3][ti][int(px / (Lx / nx_)), int(py / (Ly / ny_))] for px, py in probes])

    times = (0, 10, 30)
    runs = {}
    for name, (nx_, ny_, dt_) in {'100x20 dt=.01': (100, 20, 0.01), '100x20 dt=.005': (100, 20, 0.005),
                                  '200x40 dt=.005': (200, 40, 0.005)}.items():
        t0 = time.time()
        runs[name] = (solve(nx_, ny_, times, dt=dt_), nx_, ny_)
        r, a, b = runs[name]
        print(f"3. {name}: {time.time() - t0:.0f} s; T at probes, t=10 s {np.round(sample(r, a, b, 1), 1)}, "
              f"t=30 s {np.round(sample(r, a, b, 2), 1)}")
    for ti, label in ((1, '10 s'), (2, '30 s')):
        d_dt = np.max(np.abs(sample(*runs['100x20 dt=.01'], ti) - sample(*runs['100x20 dt=.005'], ti)))
        d_grid = np.max(np.abs(sample(*runs['100x20 dt=.005'], ti) - sample(*runs['200x40 dt=.005'], ti)))
        print(f"   t={label}: time-step effect {d_dt:.1f} K, grid effect {d_grid:.1f} K")

    # 4. Independent BDF solution at 6 s (before ignition) on the same grid
    Tb, Yb = solve_bdf(100, 20, 6.0)
    Ts = solve(100, 20, (0, 6), dt=0.005)[3][1]
    d = np.max(np.abs(Tb - Ts))
    print(f"4. splitting vs independent BDF at t = 6 s (before ignition): max difference {d:.2f} K")
    ok &= d < 3.0
    print("VERIFY (checks 1, 2 and 4 pass/fail; 3 is reported for judgement):", "PASS" if ok else "FAIL")
    return ok


def main():
    t0 = time.time()
    x, y, t, T, Y = solve()
    os.makedirs('data', exist_ok=True)
    np.savez('data/reference_fd.npz', x=x, y=y, t=t, T=T, Y=Y)
    print(f"Reference solved in {time.time() - t0:.0f} s, saved to data/reference_fd.npz")
    jm = len(y) // 2
    for ti, tt in enumerate(t):
        if tt in (10.0, 30.0):
            row = " | ".join(f"x={xp * 1e3:5.1f}mm T={T[ti, int(xp / (Lx / len(x))), jm]:6.1f}K"
                             for xp in (0.0005, 0.002, 0.005, 0.01, 0.05, 0.0995))
            print(f"t={tt:4.0f}s  {row}")
    i2, i50 = int(0.002 / (Lx / len(x))), int(0.05 / (Lx / len(x)))
    print("y at x=2mm,  t=30:", np.round(Y[-1, :, i2, jm], 3))
    print("y at x=50mm, t=30:", np.round(Y[-1, :, i50, jm], 3), "(initial", kinetics.Y0, ")")
    print(f"T range at t=30: {T[-1].min():.1f} .. {T[-1].max():.1f} K")
    print("time at which mid-height T first exceeds 600 K:")
    for xp in (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.0995):
        hot = np.where(T[:, int(xp / (Lx / len(x))), jm] > 600)[0]
        print(f"  x = {xp * 1e3:5.1f} mm: " + (f"{t[hot[0]]:g} s" if len(hot) else "not by 30 s"))


if __name__ == '__main__':
    if '--verify' in sys.argv:
        sys.exit(0 if verify() else 1)
    main()
