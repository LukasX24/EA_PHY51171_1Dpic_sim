"""Unit tests for 1D1V PIC grid operators, Poisson solvers, and Leapfrog time-stepping."""

import numpy as np
import pytest
from pic1d import (
    deposit_charge_shape,
    interpolate_field_shape,
    solve_field_fft,
    solve_potential_fft,
    SimulationConfig,
    init_warm_maxwellian,
    run_pic_simulation,
)
from pic1d.initializers import init_cold_plasma, init_warm_maxwellian


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_charge_neutrality_all_shapes(order: int) -> None:
    """Total deposited charge including neutralizing ion background must integrate to zero."""
    rng = np.random.default_rng(7)
    L, Nx, Np, q = 2.0 * np.pi, 64, 4096, -1.0
    dx = L / Nx
    n0 = Np / L
    x = rng.uniform(0.0, L, size=Np)
    rho = deposit_charge_shape(x, q_part=q, Nx=Nx, dx=dx, n0=n0, order=order)
    assert np.isclose(np.sum(rho) * dx, 0.0, atol=1e-10)


def test_spectral_poisson_exactness() -> None:
    """FFT field and potential solvers must recover exact analytical sin/cos modes."""
    L, Nx = 2.0 * np.pi, 128
    dx = L / Nx
    x = np.linspace(0.0, L, Nx, endpoint=False)
    k = 3.0
    rho = np.cos(k * x)

    E = solve_field_fft(rho, Nx=Nx, dx=dx, k_filter=False)
    phi = solve_potential_fft(rho, Nx=Nx, dx=dx)

    np.testing.assert_allclose(E, np.sin(k * x) / k, atol=1e-12)
    np.testing.assert_allclose(phi, np.cos(k * x) / (k ** 2), atol=1e-12)


@pytest.mark.parametrize("order", [0, 1, 2, 3])
def test_momentum_conservation_symmetric_shapes(order: int) -> None:
    """Equal-weight deposition and interpolation guarantees zero self-force & momentum conservation."""
    L, Nx, Np = 2.0 * np.pi, 64, 8192
    cfg = SimulationConfig(L=L, Nx=Nx, Np=Np, dt=0.05, T_end=10.0, shape_order=order)
    state = init_warm_maxwellian(Np=Np, L=L, v_th=0.4, mode_m=1, eps_n=0.05, quiet_start=True, seed=99)
    res = run_pic_simulation(cfg, state)
    assert np.max(np.abs(res.P_tot - res.P_tot[0])) < 1e-11


def test_leapfrog_second_order_energy_scaling() -> None:
    """Halving dt must reduce max relative total energy error by ~4x (O(dt^2) slope ~ 2.0)."""
    L, Nx, Np, T_end = 2.0 * np.pi, 64, 8192, 10.0
    dts = [0.20, 0.10, 0.05]
    errs = []
    for dt in dts:
        cfg = SimulationConfig(L=L, Nx=Nx, Np=Np, dt=dt, T_end=T_end)
        state = init_cold_plasma(Np=Np, L=L, mode_m=1, x1_amp=0.05)
        res = run_pic_simulation(cfg, state)
        errs.append(np.max(np.abs(res.TE - res.TE[0])) / res.TE[0])

    slope, _ = np.polyfit(np.log10(dts), np.log10(errs), 1)
    assert 1.85 <= slope <= 2.15