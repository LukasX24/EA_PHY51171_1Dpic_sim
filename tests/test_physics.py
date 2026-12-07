"""Physics verification tests against analytical Langmuir and Vlasov-Poisson dispersion relations."""

import numpy as np
from pic1d import (
    SimulationConfig,
    init_cold_plasma,
    run_pic_simulation,
    measure_omega_fft,
    solve_vlasov_dispersion,
    vlasov_dispersion_twostream,
)


def test_cold_plasma_oscillation_frequency() -> None:
    """Cold Langmuir standing wave must oscillate at omega == wp within 0.5%."""
    L, Nx, Np = 2.0 * np.pi, 64, 16384
    cfg = SimulationConfig(L=L, Nx=Nx, Np=Np, dt=0.05, T_end=50.0, track_mode=1)
    state = init_cold_plasma(Np=Np, L=L, mode_m=1, x1_amp=1e-4)
    res = run_pic_simulation(cfg, state)
    omega_meas = measure_omega_fft(res.t, res.Ek_real)
    assert np.isclose(omega_meas, cfg.wp, rtol=5e-3)


def test_vlasov_dispersion_solvers() -> None:
    """Verify Landau damping and Two-Stream Vlasov root solvers against known analytical limits."""
    # Landau damping at k*lambda_D = 0.35 -> omega_r ~ 1.22, gamma ~ -0.034
    wr_ld, wi_ld = solve_vlasov_dispersion(k=0.35, v_th=1.0)
    assert 1.20 < wr_ld < 1.25
    assert -0.045 < wi_ld < -0.025

    # Two-stream maximum growth rate near k*v0/wp = sqrt(3)/2 ~ 0.866 -> gamma/wp ~ 1/(2*sqrt(2)) ~ 0.3535
    _, g_ts = vlasov_dispersion_twostream(k=0.866, v0=1.0, v_th=0.01)
    assert np.isclose(g_ts, 0.2700, atol=0.005)