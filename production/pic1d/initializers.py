"""Deterministic quiet-start and stochastic particle initializers for 1D1V PIC."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class ParticleState:
    """Initial phase-space coordinates and kinetic species label."""
    x: np.ndarray
    v: np.ndarray
    species: np.ndarray | None = None


def init_initial_two_beams(
    Np: int = 50000,
    L: float = 4.0 * np.pi,
    v0: float = 40.0,
    v_th: float = 15.0,
    seed: int = 42,
) -> ParticleState:
    """Initial exploratory two-beam setup with cos(8*pi*x/L) spatial perturbation."""
    np.random.seed(seed)
    x = np.random.uniform(0.0, L, Np)
    v = np.zeros(Np, dtype=np.float64)
    half_N = Np // 2
    v[:half_N] = v0 + v_th * np.random.randn(half_N)
    v[half_N:] = -v0 + v_th * np.random.randn(Np - half_N)
    x = np.mod(x + 0.01 * np.cos(8.0 * np.pi * x / L), L)
    species = np.concatenate([
        np.zeros(half_N, dtype=np.int8),
        np.ones(Np - half_N, dtype=np.int8),
    ])
    return ParticleState(x=x, v=v, species=species)


def init_quiet_maxwellian(
    Np: int,
    L: float,
    v_th: float = 0.0,
    mode_m: int = 1,
    delta_n: float = 1e-3,
    seed: int = 42,
) -> ParticleState:
    """Single-mode quiet-start uniform lattice + antithetic stationary Maxwellian."""
    rng = np.random.default_rng(seed)
    k = 2.0 * np.pi * mode_m / L
    dx_amp = delta_n / k
    x0 = np.linspace(0.0, L, Np, endpoint=False)
    x = np.mod(x0 + dx_amp * np.sin(k * x0), L)

    if v_th == 0.0:
        v = np.zeros(Np, dtype=np.float64)
    else:
        half = Np // 2
        v_half = v_th * rng.standard_normal(half)
        v = np.empty(Np, dtype=np.float64)
        v[0::2] = v_half
        v[1::2] = -v_half
        if Np % 2 == 1:
            v[-1] = 0.0
    return ParticleState(x=x, v=v)


def init_random_thermal(
    Np: int,
    L: float,
    v_th0: float,
    seed: int = 42,
) -> ParticleState:
    """Uniform random positions + zero-mean Maxwellian velocities (for heating & PPC sweeps)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, L, Np)
    v = v_th0 * rng.standard_normal(Np)
    v -= np.mean(v)
    return ParticleState(x=x, v=v)


def init_two_stream_eigenmode(
    Np: int,
    L: float,
    wp: float,
    v0: float,
    v_th: float,
    mode_m: int,
    delta_x_amp: float = 1e-3,
    seed: int = 42,
) -> tuple[ParticleState, float]:
    """Quiet-start counter-streaming beams seeded with the exact cold-beam unstable eigenmode."""
    rng = np.random.default_rng(seed)
    k = 2.0 * np.pi * mode_m / L
    kv0_wp = (k * v0) / wp

    if 0.0 < kv0_wp < 1.0:
        disc = np.sqrt(0.25 + 2.0 * (kv0_wp ** 2)) - 0.5 - (kv0_wp ** 2)
        gamma_th_wp = float(np.sqrt(max(0.0, disc)))
    else:
        gamma_th_wp = 0.0

    half_N = Np // 2
    x0_beam = np.linspace(0.0, L, half_N, endpoint=False)
    if gamma_th_wp > 0.0:
        g_abs = gamma_th_wp * wp
        theta = np.arctan2(g_abs, k * v0)
        xi_p, xi_m = delta_x_amp * np.exp(2j * theta), delta_x_amp * np.exp(-2j * theta)
        ph = np.exp(1j * k * x0_beam)
        dx1, dx2 = np.real(xi_p * ph), np.real(xi_m * ph)
        dv1 = np.real((g_abs + 1j * k * v0) * xi_p * ph)
        dv2 = np.real((g_abs - 1j * k * v0) * xi_m * ph)
    else:
        dx1 = dx2 = delta_x_amp * np.sin(k * x0_beam)
        dv1 = dv2 = np.zeros(half_N)

    x = np.empty(Np, dtype=np.float64)
    x[:half_N] = np.mod(x0_beam + dx1, L)
    x[half_N : 2 * half_N] = np.mod(x0_beam + dx2, L)
    if Np % 2 == 1:
        x[-1] = 0.0

    v = np.empty(Np, dtype=np.float64)
    if v_th == 0.0:
        v[:half_N] = v0
        v[half_N : 2 * half_N] = -v0
    else:
        q_N = half_N // 2
        dv_t1 = v_th * rng.standard_normal(q_N)
        v1 = np.empty(half_N)
        v1[0::2] = v0 + dv_t1
        v1[1::2] = v0 - dv_t1
        if half_N % 2 == 1:
            v1[-1] = v0

        dv_t2 = v_th * rng.standard_normal(q_N)
        v2 = np.empty(half_N)
        v2[0::2] = -v0 + dv_t2
        v2[1::2] = -v0 - dv_t2
        if half_N % 2 == 1:
            v2[-1] = -v0

        v[:half_N], v[half_N : 2 * half_N] = v1, v2

    if Np % 2 == 1:
        v[-1] = 0.0
    v[:half_N] += dv1
    v[half_N : 2 * half_N] += dv2

    species = np.concatenate([
        np.zeros(half_N, dtype=np.int8),
        np.ones(Np - half_N, dtype=np.int8),
    ])
    return ParticleState(x=x, v=v, species=species), gamma_th_wp


def init_bump_on_tail(
    Np: int,
    L: float,
    alpha_b: float = 0.05,
    v_th_c: float = 10.0,
    v_b: float = 62.0,
    v_th_b: float = 4.5,
    mode_m: int = 3,
    delta_x_amp: float = 1.5e-3,
    seed: int = 42,
) -> ParticleState:
    """Quiet-start dense Maxwellian core (1 - alpha_b) + fast drifting tail beam (alpha_b)."""
    rng = np.random.default_rng(seed)
    k = 2.0 * np.pi * mode_m / L
    N_beam = int(np.round(alpha_b * Np))
    N_core = Np - N_beam

    x0_c = np.linspace(0.0, L, N_core, endpoint=False)
    x_c = np.mod(x0_c + delta_x_amp * np.sin(k * x0_c), L)
    x0_b = np.linspace(0.0, L, N_beam, endpoint=False)
    x_b = np.mod(x0_b + delta_x_amp * np.sin(k * x0_b), L)
    x = np.concatenate([x_c, x_b])

    hc = N_core // 2
    vc_half = v_th_c * rng.standard_normal(hc)
    v_c = np.empty(N_core)
    v_c[0::2] = vc_half
    v_c[1::2] = -vc_half
    if N_core % 2 == 1:
        v_c[-1] = 0.0

    hb = N_beam // 2
    dvb_half = v_th_b * rng.standard_normal(hb)
    v_b_arr = np.empty(N_beam)
    v_b_arr[0::2] = v_b + dvb_half
    v_b_arr[1::2] = v_b - dvb_half
    if N_beam % 2 == 1:
        v_b_arr[-1] = v_b

    v = np.concatenate([v_c, v_b_arr])
    species = np.concatenate([
        np.zeros(N_core, dtype=np.int8),
        np.ones(N_beam, dtype=np.int8),
    ])
    return ParticleState(x=x, v=v, species=species)

def init_cold_plasma(
    Np: int,
    L: float,
    mode_m: int = 1,
    x1_amp: float = 1e-4,
    delta_n: float | None = None,
    seed: int = 42,
) -> ParticleState:
    """Backward-compatible wrapper for cold plasma oscillation tests (cos perturbation -> real Ek)."""
    k = 2.0 * np.pi * mode_m / L
    amp = (delta_n / k) if delta_n is not None else x1_amp
    x0 = (np.arange(Np, dtype=np.float64) + 0.5) * (L / Np)
    x = np.mod(x0 + amp * np.cos(k * x0), L)
    v = np.zeros(Np, dtype=np.float64)
    return ParticleState(x=x, v=v)


def init_warm_maxwellian(
    Np: int,
    L: float,
    v_th: float = 1.0,
    mode_m: int = 1,
    eps_n: float = 1e-3,
    quiet_start: bool = True,
    seed: int = 42,
) -> ParticleState:
    """Backward-compatible wrapper for warm Maxwellian plasma tests."""
    return init_quiet_maxwellian(Np=Np, L=L, v_th=v_th, mode_m=mode_m, delta_n=eps_n, seed=seed)

def init_two_stream(
    Np: int,
    L: float,
    v0: float = 1.0,
    v_th: float = 0.0,
    mode_m: int = 1,
    delta_x_amp: float = 1e-3,
    seed: int = 42,
    q: float = -1.0,
    m: float = 1.0,
) -> tuple[ParticleState, float]:
    """Backward-compatible wrapper for counter-streaming two-beam tests."""
    wp = float(np.sqrt((Np / L) * (q ** 2) / m))
    return init_two_stream_eigenmode(
        Np=Np, L=L, wp=wp, v0=v0, v_th=v_th, mode_m=mode_m, delta_x_amp=delta_x_amp, seed=seed
    )