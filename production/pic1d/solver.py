"""Core 1D1V PIC grid operators: B-spline deposition/interpolation & spectral Poisson solvers."""

from __future__ import annotations
import numpy as np


def deposit_charge_shape(
    x_pos: np.ndarray,
    q_part: float,
    Nx: int,
    dx: float,
    n0: float,
    order: int = 1,
) -> np.ndarray:
    """Deposit macroparticle charge density onto a periodic 1D grid using B-spline shapes.

    Parameters
    ----------
    x_pos : np.ndarray
        Particle positions in [0, L).
    q_part : float
        Macroparticle charge.
    Nx : int
        Number of spatial grid cells.
    dx : float
        Grid spacing L / Nx.
    n0 : float
        Neutralizing immobile ion background number density (with q_ion = -q_part).
    order : int, optional
        Shape function order: 0=NGP, 1=CIC, 2=TSC, 3=PCS.
    """
    rho = np.zeros(Nx, dtype=np.float64)
    scale = q_part / dx
    xi = x_pos / dx

    if order == 0:  # NGP
        i0 = np.floor(xi + 0.5).astype(np.int64) % Nx
        np.add.at(rho, i0, scale)

    elif order == 1:  # CIC
        i0 = np.floor(xi).astype(np.int64)
        f = xi - i0
        np.add.at(rho, i0 % Nx, (1.0 - f) * scale)
        np.add.at(rho, (i0 + 1) % Nx, f * scale)

    elif order == 2:  # TSC
        i0 = np.floor(xi + 0.5).astype(np.int64)
        d = xi - i0
        w_m1 = 0.5 * (0.5 - d) ** 2
        w_0 = 0.75 - d ** 2
        w_p1 = 0.5 * (0.5 + d) ** 2
        np.add.at(rho, (i0 - 1) % Nx, w_m1 * scale)
        np.add.at(rho, i0 % Nx, w_0 * scale)
        np.add.at(rho, (i0 + 1) % Nx, w_p1 * scale)

    elif order == 3:  # PCS
        i0 = np.floor(xi).astype(np.int64)
        f = xi - i0
        w_m1 = ((1.0 - f) ** 3) / 6.0
        w_0 = (3.0 * f ** 3 - 6.0 * f ** 2 + 4.0) / 6.0
        w_p1 = (-3.0 * f ** 3 + 3.0 * f ** 2 + 3.0 * f + 1.0) / 6.0
        w_p2 = (f ** 3) / 6.0
        np.add.at(rho, (i0 - 1) % Nx, w_m1 * scale)
        np.add.at(rho, i0 % Nx, w_0 * scale)
        np.add.at(rho, (i0 + 1) % Nx, w_p1 * scale)
        np.add.at(rho, (i0 + 2) % Nx, w_p2 * scale)

    else:
        raise ValueError(f"Unsupported shape order {order}; expected 0, 1, 2, or 3.")

    # Neutralizing background charge: rho_ion = -q_part * n0
    rho -= q_part * n0
    return rho


def interpolate_field_shape(
    x_pos: np.ndarray,
    E_grid: np.ndarray,
    Nx: int,
    dx: float,
    order: int = 1,
) -> np.ndarray:
    """Interpolate grid electric field to particle positions using symmetric B-spline weights."""
    xi = x_pos / dx

    if order == 0:  # NGP
        i0 = np.floor(xi + 0.5).astype(np.int64) % Nx
        return E_grid[i0]

    elif order == 1:  # CIC
        i0 = np.floor(xi).astype(np.int64)
        f = xi - i0
        return (1.0 - f) * E_grid[i0 % Nx] + f * E_grid[(i0 + 1) % Nx]

    elif order == 2:  # TSC
        i0 = np.floor(xi + 0.5).astype(np.int64)
        d = xi - i0
        w_m1 = 0.5 * (0.5 - d) ** 2
        w_0 = 0.75 - d ** 2
        w_p1 = 0.5 * (0.5 + d) ** 2
        return (
            w_m1 * E_grid[(i0 - 1) % Nx]
            + w_0 * E_grid[i0 % Nx]
            + w_p1 * E_grid[(i0 + 1) % Nx]
        )

    elif order == 3:  # PCS
        i0 = np.floor(xi).astype(np.int64)
        f = xi - i0
        w_m1 = ((1.0 - f) ** 3) / 6.0
        w_0 = (3.0 * f ** 3 - 6.0 * f ** 2 + 4.0) / 6.0
        w_p1 = (-3.0 * f ** 3 + 3.0 * f ** 2 + 3.0 * f + 1.0) / 6.0
        w_p2 = (f ** 3) / 6.0
        return (
            w_m1 * E_grid[(i0 - 1) % Nx]
            + w_0 * E_grid[i0 % Nx]
            + w_p1 * E_grid[(i0 + 1) % Nx]
            + w_p2 * E_grid[(i0 + 2) % Nx]
        )

    raise ValueError(f"Unsupported shape order {order}; expected 0, 1, 2, or 3.")


def solve_field_fft(
    rho: np.ndarray,
    Nx: int,
    dx: float,
    k_filter: bool = False,
) -> np.ndarray:
    """Solve 1D periodic Gauss's law dE/dx = rho (eps0 = 1) in Fourier space."""
    rho_k = np.fft.rfft(rho)
    k = 2.0 * np.pi * np.fft.rfftfreq(Nx, d=dx)
    E_k = np.zeros_like(rho_k, dtype=np.complex128)
    k_eff = k * np.sinc(k * dx / (2.0 * np.pi)) if k_filter else k
    E_k[1:] = rho_k[1:] / (1j * k_eff[1:])
    return np.fft.irfft(E_k, n=Nx)


def solve_potential_fft(rho: np.ndarray, Nx: int, dx: float) -> np.ndarray:
    """Solve 1D periodic Poisson equation d^2(phi)/dx^2 = -rho (eps0 = 1) in Fourier space."""
    rho_k = np.fft.rfft(rho)
    k = 2.0 * np.pi * np.fft.rfftfreq(Nx, d=dx)
    phi_k = np.zeros_like(rho_k, dtype=np.complex128)
    phi_k[1:] = rho_k[1:] / (k[1:] ** 2)
    return np.fft.irfft(phi_k, n=Nx)