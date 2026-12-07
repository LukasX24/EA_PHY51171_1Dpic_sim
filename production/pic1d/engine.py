"""Unified time-stepping engine for 1D1V Electrostatic PIC simulations."""

from __future__ import annotations
from dataclasses import dataclass, field
import time
import warnings
import numpy as np

from .solver import (
    deposit_charge_shape,
    interpolate_field_shape,
    solve_field_fft,
    solve_potential_fft,
)
from .initializers import ParticleState

@dataclass
class SimulationConfig:
    """Physical and numerical parameters for a 1D1V PIC run."""
    L: float
    Nx: int
    Np: int
    dt: float
    n_steps: int | None = None
    T_end: float | None = None
    q: float | None = None
    m: float | None = None
    shape_order: int = 1
    k_filter: bool = False
    track_mode: int | None = None
    record_grid: bool = False
    record_psd: bool = False
    snapshot_count: int = 0
    snapshot_stride_part: int | None = None
    snapshot_store_v_all: bool = False
    blowup_cap: float | None = None
    check_stability: bool = False

    def __post_init__(self) -> None:
        if self.n_steps is None:
            if self.T_end is None:
                raise ValueError("Provide either n_steps or T_end.")
            self.n_steps = int(np.ceil(self.T_end / self.dt))
            # Unit-plasma-frequency normalization (wp = 1) when invoked via T_end
            if self.q is None:
                self.q = -self.L / self.Np
            if self.m is None:
                self.m = self.L / self.Np
        else:
            if self.q is None:
                self.q = -1.0
            if self.m is None:
                self.m = 1.0
                
    @property
    def dx(self) -> float:
        return self.L / self.Nx

    @property
    def n0(self) -> float:
        return self.Np / self.L

    @property
    def wp(self) -> float:
        return float(np.sqrt(self.n0 * (self.q ** 2) / self.m))

    @property
    def Tp(self) -> float:
        return float(2.0 * np.pi / self.wp)

    @property
    def x_grid(self) -> np.ndarray:
        return np.linspace(0.0, self.L, self.Nx, endpoint=False)


@dataclass
class SimulationResult:
    """Time-series diagnostics and phase-space snapshots from a PIC simulation."""
    config: SimulationConfig
    t: np.ndarray
    t_wp: np.ndarray
    KE: np.ndarray
    PE: np.ndarray
    TE: np.ndarray
    KE_sp0: np.ndarray | None = None
    KE_sp1: np.ndarray | None = None
    P_tot: np.ndarray | None = None
    E_rms: np.ndarray | None = None
    Ek_complex: np.ndarray | None = None
    E_xt: np.ndarray | None = None
    rho_xt: np.ndarray | None = None
    E_psd_mean: np.ndarray | None = None
    snapshots: dict = field(default_factory=dict)
    blew_up: bool = False
    valid_steps: int = 0
    cpu_time_s: float = 0.0
    x_final: np.ndarray | None = None
    v_final: np.ndarray | None = None

    @property
    def Ek_real(self) -> np.ndarray | None:
        return np.real(self.Ek_complex) if self.Ek_complex is not None else None

    @property
    def Ek_imag(self) -> np.ndarray | None:
        return np.imag(self.Ek_complex) if self.Ek_complex is not None else None

    @property
    def Ek_abs(self) -> np.ndarray | None:
        return np.abs(self.Ek_complex) if self.Ek_complex is not None else None


def run_pic_simulation(
    cfg: SimulationConfig,
    init_state: ParticleState,
) -> SimulationResult:
    """Execute a 1D1V Leapfrog PIC simulation matching phy_ea_3a_2.py conventions."""
    dx = cfg.dx
    n0 = cfg.n0
    wp = cfg.wp
    n_steps = cfg.n_steps

    if cfg.check_stability and wp * cfg.dt >= 2.0:
        warnings.warn(
            f"Leapfrog instability risk: wp * dt = {wp * cfg.dt:.3f} >= 2.0",
            RuntimeWarning,
            stacklevel=2,
        )

    x = init_state.x.copy()
    v = init_state.v.copy()
    species = init_state.species
    has_two_species = species is not None and np.any(species == 1)
    if has_two_species:
        sp0_idx = np.where(species == 0)[0]
        sp1_idx = np.where(species == 1)[0]

    t_arr = np.arange(n_steps, dtype=np.float64) * cfg.dt
    KE_arr = np.zeros(n_steps, dtype=np.float64)
    PE_arr = np.zeros(n_steps, dtype=np.float64)
    TE_arr = np.zeros(n_steps, dtype=np.float64)
    P_arr = np.zeros(n_steps, dtype=np.float64)
    E_rms_arr = np.zeros(n_steps, dtype=np.float64)
    KE_sp0 = np.zeros(n_steps, dtype=np.float64) if has_two_species else None
    KE_sp1 = np.zeros(n_steps, dtype=np.float64) if has_two_species else None

    Ek_complex = np.zeros(n_steps, dtype=np.complex128) if cfg.track_mode is not None else None
    E_xt = np.zeros((n_steps, cfg.Nx), dtype=np.float64) if cfg.record_grid else None
    rho_xt = np.zeros((n_steps, cfg.Nx), dtype=np.float64) if cfg.record_grid else None
    E_spec_accum = np.zeros(cfg.Nx // 2 + 1, dtype=np.float64) if cfg.record_psd else None

    # Snapshot setup
    snapshots: dict = {
        "x": [], "v": [], "x0": [], "v0": [], "x1": [], "v1": [],
        "v_all": [], "E": [], "phi": [], "rho": [], "t_wp": [], "step": [],
    }
    snap_interval = (
        max(1, n_steps // max(1, cfg.snapshot_count - 1))
        if cfg.snapshot_count > 0
        else None
    )
    stride = cfg.snapshot_stride_part or max(1, cfg.Np // 6000)

    def _record_step(step_idx: int, x_curr: np.ndarray, v_sync: np.ndarray, rho_curr: np.ndarray, E_curr: np.ndarray) -> None:
        nonlocal E_spec_accum
        ke = 0.5 * cfg.m * np.sum(v_sync ** 2)
        pe = 0.5 * np.sum(E_curr ** 2) * dx
        KE_arr[step_idx] = ke
        PE_arr[step_idx] = pe
        TE_arr[step_idx] = ke + pe
        P_arr[step_idx] = cfg.m * np.sum(v_sync)
        E_rms_arr[step_idx] = float(np.sqrt(np.mean(E_curr ** 2)))

        if has_two_species:
            KE_sp0[step_idx] = 0.5 * cfg.m * np.sum(v_sync[sp0_idx] ** 2)
            KE_sp1[step_idx] = 0.5 * cfg.m * np.sum(v_sync[sp1_idx] ** 2)

        if cfg.track_mode is not None:
            Ek_complex[step_idx] = np.fft.fft(E_curr)[cfg.track_mode] / cfg.Nx

        if cfg.record_grid:
            E_xt[step_idx] = E_curr
            rho_xt[step_idx] = rho_curr

        if cfg.record_psd:
            E_k_r = np.fft.rfft(E_curr) / cfg.Nx
            E_spec_accum += np.abs(E_k_r) ** 2

        if snap_interval is not None and (step_idx % snap_interval == 0 or step_idx == n_steps - 1):
            snapshots["x"].append(x_curr[::stride].copy())
            snapshots["v"].append(v_sync[::stride].copy())
            if has_two_species:
                s0 = max(1, len(sp0_idx) // 4500) if cfg.snapshot_stride_part is None else cfg.snapshot_stride_part
                s1 = max(1, len(sp1_idx) // 4000) if cfg.snapshot_stride_part is None else cfg.snapshot_stride_part
                snapshots["x0"].append(x_curr[sp0_idx[::s0]].copy())
                snapshots["v0"].append(v_sync[sp0_idx[::s0]].copy())
                snapshots["x1"].append(x_curr[sp1_idx[::s1]].copy())
                snapshots["v1"].append(v_sync[sp1_idx[::s1]].copy())
            if cfg.snapshot_store_v_all:
                snapshots["v_all"].append(v_sync.copy())
            snapshots["E"].append(E_curr.copy())
            snapshots["phi"].append(solve_potential_fft(rho_curr, cfg.Nx, dx))
            snapshots["rho"].append(rho_curr.copy())
            snapshots["t_wp"].append(step_idx * cfg.dt * wp)
            snapshots["step"].append(step_idx)

    t_cpu_start = time.perf_counter()

    # Step 0 fields BEFORE backward half-step push
    rho_0 = deposit_charge_shape(x, cfg.q, cfg.Nx, dx, n0, order=cfg.shape_order)
    E_grid = solve_field_fft(rho_0, cfg.Nx, dx, k_filter=cfg.k_filter)
    E_p = interpolate_field_shape(x, E_grid, cfg.Nx, dx, order=cfg.shape_order)
    _record_step(0, x, v, rho_0, E_grid)

    v_half = v - 0.5 * (cfg.q / cfg.m) * E_p * cfg.dt

    blew_up = False
    valid_steps = n_steps
    v_sync = v.copy()

    for step in range(1, n_steps):
        v_half = v_half + (cfg.q / cfg.m) * E_p * cfg.dt
        x = np.mod(x + v_half * cfg.dt, cfg.L)

        rho = deposit_charge_shape(x, cfg.q, cfg.Nx, dx, n0, order=cfg.shape_order)
        E_grid = solve_field_fft(rho, cfg.Nx, dx, k_filter=cfg.k_filter)
        E_p = interpolate_field_shape(x, E_grid, cfg.Nx, dx, order=cfg.shape_order)

        v_sync = v_half + 0.5 * (cfg.q / cfg.m) * E_p * cfg.dt
        _record_step(step, x, v_sync, rho, E_grid)

        if cfg.blowup_cap is not None and (not np.isfinite(TE_arr[step]) or TE_arr[step] > cfg.blowup_cap * TE_arr[0]):
            blew_up = True
            valid_steps = step + 1
            if snap_interval is not None and snapshots["step"][-1] != step:
                snapshots["x"].append(x[::stride].copy())
                snapshots["v"].append(v_sync[::stride].copy())
                snapshots["E"].append(E_grid.copy())
                snapshots["phi"].append(solve_potential_fft(rho, cfg.Nx, dx))
                snapshots["rho"].append(rho.copy())
                snapshots["t_wp"].append(step * cfg.dt * wp)
                snapshots["step"].append(step)
            break

    cpu_time_s = time.perf_counter() - t_cpu_start

    return SimulationResult(
        config=cfg,
        t=t_arr[:valid_steps],
        t_wp=t_arr[:valid_steps] * wp,
        KE=KE_arr[:valid_steps],
        PE=PE_arr[:valid_steps],
        TE=TE_arr[:valid_steps],
        KE_sp0=KE_sp0[:valid_steps] if has_two_species else None,
        KE_sp1=KE_sp1[:valid_steps] if has_two_species else None,
        P_tot=P_arr[:valid_steps],
        E_rms=E_rms_arr[:valid_steps],
        Ek_complex=Ek_complex[:valid_steps] if cfg.track_mode is not None else None,
        E_xt=E_xt[:valid_steps] if cfg.record_grid else None,
        rho_xt=rho_xt[:valid_steps] if cfg.record_grid else None,
        E_psd_mean=(E_spec_accum / valid_steps) if cfg.record_psd else None,
        snapshots=snapshots,
        blew_up=blew_up,
        valid_steps=valid_steps,
        cpu_time_s=cpu_time_s,
        x_final=x,
        v_final=v_sync,
    )