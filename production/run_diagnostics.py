"""Run Numerical Diagnostics 1-4 -> results/diag*.npz."""

from __future__ import annotations
from pathlib import Path
import time
import numpy as np

from pic1d import (
    SimulationConfig,
    init_quiet_maxwellian,
    init_random_thermal,
    run_pic_simulation,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SEED = 42


def run_diag1_energy_dt() -> None:
    """Axis 1: Energy Conservation & Leapfrog Stability across wp * dt."""
    wp_dt_list = [0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.4, 1.85, 1.95, 2.02, 2.06, 2.12, 2.20, 2.35, 2.50, 3.0, 5.0, 10.0]
    plot_wp_dt = [0.1, 1.0, 2.06, 10.0]
    Np, Nx, L, n_periods, v_th, mode, delta_n = 32000, 64, 4.0 * np.pi, 7.0, 2.5, 1, 1e-4

    t_start = time.perf_counter()
    wp = np.sqrt(Np / L)
    Tp = 2.0 * np.pi / wp

    max_err_list, gamma_meas_list, unstable_list = [], [], []
    payload: dict = {
        "wp_dt_list": np.array(wp_dt_list),
        "plot_wp_dt": np.array(plot_wp_dt),
        "n_periods": n_periods,
        "L": L, "Nx": Nx, "Np": Np, "wp": wp,
        "x_nodes": np.linspace(0.0, L, Nx, endpoint=False),
    }

    for idx, wdt in enumerate(wp_dt_list):
        dt = wdt / wp
        n_steps = max(6, int(np.round(n_periods * Tp / dt)))
        cfg = SimulationConfig(
            L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
            track_mode=mode, snapshot_count=65, blowup_cap=1e6,
        )
        state = init_quiet_maxwellian(Np=Np, L=L, v_th=v_th, mode_m=mode, delta_n=delta_n, seed=SEED)
        res = run_pic_simulation(cfg, state)

        W0 = float(res.TE[0])
        rel_err = (res.TE - W0) / W0
        max_rel_err = float(np.max(np.abs(rel_err)))
        is_unstable = bool(res.blew_up or max_rel_err > 0.25)

        gamma_num_wp = 0.0
        if is_unstable:
            E_k_abs = np.abs(res.Ek_complex)
            finite_mask = np.isfinite(E_k_abs) & (E_k_abs > 0.0)
            E_valid = E_k_abs[finite_mask]
            t_wp_valid = res.t_wp[finite_mask]
            if len(E_valid) >= 5:
                E_peak = np.max(E_valid)
                sat_cand = np.where(E_valid >= 0.15 * E_peak)[0]
                idx_end = int(sat_cand[0]) if len(sat_cand) > 0 else len(E_valid) - 1
                idx_start = 2 if idx_end >= 5 else 0
                idx_end = max(idx_end, min(len(E_valid) - 1, idx_start + 3))
                slope_e, _ = np.polyfit(
                    t_wp_valid[idx_start : idx_end + 1],
                    np.log(E_valid[idx_start : idx_end + 1]),
                    1,
                )
                gamma_num_wp = max(0.0, float(slope_e))

        max_err_list.append(max_rel_err)
        gamma_meas_list.append(gamma_num_wp)
        unstable_list.append(is_unstable)

        payload[f"t_wp_{idx}"] = res.t_wp
        payload[f"W_kin_{idx}"] = res.KE
        payload[f"W_elec_{idx}"] = res.PE
        payload[f"W_tot_{idx}"] = res.TE
        payload[f"W0_{idx}"] = W0
        payload[f"rel_err_{idx}"] = rel_err
        payload[f"max_rel_err_{idx}"] = max_rel_err
        payload[f"is_unstable_{idx}"] = is_unstable
        if wdt in (1.0, 2.06):
            tag = "1.00" if wdt == 1.0 else "2.06"
            payload[f"snap_x_{tag}"] = np.array(res.snapshots["x"])
            payload[f"snap_v_{tag}"] = np.array(res.snapshots["v"])
            payload[f"snap_E_{tag}"] = np.array(res.snapshots["E"])
            payload[f"snap_twp_{tag}"] = np.array(res.snapshots["t_wp"])

    payload["max_err_arr"] = np.array(max_err_list)
    payload["gamma_meas_arr"] = np.array(gamma_meas_list)
    payload["unstable_arr"] = np.array(unstable_list)
    np.savez(RESULTS_DIR / "diag1_dt.npz", **payload)
    print(f"Axis 1 sweep finished in {time.perf_counter() - t_start:.2f} s -> diag1_dt.npz")


def run_diag2_numerical_heating() -> None:
    """Axis 2: Finite-Grid Numerical Heating across dx / lambda_D."""
    dx_lD_list = [0.4, 0.8, 1.2, 1.8, 2.5, 3.2, 4.0, 5.0]
    plot_dx_lD = [0.4, 1.8, 3.2, 5.0]
    Np, Nx, L, n_periods, wp_dt = 16000, 64, 4.0 * np.pi, 50.0, 0.25

    t_start = time.perf_counter()
    dx = L / Nx
    wp = np.sqrt(Np / L)
    Tp = 2.0 * np.pi / wp
    dt = wp_dt / wp
    n_steps = max(10, int(np.round(n_periods * Tp / dt)))

    gamma_heat_list, final_gain_list, elec_noise_list, final_Tratio_list = [], [], [], []
    payload: dict = {
        "dx_lD_list": np.array(dx_lD_list),
        "plot_dx_lD": np.array(plot_dx_lD),
        "n_periods": n_periods,
        "L": L, "Nx": Nx, "Np": Np, "wp": wp,
    }

    for idx, ratio in enumerate(dx_lD_list):
        v_th0 = wp * (dx / ratio)
        cfg = SimulationConfig(
            L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
            snapshot_count=65 if ratio == dx_lD_list[-1] else 0,
        )
        state = init_random_thermal(Np=Np, L=L, v_th0=v_th0, seed=SEED)
        v_init = state.v.copy()
        res = run_pic_simulation(cfg, state)

        W0 = float(res.TE[0])
        rel_growth = (res.TE - W0) / W0
        fit_start = max(1, int(0.05 * n_steps))
        gamma_heat_wp, intercept_heat = np.polyfit(res.t_wp[fit_start:], rel_growth[fit_start:], 1)
        fit_line = intercept_heat + gamma_heat_wp * res.t_wp
        final_T_ratio = float(np.var(res.v_final) / (v_th0 ** 2))
        mean_elec_ratio = float(np.mean(res.PE[fit_start:]) / W0)

        gamma_heat_list.append(float(gamma_heat_wp))
        final_gain_list.append(float(rel_growth[-1] * 100.0))
        elec_noise_list.append(mean_elec_ratio * 100.0)
        final_Tratio_list.append(final_T_ratio)

        payload[f"t_wp_{idx}"] = res.t_wp
        payload[f"rel_growth_{idx}"] = rel_growth
        payload[f"fit_line_{idx}"] = fit_line
        payload[f"gamma_heat_wp_{idx}"] = float(gamma_heat_wp)
        payload[f"final_T_ratio_{idx}"] = final_T_ratio
        payload[f"v_init_norm_{idx}"] = v_init / v_th0
        payload[f"v_fin_norm_{idx}"] = res.v_final / v_th0

        if ratio == dx_lD_list[-1]:
            payload["snap_x_last"] = np.array(res.snapshots["x"])
            payload["snap_vnorm_last"] = np.array(res.snapshots["v"]) / v_th0
            payload["snap_twp_last"] = np.array(res.snapshots["t_wp"])
            payload["snap_E_last"] = np.array(res.snapshots["E"])

    payload["gamma_heat_arr"] = np.array(gamma_heat_list)
    payload["final_gain_arr"] = np.array(final_gain_list)
    payload["elec_noise_arr"] = np.array(elec_noise_list)
    payload["final_Tratio_arr"] = np.array(final_Tratio_list)
    np.savez(RESULTS_DIR / "diag2_heat.npz", **payload)
    print(f"Axis 2 sweep finished in {time.perf_counter() - t_start:.2f} s -> diag2_heat.npz")


def run_diag3_shape_functions() -> None:
    """Axis 3: Particle Shape Functions (0: NGP, 1: CIC, 2: TSC)."""
    shape_orders = [0, 1, 2]
    shape_names = {0: "NGP (0th-Order)", 1: "CIC (1st-Order)", 2: "TSC (2nd-Order)"}
    dx_over_lD, Np, Nx, L, n_periods, wp_dt = 2.5, 16000, 64, 4.0 * np.pi, 40.0, 0.25

    t_start = time.perf_counter()
    dx = L / Nx
    wp = np.sqrt(Np / L)
    Tp = 2.0 * np.pi / wp
    dt = wp_dt / wp
    n_steps = max(10, int(np.round(n_periods * Tp / dt)))
    v_th0 = wp * (dx / dx_over_lD)

    payload: dict = {
        "shape_orders": np.array(shape_orders),
        "dx_over_lD": dx_over_lD,
        "n_periods": n_periods,
        "L": L, "Nx": Nx, "Np": Np, "dx": dx,
        "x_nodes": np.linspace(0.0, L, Nx, endpoint=False),
        "k_modes": 2.0 * np.pi * np.fft.rfftfreq(Nx, d=dx),
    }

    for order in shape_orders:
        cfg = SimulationConfig(
            L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
            shape_order=order, record_psd=True, snapshot_count=65,
        )
        state = init_random_thermal(Np=Np, L=L, v_th0=v_th0, seed=SEED)
        res = run_pic_simulation(cfg, state)

        W0 = float(res.TE[0])
        rel_growth = (res.TE - W0) / W0
        fit_start = max(1, int(0.05 * n_steps))
        gamma_heat_wp, intercept_heat = np.polyfit(res.t_wp[fit_start:], rel_growth[fit_start:], 1)
        fit_line = intercept_heat + gamma_heat_wp * res.t_wp
        E_final = res.snapshots["E"][-1]
        E_roughness = float(np.sqrt(np.mean(np.diff(E_final, append=E_final[0]) ** 2)))

        payload[f"label_{order}"] = shape_names[order]
        payload[f"t_wp_{order}"] = res.t_wp
        payload[f"rel_growth_{order}"] = rel_growth
        payload[f"fit_line_{order}"] = fit_line
        payload[f"final_rel_growth_{order}"] = float(rel_growth[-1])
        payload[f"gamma_heat_wp_{order}"] = float(gamma_heat_wp)
        payload[f"E_roughness_{order}"] = E_roughness
        payload[f"E_psd_mean_{order}"] = res.E_psd_mean
        payload[f"cpu_time_s_{order}"] = res.cpu_time_s
        payload[f"us_per_part_step_{order}"] = (res.cpu_time_s * 1e6) / (Np * n_steps)
        payload[f"snap_E_{order}"] = np.array(res.snapshots["E"])
        payload[f"snap_rho_{order}"] = np.array(res.snapshots["rho"])
        payload[f"snap_twp_{order}"] = np.array(res.snapshots["t_wp"])

    np.savez(RESULTS_DIR / "diag3_shape.npz", **payload)
    print(f"Axis 3 benchmark finished in {time.perf_counter() - t_start:.2f} s -> diag3_shape.npz")


def run_diag4_ppc() -> None:
    """Axis 4: Particles Per Cell (PPC — Shot Noise vs. Computational Cost)."""
    ppc_list = [8, 16, 32, 64, 128, 256, 512, 1024]
    plot_ppc = [16, 64, 256, 1024]
    Nx, L, dx_over_lD, n_periods, wp_dt = 64, 4.0 * np.pi, 1.5, 12.0, 0.25

    t_start = time.perf_counter()
    dx = L / Nx
    noise_energy_list, rms_field_list = [], []
    payload: dict = {
        "ppc_list": np.array(ppc_list),
        "plot_ppc": np.array(plot_ppc),
        "n_periods": n_periods,
        "L": L, "Nx": Nx,
        "x_nodes": np.linspace(0.0, L, Nx, endpoint=False),
    }

    for idx, ppc in enumerate(ppc_list):
        Np = ppc * Nx
        wp = np.sqrt(Np / L)
        Tp = 2.0 * np.pi / wp
        v_th0 = wp * (dx / dx_over_lD)
        dt = wp_dt / wp
        n_steps = max(10, int(np.round(n_periods * Tp / dt)))

        cfg = SimulationConfig(
            L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
            snapshot_count=65 if ppc in (16, 1024) else 0,
        )
        state = init_random_thermal(Np=Np, L=L, v_th0=v_th0, seed=SEED)
        v_init = state.v.copy()
        res = run_pic_simulation(cfg, state)

        W0 = float(res.TE[0])
        steady_start = max(1, int(0.25 * n_steps))
        mean_elec_ratio = float(np.mean(res.PE[steady_start:]) / W0)
        mean_E_rms = float(np.mean(res.E_rms[steady_start:]))

        noise_energy_list.append(mean_elec_ratio * 100.0)
        rms_field_list.append(mean_E_rms)

        payload[f"Np_{idx}"] = Np
        payload[f"t_wp_{idx}"] = res.t_wp
        payload[f"W_elec_{idx}"] = res.PE
        payload[f"W0_{idx}"] = W0
        payload[f"mean_elec_ratio_{idx}"] = mean_elec_ratio
        payload[f"v_init_norm_{idx}"] = v_init / v_th0
        payload[f"v_fin_norm_{idx}"] = res.v_final / v_th0
        if ppc in (16, 1024):
            payload[f"snap_E_ppc{ppc}"] = np.array(res.snapshots["E"])
            payload[f"snap_twp_ppc{ppc}"] = np.array(res.snapshots["t_wp"])

    payload["noise_energy_arr"] = np.array(noise_energy_list)
    payload["rms_field_arr"] = np.array(rms_field_list)
    np.savez(RESULTS_DIR / "diag4_ppc.npz", **payload)
    print(f"Axis 4 sweep finished in {time.perf_counter() - t_start:.2f} s -> diag4_ppc.npz")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_diag1_energy_dt()
    run_diag2_numerical_heating()
    run_diag3_shape_functions()
    run_diag4_ppc()