"""Run Instability Analysis Parts 1-4 -> results/instab*.npz."""

from __future__ import annotations
from pathlib import Path
import time
import numpy as np

from pic1d import (
    SimulationConfig,
    init_two_stream_eigenmode,
    init_bump_on_tail,
    run_pic_simulation,
    extract_peak_frequency,
    extract_linear_growth,
    solve_bump_on_tail_dispersion,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SEED = 42


def _run_two_stream_case(
    mode: int,
    v0: float,
    v_th: float,
    Np: int,
    Nx: int,
    L: float,
    wp_dt: float,
    n_periods: float,
    delta_x_amp: float,
    seed: int,
    n_snapshots: int = 80,
) -> dict:
    wp = np.sqrt(Np / L)
    Tp = 2.0 * np.pi / wp
    dt = wp_dt / wp
    n_steps = max(20, int(np.round(n_periods * Tp / dt)))
    k = 2.0 * np.pi * mode / L
    kv0_wp = (k * v0) / wp

    cfg = SimulationConfig(
        L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
        track_mode=mode, snapshot_count=n_snapshots,
    )
    state, gamma_th_wp = init_two_stream_eigenmode(
        Np=Np, L=L, wp=wp, v0=v0, v_th=v_th, mode_m=mode, delta_x_amp=delta_x_amp, seed=seed,
    )
    res = run_pic_simulation(cfg, state)

    E_abs = np.abs(res.Ek_complex)
    E_peak = float(np.max(E_abs))
    peak_idx = int(np.argmax(E_abs))
    t_sat_wp = float(res.t_wp[peak_idx])

    fit = extract_linear_growth(res.t_wp, E_abs, res.PE, L * (E_abs ** 2))
    t_nl_wp = fit["t_nl"]
    E_stable_max = float(np.max(E_abs[res.t_wp <= t_nl_wp]))

    return {
        "mode": mode,
        "k": k,
        "kv0_wp": float(kv0_wp),
        "v0": v0,
        "v_th": v_th,
        "wp": float(wp),
        "t_wp": res.t_wp,
        "E_abs": E_abs,
        "W_kin": res.KE,
        "W_elec": res.PE,
        "W_tot": res.TE,
        "W0": float(res.TE[0]),
        "gamma_th_wp": gamma_th_wp,
        "gamma_meas_wp": fit["gamma"],
        "E_fit_amp0": fit["amp0"],
        "fit_window_wp": np.array(fit["window"]),
        "t_sat_wp": t_sat_wp,
        "E_peak": E_peak,
        "t_nl_wp": t_nl_wp,
        "E_stable_max": E_stable_max,
        "snap_x1": np.array(res.snapshots["x0"]),
        "snap_v1": np.array(res.snapshots["v0"]),
        "snap_x2": np.array(res.snapshots["x1"]),
        "snap_v2": np.array(res.snapshots["v1"]),
        "snap_E": np.array(res.snapshots["E"]),
        "snap_phi": np.array(res.snapshots["phi"]),
        "snap_twp": np.array(res.snapshots["t_wp"]),
    }


def run_instab1_and_3_twostream() -> None:
    """Part 1 (Two-Stream Overview) & Part 3 (Nonlinear Trapping & Holes)."""
    t_start = time.perf_counter()
    data = _run_two_stream_case(
        mode=2, v0=43.7, v_th=1.5, Np=64000, Nx=64, L=4.0 * np.pi,
        wp_dt=0.05, n_periods=15.0, delta_x_amp=1e-3, seed=SEED, n_snapshots=80,
    )
    data["L"] = 4.0 * np.pi
    data["Nx"] = 64
    np.savez(RESULTS_DIR / "instab_twostream.npz", **data)
    print(f"Two-Stream run finished in {time.perf_counter() - t_start:.2f} s -> instab_twostream.npz")


def run_instab2_wavenumber_sweep() -> None:
    """Part 2: Linear Growth Rate gamma(k) vs. Linear Theory across modes m = 1..8."""
    modes_ts_sweep = [1, 2, 3, 4, 5, 6, 7, 8]
    plot_modes_ts = [1, 4, 6, 8]
    v0_sw, v_th_sw, Np_sw, Nx_sw, L_sw = 30.0, 0.5, 64000, 128, 5.0 * np.pi

    t_start = time.perf_counter()
    payload: dict = {
        "modes_ts_sweep": np.array(modes_ts_sweep),
        "plot_modes_ts": np.array(plot_modes_ts),
        "v0_sweep": v0_sw, "v_th_sweep": v_th_sw,
        "Np_sweep": Np_sw, "Nx_sweep": Nx_sw, "L_sweep": L_sw,
    }
    k_arr, kv0_arr, g_th_arr, g_meas_arr = [], [], [], []

    for m_idx in modes_ts_sweep:
        d = _run_two_stream_case(
            mode=m_idx, v0=v0_sw, v_th=v_th_sw, Np=Np_sw, Nx=Nx_sw, L=L_sw,
            wp_dt=0.05, n_periods=10.0, delta_x_amp=5e-4, seed=SEED + m_idx, n_snapshots=65,
        )
        payload["wp"] = d["wp"]
        k_arr.append(d["k"])
        kv0_arr.append(d["kv0_wp"])
        g_th_arr.append(d["gamma_th_wp"])
        g_meas_arr.append(d["gamma_meas_wp"])

        for key in ("t_wp", "E_abs", "kv0_wp", "gamma_th_wp", "gamma_meas_wp",
                    "E_fit_amp0", "fit_window_wp", "E_peak", "t_nl_wp", "E_stable_max"):
            payload[f"{key}_m{m_idx}"] = d[key]

    payload["k_sw_arr"] = np.array(k_arr)
    payload["kv0_wp_arr"] = np.array(kv0_arr)
    payload["gamma_th_arr"] = np.array(g_th_arr)
    payload["gamma_meas_arr"] = np.array(g_meas_arr)
    np.savez(RESULTS_DIR / "instab_sweep.npz", **payload)
    print(f"Wavenumber sweep finished in {time.perf_counter() - t_start:.2f} s -> instab_sweep.npz")


def run_instab4_bump_on_tail() -> None:
    """Part 4: Bump-on-Tail Instability (Thermal Core + Fast Tail Beam)."""
    mode_bot, alpha_bot, v_th_c, v_b, v_th_b = 3, 0.05, 10.0, 62.0, 4.5
    Np, Nx, L, wp_dt, n_periods, delta_x_amp = 80000, 64, 4.0 * np.pi, 0.05, 14.0, 1.5e-3

    t_start = time.perf_counter()
    wp = np.sqrt(Np / L)
    Tp = 2.0 * np.pi / wp
    dt = wp_dt / wp
    n_steps = max(20, int(np.round(n_periods * Tp / dt)))
    k = 2.0 * np.pi * mode_bot / L

    w_r_th, gamma_th = solve_bump_on_tail_dispersion(k, wp, alpha_bot, v_th_c, v_b, v_th_b)
    v_ph_th = w_r_th / k

    cfg = SimulationConfig(
        L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
        track_mode=mode_bot, record_grid=True, snapshot_count=80, snapshot_store_v_all=True,
    )
    state = init_bump_on_tail(
        Np=Np, L=L, alpha_b=alpha_bot, v_th_c=v_th_c, v_b=v_b, v_th_b=v_th_b,
        mode_m=mode_bot, delta_x_amp=delta_x_amp, seed=SEED,
    )
    res = run_pic_simulation(cfg, state)

    E_abs = np.abs(res.Ek_complex)
    E_init = max(float(E_abs[0]), 1e-12)
    E_peak = float(np.max(E_abs))
    peak_idx = int(np.argmax(E_abs))
    t_sat_wp = float(res.t_wp[peak_idx])

    valid_win = np.where((E_abs >= 2.5 * E_init) & (E_abs <= 0.40 * E_peak))[0]
    valid_win = valid_win[valid_win < peak_idx]
    if len(valid_win) >= 6:
        slope_g, intercept_g = np.polyfit(res.t_wp[valid_win], np.log(E_abs[valid_win]), 1)
        gamma_meas_wp = max(0.0, float(slope_g))
        E_fit_amp0 = float(np.exp(intercept_g))
        fit_window_wp = np.array([float(res.t_wp[valid_win[0]]), float(res.t_wp[valid_win[-1]])])
    else:
        gamma_meas_wp, E_fit_amp0, fit_window_wp = 0.0, E_init, np.array([0.0, 0.0])

    if len(valid_win) >= 10:
        w_meas_r, _, _ = extract_peak_frequency(
            res.t[valid_win[0] : peak_idx + 1],
            np.imag(res.Ek_complex[valid_win[0] : peak_idx + 1]),
        )
    else:
        w_meas_r = w_r_th

    np.savez(
        RESULTS_DIR / "instab_bot.npz",
        mode=mode_bot, k=k, alpha_b=alpha_bot, v_th_c=v_th_c, v_b=v_b, v_th_b=v_th_b,
        L=L, Nx=Nx, Np=Np, wp=wp,
        t_wp=res.t_wp, E_abs=E_abs, E_xt=res.E_xt,
        W_kin_core=res.KE_sp0, W_kin_beam=res.KE_sp1, W_elec=res.PE, W_tot=res.TE, W0=float(res.TE[0]),
        gamma_th_wp=gamma_th / wp, v_ph_th=v_ph_th,
        gamma_meas_wp=gamma_meas_wp, v_ph_meas=w_meas_r / k,
        E_fit_amp0=E_fit_amp0, fit_window_wp=fit_window_wp,
        t_sat_wp=t_sat_wp, E_peak=E_peak,
        snap_xc=np.array(res.snapshots["x0"]),
        snap_vc=np.array(res.snapshots["v0"]),
        snap_xb=np.array(res.snapshots["x1"]),
        snap_vb=np.array(res.snapshots["v1"]),
        snap_vall=np.array(res.snapshots["v_all"]),
        snap_phi=np.array(res.snapshots["phi"]),
        snap_twp=np.array(res.snapshots["t_wp"]),
    )
    print(f"Bump-on-Tail finished in {time.perf_counter() - t_start:.2f} s -> instab_bot.npz")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_instab1_and_3_twostream()
    run_instab2_wavenumber_sweep()
    run_instab4_bump_on_tail()