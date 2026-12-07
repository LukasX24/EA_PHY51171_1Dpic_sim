"""Run Initial Two-Beams & Validation Benchmarks 1-3 -> results/*.npz."""

from __future__ import annotations
from pathlib import Path
import time
import numpy as np

from pic1d import (
    SimulationConfig,
    init_initial_two_beams,
    init_quiet_maxwellian,
    run_pic_simulation,
    extract_peak_frequency,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SEED = 42


def run_initial_two_beams() -> None:
    """Section 01: Initial Exploratory Two-Beam Simulation."""
    L, Nx, Np, dt, n_steps = 4.0 * np.pi, 64, 50000, 0.004, 1000
    cfg = SimulationConfig(
        L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
        snapshot_count=n_steps, snapshot_stride_part=5, check_stability=True,
    )
    print(f"WARNING : In order for the code to be stable, wp * dt < 2. Here, wp * dt = {cfg.wp * dt}")
    state = init_initial_two_beams(Np=Np, L=L, v0=40.0, v_th=15.0, seed=SEED)
    res = run_pic_simulation(cfg, state)

    np.savez(
        RESULTS_DIR / "init_two_beams.npz",
        L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps, wp=cfg.wp,
        x_grid=cfg.x_grid,
        time=res.t,
        kin=res.KE,
        elec=res.PE,
        total=res.TE,
        snap_x1=np.array(res.snapshots["x0"]),
        snap_v1=np.array(res.snapshots["v0"]),
        snap_x2=np.array(res.snapshots["x1"]),
        snap_v2=np.array(res.snapshots["v1"]),
        snap_E=np.array(res.snapshots["E"]),
        snap_rho=np.array(res.snapshots["rho"]),
        snap_steps=np.array(res.snapshots["step"]),
    )
    print("[Init] Saved init_two_beams.npz")


def run_benchmark_1() -> None:
    """Benchmark 1: Cold Electron Plasma Oscillations (w_p)."""
    modes_b1 = [1, 2, 5, 10]
    plot_modes = [1, 5]
    v_th, Np, Nx, L, dt, n_steps, delta_n = 0.0, 64000, 64, 4.0 * np.pi, 0.002, 1200, 1e-3

    t_start = time.perf_counter()
    payload: dict = {
        "modes_b1": np.array(modes_b1),
        "plot_modes": np.array(plot_modes),
        "L": L, "Nx": Nx, "Np": Np, "dt": dt, "n_steps": n_steps,
        "x_nodes": np.linspace(0.0, L, Nx, endpoint=False),
    }

    for m_idx in modes_b1:
        cfg = SimulationConfig(
            L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
            track_mode=m_idx, record_grid=(m_idx in plot_modes), check_stability=True,
        )
        state = init_quiet_maxwellian(Np=Np, L=L, v_th=v_th, mode_m=m_idx, delta_n=delta_n, seed=SEED)
        res = run_pic_simulation(cfg, state)
        w_meas, freqs, psd = extract_peak_frequency(res.t, np.imag(res.Ek_complex))

        payload["wp"] = cfg.wp
        payload[f"t_m{m_idx}"] = res.t
        payload[f"k_m{m_idx}"] = 2.0 * np.pi * m_idx / L
        payload[f"Ek_m{m_idx}"] = res.Ek_complex
        payload[f"w_meas_m{m_idx}"] = w_meas
        payload[f"freqs_m{m_idx}"] = freqs
        payload[f"psd_m{m_idx}"] = psd
        if m_idx in plot_modes:
            payload[f"Ext_m{m_idx}"] = res.E_xt

    np.savez(RESULTS_DIR / "bench1_cold.npz", **payload)
    print(f"Benchmark 1 finished in {time.perf_counter() - t_start:.2f} s -> bench1_cold.npz")


def run_benchmark_2() -> None:
    """Benchmark 2: Bohm-Gross Dispersion Relation of Langmuir Waves."""
    modes_b2 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    plot_modes = [1, 3, 10]
    v_th, Np, Nx, L, dt, n_steps, delta_n = 14.0, 64000, 64, 4.0 * np.pi, 0.002, 450, 50e-3

    t_start = time.perf_counter()
    k_vals, w_meas_vals = [], []
    payload: dict = {
        "modes_b2": np.array(modes_b2),
        "plot_modes": np.array(plot_modes),
        "v_th": v_th, "L": L, "Nx": Nx, "Np": Np, "dt": dt, "n_steps": n_steps,
        "x_nodes": np.linspace(0.0, L, Nx, endpoint=False),
    }

    for m_idx in modes_b2:
        cfg = SimulationConfig(
            L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
            track_mode=m_idx, record_grid=(m_idx in plot_modes),
        )
        state = init_quiet_maxwellian(Np=Np, L=L, v_th=v_th, mode_m=m_idx, delta_n=delta_n, seed=4 + m_idx)
        res = run_pic_simulation(cfg, state)
        w_meas, freqs, psd = extract_peak_frequency(res.t, np.imag(res.Ek_complex))

        k_m = 2.0 * np.pi * m_idx / L
        k_vals.append(k_m)
        w_meas_vals.append(w_meas)
        payload["wp"] = cfg.wp
        payload["lambda_D"] = v_th / cfg.wp
        payload[f"t_m{m_idx}"] = res.t
        payload[f"Ek_m{m_idx}"] = res.Ek_complex
        payload[f"freqs_m{m_idx}"] = freqs
        payload[f"psd_m{m_idx}"] = psd
        if m_idx in plot_modes:
            payload[f"Ext_m{m_idx}"] = res.E_xt

    payload["k_vals"] = np.array(k_vals)
    payload["w_meas_vals"] = np.array(w_meas_vals)
    np.savez(RESULTS_DIR / "bench2_bohm_gross.npz", **payload)
    print(f"Benchmark 2 finished in {time.perf_counter() - t_start:.2f} s -> bench2_bohm_gross.npz")


def run_benchmark_3() -> None:
    """Benchmark 3: Collisionless Landau Damping."""
    v_th_list = [55.0, 62.0, 68.0, 74.0]
    plot_vth = [55.0, 68.0]
    mode, Np, Nx, L, dt, n_steps, delta_n = 1, 128000, 64, 4.0 * np.pi, 0.002, 550, 2e-2

    t_start = time.perf_counter()
    klD_vals, gamma_meas_vals, gamma_theory_vals = [], [], []
    payload: dict = {
        "v_th_list": np.array(v_th_list),
        "plot_vth": np.array(plot_vth),
        "L": L, "Nx": Nx, "Np": Np, "dt": dt, "n_steps": n_steps,
        "x_nodes": np.linspace(0.0, L, Nx, endpoint=False),
    }

    for idx, v_th_val in enumerate(v_th_list):
        cfg = SimulationConfig(
            L=L, Nx=Nx, Np=Np, dt=dt, n_steps=n_steps,
            track_mode=mode, record_grid=(v_th_val in plot_vth),
        )
        state = init_quiet_maxwellian(Np=Np, L=L, v_th=v_th_val, mode_m=mode, delta_n=delta_n, seed=42 + idx)
        res = run_pic_simulation(cfg, state)

        wp_ld = cfg.wp
        k_ld = 2.0 * np.pi * mode / L
        Tp_ld = cfg.Tp
        klD = k_ld * (v_th_val / wp_ld)
        gamma_th = np.sqrt(np.pi / 8.0) * (wp_ld / (klD ** 3)) * np.exp(-1.0 / (2.0 * klD ** 2) - 1.5)

        E_abs = np.abs(res.Ek_complex)
        E_imag = np.imag(res.Ek_complex)

        min_sep = max(1, int(0.35 * Tp_ld / dt))
        raw_peaks = np.where((E_abs[1:-1] > E_abs[:-2]) & (E_abs[1:-1] >= E_abs[2:]))[0] + 1
        peak_idx: list[int] = []
        for p in raw_peaks:
            if not peak_idx or (p - peak_idx[-1]) >= min_sep:
                peak_idx.append(int(p))
            elif E_abs[p] > E_abs[peak_idx[-1]]:
                peak_idx[-1] = int(p)
        peak_arr = np.array(peak_idx, dtype=int)

        cand_peaks = peak_arr[(res.t[peak_arr] > 0.45 * np.pi / wp_ld) & (E_abs[peak_arr] > 22.0)]
        end_idx = len(cand_peaks)
        for j in range(1, len(cand_peaks)):
            if E_abs[cand_peaks[j]] > 1.03 * E_abs[cand_peaks[j - 1]]:
                end_idx = j
                break
        fit_peaks = cand_peaks[: max(end_idx, 3)]

        slope_ld, intercept_ld = np.polyfit(res.t[fit_peaks], np.log(E_abs[fit_peaks]), 1)
        gamma_m = float(-slope_ld)
        E0_fit = float(np.exp(intercept_ld))
        rel_err = 100.0 * abs(gamma_m - gamma_th) / gamma_th
        w_real, _, _ = extract_peak_frequency(res.t[: fit_peaks[-1] + 1], E_imag[: fit_peaks[-1] + 1])
        v_ph = w_real / k_ld

        klD_vals.append(klD)
        gamma_meas_vals.append(gamma_m)
        gamma_theory_vals.append(gamma_th)

        tag = f"v{int(v_th_val)}"
        payload["wp"] = wp_ld
        payload["k"] = k_ld
        payload[f"t_{tag}"] = res.t
        payload[f"Ek_{tag}"] = res.Ek_complex
        payload[f"v_final_{tag}"] = res.v_final
        payload[f"klD_{tag}"] = klD
        payload[f"gamma_meas_{tag}"] = gamma_m
        payload[f"gamma_th_{tag}"] = gamma_th
        payload[f"E0_fit_{tag}"] = E0_fit
        payload[f"fit_peaks_{tag}"] = fit_peaks
        payload[f"rel_err_{tag}"] = rel_err
        payload[f"v_ph_{tag}"] = v_ph
        if v_th_val in plot_vth:
            payload[f"Ext_{tag}"] = res.E_xt

    payload["klD_vals"] = np.array(klD_vals)
    payload["gamma_meas_vals"] = np.array(gamma_meas_vals)
    payload["gamma_theory_vals"] = np.array(gamma_theory_vals)
    np.savez(RESULTS_DIR / "bench3_landau.npz", **payload)
    print(f"Benchmark 3 finished in {time.perf_counter() - t_start:.2f} s -> bench3_landau.npz")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_initial_two_beams()
    run_benchmark_1()
    run_benchmark_2()
    run_benchmark_3()