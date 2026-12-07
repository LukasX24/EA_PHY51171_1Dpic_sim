"""Generate exact 300 DPI figures matching phy_ea_3a_2.py for Initial Two-Beams & Benchmarks 1-3."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from pic1d import extract_peak_frequency

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def save_slide_fig(fig: plt.Figure, section: str, filename: str, dpi: int = 300) -> None:
    out_dir = FIGURES_DIR / section
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"[Saved PNG]  {out_path}")


def plot_initial_two_beams() -> None:
    d = np.load(RESULTS_DIR / "init_two_beams.npz")
    fig = plt.figure(figsize=(8, 4))
    plt.plot(d["time"], d["kin"], label="Kinetic Energy")
    plt.plot(d["time"], d["elec"], label="Electric Field Energy")
    plt.plot(d["time"], d["total"], label="Total Energy", linestyle=":")
    plt.xlabel("Time t")
    plt.ylabel("Energy")
    plt.title("Energy Conservation & Transfer Diagnostic")
    plt.legend()
    plt.grid(True)
    save_slide_fig(fig, "01_initial_two_beams", "two_beams_energy_diagnostic.png")


def plot_benchmark_1() -> None:
    d = np.load(RESULTS_DIR / "bench1_cold.npz")
    modes_b1 = [int(m) for m in d["modes_b1"]]
    plot_modes = [int(m) for m in d["plot_modes"]]
    wp_theory = float(d["wp"])
    Tp = 2.0 * np.pi / wp_theory
    x_nodes = d["x_nodes"]

    n_plot_rows = len(plot_modes)
    fig = plt.figure(figsize=(14, 3.6 * n_plot_rows + 4.2), constrained_layout=True)
    gs = fig.add_gridspec(n_plot_rows + 1, 2, height_ratios=[1.0] * n_plot_rows + [1.15])

    for row_idx, m_idx in enumerate(plot_modes):
        t_arr = d[f"t_m{m_idx}"]
        t_norm = t_arr / Tp
        E_xt = d[f"Ext_m{m_idx}"]
        Ek = d[f"Ek_m{m_idx}"]
        k_val = float(d[f"k_m{m_idx}"])

        ax_xt = fig.add_subplot(gs[row_idx, 0])
        vmax = float(np.max(np.abs(E_xt)))
        im = ax_xt.pcolormesh(t_norm, x_nodes, E_xt.T, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax_xt, pad=0.015)
        cbar.set_label("$E(x, t)$")
        ax_xt.set_xlim(0, min(8, t_norm[-1]))
        ax_xt.set_xlabel(r"Normalized Time $t / T_p$")
        ax_xt.set_ylabel("Position $x$")
        ax_xt.set_title(rf"Space-Time $E(x, t)$ — Mode $m={m_idx}$ ($k={k_val:.2f}$)", fontweight="bold")

        ax_ts = fig.add_subplot(gs[row_idx, 1])
        sig_m = np.imag(Ek)
        ax_ts.plot(t_norm, sig_m, color="royalblue", lw=2.0, label=rf"PIC $\mathrm{{Im}}(\hat{{E}}_{{k_{{{m_idx}}}}}(t))$")
        ax_ts.plot(t_norm, sig_m[0] * np.cos(wp_theory * t_arr), color="crimson", ls="--", lw=1.6, label=r"Theory $E_0 \cos(\omega_p t)$")
        ax_ts.set_xlim(0, min(6, t_norm[-1]))
        ax_ts.set_xlabel(r"Normalized Time $t / T_p$")
        ax_ts.set_ylabel(r"$\mathrm{Im}(\hat{E}_k)$")
        ax_ts.set_title(rf"Time Evolution vs. Theory — Mode $m={m_idx}$", fontweight="bold")
        ax_ts.legend(loc="upper right", fontsize=9)
        ax_ts.grid(True, ls="--", alpha=0.35)

    ax_sp = fig.add_subplot(gs[n_plot_rows, :])
    cmap_b1 = plt.get_cmap("tab10")
    for idx, m_idx in enumerate(modes_b1):
        w_meas, freqs, psd = extract_peak_frequency(d[f"t_m{m_idx}"], np.imag(d[f"Ek_m{m_idx}"]))
        k_val = float(d[f"k_m{m_idx}"])
        err_pct = 100.0 * abs(w_meas - wp_theory) / wp_theory
        ax_sp.plot(
            freqs / wp_theory, psd, color=cmap_b1(idx % 10), lw=2.0,
            label=rf"$m={m_idx}$ ($k={k_val:.1f}$): $\omega/\omega_p = {w_meas / wp_theory:.4f}$ (err {err_pct:.2f}%)",
        )

    ax_sp.axvline(1.0, color="crimson", ls="--", lw=2.0, label=rf"Theory $\omega_p = {wp_theory:.2f}$")
    ax_sp.set_xlim(0.75, 1.25)
    ax_sp.set_xlabel(r"Normalized Frequency $\omega / \omega_p$")
    ax_sp.set_ylabel("Normalized Spectral Power")
    ax_sp.set_title(r"Scale Invariance & Grid Dispersion Across All Simulated Modes ($\omega$ vs. $k$)", fontweight="bold")
    ax_sp.legend(loc="upper right", fontsize=9)
    ax_sp.grid(True, ls="--", alpha=0.35)

    save_slide_fig(fig, "02_validation_benchmarks", "bench1_cold_plasma_oscillations.png")


def plot_benchmark_2() -> None:
    d = np.load(RESULTS_DIR / "bench2_bohm_gross.npz")
    modes_b2 = [int(m) for m in d["modes_b2"]]
    plot_modes = [int(m) for m in d["plot_modes"]]
    v_th = float(d["v_th"])
    wp_bg = float(d["wp"])
    lambda_D_bg = float(d["lambda_D"])
    Tp_bg = 2.0 * np.pi / wp_bg
    x_nodes = d["x_nodes"]
    k_vals = d["k_vals"]
    w_meas_vals = d["w_meas_vals"]

    k_max_plot = max(float(np.max(k_vals)) * 1.12, 2.7)
    k_dense = np.linspace(0.0, k_max_plot, 400)
    w_bohm_gross = np.sqrt(wp_bg ** 2 + 3.0 * (k_dense ** 2) * (v_th ** 2))

    n_plot_rows = len(plot_modes)
    fig = plt.figure(figsize=(14, 3.6 * n_plot_rows + 8.2), constrained_layout=True)
    gs = fig.add_gridspec(n_plot_rows + 2, 2, height_ratios=[1.0] * n_plot_rows + [1.1, 1.05])

    for row_idx, m_idx in enumerate(plot_modes):
        t_arr = d[f"t_m{m_idx}"]
        t_norm = t_arr / Tp_bg
        k_m = k_vals[modes_b2.index(m_idx)]
        klD_m = k_m * lambda_D_bg
        w_bg_m = np.sqrt(wp_bg ** 2 + 3.0 * (k_m ** 2) * (v_th ** 2))
        gamma_l_m = np.sqrt(np.pi / 8.0) * (wp_bg / (klD_m ** 3)) * np.exp(-1.0 / (2.0 * klD_m ** 2) - 1.5)

        ax_xt = fig.add_subplot(gs[row_idx, 0])
        E_xt = d[f"Ext_m{m_idx}"]
        vmax = float(np.max(np.abs(E_xt)))
        im = ax_xt.pcolormesh(t_norm, x_nodes, E_xt.T, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax_xt, pad=0.015)
        cbar.set_label("$E(x, t)$")
        ax_xt.set_xlim(0, min(8, t_norm[-1]))
        ax_xt.set_xlabel(r"Normalized Time $t / T_p$")
        ax_xt.set_ylabel("Position $x$")
        ax_xt.set_title(rf"Space-Time $E(x, t)$ — Mode $m={m_idx}$ ($k\lambda_D={klD_m:.2f}$)", fontweight="bold")

        ax_ts = fig.add_subplot(gs[row_idx, 1])
        sig_m = np.imag(d[f"Ek_m{m_idx}"])
        ax_ts.plot(t_norm, sig_m, color="royalblue", lw=2.0, label=rf"PIC $\mathrm{{Im}}(\hat{{E}}_{{k_{{{m_idx}}}}}(t))$")
        ax_ts.plot(
            t_norm, sig_m[0] * np.exp(-gamma_l_m * t_arr) * np.cos(w_bg_m * t_arr),
            color="crimson", ls="--", lw=1.6,
            label=rf"Bohm–Gross + Landau ($\omega_{{BG}}/\omega_p={w_bg_m/wp_bg:.3f}$)",
        )
        ax_ts.set_xlim(0, min(6, t_norm[-1]))
        ax_ts.set_xlabel(r"Normalized Time $t / T_p$")
        ax_ts.set_ylabel(r"$\mathrm{Im}(\hat{E}_k)$")
        ax_ts.set_title(rf"Time Evolution vs. Bohm–Gross Theory — Mode $m={m_idx}$", fontweight="bold")
        ax_ts.legend(loc="upper right", fontsize=8.5)
        ax_ts.grid(True, ls="--", alpha=0.35)

    ax_disp = fig.add_subplot(gs[n_plot_rows, 0])
    ax_disp.fill_between(k_dense * lambda_D_bg, 1.0, w_bohm_gross / wp_bg, color="gold", alpha=0.22, label=r"Thermal Pressure Boost ($3 k^2 v_{th}^2$)")
    ax_disp.plot(k_dense * lambda_D_bg, w_bohm_gross / wp_bg, color="crimson", lw=2.3, label=r"Bohm–Gross: $\sqrt{\omega_p^2 + 3 k^2 v_{th}^2}$")
    ax_disp.axhline(1.0, color="dimgray", ls="--", lw=1.6, label=r"Cold Plasma Limit ($\omega = \omega_p$)")
    ax_disp.scatter(k_vals * lambda_D_bg, w_meas_vals / wp_bg, color="royalblue", edgecolor="black", s=85, zorder=5, label=f"PIC Modes ($m={modes_b2}$)")
    for m_idx, kv, wv in zip(modes_b2, k_vals, w_meas_vals):
        ax_disp.annotate(f"m={m_idx}", (kv * lambda_D_bg, wv / wp_bg), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9, fontweight="bold")

    x_disp_max = float(np.max(k_vals * lambda_D_bg)) * 1.15
    y_disp_max = max(float(np.max(w_meas_vals / wp_bg)), float(np.interp(x_disp_max, k_dense * lambda_D_bg, w_bohm_gross / wp_bg))) * 1.07
    ax_disp.set_xlim(0, x_disp_max)
    ax_disp.set_ylim(0.95, y_disp_max)
    ax_disp.set_xlabel(r"Normalized Wavenumber $k \lambda_D$")
    ax_disp.set_ylabel(r"Normalized Frequency $\omega / \omega_p$")
    ax_disp.set_title("Langmuir Wave Dispersion Relation (Bohm–Gross)", fontweight="bold")
    ax_disp.legend(loc="upper left", fontsize=8.5)
    ax_disp.grid(True, ls="--", alpha=0.35)

    ax_lin = fig.add_subplot(gs[n_plot_rows, 1])
    bg_mask = (k_vals * lambda_D_bg) <= 0.55
    slope_fit, intercept_fit = np.polyfit(k_vals[bg_mask] ** 2, w_meas_vals[bg_mask] ** 2, 1)
    gamma_adiabatic_meas = slope_fit / (v_th ** 2)
    ax_lin.plot(k_dense ** 2, wp_bg ** 2 + 3.0 * (v_th ** 2) * (k_dense ** 2), color="crimson", lw=2.2, label=rf"Theory: $\omega_p^2 + 3 v_{{th}}^2 k^2$ (slope = {3 * v_th**2:.0f})")
    ax_lin.plot(k_dense ** 2, intercept_fit + slope_fit * (k_dense ** 2), color="royalblue", ls=":", lw=2.0, label=rf"PIC Fit ($k\lambda_D \leq 0.55$): $\gamma_e = {gamma_adiabatic_meas:.2f}$ (theory $3.00$)")
    ax_lin.scatter(k_vals ** 2, w_meas_vals ** 2, color="royalblue", edgecolor="black", s=85, zorder=5)
    for m_idx, kv, wv in zip(modes_b2, k_vals, w_meas_vals):
        ax_lin.annotate(f"m={m_idx}", (kv ** 2, wv ** 2), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax_lin.set_xlim(0, float(np.max(k_vals ** 2)) * 1.12)
    ax_lin.set_xlabel(r"Squared Wavenumber $k^2$")
    ax_lin.set_ylabel(r"Squared Frequency $\omega^2$")
    ax_lin.set_title(r"Linearized Verification: $\omega^2 = \omega_p^2 + \gamma_e v_{th}^2 k^2$", fontweight="bold")
    ax_lin.legend(loc="upper left", fontsize=8.5)
    ax_lin.grid(True, ls="--", alpha=0.35)

    ax_ridge = fig.add_subplot(gs[n_plot_rows + 1, :])
    cmap_b2 = plt.cm.viridis(np.linspace(0.15, 0.85, max(len(modes_b2), 2)))
    w_ridge_max = max(1.50, float(np.max(w_bohm_gross / wp_bg)) * 1.08, float(np.max(w_meas_vals / wp_bg)) * 1.12)
    for idx, (m_idx, col) in enumerate(zip(modes_b2, cmap_b2)):
        freqs, psd = d[f"freqs_m{m_idx}"], d[f"psd_m{m_idx}"]
        offset = idx * 1.15
        w_th_m = np.sqrt(wp_bg ** 2 + 3.0 * (k_vals[idx] ** 2) * (v_th ** 2))
        ax_ridge.fill_between(freqs / wp_bg, offset, offset + psd, color=col, alpha=0.45)
        ax_ridge.plot(freqs / wp_bg, offset + psd, color=col, lw=1.8)
        ax_ridge.plot([w_th_m / wp_bg, w_th_m / wp_bg], [offset, offset + 1.0], color="crimson", ls="--", lw=1.4)
        ax_ridge.text(0.77, offset + 0.35, rf"Mode $m={m_idx}$ ($k\lambda_D={k_vals[idx] * lambda_D_bg:.2f}$)", fontsize=9.5, fontweight="bold", color=col)

    ax_ridge.axvline(1.0, color="dimgray", ls=":", lw=1.5, label=r"Cold $\omega_p$")
    ax_ridge.set_xlim(0.75, w_ridge_max)
    ax_ridge.set_ylim(-0.05, len(modes_b2) * 1.15 + 0.1)
    ax_ridge.set_yticks([])
    ax_ridge.set_xlabel(r"Normalized Frequency $\omega / \omega_p$")
    ax_ridge.set_title("Spectral Peak Shift with Increasing Wavenumber $k$ (Dashed Red = Bohm–Gross Prediction)", fontweight="bold")
    ax_ridge.grid(True, axis="x", ls="--", alpha=0.35)

    save_slide_fig(fig, "02_validation_benchmarks", "bench2_bohm_gross_dispersion.png")


def plot_benchmark_3() -> None:
    d = np.load(RESULTS_DIR / "bench3_landau.npz")
    v_th_list = [float(v) for v in d["v_th_list"]]
    plot_vth = [float(v) for v in d["plot_vth"]]
    wp_ld = float(d["wp"])
    Tp_ld = 2.0 * np.pi / wp_ld
    x_nodes = d["x_nodes"]
    klD_vals = d["klD_vals"]
    gamma_meas_vals = d["gamma_meas_vals"]

    n_plot_rows = len(plot_vth)
    fig = plt.figure(figsize=(14, 3.6 * n_plot_rows + 8.5), constrained_layout=True)
    gs = fig.add_gridspec(n_plot_rows + 2, 2, height_ratios=[1.0] * n_plot_rows + [1.15, 1.05])

    for row_idx, v_th_val in enumerate(plot_vth):
        tag = f"v{int(v_th_val)}"
        t_arr = d[f"t_{tag}"]
        t_norm = t_arr / Tp_ld
        klD = float(d[f"klD_{tag}"])
        g_m = float(d[f"gamma_meas_{tag}"])
        g_th = float(d[f"gamma_th_{tag}"])
        E0_f = float(d[f"E0_fit_{tag}"])
        r_err = float(d[f"rel_err_{tag}"])

        ax_xt = fig.add_subplot(gs[row_idx, 0])
        E_xt = d[f"Ext_{tag}"]
        vmax = float(np.max(np.abs(E_xt)))
        im = ax_xt.pcolormesh(t_norm, x_nodes, E_xt.T, shading="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax_xt, pad=0.015)
        cbar.set_label("$E(x, t)$")
        ax_xt.set_xlim(0, min(10, t_norm[-1]))
        ax_xt.set_xlabel(r"Normalized Time $t / T_p$")
        ax_xt.set_ylabel("Position $x$")
        ax_xt.set_title(rf"Space-Time $E(x, t)$ — $v_{{th}}={v_th_val:.0f}$ ($k\lambda_D={klD:.3f}$)", fontweight="bold")

        ax_lin = fig.add_subplot(gs[row_idx, 1])
        E_imag = np.imag(d[f"Ek_{tag}"])
        env_meas = E0_f * np.exp(-g_m * t_arr)
        env_th = E0_f * np.exp(-g_th * t_arr)
        ax_lin.plot(t_norm, E_imag, color="royalblue", lw=1.6, label=r"PIC $\mathrm{Im}(\hat{E}_k(t))$")
        ax_lin.plot(t_norm, env_meas, color="darkorange", lw=1.9, label=rf"PIC Fit: $\gamma/\omega_p = {g_m / wp_ld:.4f}$")
        ax_lin.plot(t_norm, -env_meas, color="darkorange", lw=1.9)
        ax_lin.plot(t_norm, env_th, color="crimson", ls="--", lw=1.6, label=rf"Theory: $\gamma_L/\omega_p = {g_th / wp_ld:.4f}$ (err {r_err:.1f}%)")
        ax_lin.plot(t_norm, -env_th, color="crimson", ls="--", lw=1.6)
        ax_lin.set_xlim(0, min(10, t_norm[-1]))
        ax_lin.set_xlabel(r"Normalized Time $t / T_p$")
        ax_lin.set_ylabel(r"$\mathrm{Im}(\hat{E}_k)$")
        ax_lin.set_title(rf"Damped Langmuir Wave Envelope — $v_{{th}}={v_th_val:.0f}$ ($k\lambda_D={klD:.3f}$)", fontweight="bold")
        ax_lin.legend(loc="upper right", fontsize=8.5)
        ax_lin.grid(True, ls="--", alpha=0.35)

    ax_log = fig.add_subplot(gs[n_plot_rows, 0])
    cmap_b3 = plt.get_cmap("tab10")
    log_y_mins, log_y_maxs, log_x_ends = [], [], []
    for idx, v_th_val in enumerate(v_th_list):
        tag = f"v{int(v_th_val)}"
        t_arr = d[f"t_{tag}"]
        Ek = d[f"Ek_{tag}"]
        klD = float(d[f"klD_{tag}"])
        g_m = float(d[f"gamma_meas_{tag}"])
        g_th = float(d[f"gamma_th_{tag}"])
        E0_f = float(d[f"E0_fit_{tag}"])
        fp = d[f"fit_peaks_{tag}"]
        col = cmap_b3(idx % 10)

        n_third = max(3, len(t_arr) // 3)
        t_sub = t_arr[:n_third]
        t_wp_sub = t_sub * wp_ld
        E_abs_sub = np.abs(Ek[:n_third])
        env_sub = E0_f * np.exp(-g_m * t_sub)
        fp_sub = fp[fp < n_third]

        ax_log.semilogy(t_wp_sub, E_abs_sub, color=col, alpha=0.35, lw=1.2)
        if len(fp_sub) > 0:
            ax_log.scatter(t_wp_sub[fp_sub], E_abs_sub[fp_sub], color=col, s=34, zorder=5)
        ax_log.semilogy(t_wp_sub, env_sub, color=col, lw=2.1, label=rf"$k\lambda_D={klD:.3f}$: $\gamma/\omega_p={g_m / wp_ld:.4f}$ (th {g_th / wp_ld:.4f})")

        pos_vals = np.concatenate([E_abs_sub[E_abs_sub > 0], env_sub[env_sub > 0]])
        log_y_mins.append(float(np.min(pos_vals)))
        log_y_maxs.append(float(np.max(pos_vals)))
        log_x_ends.append(float(t_wp_sub[-1]))

    ax_log.set_xlim(0.0, max(log_x_ends))
    ax_log.set_ylim(min(log_y_mins) * 0.70, max(log_y_maxs) * 1.65)
    ax_log.set_xlabel(r"Normalized Time $\omega_p t$ (First 1/3)")
    ax_log.set_ylabel(r"Mode Amplitude $|\hat{E}_k(t)|$ (Log Scale)")
    ax_log.set_title(r"Exponential Landau Decay Across $k\lambda_D$ Regimes (First 1/3)", fontweight="bold")
    ax_log.legend(loc="lower left", fontsize=8.5)
    ax_log.grid(True, which="both", ls="--", alpha=0.3)

    ax_rate = fig.add_subplot(gs[n_plot_rows, 1])
    klD_dense = np.linspace(max(0.18, float(np.min(klD_vals)) * 0.85), float(np.max(klD_vals)) * 1.08, 300)
    gamma_curve = np.sqrt(np.pi / 8.0) * (1.0 / (klD_dense ** 3)) * np.exp(-1.0 / (2.0 * klD_dense ** 2) - 1.5)
    ax_rate.plot(klD_dense, gamma_curve, color="crimson", lw=2.3, label=r"Kinetic Theory: $\sqrt{\frac{\pi}{8}} (k\lambda_D)^{-3} e^{-\frac{1}{2 k^2\lambda_D^2} - \frac{3}{2}}$")
    ax_rate.scatter(klD_vals, gamma_meas_vals / wp_ld, color="royalblue", edgecolor="black", s=90, zorder=5, label="PIC Measured Damping Rate")
    for v_th_val, x_pt, y_pt in zip(v_th_list, klD_vals, gamma_meas_vals / wp_ld):
        ax_rate.annotate(rf"$v_{{th}}={v_th_val:.0f}$", (x_pt, y_pt), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.5, fontweight="bold")

    y_rate_max = max(float(np.max(gamma_curve)), float(np.max(gamma_meas_vals / wp_ld))) * 1.18
    ax_rate.set_xlim(klD_dense[0], klD_dense[-1])
    ax_rate.set_ylim(-0.005 * max(y_rate_max, 1e-3), max(y_rate_max, 1e-2))
    ax_rate.set_xlabel(r"Normalized Wavenumber $k \lambda_D$")
    ax_rate.set_ylabel(r"Normalized Damping Rate $\gamma_L / \omega_p$")
    ax_rate.set_title(r"Landau Damping Rate $\gamma_L / \omega_p$ vs. $k\lambda_D$", fontweight="bold")
    ax_rate.legend(loc="upper left", fontsize=8.5)
    ax_rate.grid(True, ls="--", alpha=0.35)

    ref_vth = plot_vth[-1]
    ref_tag = f"v{int(ref_vth)}"
    v_final_ref = d[f"v_final_{ref_tag}"]
    v_ph_ref = float(d[f"v_ph_{ref_tag}"])
    klD_ref = float(d[f"klD_{ref_tag}"])

    v_lim = max(4.5 * ref_vth, 1.22 * abs(v_ph_ref))
    v_grid = np.linspace(-v_lim, v_lim, 600)
    f_maxwell = np.exp(-0.5 * (v_grid / ref_vth) ** 2) / (np.sqrt(2.0 * np.pi) * ref_vth)

    ax_fv_log = fig.add_subplot(gs[n_plot_rows + 1, 0])
    hist_counts_log, _, _ = ax_fv_log.hist(v_final_ref, bins=110, density=True, color="steelblue", alpha=0.45, edgecolor="none", label=rf"PIC Electron $f(v)$ ($v_{{th}}={ref_vth:.0f}$)")
    ax_fv_log.semilogy(v_grid, f_maxwell, color="black", lw=2.0, label=r"Maxwellian $f_0(v)$")

    f_peak_log = float(np.max(f_maxwell))
    pos_hist_log = hist_counts_log[hist_counts_log > 0]
    f_min_data = float(np.min(pos_hist_log)) if len(pos_hist_log) > 0 else f_peak_log * 1e-5
    y_log_fv_bot = max(1e-12, min(f_min_data * 0.25, f_peak_log * 1e-5))
    y_log_fv_top = f_peak_log * 2.4

    res_band_pos = (v_grid >= v_ph_ref - 0.30 * ref_vth) & (v_grid <= v_ph_ref + 0.30 * ref_vth)
    res_band_neg = (v_grid >= -v_ph_ref - 0.30 * ref_vth) & (v_grid <= -v_ph_ref + 0.30 * ref_vth)
    ax_fv_log.fill_between(v_grid[res_band_pos], y_log_fv_bot, f_maxwell[res_band_pos], color="crimson", alpha=0.30, label=r"Resonant Zones ($\pm v_{ph}$)")
    ax_fv_log.fill_between(v_grid[res_band_neg], y_log_fv_bot, f_maxwell[res_band_neg], color="crimson", alpha=0.30)
    ax_fv_log.axvline(v_ph_ref, color="crimson", ls="--", lw=1.8, label=rf"$\pm v_{{ph}} = \pm {v_ph_ref:.1f}$ ({v_ph_ref / ref_vth:.2f} $v_{{th}}$)")
    ax_fv_log.axvline(-v_ph_ref, color="crimson", ls="--", lw=1.8)
    ax_fv_log.set_xlim(-v_lim, v_lim)
    ax_fv_log.set_ylim(y_log_fv_bot, y_log_fv_top)
    ax_fv_log.set_xlabel("Particle Velocity $v$")
    ax_fv_log.set_ylabel(r"Probability Density $f(v)$ (Log Scale)")
    ax_fv_log.set_title(r"Full Distribution $f(v)$ on Log Scale (Resonant Tail Visible)", fontweight="bold")
    ax_fv_log.legend(loc="lower center", fontsize=8.2)
    ax_fv_log.grid(True, which="both", ls="--", alpha=0.3)

    ax_fv_zoom = fig.add_subplot(gs[n_plot_rows + 1, 1])
    z_min = max(1.8 * ref_vth, v_ph_ref - 1.15 * ref_vth)
    z_max = max(4.5 * ref_vth, v_ph_ref + 0.85 * ref_vth)
    zoom_counts, _, _ = ax_fv_zoom.hist(v_final_ref, bins=np.linspace(z_min, z_max, 36), density=True, color="steelblue", alpha=0.50, edgecolor="white", lw=0.6, label="PIC Resonant Tail Electrons")
    v_zoom = np.linspace(z_min, z_max, 300)
    f_zoom = np.exp(-0.5 * (v_zoom / ref_vth) ** 2) / (np.sqrt(2.0 * np.pi) * ref_vth)
    ax_fv_zoom.semilogy(v_zoom, f_zoom, color="black", lw=2.2, label=r"Maxwellian $f_0(v)$ ($\partial f_0 / \partial v < 0$)")

    f_zoom_max = max(float(np.max(f_zoom)), float(np.max(zoom_counts)), 1e-12)
    pos_zoom = zoom_counts[zoom_counts > 0]
    f_zoom_min_data = float(np.min(pos_zoom)) if len(pos_zoom) > 0 else f_zoom_max * 1e-3
    y_zoom_bot = max(1e-12, min(f_zoom_min_data * 0.35, f_zoom_max * 1e-3)) / 100.0
    y_zoom_top = f_zoom_max * 2.2

    z_band = (v_zoom >= v_ph_ref - 0.25 * ref_vth) & (v_zoom <= v_ph_ref + 0.25 * ref_vth)
    ax_fv_zoom.fill_between(v_zoom[z_band], y_zoom_bot, f_zoom[z_band], color="crimson", alpha=0.28, label=r"Resonant Wave-Particle Interaction Band")
    ax_fv_zoom.axvline(v_ph_ref, color="crimson", ls="--", lw=2.0, label=rf"Phase Velocity $v_{{ph}} = {v_ph_ref:.1f}$")

    f_at_vph = float(np.exp(-0.5 * (v_ph_ref / ref_vth) ** 2) / (np.sqrt(2.0 * np.pi) * ref_vth))
    ax_fv_zoom.annotate("More slower particles\n(absorb wave energy)", xy=(v_ph_ref - 0.14 * ref_vth, max(f_at_vph * 1.45, y_zoom_bot * 10.0)), xytext=(z_min + 0.08 * (z_max - z_min), f_zoom_max * 0.25), arrowprops=dict(arrowstyle="->", color="navy", lw=1.4), fontsize=8.5, fontweight="bold", color="navy")
    ax_fv_zoom.annotate("Fewer faster particles\n(give energy to wave)", xy=(v_ph_ref + 0.14 * ref_vth, max(f_at_vph * 0.65, y_zoom_bot * 4.0)), xytext=(min(v_ph_ref + 0.15 * ref_vth, z_max - 0.35 * (z_max - z_min)), f_zoom_max * 0.04), arrowprops=dict(arrowstyle="->", color="darkred", lw=1.4), fontsize=8.5, fontweight="bold", color="darkred")

    ax_fv_zoom.set_xlim(z_min, z_max)
    ax_fv_zoom.set_yscale("log")
    ax_fv_zoom.set_ylim(y_zoom_bot, y_zoom_top)
    ax_fv_zoom.set_xlabel("Particle Velocity $v$")
    ax_fv_zoom.set_ylabel(r"Probability Density $f(v)$ (Log Scale)")
    ax_fv_zoom.set_title(rf"Zoomed Resonant Tail Around $v_{{ph}} = \omega_r / k$ ($k\lambda_D = {klD_ref:.3f}$)", fontweight="bold")
    ax_fv_zoom.legend(loc="upper right", fontsize=8.3)
    ax_fv_zoom.grid(True, which="both", ls="--", alpha=0.35)

    save_slide_fig(fig, "02_validation_benchmarks", "bench3_landau_damping.png")


if __name__ == "__main__":
    plot_initial_two_beams()
    plot_benchmark_1()
    plot_benchmark_2()
    plot_benchmark_3()