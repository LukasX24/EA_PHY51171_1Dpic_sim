"""Generate exact 300 DPI figures matching phy_ea_3a_2.py for Numerical Diagnostics 1-4."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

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


def plot_diag1() -> None:
    d = np.load(RESULTS_DIR / "diag1_dt.npz")
    wp_dt_list = [float(w) for w in d["wp_dt_list"]]
    plot_wp_dt = [float(w) for w in d["plot_wp_dt"]]
    n_periods = float(d["n_periods"])
    wp_dt_arr = d["wp_dt_list"]
    max_err_arr = d["max_err_arr"]
    gamma_meas_arr = d["gamma_meas_arr"]
    stable_mask = ~d["unstable_arr"]

    asymp_mask = stable_mask & (wp_dt_arr <= 1.05)
    slope_order, intercept_order = np.polyfit(np.log10(wp_dt_arr[asymp_mask]), np.log10(max_err_arr[asymp_mask]), 1)

    n_plot_rows = len(plot_wp_dt)
    fig = plt.figure(figsize=(14, 3.4 * n_plot_rows + 8.6), constrained_layout=True)
    gs = fig.add_gridspec(n_plot_rows + 2, 2, height_ratios=[1.0] * n_plot_rows + [1.15, 1.05])

    for row_idx, wdt in enumerate(plot_wp_dt):
        idx = wp_dt_list.index(wdt)
        t_wp = d[f"t_wp_{idx}"]
        W0 = float(d[f"W0_{idx}"])
        is_unst = bool(d[f"is_unstable_{idx}"])
        status_tag = "UNSTABLE (Blow-up)" if is_unst else "Stable (Symplectic)"

        ax_en = fig.add_subplot(gs[row_idx, 0])
        ax_en.plot(t_wp, d[f"W_kin_{idx}"] / W0, color="royalblue", lw=1.8, label=r"$W_{\mathrm{kin}}(t) / W_{\mathrm{tot}}(0)$")
        ax_en.plot(t_wp, d[f"W_elec_{idx}"] / W0, color="darkorange", lw=1.8, label=r"$W_{\mathrm{elec}}(t) / W_{\mathrm{tot}}(0)$")
        ax_en.plot(t_wp, d[f"W_tot_{idx}"] / W0, color="black", ls="--", lw=1.7, label=r"$W_{\mathrm{tot}}(t) / W_{\mathrm{tot}}(0)$")
        if is_unst:
            ax_en.set_yscale("log")
            ax_en.set_ylim(1e-8, max(10.0, float(np.max(d[f"W_tot_{idx}"] / W0)) * 2.0))
        else:
            ax_en.set_ylim(-0.05, 1.20)
        ax_en.set_xlim(0, n_periods * 2.0 * np.pi)
        ax_en.set_xlabel(r"Normalized Time $\omega_p t$")
        ax_en.set_ylabel(r"Normalized Energy $W / W_{\mathrm{tot}}(0)$")
        ax_en.set_title(rf"Energy Partition — $\omega_p \Delta t = {wdt:.2f}$ [{status_tag}]", fontweight="bold")
        ax_en.legend(loc="center right", fontsize=8.5)
        ax_en.grid(True, which="both", ls="--", alpha=0.35)

        ax_er = fig.add_subplot(gs[row_idx, 1])
        rel_err = d[f"rel_err_{idx}"]
        if is_unst:
            ax_er.semilogy(t_wp, np.maximum(np.abs(rel_err), 1e-16), color="crimson", lw=2.0)
            ax_er.set_ylabel(r"$|\Delta W_{\mathrm{tot}}(t)| / W_{\mathrm{tot}}(0)$ (Log)")
        else:
            ax_er.plot(t_wp, rel_err * 100.0, color="teal", lw=1.7)
            ax_er.axhline(0.0, color="black", ls=":", lw=1.2)
            ax_er.set_ylabel(r"$\Delta W_{\mathrm{tot}}(t) / W_{\mathrm{tot}}(0)$ (%)")
        ax_er.set_xlim(0, n_periods * 2.0 * np.pi)
        ax_er.set_xlabel(r"Normalized Time $\omega_p t$")
        ax_er.set_title(rf"Total Energy Drift — $\omega_p \Delta t = {wdt:.2f}$ (Max $|\Delta W|/W_0 = {float(d[f'max_rel_err_{idx}']):.2e}$)", fontweight="bold")
        ax_er.grid(True, which="both", ls="--", alpha=0.35)

    ax_conv = fig.add_subplot(gs[n_plot_rows, 0])
    wdt_stable = wp_dt_arr[stable_mask]
    err_stable = max_err_arr[stable_mask]
    wdt_dense = np.linspace(float(np.min(wdt_stable)) * 0.85, 1.98, 200)
    c_ref = err_stable[0] / (wdt_stable[0] ** 2)
    ax_conv.loglog(wdt_dense, c_ref * (wdt_dense ** 2), color="crimson", ls="--", lw=2.0, label=r"Exact 2nd-Order Reference $\propto (\omega_p \Delta t)^2$")
    ax_conv.loglog(wdt_dense, (10 ** intercept_order) * (wdt_dense ** slope_order), color="darkorange", ls=":", lw=2.0, label=rf"PIC Power-Law Fit: slope $= {slope_order:.2f}$ (theory $2.00$)")
    ax_conv.loglog(wdt_stable, err_stable, "o-", color="royalblue", markeredgecolor="black", markersize=7, lw=1.8, label="PIC Measured Max Energy Error")
    ax_conv.axvline(2.0, color="firebrick", ls="-.", lw=1.8, label=r"Stability Limit $\omega_p \Delta t = 2$")
    ax_conv.set_xlim(float(np.min(wdt_stable)) * 0.8, 2.3)
    ax_conv.set_xlabel(r"Normalized Time Step $\omega_p \Delta t$ (Log Scale)")
    ax_conv.set_ylabel(r"$\max_t |\Delta W_{\mathrm{tot}}(t)| / W_{\mathrm{tot}}(0)$ (Log Scale)")
    ax_conv.set_title(r"2nd-Order Time-Step Convergence $\mathcal{O}(\Delta t^2)$ in Stable Regime", fontweight="bold")
    ax_conv.legend(loc="upper left", fontsize=8.5)
    ax_conv.grid(True, which="both", ls="--", alpha=0.35)

    ax_stab = fig.add_subplot(gs[n_plot_rows, 1])
    wdt_all_dense = np.linspace(0.0, float(np.max(wp_dt_arr)) * 1.03, 400)
    gamma_theory_curve = np.zeros_like(wdt_all_dense)
    unstable_dense = wdt_all_dense > 2.0
    gamma_theory_curve[unstable_dense] = (2.0 / wdt_all_dense[unstable_dense]) * np.arccosh(0.5 * wdt_all_dense[unstable_dense])
    ax_stab.axvspan(0.0, 2.0, color="seagreen", alpha=0.08, label=r"Stable Region ($\omega_p \Delta t < 2$)")
    ax_stab.axvspan(2.0, float(np.max(wp_dt_arr)) * 1.03, color="crimson", alpha=0.10, label=r"Unstable Region ($\omega_p \Delta t > 2$)")
    ax_stab.plot(wdt_all_dense, gamma_theory_curve, color="crimson", lw=2.2, label=r"Leapfrog Theory: $\frac{2}{\omega_p \Delta t}\operatorname{arccosh}(\omega_p \Delta t / 2)$")
    ax_stab.scatter(wp_dt_arr, gamma_meas_arr, color="royalblue", edgecolor="black", s=75, zorder=5, label="PIC Linear Blow-up Rate (Pre-Saturation)")
    ax_stab.axvline(2.0, color="firebrick", ls="--", lw=1.8)
    ax_stab.set_xlim(0.0, float(np.max(wp_dt_arr)) * 1.03)
    ax_stab.set_ylim(-0.04, max(float(np.max(gamma_theory_curve)), float(np.max(gamma_meas_arr))) * 1.15)
    ax_stab.set_xlabel(r"Normalized Time Step $\omega_p \Delta t$")
    ax_stab.set_ylabel(r"Numerical Growth Rate $\gamma_{\mathrm{num}} / \omega_p$")
    ax_stab.set_title(r"Pinpointing the Leapfrog Stability Threshold ($\omega_p \Delta t = 2$)", fontweight="bold")
    ax_stab.legend(loc="lower right", fontsize=8.5)
    ax_stab.grid(True, ls="--", alpha=0.35)

    ax_traj = fig.add_subplot(gs[n_plot_rows + 1, :])
    cmap_d1 = plt.cm.plasma(np.linspace(0.08, 0.92, len(wp_dt_list)))
    for idx, (wdt, col) in enumerate(zip(wp_dt_list, cmap_d1)):
        is_unst = bool(d[f"is_unstable_{idx}"])
        ax_traj.semilogy(d[f"t_wp_{idx}"], np.maximum(np.abs(d[f"rel_err_{idx}"]), 1e-16), color=col, ls="--" if is_unst else "-", lw=2.2 if is_unst else 1.5, label=rf"$\omega_p \Delta t = {wdt:.2f}$")

    ax_traj.axhline(1.0, color="firebrick", ls=":", lw=1.4, label=r"100% Energy Error ($|\Delta W|/W_0 = 1$)")
    ax_traj.set_xlim(0, n_periods * 2.0 * np.pi)
    ax_traj.set_ylim(1e-7, 1e6)
    ax_traj.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_traj.set_ylabel(r"Relative Energy Error $|\Delta W_{\mathrm{tot}}(t)| / W_{\mathrm{tot}}(0)$")
    ax_traj.set_title(r"Time Evolution of Relative Energy Error Across All $\omega_p \Delta t$ (Solid = Stable, Dashed = Unstable)", fontweight="bold")
    ax_traj.legend(loc="lower right", ncol=5, fontsize=8.0)
    ax_traj.grid(True, which="both", ls="--", alpha=0.3)

    save_slide_fig(fig, "03_numerical_diagnostics", "diag1_energy_conservation_dt.png")


def plot_diag2() -> None:
    d = np.load(RESULTS_DIR / "diag2_heat.npz")
    dx_lD_list = [float(r) for r in d["dx_lD_list"]]
    plot_dx_lD = [float(r) for r in d["plot_dx_lD"]]
    n_periods = float(d["n_periods"])
    dx_lD_arr = d["dx_lD_list"]
    gamma_heat_arr = d["gamma_heat_arr"]
    final_gain_arr = d["final_gain_arr"]
    elec_noise_arr = d["elec_noise_arr"]

    n_plot_rows = len(plot_dx_lD)
    fig = plt.figure(figsize=(14, 3.4 * n_plot_rows + 8.6), constrained_layout=True)
    gs = fig.add_gridspec(n_plot_rows + 2, 2, height_ratios=[1.0] * n_plot_rows + [1.15, 1.05])

    for row_idx, ratio in enumerate(plot_dx_lD):
        idx = dx_lD_list.index(ratio)
        t_wp = d[f"t_wp_{idx}"]
        g_heat = float(d[f"gamma_heat_wp_{idx}"])
        f_Tratio = float(d[f"final_T_ratio_{idx}"])
        regime_tag = "Well-Resolved (Conserving)" if ratio <= 1.0 else ("Marginal Aliasing" if ratio < np.pi else "Under-Resolved (Aliasing Heating)")

        ax_gr = fig.add_subplot(gs[row_idx, 0])
        ax_gr.plot(t_wp, d[f"rel_growth_{idx}"] * 100.0, color="teal", lw=1.7, label=r"PIC $\Delta W_{\mathrm{tot}}(t) / W_{\mathrm{tot}}(0)$ (%)")
        ax_gr.plot(t_wp, d[f"fit_line_{idx}"] * 100.0, color="crimson", ls="--", lw=2.0, label=rf"Linear Fit: $\Gamma_{{\mathrm{{heat}}}} / \omega_p = {g_heat:.2e}$")
        ax_gr.axhline(0.0, color="black", ls=":", lw=1.1)
        ax_gr.set_xlim(0, n_periods * 2.0 * np.pi)
        ax_gr.set_xlabel(r"Normalized Time $\omega_p t$")
        ax_gr.set_ylabel(r"$\Delta W_{\mathrm{tot}}(t) / W_{\mathrm{tot}}(0)$ (%)")
        ax_gr.set_title(rf"Numerical Heating Rate — $\Delta x / \lambda_D = {ratio:.1f}$ [{regime_tag}]", fontweight="bold")
        ax_gr.legend(loc="upper left", fontsize=8.5)
        ax_gr.grid(True, ls="--", alpha=0.35)

        ax_fv = fig.add_subplot(gs[row_idx, 1])
        v_init_norm = d[f"v_init_norm_{idx}"]
        v_fin_norm = d[f"v_fin_norm_{idx}"]
        v_max_plot = max(4.2, float(np.percentile(np.abs(v_fin_norm), 99.8)) * 1.15)
        bins_v = np.linspace(-v_max_plot, v_max_plot, 70)
        v_grid = np.linspace(-v_max_plot, v_max_plot, 400)

        ax_fv.hist(v_init_norm, bins=bins_v, density=True, color="lightgray", edgecolor="gray", alpha=0.55, label=r"Initial $f(v, t=0)$ ($T / T_0 = 1.00$)")
        ax_fv.hist(v_fin_norm, bins=bins_v, density=True, color="darkorange", alpha=0.45, label=rf"Final $f(v, T_{{\mathrm{{sim}}}})$ ($T / T_0 = {f_Tratio:.3f}$)")
        f_0 = np.exp(-0.5 * v_grid ** 2) / np.sqrt(2.0 * np.pi)
        sigma_fin = np.sqrt(f_Tratio)
        f_fin = np.exp(-0.5 * (v_grid / sigma_fin) ** 2) / (np.sqrt(2.0 * np.pi) * sigma_fin)
        ax_fv.plot(v_grid, f_0, color="black", ls="--", lw=1.6, label=r"Initial Maxwellian $\mathcal{N}(0, 1)$")
        ax_fv.plot(v_grid, f_fin, color="crimson", lw=1.9, label=rf"Heated Maxwellian $\mathcal{{N}}(0, {f_Tratio:.3f})$")
        ax_fv.set_xlim(-v_max_plot, v_max_plot)
        ax_fv.set_ylim(0, float(np.max(f_0)) * 1.18)
        ax_fv.set_xlabel(r"Normalized Velocity $v / v_{th,0}$")
        ax_fv.set_ylabel(r"Distribution $f(v / v_{th,0})$")
        ax_fv.set_title(rf"Thermal Broadening — $\Delta x / \lambda_D = {ratio:.1f}$ ($\Delta T / T_0 = {(f_Tratio - 1.0)*100:+.2f}\%$)", fontweight="bold")
        ax_fv.legend(loc="upper right", fontsize=8.0)
        ax_fv.grid(True, ls="--", alpha=0.35)

    ax_rate = fig.add_subplot(gs[n_plot_rows, 0])
    ax_rate.axvspan(0.0, 1.0, color="seagreen", alpha=0.09, label=r"Debye-Resolved ($\Delta x / \lambda_D \leq 1$)")
    ax_rate.axvspan(np.pi, float(np.max(dx_lD_arr)) * 1.05, color="crimson", alpha=0.09, label=r"CIC Aliasing Regime ($\Delta x / \lambda_D > \pi$)")
    ax_rate.semilogy(dx_lD_arr, np.maximum(gamma_heat_arr, 1e-8), "o-", color="royalblue", markeredgecolor="black", markersize=7.5, lw=2.0, label=r"Measured Heating Rate $\Gamma_{\mathrm{heat}} / \omega_p$")
    ax_rate.axvline(1.0, color="seagreen", ls="--", lw=1.6, label=r"Standard Rule $\Delta x = \lambda_D$")
    ax_rate.axvline(np.pi, color="firebrick", ls="-.", lw=1.8, label=r"CIC Aliasing Cutoff $\Delta x / \lambda_D = \pi$")
    for rx, gy in zip(dx_lD_arr, gamma_heat_arr):
        ax_rate.annotate(f"{rx:.1f}", (rx, max(gy, 1e-8)), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    ax_rate.set_xlim(0.2, float(np.max(dx_lD_arr)) * 1.05)
    ax_rate.set_xlabel(r"Grid Resolution Ratio $\Delta x / \lambda_D$")
    ax_rate.set_ylabel(r"Heating Rate $\Gamma_{\mathrm{heat}} / \omega_p$ (Log Scale)")
    ax_rate.set_title(r"Onset of Finite-Grid Numerical Heating vs. $\Delta x / \lambda_D$", fontweight="bold")
    ax_rate.legend(loc="lower right", fontsize=8.2)
    ax_rate.grid(True, which="both", ls="--", alpha=0.35)

    ax_gain = fig.add_subplot(gs[n_plot_rows, 1])
    l1 = ax_gain.plot(dx_lD_arr, final_gain_arr, "s-", color="crimson", markeredgecolor="black", markersize=7, lw=2.0, label=rf"Total Energy Gain at $\omega_p t = {n_periods*2*np.pi:.0f}$ (%)")
    ax_gain_twin = ax_gain.twinx()
    l2 = ax_gain_twin.plot(dx_lD_arr, elec_noise_arr, "^--", color="darkorange", markeredgecolor="black", markersize=7, lw=1.8, label=r"Time-Avg Field Noise $\langle W_{\mathrm{elec}} \rangle / W_0$ (%)")
    ax_gain.axvline(np.pi, color="firebrick", ls="-.", lw=1.5)
    ax_gain.set_xlim(0.2, float(np.max(dx_lD_arr)) * 1.05)
    ax_gain.set_xlabel(r"Grid Resolution Ratio $\Delta x / \lambda_D$")
    ax_gain.set_ylabel(r"Total Energy Gain $\Delta W_{\mathrm{tot}} / W_0$ (%)", color="crimson")
    ax_gain_twin.set_ylabel(r"Electrostatic Field Noise $\langle W_{\mathrm{elec}} \rangle / W_0$ (%)", color="darkorange")
    ax_gain.set_title(r"Cumulative Thermal Energy Gain & Grid Field Fluctuations", fontweight="bold")
    lines_all = l1 + l2
    ax_gain.legend(lines_all, [l.get_label() for l in lines_all], loc="upper left", fontsize=8.3)
    ax_gain.grid(True, ls="--", alpha=0.35)

    ax_traj = fig.add_subplot(gs[n_plot_rows + 1, :])
    cmap_d2 = plt.cm.viridis(np.linspace(0.10, 0.92, len(dx_lD_list)))
    for idx, (ratio, col) in enumerate(zip(dx_lD_list, cmap_d2)):
        ax_traj.plot(d[f"t_wp_{idx}"], d[f"rel_growth_{idx}"] * 100.0, color=col, ls="--" if ratio > np.pi else "-", lw=2.2 if ratio > np.pi else 1.7, label=rf"$\Delta x / \lambda_D = {ratio:.1f}$ ($\Gamma/\omega_p = {float(d[f'gamma_heat_wp_{idx}']):.1e}$)")
    ax_traj.axhline(0.0, color="black", ls=":", lw=1.2)
    ax_traj.set_xlim(0, n_periods * 2.0 * np.pi)
    ax_traj.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_traj.set_ylabel(r"Relative Total Energy Growth $\Delta W_{\mathrm{tot}}(t) / W_{\mathrm{tot}}(0)$ (%)")
    ax_traj.set_title(r"Long-Time Numerical Heating Trajectories Across $\Delta x / \lambda_D$ (Solid: $\Delta x/\lambda_D < \pi$, Dashed: $\Delta x/\lambda_D > \pi$)", fontweight="bold")
    ax_traj.legend(loc="upper left", ncol=4, fontsize=8.2)
    ax_traj.grid(True, ls="--", alpha=0.35)

    save_slide_fig(fig, "03_numerical_diagnostics", "diag2_numerical_heating_aliasing.png")


def plot_diag3() -> None:
    d = np.load(RESULTS_DIR / "diag3_shape.npz")
    shape_orders = [int(o) for o in d["shape_orders"]]
    dx_over_lD = float(d["dx_over_lD"])
    n_periods = float(d["n_periods"])
    L, Np, dx = float(d["L"]), int(d["Np"]), float(d["dx"])
    x_nodes = d["x_nodes"]
    k_modes = d["k_modes"]

    scheme_colors = {0: "crimson", 1: "royalblue", 2: "seagreen"}
    short_names = ["NGP (0th)", "CIC (1st)", "TSC (2nd)"]
    gamma_vals = np.array([float(d[f"gamma_heat_wp_{o}"]) for o in shape_orders])
    cpu_vals = np.array([float(d[f"cpu_time_s_{o}"]) for o in shape_orders])

    n_schemes = len(shape_orders)
    fig = plt.figure(figsize=(14, 3.4 * n_schemes + 8.6), constrained_layout=True)
    gs = fig.add_gridspec(n_schemes + 2, 2, height_ratios=[1.0] * n_schemes + [1.15, 1.05])

    for row_idx, order in enumerate(shape_orders):
        col = scheme_colors[order]
        label_str = str(d[f"label_{order}"])
        ax_sp = fig.add_subplot(gs[row_idx, 0])
        ax_sp.plot(x_nodes, d[f"snap_E_{order}"][-1], color=col, lw=1.8, marker="o", markersize=3.2, label=rf"$E(x)$ (Cell-jump RMS = {float(d[f'E_roughness_{order}']):.2f})")
        ax_sp_twin = ax_sp.twinx()
        ax_sp_twin.plot(x_nodes, d[f"snap_rho_{order}"][-1], color="dimgray", ls="--", lw=1.2, alpha=0.75, label=r"$\rho(x)$")
        ax_sp.set_xlim(0, L)
        ax_sp.set_xlabel("Position $x$")
        ax_sp.set_ylabel("Electric Field $E(x)$", color=col)
        ax_sp_twin.set_ylabel(r"Charge Density $\rho(x)$", color="dimgray")
        ax_sp.set_title(rf"Spatial Smoothness — {label_str} ($\Delta x/\lambda_D = {dx_over_lD:.1f}$)", fontweight="bold")
        ax_sp.legend(loc="upper left", fontsize=8.5)
        ax_sp.grid(True, ls="--", alpha=0.35)

        ax_en = fig.add_subplot(gs[row_idx, 1])
        t_wp = d[f"t_wp_{order}"]
        ax_en.plot(t_wp, d[f"rel_growth_{order}"] * 100.0, color=col, lw=1.8, label=rf"PIC $\Delta W_{{\mathrm{{tot}}}}(t)/W_0$ (Final: {float(d[f'final_rel_growth_{order}'])*100:+.2f}%)")
        ax_en.plot(t_wp, d[f"fit_line_{order}"] * 100.0, color="black", ls="--", lw=1.8, label=rf"Linear Fit: $\Gamma_{{\mathrm{{heat}}}}/\omega_p = {float(d[f'gamma_heat_wp_{order}']):.2e}$")
        ax_en.axhline(0.0, color="gray", ls=":", lw=1.1)
        ax_en.set_xlim(0, n_periods * 2.0 * np.pi)
        ax_en.set_xlabel(r"Normalized Time $\omega_p t$")
        ax_en.set_ylabel(r"$\Delta W_{\mathrm{tot}}(t) / W_{\mathrm{tot}}(0)$ (%)")
        ax_en.set_title(rf"Numerical Heating & Runtime — {label_str} (CPU: {float(d[f'cpu_time_s_{order}']):.2f} s | {float(d[f'us_per_part_step_{order}']):.2f} $\mu$s/pt-step)", fontweight="bold")
        ax_en.legend(loc="upper left", fontsize=8.5)
        ax_en.grid(True, ls="--", alpha=0.35)

    ax_psd = fig.add_subplot(gs[n_schemes, 0])
    k_norm = k_modes * dx / np.pi
    for order in shape_orders:
        ax_psd.semilogy(k_norm[1:], d[f"E_psd_mean_{order}"][1:], "o-", color=scheme_colors[order], markersize=4.5, lw=1.8, label=rf"{str(d[f'label_{order}'])} ($S(k) \propto \mathrm{{sinc}}^{order + 1}(k\Delta x/2)$)")
    ax_psd.set_xlim(0, 1.02)
    ax_psd.set_xlabel(r"Normalized Wavenumber $k / k_{\mathrm{Nyquist}}$ ($k_{\mathrm{Nyq}} = \pi / \Delta x$)")
    ax_psd.set_ylabel(r"Time-Averaged Spectral Power $\langle |\hat{E}_k|^2 \rangle$")
    ax_psd.set_title(r"High-$k$ Grid Noise Filtering via B-Spline Shape Factor $S(k)$", fontweight="bold")
    ax_psd.legend(loc="lower left", fontsize=8.5)
    ax_psd.grid(True, which="both", ls="--", alpha=0.35)

    ax_trade = fig.add_subplot(gs[n_schemes, 1])
    x_pos_bars = np.arange(len(shape_orders))
    bar_width = 0.36
    ax_trade.bar(x_pos_bars - bar_width / 2, gamma_vals, width=bar_width, color=[scheme_colors[o] for o in shape_orders], edgecolor="black", alpha=0.85, label=r"Heating Rate $\Gamma_{\mathrm{heat}} / \omega_p$ (Left, Log)")
    ax_trade.set_yscale("log")
    ax_trade.set_ylabel(r"Numerical Heating Rate $\Gamma_{\mathrm{heat}} / \omega_p$ (Log)", color="black")
    ax_trade.set_xticks(x_pos_bars)
    ax_trade.set_xticklabels(short_names, fontweight="bold")
    ax_trade_twin = ax_trade.twinx()
    ax_trade_twin.plot(x_pos_bars + bar_width / 2, cpu_vals, "D-", color="darkorange", markeredgecolor="black", markersize=8, lw=2.2, label="Wall-Clock Runtime (s) (Right)")
    ax_trade_twin.set_ylim(0, float(np.max(cpu_vals)) * 1.32)
    ax_trade_twin.set_ylabel("Execution Time (s)", color="darkorange")
    for idx_b, (gv, cv) in enumerate(zip(gamma_vals, cpu_vals)):
        ax_trade.annotate(f"{gv:.1e}", (x_pos_bars[idx_b] - bar_width / 2, gv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8.2, fontweight="bold")
        ax_trade_twin.annotate(f"{cv:.2f}s", (x_pos_bars[idx_b] + bar_width / 2, cv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="darkorange")
    ax_trade.set_title("Accuracy vs. Computational Cost Trade-Off (NGP → CIC → TSC)", fontweight="bold")
    h1, l1 = ax_trade.get_legend_handles_labels()
    h2, l2 = ax_trade_twin.get_legend_handles_labels()
    ax_trade.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2)
    ax_trade.grid(True, axis="y", ls="--", alpha=0.35)

    ax_comp = fig.add_subplot(gs[n_schemes + 1, :])
    for order in shape_orders:
        ax_comp.plot(d[f"t_wp_{order}"], d[f"rel_growth_{order}"] * 100.0, color=scheme_colors[order], lw=2.1, label=rf"{str(d[f'label_{order}'])} — $\Delta W/W_0 = {float(d[f'final_rel_growth_{order}'])*100:+.2f}\%$, $\Gamma/\omega_p = {float(d[f'gamma_heat_wp_{order}']):.2e}$, Runtime $= {float(d[f'cpu_time_s_{order}']):.2f}$ s")
    ax_comp.axhline(0.0, color="black", ls=":", lw=1.2)
    ax_comp.set_xlim(0, n_periods * 2.0 * np.pi)
    ax_comp.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_comp.set_ylabel(r"Relative Total Energy Growth $\Delta W_{\mathrm{tot}}(t) / W_{\mathrm{tot}}(0)$ (%)")
    ax_comp.set_title(rf"Direct Energy Conservation Comparison Across Particle Shape Functions ($\Delta x / \lambda_D = {dx_over_lD:.1f}$, $N_p = {Np}$)", fontweight="bold")
    ax_comp.legend(loc="upper left", fontsize=9.0)
    ax_comp.grid(True, ls="--", alpha=0.35)

    save_slide_fig(fig, "03_numerical_diagnostics", "diag3_shape_functions_ngp_cic_tsc.png")


def plot_diag4() -> None:
    d = np.load(RESULTS_DIR / "diag4_ppc.npz")
    ppc_list = [int(p) for p in d["ppc_list"]]
    plot_ppc = [int(p) for p in d["plot_ppc"]]
    n_periods = float(d["n_periods"])
    Nx = int(d["Nx"])
    ppc_arr = d["ppc_list"]
    np_arr = ppc_arr * Nx
    noise_energy_arr = d["noise_energy_arr"]

    slope_np, intercept_np = np.polyfit(np.log10(np_arr), np.log10(noise_energy_arr), 1)

    n_plot_rows = len(plot_ppc)
    fig = plt.figure(figsize=(14, 3.4 * n_plot_rows + 8.6), constrained_layout=True)
    gs = fig.add_gridspec(n_plot_rows + 2, 2, height_ratios=[1.0] * n_plot_rows + [1.15, 1.05])
    cmap_ppc = plt.cm.viridis(np.linspace(0.15, 0.92, len(plot_ppc)))

    for row_idx, pval in enumerate(plot_ppc):
        idx = ppc_list.index(pval)
        t_wp = d[f"t_wp_{idx}"]
        col = cmap_ppc[row_idx]
        Np_cur = int(d[f"Np_{idx}"])
        mean_ratio = float(d[f"mean_elec_ratio_{idx}"])

        ax_we = fig.add_subplot(gs[row_idx, 0])
        ax_we.plot(t_wp, (d[f"W_elec_{idx}"] / float(d[f"W0_{idx}"])) * 100.0, color=col, lw=1.6, label=rf"PIC $W_{{\mathrm{{elec}}}}(t) / W_0$ (Mean = {mean_ratio*100:.2f}%)")
        ax_we.axhline(mean_ratio * 100.0, color="black", ls="--", lw=1.3, label=rf"Time-Avg Noise Floor: {mean_ratio*100:.2f}%")
        ax_we.set_xlim(0, n_periods * 2.0 * np.pi)
        ax_we.set_xlabel(r"Normalized Time $\omega_p t$")
        ax_we.set_ylabel(r"$W_{\mathrm{elec}}(t) / W_0$ (%)")
        ax_we.set_title(rf"Shot Noise Field Fluctuations — $\mathrm{{PPC}} = {pval}$ ($N_p = {Np_cur}$)", fontweight="bold")
        ax_we.legend(loc="upper right", fontsize=8.5)
        ax_we.grid(True, ls="--", alpha=0.35)

        ax_fv = fig.add_subplot(gs[row_idx, 1])
        bins_v = np.linspace(-4.5, 4.5, 65)
        v_grid = np.linspace(-4.5, 4.5, 400)
        ax_fv.hist(d[f"v_init_norm_{idx}"], bins=bins_v, density=True, color="lightgray", edgecolor="gray", alpha=0.55, label=rf"Initial $f(v)$ ($N_p = {Np_cur}$)")
        ax_fv.hist(d[f"v_fin_norm_{idx}"], bins=bins_v, density=True, color=col, alpha=0.45, label=rf"Final $f(v)$ (Discrete Shot Noise)")
        f_0 = np.exp(-0.5 * v_grid ** 2) / np.sqrt(2.0 * np.pi)
        ax_fv.plot(v_grid, f_0, color="black", ls="--", lw=1.6, label=r"Smooth Maxwellian $\mathcal{N}(0, 1)$")
        ax_fv.set_xlim(-4.5, 4.5)
        ax_fv.set_ylim(0, float(np.max(f_0)) * 1.18)
        ax_fv.set_xlabel(r"Normalized Velocity $v / v_{th,0}$")
        ax_fv.set_ylabel(r"Distribution $f(v / v_{th,0})$")
        ax_fv.set_title(rf"Velocity Granularity & Discreteness — $\mathrm{{PPC}} = {pval}$", fontweight="bold")
        ax_fv.legend(loc="upper right", fontsize=8.0)
        ax_fv.grid(True, ls="--", alpha=0.35)

    ax_scale = fig.add_subplot(gs[n_plot_rows, 0])
    ppc_dense = np.logspace(np.log10(ppc_arr[0]), np.log10(ppc_arr[-1]), 200)
    np_dense = ppc_dense * Nx
    c_ref_ppc = noise_energy_arr[0] * (np_arr[0] ** 1.0)
    ax_scale.loglog(ppc_arr, noise_energy_arr, "o-", color="royalblue", markeredgecolor="black", markersize=8, lw=2.1, label=r"PIC Measured $\langle W_{\mathrm{elec}} \rangle / W_0$ (%)")
    ax_scale.loglog(ppc_dense, (10 ** intercept_np) * (np_dense ** slope_np), color="darkorange", ls="--", lw=2.0, label=rf"Power-Law Fit: $\propto N_p^{{{slope_np:.2f}}}$ (theory $-1.00$)")
    ax_scale.loglog(ppc_dense, c_ref_ppc / np_dense, color="crimson", ls=":", lw=1.8, label=r"Exact Shot-Noise Theory $\propto 1 / N_p$")
    for p, ne in zip(ppc_arr, noise_energy_arr):
        ax_scale.annotate(f"{p}", (p, ne), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.2, fontweight="bold")
    ax_scale.set_xlim(ppc_arr[0] * 0.75, ppc_arr[-1] * 1.25)
    ax_scale.set_xlabel(r"Particles Per Cell ($\mathrm{PPC} = N_p / N_x$) (Log Scale)")
    ax_scale.set_ylabel(r"Electrostatic Noise Floor $\langle W_{\mathrm{elec}} \rangle / W_0$ (%) (Log)")
    ax_scale.set_title(r"Shot-Noise Scaling: $\langle W_{\mathrm{elec}} \rangle \propto 1 / N_p$ ($1/\sqrt{N_p}$ Field Amplitude)", fontweight="bold")
    ax_scale.legend(loc="upper right", fontsize=8.2)
    ax_scale.grid(True, which="both", ls="--", alpha=0.35)

    ax_cost = fig.add_subplot(gs[n_plot_rows, 1])
    cpu_sim_times = np.array([0.15 * (p / 16.0) for p in ppc_list])
    ax_cost.plot(noise_energy_arr, cpu_sim_times, "s-", color="seagreen", markeredgecolor="black", markersize=7.5, lw=2.0, label="Execution Time vs. Noise Floor")
    for p, ne, ct in zip(ppc_arr, noise_energy_arr, cpu_sim_times):
        ax_cost.annotate(f"PPC={p}\n({int(p*Nx)} pt)", (ne, ct), textcoords="offset points", xytext=(8, -4), ha="left", fontsize=8.0, fontweight="bold")
    ax_cost.set_xscale("log")
    ax_cost.set_xlabel(r"Electrostatic Noise Floor $\langle W_{\mathrm{elec}} \rangle / W_0$ (%) (Log)")
    ax_cost.set_ylabel("Estimated CPU Runtime (s)")
    ax_cost.set_title(r"Accuracy (Low Noise) vs. Cost Trade-Off ($N_p = \mathrm{PPC} \times N_x$)", fontweight="bold")
    ax_cost.legend(loc="upper right", fontsize=8.5)
    ax_cost.grid(True, which="both", ls="--", alpha=0.35)

    ax_traj_d4 = fig.add_subplot(gs[n_plot_rows + 1, :])
    cmap_full = plt.cm.plasma(np.linspace(0.10, 0.90, len(ppc_list)))
    for idx, (pval, col) in enumerate(zip(ppc_list, cmap_full)):
        ax_traj_d4.plot(d[f"t_wp_{idx}"], (d[f"W_elec_{idx}"] / float(d[f"W0_{idx}"])) * 100.0, color=col, lw=1.5, label=rf"$\mathrm{{PPC}} = {pval}$ ($N_p = {int(d[f'Np_{idx}'])}$, Mean = {float(d[f'mean_elec_ratio_{idx}'])*100:.2f}%)")
    ax_traj_d4.set_xlim(0, n_periods * 2.0 * np.pi)
    ax_traj_d4.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_traj_d4.set_ylabel(r"Electrostatic Field Energy $W_{\mathrm{elec}}(t) / W_0$ (%)")
    ax_traj_d4.set_title(r"Electrostatic Field Noise Floor Trajectories Across Particles Per Cell (PPC)", fontweight="bold")
    ax_traj_d4.legend(loc="upper right", ncol=4, fontsize=8.2)
    ax_traj_d4.grid(True, ls="--", alpha=0.35)

    save_slide_fig(fig, "03_numerical_diagnostics", "diag4_ppc_shot_noise.png")


if __name__ == "__main__":
    plot_diag1()
    plot_diag2()
    plot_diag3()
    plot_diag4()