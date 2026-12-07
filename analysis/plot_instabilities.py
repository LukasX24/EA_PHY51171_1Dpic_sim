"""Generate exact 300 DPI figures matching phy_ea_3a_2.py for Instability Analysis Parts 1-4."""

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


def plot_instability_1() -> None:
    d = np.load(RESULTS_DIR / "instab_twostream.npz")
    t_snaps_wp = d["snap_twp"]
    t_sat = float(d["t_sat_wp"])
    v0_ts = float(d["v0"])
    L_ts = float(d["L"])
    mode_ts = int(d["mode"])
    g_meas = float(d["gamma_meas_wp"])
    g_th = float(d["gamma_th_wp"])
    err_ts1_pct = 100.0 * abs(g_meas - g_th) / g_th

    milestone_targets = [
        (0.0, "Stage 1: Initial Counter-Streaming Beams"),
        (0.62 * t_sat, "Stage 2: Linear Exponential Bunching"),
        (t_sat, "Stage 3: Nonlinear Saturation & Wave Breaking"),
        (t_snaps_wp[-1], "Stage 4: Trapped Phase-Space Vortices (Holes)"),
    ]
    milestone_indices = [int(np.argmin(np.abs(t_snaps_wp - t_tgt))) for t_tgt, _ in milestone_targets]

    fig = plt.figure(figsize=(14.5, 11.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.15])

    for idx_plot, (s_idx, stage_title) in enumerate(zip(milestone_indices, [m[1] for m in milestone_targets])):
        ax = fig.add_subplot(gs[idx_plot // 2, idx_plot % 2])
        x1, v1 = d["snap_x1"][s_idx], d["snap_v1"][s_idx]
        x2, v2 = d["snap_x2"][s_idx], d["snap_v2"][s_idx]
        x_all = np.concatenate([x1, x2])
        v_all = np.concatenate([v1, v2])
        cols = np.repeat(["crimson", "royalblue"], [len(x1), len(x2)])
        shuf = np.random.default_rng(100 + idx_plot).permutation(len(x_all))

        ax.scatter([], [], color="crimson", s=24, label=rf"Beam 1 ($+v_0 = +{v0_ts:.1f}$)")
        ax.scatter([], [], color="royalblue", s=24, label=rf"Beam 2 ($-v_0 = -{v0_ts:.1f}$)")
        ax.scatter(x_all[shuf], v_all[shuf], c=cols[shuf], s=0.9, alpha=0.55)
        ax.axhline(0.0, color="black", ls=":", lw=1.0, alpha=0.6)
        ax.set_xlim(0, L_ts)
        ax.set_ylim(-2.6 * v0_ts, 2.6 * v0_ts)
        ax.set_xlabel("Position $x$")
        ax.set_ylabel("Velocity $v$")
        ax.set_title(rf"{stage_title} ($\omega_p t = {t_snaps_wp[s_idx]:.1f}$)", fontweight="bold")
        if idx_plot == 0:
            ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(True, ls="--", alpha=0.3)

    ax_growth = fig.add_subplot(gs[2, 0])
    t_wp = d["t_wp"]
    E_abs = d["E_abs"]
    t_fit0, t_fit1 = d["fit_window_wp"]
    amp0 = float(d["E_fit_amp0"])
    ax_growth.axvspan(t_fit0, t_fit1, color="gold", alpha=0.20, label="Linear Fit Window")
    ax_growth.semilogy(t_wp, E_abs, color="royalblue", lw=2.0, label=rf"PIC Mode $|\hat{{E}}_{{k_{{{mode_ts}}}}}(t)|$")
    ax_growth.semilogy(t_wp, amp0 * np.exp(g_meas * t_wp), color="darkorange", ls="--", lw=1.9, label=rf"PIC Fit: $\gamma / \omega_p = {g_meas:.4f}$")
    ax_growth.semilogy(t_wp, amp0 * np.exp(g_th * t_wp), color="crimson", ls=":", lw=2.0, label=rf"Linear Theory: $\gamma_{{\mathrm{{th}}}} / \omega_p = {g_th:.4f}$ (err {err_ts1_pct:.2f}%)")
    ax_growth.axvline(t_sat, color="dimgray", ls="-.", lw=1.5, label=rf"Saturation $\omega_p t_{{\mathrm{{sat}}}} = {t_sat:.1f}$")
    ax_growth.set_xlim(0, t_wp[-1])
    ax_growth.set_ylim(0.5 * float(np.min(E_abs[E_abs > 0])), 3.0 * float(d["E_peak"]))
    ax_growth.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_growth.set_ylabel(r"Fourier Mode Amplitude $|\hat{E}_k(t)|$ (Log Scale)")
    ax_growth.set_title(rf"Exponential Instability Growth & Saturation ($m={mode_ts}$, $kv_0/\omega_p={float(d['kv0_wp']):.2f}$)", fontweight="bold")
    ax_growth.legend(loc="lower right", fontsize=8.3)
    ax_growth.grid(True, which="both", ls="--", alpha=0.35)

    ax_en = fig.add_subplot(gs[2, 1])
    W0 = float(d["W0"])
    ax_en.plot(t_wp, (d["W_kin"] / W0) * 100.0, color="royalblue", lw=2.0, label=r"Beam Kinetic Energy $W_{\mathrm{kin}}(t) / W_0$ (%)")
    ax_en.plot(t_wp, (d["W_elec"] / W0) * 100.0, color="crimson", lw=2.0, label=r"Electrostatic Field Energy $W_{\mathrm{elec}}(t) / W_0$ (%)")
    ax_en.plot(t_wp, (d["W_tot"] / W0) * 100.0, color="black", ls="--", lw=1.6, label=r"Total Energy $W_{\mathrm{tot}}(t) / W_0$ (%)")
    ax_en.axvline(t_sat, color="dimgray", ls="-.", lw=1.5)
    max_elec_pct = float(np.max(d["W_elec"] / W0) * 100.0)
    ax_en.set_xlim(0, t_wp[-1])
    ax_en.set_ylim(-2.0, 108.0)
    ax_en.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_en.set_ylabel(r"Normalized Energy $W(t) / W_{\mathrm{tot}}(0)$ (%)")
    ax_en.set_title(rf"Beam-to-Wave Energy Conversion (Peak $W_{{\mathrm{{elec}}}}/W_0 = {max_elec_pct:.1f}\%$)", fontweight="bold")
    ax_en.legend(loc="center right", fontsize=8.5)
    ax_en.grid(True, ls="--", alpha=0.35)

    save_slide_fig(fig, "04_instability_analysis", "instab1_two_stream_overview.png")


def plot_instability_2() -> None:
    d = np.load(RESULTS_DIR / "instab_sweep.npz")
    modes_ts_sweep = [int(m) for m in d["modes_ts_sweep"]]
    plot_modes_ts = [int(m) for m in d["plot_modes_ts"]]
    v0_sweep = float(d["v0_sweep"])
    v_th_sweep = float(d["v_th_sweep"])
    Nx_sweep = int(d["Nx_sweep"])
    L_sweep = float(d["L_sweep"])
    wp_sw = float(d["wp"])
    dx_sw = L_sweep / Nx_sweep
    kv0_wp_arr = d["kv0_wp_arr"]
    gamma_meas_arr = d["gamma_meas_arr"]

    kv_dense = np.linspace(0.0, max(1.40, float(np.max(kv0_wp_arr)) * 1.06), 400)
    gamma_cold_dense = np.zeros_like(kv_dense)
    unst_mask = (kv_dense > 0.0) & (kv_dense < 1.0)
    gamma_cold_dense[unst_mask] = np.sqrt(np.sqrt(0.25 + 2.0 * kv_dense[unst_mask] ** 2) - 0.5 - kv_dense[unst_mask] ** 2)

    k_dense_sw = kv_dense * wp_sw / v0_sweep
    sinc_cic = np.sinc(k_dense_sw * dx_sw / (2.0 * np.pi)) ** 2
    kv_eff = kv_dense / np.maximum(sinc_cic, 1e-8)
    gamma_warm_cic_dense = np.zeros_like(kv_dense)
    unst_warm = (kv_eff > 0.0) & (kv_eff < 1.0)
    raw_warm = (
        np.sqrt(0.25 + 2.0 * kv_eff[unst_warm] ** 2)
        - 0.5
        - kv_eff[unst_warm] ** 2
        - 3.0 * ((k_dense_sw[unst_warm] * v_th_sweep) / (wp_sw * sinc_cic[unst_warm])) ** 2
    )
    gamma_warm_cic_dense[unst_warm] = sinc_cic[unst_warm] * np.sqrt(np.maximum(0.0, raw_warm))

    n_detail_rows = int(np.ceil(len(plot_modes_ts) / 2))
    fig = plt.figure(figsize=(14.5, 3.3 * n_detail_rows + 4.8), constrained_layout=True)
    gs = fig.add_gridspec(n_detail_rows + 1, 2, height_ratios=[1.0] * n_detail_rows + [1.35])

    for idx_p, m_idx in enumerate(plot_modes_ts):
        ax_m = fig.add_subplot(gs[idx_p // 2, idx_p % 2])
        t_wp = d[f"t_wp_m{m_idx}"]
        E_abs = d[f"E_abs_m{m_idx}"]
        g_th = float(d[f"gamma_th_wp_m{m_idx}"])
        g_meas = float(d[f"gamma_meas_wp_m{m_idx}"])
        is_unst = g_th > 0.0

        if is_unst:
            tf0, tf1 = d[f"fit_window_wp_m{m_idx}"]
            amp0 = float(d[f"E_fit_amp0_m{m_idx}"])
            ax_m.axvspan(tf0, tf1, color="gold", alpha=0.20, label="Linear Fit Window")
            ax_m.semilogy(t_wp, E_abs, color="royalblue", lw=1.9, label=rf"PIC $|\hat{{E}}_{{k_{{{m_idx}}}}}(t)|$")
            ax_m.semilogy(t_wp, amp0 * np.exp(g_meas * t_wp), color="darkorange", ls="--", lw=1.8, label=rf"PIC Fit: $\gamma/\omega_p = {g_meas:.4f}$")
            ax_m.semilogy(t_wp, amp0 * np.exp(g_th * t_wp), color="crimson", ls=":", lw=1.9, label=rf"Cold Theory: $\gamma_{{\mathrm{{th}}}}/\omega_p = {g_th:.4f}$")
            ax_m.set_ylim(0.4 * float(np.min(E_abs[E_abs > 0])), 3.5 * float(d[f"E_peak_m{m_idx}"]))
            status_str = "UNSTABLE (Exponential Growth)"
        else:
            ax_m.semilogy(t_wp, E_abs, color="seagreen", lw=1.8, label=rf"PIC $|\hat{{E}}_{{k_{{{m_idx}}}}}(t)|$")
            ax_m.axhline(float(d[f"E_stable_max_m{m_idx}"]), color="dimgray", ls="--", lw=1.3, label=r"Max before nonlinear onset ($\gamma = 0$)")
            ax_m.axvline(float(d[f"t_nl_wp_m{m_idx}"]), color="firebrick", ls="-.", lw=1.5, label="Other modes go nonlinear (harmonic spill-over)")
            ax_m.set_ylim(0.2 * float(np.min(E_abs[E_abs > 0])), 15.0 * float(np.max(E_abs)))
            status_str = r"STABLE ($kv_0/\omega_p \geq 1$, Cutoff)"

        ax_m.set_xlim(0, t_wp[-1])
        ax_m.set_xlabel(r"Normalized Time $\omega_p t$")
        ax_m.set_ylabel(r"$|\hat{E}_k(t)|$ (Log Scale)")
        ax_m.set_title(rf"Mode $m={m_idx}$ ($kv_0/\omega_p = {float(d[f'kv0_wp_m{m_idx}']):.3f}$) — {status_str}", fontweight="bold")
        ax_m.legend(loc="lower right" if is_unst else "upper right", fontsize=8.2)
        ax_m.grid(True, which="both", ls="--", alpha=0.35)

    ax_disp = fig.add_subplot(gs[n_detail_rows, :])
    ax_disp.axvspan(0.0, 1.0, color="crimson", alpha=0.07, label=r"Unstable Two-Stream Band ($0 < kv_0/\omega_p < 1$)")
    ax_disp.axvspan(1.0, float(np.max(kv_dense)), color="seagreen", alpha=0.07, label=r"Stable Oscillatory Regime ($kv_0/\omega_p \geq 1$)")
    ax_disp.plot(kv_dense, gamma_cold_dense, color="crimson", lw=2.4, label=r"Cold-Beam Linear Theory: $\gamma_{\mathrm{th}}(k)/\omega_p$")
    ax_disp.plot(kv_dense, gamma_warm_cic_dense, color="darkorange", ls="--", lw=2.0, label=rf"Warm-Beam ($v_{{th}}={v_th_sweep}$) + CIC Grid Correction")
    ax_disp.scatter(kv0_wp_arr, gamma_meas_arr, color="royalblue", edgecolor="black", s=95, zorder=5, label=rf"PIC Measured Growth Rate ($m = {modes_ts_sweep[0]}\dots{modes_ts_sweep[-1]}$)")

    kv_opt = np.sqrt(3.0 / 8.0)
    g_opt = 1.0 / (2.0 * np.sqrt(2.0))
    ax_disp.scatter([kv_opt], [g_opt], color="gold", edgecolor="black", marker="*", s=220, zorder=6, label=rf"Theoretical Peak: $kv_0/\omega_p = \sqrt{{3/8}} \approx 0.612$, $\gamma_{{\max}}/\omega_p \approx 0.3536$")
    ax_disp.axvline(1.0, color="firebrick", ls="-.", lw=1.8, label=r"Marginal Stability Cutoff: $k_{\max} = \omega_p / v_0$")

    for m_idx, x_kv, y_gm in zip(modes_ts_sweep, kv0_wp_arr, gamma_meas_arr):
        ax_disp.annotate(f"m={m_idx}", (x_kv, y_gm), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.8, fontweight="bold")

    ax_disp.set_xlim(0.0, float(np.max(kv_dense)))
    ax_disp.set_ylim(-0.025, 0.42)
    ax_disp.set_xlabel(r"Normalized Wavenumber $k v_0 / \omega_p$")
    ax_disp.set_ylabel(r"Normalized Linear Growth Rate $\gamma(k) / \omega_p$")
    ax_disp.set_title(r"Two-Stream Instability Dispersion Curve: PIC Growth Rate $\gamma(k)/\omega_p$ vs. Linear Theory", fontweight="bold")
    ax_disp.legend(loc="upper right", ncol=2, fontsize=8.5)
    ax_disp.grid(True, ls="--", alpha=0.35)

    save_slide_fig(fig, "04_instability_analysis", "instab2_growth_rate_vs_k.png")


def plot_instability_3() -> None:
    d = np.load(RESULTS_DIR / "instab_twostream.npz")
    t_snaps_nl = d["snap_twp"]
    t_wp_nl = d["t_wp"]
    wp_nl = float(d["wp"])
    v0_nl = float(d["v0"])
    k_nl = float(d["k"])
    L_nl = float(d["L"])
    Nx_nl = int(d["Nx"])
    x_grid_nl = np.linspace(0.0, L_nl, Nx_nl, endpoint=False)

    x1_mat, v1_mat = d["snap_x1"], d["snap_v1"]
    x2_mat, v2_mat = d["snap_x2"], d["snap_v2"]
    phi_mat, E_mat = d["snap_phi"], d["snap_E"]

    dt_snap = np.diff(t_snaps_nl) / wp_nl
    x1_unwrap = np.zeros_like(x1_mat)
    x1_unwrap[0] = x1_mat[0]
    for f_idx in range(1, len(t_snaps_nl)):
        x1_unwrap[f_idx] = x1_unwrap[f_idx - 1] + 0.5 * (v1_mat[f_idx - 1] + v1_mat[f_idx]) * dt_snap[f_idx - 1]

    sat_frame = int(np.argmin(np.abs(t_snaps_nl - float(d["t_sat_wp"]))))
    post_sat_net_dx = np.abs(x1_unwrap[-1] - x1_unwrap[sat_frame])
    post_sat_vmax = np.max(np.abs(v1_mat[sat_frame:]), axis=0)
    trapped_cand = np.where((post_sat_net_dx < 0.30 * L_nl) & (post_sat_vmax < 0.75 * v0_nl))[0]
    passing_cand = np.where((x1_unwrap[-1] - x1_unwrap[sat_frame] > 2.2 * L_nl) & (np.min(v1_mat, axis=0) > 0.35 * v0_nl))[0]
    idx_trap_ex = int(trapped_cand[0]) if len(trapped_cand) > 0 else 0
    idx_pass_ex = int(passing_cand[0]) if len(passing_cand) > 0 else 1

    phi_fin = phi_mat[-1]
    phi_fin_min, phi_fin_max = float(np.min(phi_fin)), float(np.max(phi_fin))
    v_trap_halfwidth = float(np.sqrt(2.0 * (phi_fin_max - phi_fin_min)))

    x_all_fin = np.concatenate([x1_mat[-1], x2_mat[-1]])
    v_all_fin = np.concatenate([v1_mat[-1], v2_mat[-1]])
    phi_at_part = np.interp(x_all_fin, x_grid_nl, phi_fin, period=L_nl)
    trapped_frac_pct = 100.0 * float(np.mean(0.5 * (v_all_fin ** 2) - phi_at_part < -phi_fin_min))

    E_sat_peak = float(np.max(np.abs(E_mat[sat_frame])))
    omega_B = float(np.sqrt(k_nl * E_sat_peak))
    T_bounce_wp = 2.0 * np.pi * wp_nl / omega_B

    fig = plt.figure(figsize=(14.5, 11.8), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1.0, 1.05])

    ax_sep = fig.add_subplot(gs[0, 0])
    x_dense_nl = np.linspace(0.0, L_nl, 400)
    phi_dense_nl = np.interp(x_dense_nl, x_grid_nl, phi_fin, period=L_nl)
    v_sep_curve = np.sqrt(np.maximum(0.0, 2.0 * (phi_dense_nl - phi_fin_min)))
    shuf_fin = np.random.default_rng(99).permutation(len(x_all_fin))
    cols_fin = np.repeat(["crimson", "royalblue"], [len(x1_mat[-1]), len(x2_mat[-1])])
    ax_sep.scatter(x_all_fin[shuf_fin], v_all_fin[shuf_fin], c=cols_fin[shuf_fin], s=0.9, alpha=0.45)
    ax_sep.plot(x_dense_nl, v_sep_curve, color="black", lw=2.2, label=r"Separatrix $v_{\mathrm{sep}}(x) = \pm\sqrt{2|q|(\phi(x)-\phi_{\min})/m}$")
    ax_sep.plot(x_dense_nl, -v_sep_curve, color="black", lw=2.2)
    ax_sep.fill_between(x_dense_nl, -v_sep_curve, v_sep_curve, color="gold", alpha=0.14, label=rf"Trapped Region ({trapped_frac_pct:.1f}% of electrons)")
    x_min_loc = x_grid_nl[np.argmin(phi_fin)]
    x_max_loc = x_grid_nl[np.argmax(phi_fin)]
    ax_sep.scatter([x_min_loc], [0.0], color="black", marker="x", s=110, lw=2.5, zorder=6, label=r"X-Point ($\phi_{\min}$, Saddle)")
    ax_sep.scatter([x_max_loc], [0.0], color="gold", edgecolor="black", marker="o", s=95, zorder=6, label=r"O-Point ($\phi_{\max}$, Hole Center)")
    ax_sep.set_xlim(0, L_nl)
    ax_sep.set_ylim(-2.5 * v0_nl, 2.5 * v0_nl)
    ax_sep.set_xlabel("Position $x$")
    ax_sep.set_ylabel("Velocity $v$")
    ax_sep.set_title(rf"Phase-Space Holes & Separatrix ($\omega_p t = {t_snaps_nl[-1]:.1f}$)", fontweight="bold")
    ax_sep.legend(loc="upper right", fontsize=8.0)
    ax_sep.grid(True, ls="--", alpha=0.3)

    ax_hole = fig.add_subplot(gs[0, 1])
    H_xv, x_edges, v_edges = np.histogram2d(x_all_fin, v_all_fin, bins=[64, 72], range=[[0, L_nl], [-2.5 * v0_nl, 2.5 * v0_nl]], density=True)
    im_h = ax_hole.pcolormesh(x_edges, v_edges, H_xv.T, shading="auto", cmap="inferno")
    cbar_h = fig.colorbar(im_h, ax=ax_hole, pad=0.015)
    cbar_h.set_label(r"Phase-Space Density $f(x, v)$")
    ax_hole.plot(x_dense_nl, v_sep_curve, color="cyan", ls="--", lw=1.6, label="Separatrix Boundary")
    ax_hole.plot(x_dense_nl, -v_sep_curve, color="cyan", ls="--", lw=1.6)
    ax_hole.annotate("Depleted Phase-Space\nHole (BGK Vortex Core)", xy=(x_max_loc, 0.0), xytext=(min(L_nl * 0.58, x_max_loc + 1.4), 1.45 * v0_nl), arrowprops=dict(arrowstyle="->", color="white", lw=1.6), color="white", fontweight="bold", fontsize=8.5)
    ax_hole.set_xlim(0, L_nl)
    ax_hole.set_ylim(-2.5 * v0_nl, 2.5 * v0_nl)
    ax_hole.set_xlabel("Position $x$")
    ax_hole.set_ylabel("Velocity $v$")
    ax_hole.set_title("Coarse-Grained $f(x, v)$: Hollow BGK Phase-Space Holes", fontweight="bold")
    ax_hole.legend(loc="upper left", fontsize=8.3)

    ax_orb = fig.add_subplot(gs[1, 0])
    ax_orb.plot(x_dense_nl, v_sep_curve, color="gray", ls="--", lw=1.4, label="Final Separatrix")
    ax_orb.plot(x_dense_nl, -v_sep_curve, color="gray", ls="--", lw=1.4)
    x_tr, v_tr = x1_mat[:, idx_trap_ex], v1_mat[:, idx_trap_ex]
    jumps_tr = np.where(np.abs(np.diff(x_tr)) > 0.5 * L_nl)[0] + 1
    for seg_x, seg_v in zip(np.split(x_tr, jumps_tr), np.split(v_tr, jumps_tr)):
        ax_orb.plot(seg_x, seg_v, color="crimson", lw=1.8)
    ax_orb.plot([], [], color="crimson", lw=2.0, label="Trapped Electron Orbit (Closed Loop in Well)")
    ax_orb.scatter([x_tr[0]], [v_tr[0]], color="crimson", edgecolor="black", marker="o", s=55, zorder=6)
    ax_orb.scatter([x_tr[-1]], [v_tr[-1]], color="crimson", edgecolor="black", marker="s", s=55, zorder=6)

    x_pa, v_pa = x1_mat[:, idx_pass_ex], v1_mat[:, idx_pass_ex]
    jumps_pa = np.where(np.abs(np.diff(x_pa)) > 0.5 * L_nl)[0] + 1
    for seg_x, seg_v in zip(np.split(x_pa, jumps_pa), np.split(v_pa, jumps_pa)):
        ax_orb.plot(seg_x, seg_v, color="royalblue", lw=1.6, alpha=0.85)
    ax_orb.plot([], [], color="royalblue", lw=2.0, label="Passing Electron Orbit (Open Wavy Trajectory)")
    ax_orb.set_xlim(0, L_nl)
    ax_orb.set_ylim(-2.2 * v0_nl, 2.2 * v0_nl)
    ax_orb.set_xlabel("Position $x$")
    ax_orb.set_ylabel("Velocity $v$")
    ax_orb.set_title("Lagrangian Test Orbits: Trapped Vortex Rotation vs. Passing Stream", fontweight="bold")
    ax_orb.legend(loc="lower right", fontsize=8.3)
    ax_orb.grid(True, ls="--", alpha=0.35)

    ax_vt = fig.add_subplot(gs[1, 1])
    t_sat_nl = float(d["t_sat_wp"])
    ax_vt.axvline(t_sat_nl, color="dimgray", ls="-.", lw=1.5, label=rf"Saturation $\omega_p t_{{\mathrm{{sat}}}} = {t_sat_nl:.1f}$")
    ax_vt.plot(t_snaps_nl, v_tr, color="crimson", lw=2.0, label=rf"Trapped Electron $v(t)$ (Bounce $T_B \approx {T_bounce_wp:.1f}/\omega_p$)")
    ax_vt.plot(t_snaps_nl, v_pa, color="royalblue", lw=1.8, label="Passing Electron $v(t)$ (Modulated $+v > 0$)")
    ax_vt.axhline(0.0, color="black", ls=":", lw=1.1)
    t_b0 = t_sat_nl + 1.5
    if t_b0 + T_bounce_wp < t_snaps_nl[-1]:
        ax_vt.annotate("", xy=(t_b0 + T_bounce_wp, -1.55 * v0_nl), xytext=(t_b0, -1.55 * v0_nl), arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.8))
        ax_vt.text(t_b0 + 0.5 * T_bounce_wp, -1.85 * v0_nl, rf"$T_B = 2\pi/\omega_B \approx {T_bounce_wp:.1f}/\omega_p$", ha="center", color="crimson", fontweight="bold", fontsize=8.5)
    ax_vt.set_xlim(0, t_snaps_nl[-1])
    ax_vt.set_ylim(-2.1 * v0_nl, 2.1 * v0_nl)
    ax_vt.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_vt.set_ylabel("Particle Velocity $v(t)$")
    ax_vt.set_title(r"Trapped Bounce Oscillations ($\omega_B = \sqrt{|q|kE_{\max}/m}$)", fontweight="bold")
    ax_vt.legend(loc="upper right", fontsize=8.3)
    ax_vt.grid(True, ls="--", alpha=0.35)

    ax_sat_e = fig.add_subplot(gs[2, 0])
    E_abs_nl = d["E_abs"]
    ax_sat_e.plot(t_wp_nl, E_abs_nl, color="crimson", lw=2.0, label=rf"Mode Amplitude $|\hat{{E}}_{{k_{{{int(d['mode'])}}}}}(t)|$")
    ax_sat_e.axvline(t_sat_nl, color="dimgray", ls="-.", lw=1.5, label=rf"Saturation ($\omega_p t_{{\mathrm{{sat}}}} = {t_sat_nl:.1f}$, Peak $= {float(d['E_peak']):.1f}$)")

    post_sat_mask = t_wp_nl > t_sat_nl
    post_indices = np.flatnonzero(post_sat_mask)
    E_post, t_post = E_abs_nl[post_sat_mask], t_wp_nl[post_sat_mask]
    cand_rel = np.flatnonzero((E_post[1:-1] > E_post[:-2]) & (E_post[1:-1] >= E_post[2:])) + 1
    min_prom = 0.12 * float(np.max(E_post) - np.min(E_post))
    prominent_rel = []
    for idx_rel in cand_rel:
        val = float(E_post[idx_rel])
        left_trough = float(np.min(E_post[max(0, idx_rel - 15) : idx_rel + 1]))
        right_trough = float(np.min(E_post[idx_rel : min(len(E_post), idx_rel + 16)]))
        if (val - max(left_trough, right_trough)) >= min_prom:
            prominent_rel.append(idx_rel)
    filtered_rel: list[int] = []
    for idx_rel in prominent_rel:
        if not filtered_rel or (t_post[idx_rel] - t_post[filtered_rel[-1]]) >= 0.35 * T_bounce_wp:
            filtered_rel.append(idx_rel)
        elif E_post[idx_rel] > E_post[filtered_rel[-1]]:
            filtered_rel[-1] = idx_rel
    every_second_peak_times = t_wp_nl[post_indices[np.asarray(filtered_rel, dtype=int)][1::2]]
    for idx_mark, t_peak_mark in enumerate(every_second_peak_times[:2]):
        ax_sat_e.axvline(t_peak_mark, color="darkorange", ls=":", lw=1.5, label=rf"Every 2nd Major Peak ($T_B \approx {T_bounce_wp:.1f}/\omega_p$)" if idx_mark == 0 else None)

    ax_sat_e.set_xlim(float(t_wp_nl[0]), float(t_wp_nl[-1]))
    ax_sat_e.set_ylim(0.0, 1.15 * float(d["E_peak"]))
    ax_sat_e.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_sat_e.set_ylabel(r"Mode Amplitude $|\hat{E}_k(t)|$")
    ax_sat_e.set_title(r"Nonlinear Saturation & Bounce Oscillations ($|\hat{E}_k|$ vs. $T_B$)", fontweight="bold")
    ax_sat_e.legend(loc="upper right", fontsize=8.5)
    ax_sat_e.grid(True, ls="--", alpha=0.35)

    ax_fv_nl = fig.add_subplot(gs[2, 1])
    v_all_init = np.concatenate([v1_mat[0], v2_mat[0]])
    v_all_mid = np.concatenate([v1_mat[sat_frame], v2_mat[sat_frame]])
    bins_fv = np.linspace(-2.5 * v0_nl, 2.5 * v0_nl, 85)
    ax_fv_nl.hist(v_all_init, bins=bins_fv, density=True, histtype="step", color="black", lw=1.8, ls="--", label=r"Initial Double-Beam $f(v, 0)$")
    ax_fv_nl.hist(v_all_mid, bins=bins_fv, density=True, histtype="step", color="darkorange", lw=1.8, label=rf"At Saturation ($\omega_p t = {t_sat_nl:.1f}$)")
    ax_fv_nl.hist(v_all_fin, bins=bins_fv, density=True, color="royalblue", alpha=0.45, label=rf"Final Trapped Plateau ($\omega_p t = {t_snaps_nl[-1]:.1f}$)")
    ax_fv_nl.axvspan(-v_trap_halfwidth, v_trap_halfwidth, color="gold", alpha=0.22, label=rf"Trapping Width $\pm v_{{\mathrm{{trap}}}} = \pm {v_trap_halfwidth:.1f}$")
    ax_fv_nl.set_xlim(-2.5 * v0_nl, 2.5 * v0_nl)
    ax_fv_nl.set_xlabel("Particle Velocity $v$")
    ax_fv_nl.set_ylabel("Spatially Averaged Distribution $f(v)$")
    ax_fv_nl.set_title("Quasilinear / Nonlinear Velocity Plateau Flattening", fontweight="bold")
    ax_fv_nl.legend(loc="upper right", fontsize=8.2)
    ax_fv_nl.grid(True, ls="--", alpha=0.35)

    save_slide_fig(fig, "04_instability_analysis", "instab3_nonlinear_trapping_holes.png")


def plot_instability_4() -> None:
    d = np.load(RESULTS_DIR / "instab_bot.npz")
    t_snaps_bot = d["snap_twp"]
    t_wp_bot = d["t_wp"]
    t_sat_bot = float(d["t_sat_wp"])
    sat_idx_bot = int(np.argmin(np.abs(t_snaps_bot - t_sat_bot)))
    v_ph_bot = float(d["v_ph_th"])
    alpha_bot = float(d["alpha_b"])
    v_th_c_bot = float(d["v_th_c"])
    v_b_bot = float(d["v_b"])
    v_th_b_bot = float(d["v_th_b"])
    L_bot = float(d["L"])
    Nx_bot = int(d["Nx"])
    mode_bot = int(d["mode"])
    g_meas = float(d["gamma_meas_wp"])
    g_th = float(d["gamma_th_wp"])
    err_g_bot = 100.0 * abs(g_meas - g_th) / g_th

    fig = plt.figure(figsize=(14.5, 12.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.0, 1.1])

    ax_ps_sat = fig.add_subplot(gs[0, 0])
    ax_ps_sat.scatter(d["snap_xc"][sat_idx_bot], d["snap_vc"][sat_idx_bot], color="steelblue", s=0.8, alpha=0.35, label=rf"Thermal Core ($95\%$, $v_{{th,c}}={v_th_c_bot:.0f}$)")
    ax_ps_sat.scatter(d["snap_xb"][sat_idx_bot], d["snap_vb"][sat_idx_bot], color="crimson", s=1.8, alpha=0.70, label=rf"Fast Tail Beam ($5\%$, $v_b={v_b_bot:.0f}$)")
    ax_ps_sat.axhline(v_ph_bot, color="black", ls="--", lw=1.6, label=rf"Wave Phase Velocity $v_{{ph}} = \omega_r/k = {v_ph_bot:.1f}$")
    ax_ps_sat.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax_ps_sat.set_xlim(0, L_bot)
    ax_ps_sat.set_ylim(-4.2 * v_th_c_bot, 1.45 * v_b_bot)
    ax_ps_sat.set_xlabel("Position $x$")
    ax_ps_sat.set_ylabel("Velocity $v$")
    ax_ps_sat.set_title(rf"Asymmetric Beam Trapping at Saturation ($\omega_p t = {t_sat_bot:.1f}$)", fontweight="bold")
    ax_ps_sat.legend(loc="lower right", fontsize=8.2)
    ax_ps_sat.grid(True, ls="--", alpha=0.3)

    ax_ps_fin = fig.add_subplot(gs[0, 1])
    x_dense_b = np.linspace(0.0, L_bot, 400)
    x_nodes_b = np.linspace(0.0, L_bot, Nx_bot, endpoint=False)
    phi_fin_b = d["snap_phi"][-1]
    phi_interp_b = np.interp(x_dense_b, x_nodes_b, phi_fin_b, period=L_bot)
    dv_sep_b = np.sqrt(np.maximum(0.0, 2.0 * (phi_interp_b - np.min(phi_fin_b))))
    ax_ps_fin.scatter(d["snap_xc"][-1], d["snap_vc"][-1], color="steelblue", s=0.8, alpha=0.35, label="Adiabatic Thermal Core")
    ax_ps_fin.scatter(d["snap_xb"][-1], d["snap_vb"][-1], color="crimson", s=1.8, alpha=0.70, label="Trapped Beam Vortices")
    ax_ps_fin.plot(x_dense_b, v_ph_bot + dv_sep_b, color="black", lw=1.8, label=r"Wave-Frame Separatrix $v_{ph} \pm \sqrt{2|q|\Delta\phi/m}$")
    ax_ps_fin.plot(x_dense_b, v_ph_bot - dv_sep_b, color="black", lw=1.8)
    ax_ps_fin.axhline(v_ph_bot, color="gold", ls="--", lw=1.4)
    ax_ps_fin.set_xlim(0, L_bot)
    ax_ps_fin.set_ylim(-4.2 * v_th_c_bot, 1.45 * v_b_bot)
    ax_ps_fin.set_xlabel("Position $x$")
    ax_ps_fin.set_ylabel("Velocity $v$")
    ax_ps_fin.set_title(rf"Traveling Phase-Space Holes at $v = v_{{ph}}$ ($\omega_p t = {t_snaps_bot[-1]:.1f}$)", fontweight="bold")
    ax_ps_fin.legend(loc="lower right", fontsize=8.0)
    ax_ps_fin.grid(True, ls="--", alpha=0.3)

    ax_xt_b = fig.add_subplot(gs[1, 0])
    t_max_xt = min(float(t_wp_bot[-1]), 1.45 * t_sat_bot)
    idx_xt_end = int(np.searchsorted(t_wp_bot, t_max_xt))
    vmax_b = float(np.max(np.abs(d["E_xt"][:idx_xt_end])))
    im_b = ax_xt_b.pcolormesh(t_wp_bot[:idx_xt_end], x_nodes_b, d["E_xt"][:idx_xt_end].T, shading="auto", cmap="RdBu_r", vmin=-vmax_b, vmax=vmax_b)
    cbar_b = fig.colorbar(im_b, ax=ax_xt_b, pad=0.015)
    cbar_b.set_label("$E(x, t)$")
    t_char = np.linspace(0.35 * t_sat_bot, t_max_xt, 100)
    x_char = np.mod(0.25 * L_bot + (v_ph_bot / float(d["wp"])) * (t_char - 0.35 * t_sat_bot), L_bot)
    jumps_c = np.where(np.abs(np.diff(x_char)) > 0.5 * L_bot)[0] + 1
    for sx, st in zip(np.split(x_char, jumps_c), np.split(t_char, jumps_c)):
        ax_xt_b.plot(st, sx, color="black", ls="--", lw=1.7)
    ax_xt_b.plot([], [], color="black", ls="--", lw=1.7, label=rf"Phase Velocity Slope $dx/dt = v_{{ph}} = {v_ph_bot:.1f}$")
    ax_xt_b.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_xt_b.set_ylabel("Position $x$")
    ax_xt_b.set_title(rf"Space-Time $E(x, t)$: Rightward Traveling Langmuir Wave ($m={mode_bot}$)", fontweight="bold")
    ax_xt_b.legend(loc="upper left", fontsize=8.3)

    ax_gr_b = fig.add_subplot(gs[1, 1])
    E_abs_b = d["E_abs"]
    tf0_b, tf1_b = d["fit_window_wp"]
    amp0_b = float(d["E_fit_amp0"])
    ax_gr_b.axvspan(tf0_b, tf1_b, color="gold", alpha=0.22, label="Linear Fit Window")
    ax_gr_b.semilogy(t_wp_bot, E_abs_b, color="royalblue", lw=2.0, label=rf"PIC Mode $|\hat{{E}}_{{k_{{{mode_bot}}}}}(t)|$")
    ax_gr_b.semilogy(t_wp_bot, amp0_b * np.exp(g_meas * t_wp_bot), color="darkorange", ls="--", lw=1.9, label=rf"PIC Fit: $\gamma / \omega_p = {g_meas:.4f}$")
    ax_gr_b.semilogy(t_wp_bot, amp0_b * np.exp(g_th * t_wp_bot), color="crimson", ls=":", lw=2.0, label=rf"Vlasov Theory: $\gamma_{{\mathrm{{th}}}} / \omega_p = {g_th:.4f}$ (err {err_g_bot:.2f}%)")
    ax_gr_b.axvline(t_sat_bot, color="dimgray", ls="-.", lw=1.5, label=rf"Saturation $\omega_p t_{{\mathrm{{sat}}}} = {t_sat_bot:.1f}$")
    ax_gr_b.set_xlim(0, t_wp_bot[-1])
    ax_gr_b.set_ylim(0.5 * float(np.min(E_abs_b[E_abs_b > 0])), 3.0 * float(d["E_peak"]))
    ax_gr_b.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_gr_b.set_ylabel(r"Fourier Mode Amplitude $|\hat{E}_k(t)|$ (Log Scale)")
    ax_gr_b.set_title("Inverse Landau Damping Growth & Nonlinear Saturation", fontweight="bold")
    ax_gr_b.legend(loc="lower right", fontsize=8.2)
    ax_gr_b.grid(True, which="both", ls="--", alpha=0.35)

    ax_fv_b = fig.add_subplot(gs[2, 0])
    v_grid_b = np.linspace(-3.5 * v_th_c_bot, 1.45 * v_b_bot, 600)
    f0_analytical = (
        (1.0 - alpha_bot) * np.exp(-0.5 * (v_grid_b / v_th_c_bot) ** 2) / (np.sqrt(2.0 * np.pi) * v_th_c_bot)
        + alpha_bot * np.exp(-0.5 * ((v_grid_b - v_b_bot) / v_th_b_bot) ** 2) / (np.sqrt(2.0 * np.pi) * v_th_b_bot)
    )
    bins_b = np.linspace(-3.5 * v_th_c_bot, 1.45 * v_b_bot, 110)
    ax_fv_b.plot(v_grid_b, f0_analytical, color="black", lw=2.0, label=r"Initial $f_0(v)$ (Maxwellian Core + Tail Bump)")
    ax_fv_b.hist(d["snap_vall"][sat_idx_bot], bins=bins_b, density=True, histtype="step", color="darkorange", lw=1.7, label=rf"At Saturation ($\omega_p t = {t_sat_bot:.1f}$)")
    ax_fv_b.hist(d["snap_vall"][-1], bins=bins_b, density=True, color="crimson", alpha=0.45, label=rf"Final Quasilinear Plateau ($\omega_p t = {t_snaps_bot[-1]:.1f}$)")
    ax_fv_b.axvline(v_ph_bot, color="royalblue", ls="--", lw=1.8, label=rf"Resonant $v_{{ph}} = {v_ph_bot:.1f}$ ($\partial f_0/\partial v > 0$)")
    ax_fv_b.set_yscale("log")
    ax_fv_b.set_xlim(-3.5 * v_th_c_bot, 1.45 * v_b_bot)
    ax_fv_b.set_ylim(2e-5, 1.6 * float(np.max(f0_analytical)))
    ax_fv_b.set_xlabel("Particle Velocity $v$")
    ax_fv_b.set_ylabel(r"Distribution $f(v)$ (Log Scale)")
    ax_fv_b.set_title("Quasilinear Flattening of the High-Velocity Tail Bump", fontweight="bold")
    ax_fv_b.legend(loc="lower left", fontsize=8.0)
    ax_fv_b.grid(True, which="both", ls="--", alpha=0.35)

    ax_en_b = fig.add_subplot(gs[2, 1])
    W0_b = float(d["W0"])
    ax_en_b.plot(t_wp_bot, ((d["W_kin_beam"] - d["W_kin_beam"][0]) / W0_b) * 100.0, color="crimson", lw=2.0, label=r"Fast Beam $\Delta W_{\mathrm{beam}} / W_0$ (%)")
    ax_en_b.plot(t_wp_bot, ((d["W_elec"] - d["W_elec"][0]) / W0_b) * 100.0, color="darkorange", lw=2.0, label=r"Langmuir Wave $\Delta W_{\mathrm{elec}} / W_0$ (%)")
    ax_en_b.plot(t_wp_bot, ((d["W_kin_core"] - d["W_kin_core"][0]) / W0_b) * 100.0, color="steelblue", lw=1.9, label=r"Thermal Core $\Delta W_{\mathrm{core}} / W_0$ (%)")
    ax_en_b.plot(t_wp_bot, ((d["W_tot"] - W0_b) / W0_b) * 100.0, color="black", ls="--", lw=1.5, label=r"Total Energy Drift $\Delta W_{\mathrm{tot}} / W_0$ (%)")
    ax_en_b.axhline(0.0, color="gray", ls=":", lw=1.0)
    ax_en_b.axvline(t_sat_bot, color="dimgray", ls="-.", lw=1.4)
    ax_en_b.set_xlim(0, t_wp_bot[-1])
    ax_en_b.set_xlabel(r"Normalized Time $\omega_p t$")
    ax_en_b.set_ylabel(r"Energy Change $\Delta W(t) / W_{\mathrm{tot}}(0)$ (%)")
    ax_en_b.set_title("Energy Budget: Fast Beam Deceleration Driving Langmuir Wave Growth", fontweight="bold")
    ax_en_b.legend(loc="center left", fontsize=8.2)
    ax_en_b.grid(True, ls="--", alpha=0.35)

    save_slide_fig(fig, "04_instability_analysis", "instab4_bump_on_tail_overview.png")


if __name__ == "__main__":
    plot_instability_1()
    plot_instability_2()
    plot_instability_3()
    plot_instability_4()