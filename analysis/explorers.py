"""Unified interactive ipywidgets explorer and MP4/Plotly HTML exporter for snapshot archives."""

from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


def render_snapshot_explorer(npz_path: str | Path, title: str = "PIC Phase-Space Explorer") -> None:
    """Render a 3-panel interactive ipywidgets explorer from any saved snapshot .npz archive."""
    import ipywidgets as widgets
    from IPython.display import display

    d = np.load(npz_path)
    snap_t = d["snap_t"]
    snap_x = d["snap_x"]
    snap_v = d["snap_v"]
    snap_sp = d["snap_sp"]
    snap_E = d["snap_E"]
    x_grid = d["x_grid"]
    t_full = d["t"]
    ek_full = d["Ek_amp"]

    slider = widgets.IntSlider(value=0, min=0, max=len(snap_t) - 1, step=1, description="Frame:")
    play = widgets.Play(value=0, min=0, max=len(snap_t) - 1, step=1, interval=120)
    widgets.jslink((play, "value"), (slider, "value"))
    out = widgets.Output()

    def _draw(change=None) -> None:
        idx = slider.value
        with out:
            out.clear_output(wait=True)
            fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
            sp = snap_sp[idx]
            axes[0].scatter(snap_x[idx][sp == 0], snap_v[idx][sp == 0], s=1.0, alpha=0.45, label="Species 0")
            if np.any(sp == 1):
                axes[0].scatter(snap_x[idx][sp == 1], snap_v[idx][sp == 1], s=1.0, alpha=0.45, label="Species 1")
            axes[0].set_title(rf"{title} ($t\omega_p = {snap_t[idx]:.2f}$)")
            axes[0].set_xlabel(r"$x$")
            axes[0].set_ylabel(r"$v$")

            axes[1].plot(x_grid, snap_E[idx], color="C2")
            axes[1].set_title(r"Electric Field $E(x, t)$")
            axes[1].set_xlabel(r"$x$")
            axes[1].set_ylabel(r"$E(x)$")

            axes[2].semilogy(t_full, ek_full)
            axes[2].axvline(snap_t[idx], color="C3", linestyle="--")
            axes[2].set_title(r"Mode Growth $|E_k(t)|$")
            axes[2].set_xlabel(r"$t\omega_p$")
            axes[2].set_ylabel(r"$|E_k|$")

            fig.tight_layout()
            plt.show()

    slider.observe(_draw, names="value")
    display(widgets.HBox([play, slider]), out)
    _draw()


def export_mp4_animation(npz_path: str | Path, out_mp4: str | Path, fps: int = 12) -> None:
    """Export a 2-panel phase-space + E(x,t) MP4 animation from a snapshot archive."""
    d = np.load(npz_path)
    snap_t, snap_x, snap_v, snap_sp, snap_E = d["snap_t"], d["snap_x"], d["snap_v"], d["snap_sp"], d["snap_E"]
    x_grid = d["x_grid"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    v_lim = (float(np.min(snap_v)), float(np.max(snap_v)))
    e_lim = float(np.max(np.abs(snap_E))) * 1.1

    def _update(idx: int) -> None:
        axes[0].clear()
        axes[1].clear()
        sp = snap_sp[idx]
        axes[0].scatter(snap_x[idx][sp == 0], snap_v[idx][sp == 0], s=1.0, alpha=0.45)
        if np.any(sp == 1):
            axes[0].scatter(snap_x[idx][sp == 1], snap_v[idx][sp == 1], s=1.0, alpha=0.45)
        axes[0].set_ylim(v_lim)
        axes[0].set_title(rf"Phase Space ($t\omega_p = {snap_t[idx]:.2f}$)")
        axes[0].set_xlabel(r"$x$")
        axes[0].set_ylabel(r"$v$")

        axes[1].plot(x_grid, snap_E[idx], color="C2")
        axes[1].set_ylim(-e_lim, e_lim)
        axes[1].set_title(r"Electric Field $E(x, t)$")
        axes[1].set_xlabel(r"$x$")
        axes[1].set_ylabel(r"$E(x)$")

    anim = FuncAnimation(fig, _update, frames=len(snap_t), interval=1000 // fps)
    anim.save(str(out_mp4), writer=FFMpegWriter(fps=fps))
    plt.close(fig)