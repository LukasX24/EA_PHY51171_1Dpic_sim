"""Spectral frequency extraction, linear growth-rate fitting, and kinetic Vlasov root solvers."""

from __future__ import annotations
import numpy as np
from scipy.special import wofz


def extract_peak_frequency(
    t: np.ndarray,
    signal: np.ndarray,
    pad_factor: int = 16,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Extracts dominant angular frequency w via Hann-windowed FFT + parabolic interpolation."""
    dt_val = float(t[1] - t[0])
    sig = (signal - np.mean(signal)) * np.hanning(len(signal))
    n_fft = pad_factor * len(sig)
    spec = np.abs(np.fft.rfft(sig, n=n_fft))
    freqs = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=dt_val)

    idx = int(np.argmax(spec[1:]) + 1)
    if 1 <= idx < len(spec) - 1:
        y0, y1, y2 = np.log(spec[idx - 1 : idx + 2] + 1e-30)
        delta = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
        w_peak = freqs[idx] + delta * (freqs[1] - freqs[0])
    else:
        w_peak = freqs[idx]
    return float(w_peak), freqs, spec / np.max(spec)


def extract_linear_growth(
    t_wp: np.ndarray,
    E_abs: np.ndarray,
    W_elec: np.ndarray,
    W_mode: np.ndarray,
    nl_frac: float = 1e-4,
    env_win: float = 5.0,
    fit_win: float = 4.0,
    rel_tol: float = 0.12,
    min_efolds: float = 1.5,
    g_min: float = 0.05,
    g_max: float = 0.6,
) -> dict:
    """Linear growth rate from the longest plateau of d ln|E| / dt before nonlinear onset."""
    n = len(t_wp)
    dtw = float(t_wp[1] - t_wp[0])

    W_other = np.maximum(W_elec - W_mode, 0.0)
    base = np.median(W_other[: max(5, n // 50)])
    thr = max(nl_frac * float(W_elec.max()), 10.0 * float(base))
    over = np.flatnonzero(W_other > thr)
    i_nl = int(over[0]) if over.size else n - 1

    out = dict(
        gamma=0.0,
        window=(0.0, 0.0),
        amp0=max(float(E_abs[0]), 1e-12),
        t_ref=0.0,
        E_ref=max(float(E_abs[0]), 1e-12),
        t_nl=float(t_wp[i_nl]),
        found=False,
    )

    stride = max(1, int(round(0.1 / dtw)))
    idx = np.arange(0, i_nl + 1, stride)
    if len(idx) < 12:
        return out
    t, E, dts = t_wp[idx], E_abs[idx], stride * dtw
    w_env = max(1, int(env_win / dts))
    env = np.array([E[max(0, i - w_env) : i + 1].max() for i in range(len(E))])
    lnE = np.log(np.maximum(env, 1e-30))

    h = max(3, int(fit_win / dts) // 2)
    slope = np.full(len(t), np.nan)
    for c in range(h, len(t) - h):
        sl = slice(c - h, c + h + 1)
        slope[c] = np.polyfit(t[sl], lnE[sl], 1)[0]

    best = (0.0, None, None)
    for s_ref in np.linspace(g_min, g_max, 100):
        ok = np.abs(slope - s_ref) <= rel_tol * s_ref
        c = 0
        while c < len(ok):
            if ok[c]:
                c1 = c
                while c1 + 1 < len(ok) and ok[c1 + 1]:
                    c1 += 1
                dur = (c1 - c + 1) * dts
                if dur * s_ref >= min_efolds and dur > best[0]:
                    best = (dur, c, c1)
                c = c1 + 1
            else:
                c += 1
    if best[1] is None:
        return out

    _, c0, c1 = best
    g, icpt = np.polyfit(t[c0 : c1 + 1], lnE[c0 : c1 + 1], 1)
    t_ref = 0.5 * (t[c0] + t[c1])
    out.update(
        gamma=float(g),
        window=(float(t[c0]), float(t[c1])),
        amp0=float(np.exp(icpt)),
        t_ref=float(t_ref),
        E_ref=float(np.exp(icpt + g * t_ref)),
        found=True,
    )
    return out


def solve_bump_on_tail_dispersion(
    k: float,
    wp: float,
    alpha_b: float,
    v_th_c: float,
    v_b: float,
    v_th_b: float,
) -> tuple[float, float]:
    """Solves 1 + chi_core(k, w) + chi_beam(k, w) = 0 via complex Newton-Raphson."""
    wp_c2 = (1.0 - alpha_b) * (wp ** 2)
    wp_b2 = alpha_b * (wp ** 2)

    def _Z_prime(zeta: complex) -> complex:
        Z = 1j * np.sqrt(np.pi) * wofz(zeta)
        return -2.0 * (1.0 + zeta * Z)

    def _eps(w: complex) -> complex:
        zc = w / (np.sqrt(2.0) * k * v_th_c)
        zb = (w - k * v_b) / (np.sqrt(2.0) * k * v_th_b)
        chi_c = -(wp_c2 / (2.0 * (k ** 2) * (v_th_c ** 2))) * _Z_prime(zc)
        chi_b = -(wp_b2 / (2.0 * (k ** 2) * (v_th_b ** 2))) * _Z_prime(zb)
        return 1.0 + chi_c + chi_b

    w_guess = np.sqrt(wp_c2 + 3.0 * (k ** 2) * (v_th_c ** 2)) + 0.08j * wp
    dw = 1e-6 * wp
    for _ in range(80):
        f_val = _eps(w_guess)
        if abs(f_val) < 1e-13:
            break
        df_dw = (_eps(w_guess + dw) - _eps(w_guess - dw)) / (2.0 * dw)
        w_guess -= f_val / df_dw

    return float(np.real(w_guess)), float(np.imag(w_guess))

def measure_omega_fft(
    t: np.ndarray,
    signal: np.ndarray,
    pad_factor: int = 16,
) -> float:
    """Backward-compatible wrapper returning only the dominant angular frequency w."""
    w_peak, _, _ = extract_peak_frequency(t=t, signal=signal, pad_factor=pad_factor)
    return w_peak


def fit_exponential_rate(
    t: np.ndarray,
    amplitude: np.ndarray,
    t_start: float | None = None,
    t_end: float | None = None,
) -> tuple[float, float]:
    """Backward-compatible log-linear slope & intercept fitter for exponential growth/damping."""
    mask = np.isfinite(amplitude) & (amplitude > 0.0)
    if t_start is not None:
        mask &= t >= t_start
    if t_end is not None:
        mask &= t <= t_end
    slope, intercept = np.polyfit(t[mask], np.log(amplitude[mask]), 1)
    return float(slope), float(np.exp(intercept))


def solve_bohm_gross_dispersion(k: float | np.ndarray, wp: float, v_th: float) -> float | np.ndarray:
    """Analytical Bohm-Gross Langmuir wave frequency sqrt(wp^2 + 3 k^2 v_th^2)."""
    return np.sqrt(wp ** 2 + 3.0 * (k ** 2) * (v_th ** 2))


def solve_landau_damping_rate(k: float | np.ndarray, wp: float, v_th: float) -> float | np.ndarray:
    """Weak-damping analytical Landau damping rate gamma_L."""
    klD = k * (v_th / wp)
    return np.sqrt(np.pi / 8.0) * (wp / (klD ** 3)) * np.exp(-1.0 / (2.0 * klD ** 2) - 1.5)

def solve_vlasov_dispersion(
    k: float,
    v_th: float = 1.0,
    wp: float = 1.0,
) -> tuple[float, float]:
    """Solves 1 + (wp^2 / (k^2 v_th^2)) * [1 + zeta Z(zeta)] = 0 via Newton-Raphson."""
    if k == 0.0:
        return float(wp), 0.0

    def _eps(w: complex) -> complex:
        zeta = w / (np.sqrt(2.0) * k * v_th)
        Z = 1j * np.sqrt(np.pi) * wofz(zeta)
        return 1.0 + (wp ** 2 / ((k ** 2) * (v_th ** 2))) * (1.0 + zeta * Z)

    klD = k * (v_th / wp)
    w_r0 = np.sqrt(wp ** 2 + 3.0 * (k ** 2) * (v_th ** 2))
    gamma0 = -np.sqrt(np.pi / 8.0) * (wp / (klD ** 3)) * np.exp(-1.0 / (2.0 * klD ** 2) - 1.5)
    w_guess = complex(w_r0, gamma0)
    dw = 1e-6 * wp

    for _ in range(80):
        f_val = _eps(w_guess)
        if abs(f_val) < 1e-13:
            break
        df_dw = (_eps(w_guess + dw) - _eps(w_guess - dw)) / (2.0 * dw)
        w_guess -= f_val / df_dw

    return float(np.real(w_guess)), float(np.imag(w_guess))

def vlasov_dispersion_twostream(
    k: float,
    v0: float = 1.0,
    v_th: float = 0.0,
    wp: float = 1.0,
) -> tuple[float, float]:
    """Solves 1 + chi_+(k, w) + chi_-(k, w) = 0, returning (omega_r, gamma)."""
    if k <= 0.0:
        return 0.0, 0.0

    kv0_wp = (k * v0) / wp
    disc = np.sqrt(0.25 + 2.0 * (kv0_wp ** 2)) - 0.5 - (kv0_wp ** 2) if kv0_wp < 1.0 else 0.0
    g_cold = float(wp * np.sqrt(max(0.0, disc)))
    if v_th == 0.0:
        return 0.0, g_cold

    wp_b2 = 0.5 * (wp ** 2)

    def _Z_prime(zeta: complex) -> complex:
        Z = 1j * np.sqrt(np.pi) * wofz(zeta)
        return -2.0 * (1.0 + zeta * Z)

    def _eps(w: complex) -> complex:
        zp = (w - k * v0) / (np.sqrt(2.0) * k * v_th)
        zm = (w + k * v0) / (np.sqrt(2.0) * k * v_th)
        return 1.0 - (wp_b2 / (2.0 * (k ** 2) * (v_th ** 2))) * (_Z_prime(zp) + _Z_prime(zm))

    w_guess = 1j * max(g_cold, 0.05 * wp)
    dw = 1e-6 * wp
    for _ in range(80):
        f_val = _eps(w_guess)
        if abs(f_val) < 1e-13:
            break
        df_dw = (_eps(w_guess + dw) - _eps(w_guess - dw)) / (2.0 * dw)
        w_guess -= f_val / df_dw

    return float(np.real(w_guess)), max(0.0, float(np.imag(w_guess)))