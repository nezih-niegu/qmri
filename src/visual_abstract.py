"""Render the visual abstract: one video built from the results produced by the other scripts.

Segments (1400 x 800, 30 fps): title, spin physics, axon -> MRI measurement, N entangled spins,
terminal release statistics, emulated brain map, key numbers. Each is written to video/segments/
and joined with ffmpeg into video/visual_abstract.mp4.
"""
import json
import subprocess
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import FancyBboxPatch, Rectangle, Ellipse, Circle, PathPatch
from matplotlib.path import Path
from matplotlib.colors import ListedColormap
from common import (RES, VID, T2, TAU_A, TAU_B, SIG_G, B_PEAK, AMP_MRAD, COL, NCOL, MYELIN, AXON, CELL,
                    field, phase_mrad, style)

plt = style(13)
FPS, W, H = 30, 14, 8
SEG = VID / "segments"; SEG.mkdir(exist_ok=True)
WRITER = dict(fps=FPS, codec="libx264", extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "20"])
NS = [1, 2, 4, 8]
AUTHOR = "Nezih Nieto Gutierrez"


def save(fig, update, frames, name):
    FuncAnimation(fig, update, frames=frames, blit=False).save(SEG / f"{name}.mp4", writer=FFMpegWriter(**WRITER))
    plt.close(fig)
    return SEG / f"{name}.mp4"


def header(fig, step, title):
    fig.text(0.02, 0.962, title, fontsize=18)
    fig.text(0.98, 0.962, f"{step} / 5", fontsize=14, ha="right", color="0.45")


def axon_band(ax, x1=6.3, soma=True):
    if soma:
        ax.add_patch(Circle((-0.75, 0), 0.34, fc=CELL, ec="0.35", lw=1, zorder=3))
        ax.text(-0.75, 0, "Soma", ha="center", va="center", fontsize=10, zorder=4)
    ax.plot([-0.4, x1], [0, 0], color=AXON, lw=3, zorder=1, solid_capstyle="round")
    for x0 in np.arange(-0.25, x1 - 0.3, 0.42):
        ax.add_patch(FancyBboxPatch((x0, -0.13), 0.33, 0.26, boxstyle="round,pad=0,rounding_size=0.13", fc=MYELIN, ec="0.45", lw=0.7, zorder=2))
    for yy in np.linspace(-0.45, 0.45, 3):
        ax.add_patch(PathPatch(Path([(x1, 0), (x1 + 0.25, yy * 0.5), (x1 + 0.5, yy)], [Path.MOVETO, Path.CURVE3, Path.CURVE3]), fc="none", ec=AXON, lw=1.6))
        ax.add_patch(Circle((x1 + 0.6, yy), 0.09, fc="#C9D9EA", ec="0.3", lw=0.8, zorder=3))
    ax.add_patch(Ellipse((x1 + 1.35, 0), 1.0, 1.3, fc=CELL, ec="0.35", lw=1, zorder=0))
    ax.text(x1 + 1.35, 0, "Post-\nsynaptic", ha="center", va="center", fontsize=10)


# ------------------------------------------------------------------ 0. title
def seg_title():
    fig = plt.figure(figsize=(W, H), dpi=100)
    fig.text(0.5, 0.62, "Phase-resolved magnetic resonance sensing\nof axonal propagation", ha="center", fontsize=30, linespacing=1.3)
    fig.text(0.5, 0.47, "Adaptive acquisition and limits of entanglement inference", ha="center", fontsize=18, color="0.3")
    fig.text(0.5, 0.38, AUTHOR, ha="center", fontsize=18)
    fig.text(0.5, 0.22, "Visual abstract.  Quantum results simulated with Qiskit Aer; all data synthetic.", ha="center", fontsize=14, color="0.45")
    return save(fig, lambda i: [], range(int(3.5 * FPS)), "00_title")


# ------------------------------------------------------------------ 1. spin physics
def seg_spin():
    tau_rf = 1e-3; w1 = (np.pi / 2) / tau_rf; f0 = 12.0; spread = np.linspace(-4, 4, 9); T1 = 1.0
    rot_nut = lambda t: np.array([np.sin(w1 * t), 0 * t, np.cos(w1 * t)])
    def rot_free(t, df):
        ph = 2 * np.pi * (f0 + df) * t; e2 = np.exp(-t / T2)
        return np.array([e2 * np.cos(ph), e2 * np.sin(ph), 1 - np.exp(-t / T1)])
    ens = lambda t: np.mean([rot_free(t, d) for d in spread], axis=0)
    nutf, precf, hold = 90, 240, 30
    t_nut = np.linspace(0, tau_rf, nutf); t_pre = np.linspace(0, 0.15, precf); tt = np.linspace(0, 0.15, 600)
    E = ens(tt); I1 = rot_free(tt, 0)
    fig = plt.figure(figsize=(W, H), dpi=100)
    header(fig, 1, "Spin physics: RF nutation, then free precession and dephasing")
    def sphere(rect, title):
        ax = fig.add_axes(rect, projection="3d"); u, v = np.mgrid[0:2 * np.pi:36j, 0:np.pi:18j]
        ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.88", lw=0.4)
        for a, lab in [((1.25, 0, 0), "x"), ((0, 1.25, 0), "y"), ((0, 0, 1.25), "z, $B_0$")]:
            ax.plot([0, a[0]], [0, a[1]], [0, a[2]], color="0.6", lw=0.8); ax.text(*np.array(a) * 1.08, lab, fontsize=12, color="0.35")
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1); ax.set_box_aspect((1, 1, 1)); ax.axis("off"); ax.view_init(20, -60)
        ax.set_title(title, fontsize=14, pad=-4); return ax
    aL = sphere([0.0, 0.36, 0.33, 0.53], "Lab frame (Larmor slowed for display)"); aR = sphere([0.32, 0.36, 0.33, 0.53], "Rotating frame")
    trL, = aL.plot([], [], [], color=COL["singlet"], lw=1.2); vL, = aL.plot([], [], [], color=COL["singlet"], lw=3)
    trR, = aR.plot([], [], [], color=COL["singlet"], lw=1.4); vR, = aR.plot([], [], [], color=COL["singlet"], lw=3)
    iso = [aR.plot([], [], [], color=COL["mixture"], lw=1.2, alpha=0.7)[0] for _ in spread]; sumR, = aR.plot([], [], [], color="k", lw=3.2)
    b1, = aR.plot([], [], [], color=COL["B"], lw=2.5); b1t = aR.text(0, 1.2, 0, "", color=COL["B"], fontsize=12)
    info = fig.text(0.68, 0.86, "", fontsize=13, va="top", linespacing=1.5)
    fig.text(0.68, 0.55, "The axon field adds only about 0.03 mrad\nof extra phase to this precession: invisible\nhere, so many averaged repeats are needed.", fontsize=12, color="0.4", va="top")
    x1 = fig.add_axes([0.06, 0.09, 0.2, 0.25]); x2 = fig.add_axes([0.32, 0.09, 0.33, 0.25]); x3 = fig.add_axes([0.72, 0.09, 0.25, 0.25])
    for a in (x1, x2): a.set_ylim(-1.1, 1.1)
    x1.set_xlim(0, 1); x1.set_xlabel("RF pulse (ms)"); x1.set_ylabel("Magnetization / $M_0$"); x1.set_title("Nutation", loc="left", fontsize=14)
    x2.set_xlim(0, 150); x2.set_xlabel("Time after RF (ms)"); x2.set_title("Free precession (rotating frame)", loc="left", fontsize=14)
    x3.set_xlim(0, 150); x3.set_ylim(-0.05, 1.1); x3.set_xlabel("Time after RF (ms)"); x3.set_ylabel(r"$|M_\perp|/M_0$"); x3.set_title("Receive amplitude", loc="left", fontsize=14)
    ln = {k: (x1.plot([], [], color=c, lw=2, ls=ls)[0], x2.plot([], [], color=c, lw=2, ls=ls)[0]) for k, c, ls in [("x", "0.15", "-"), ("y", "0.55", "--"), ("z", COL["singlet"], "-")]}
    x2.text(148, 1.0, "$M_x$ (solid), $M_y$ (dashed), $M_z$ (purple)", ha="right", va="top", fontsize=11, color="0.35")
    a1, = x3.plot([], [], color=COL["mixture"], lw=2); a2, = x3.plot([], [], color="k", lw=2)
    x3.text(148, 1.05, "one isochromat (green)\nensemble of 9 (black)", ha="right", va="top", fontsize=11, color="0.35")
    lab = lambda r, ph: np.array([np.cos(ph) * r[0] - np.sin(ph) * r[1], np.sin(ph) * r[0] + np.cos(ph) * r[1], r[2]])
    def upd(i):
        if i < nutf:
            t = t_nut[i]; rr = rot_nut(t_nut[:i + 1]); L = lab(rr, 2 * np.pi * 6 * t_nut[:i + 1] / tau_rf)
            trL.set_data(L[0], L[1]); trL.set_3d_properties(L[2]); vL.set_data([0, L[0, -1]], [0, L[1, -1]]); vL.set_3d_properties([0, L[2, -1]])
            trR.set_data(rr[0], rr[1]); trR.set_3d_properties(rr[2]); vR.set_data([0, rr[0, -1]], [0, rr[1, -1]]); vR.set_3d_properties([0, rr[2, -1]])
            b1.set_data([0, 0], [0, 1.0]); b1.set_3d_properties([0, 0]); b1t.set_text("$B_1$ (RF)")
            for k, j in zip("xyz", range(3)): ln[k][0].set_data(t_nut[:i + 1] * 1e3, rr[j])
            info.set_text(f"RF pulse on: nutation\nt = {t * 1e3:4.2f} ms of 1 ms\ntip angle = {np.degrees(w1 * t):4.1f}" + r"$^\circ$")
        else:
            j0 = min(i - nutf, precf - 1); t = t_pre[j0]; tp = t_pre[:j0 + 1]; r1 = rot_free(tp, 0.0)
            L = lab(r1, 2 * np.pi * 6 + 2 * np.pi * 30 * tp / 0.15); k0 = max(0, j0 - 40)
            trL.set_data(L[0, k0:], L[1, k0:]); trL.set_3d_properties(L[2, k0:]); vL.set_data([0, L[0, -1]], [0, L[1, -1]]); vL.set_3d_properties([0, L[2, -1]])
            trR.set_data(r1[0], r1[1]); trR.set_3d_properties(r1[2]); vR.set_data([0, r1[0, -1]], [0, r1[1, -1]]); vR.set_3d_properties([0, r1[2, -1]])
            b1.set_data([], []); b1.set_3d_properties([]); b1t.set_text("")
            for l_, d in zip(iso, spread):
                r_ = rot_free(t, d); l_.set_data([0, r_[0]], [0, r_[1]]); l_.set_3d_properties([0, r_[2]])
            e = ens(t); sumR.set_data([0, e[0]], [0, e[1]]); sumR.set_3d_properties([0, e[2]]); m = tt <= t
            for k, jj in zip("xyz", range(3)):
                ln[k][1].set_data(tt[m] * 1e3, E[jj][m]); ln[k][0].set_data(t_nut * 1e3, rot_nut(t_nut)[jj])
            a1.set_data(tt[m] * 1e3, np.hypot(I1[0][m], I1[1][m])); a2.set_data(tt[m] * 1e3, np.hypot(E[0][m], E[1][m]))
            info.set_text(f"RF off: free precession\nt = {t * 1e3:5.1f} ms after RF\noffsets 12 $\\pm$ 4 Hz, $T_2$ = 70 ms\nensemble $|M_\\perp|/M_0$ = {np.hypot(*e[:2]):.2f}")
        return []
    return save(fig, upd, range(nutf + precf + hold), "01_spin")


# ------------------------------------------------------------------ 2. axon -> MRI measurement
def seg_axon_mri():
    fit = json.loads((RES / "axon_mri_fit.json").read_text()); tr = pd.read_csv(RES / "axon_mri_traces.csv")
    EX = 2e4; tf = np.linspace(-1e-3, 9e-3, 2001); ms = tf * 1e3
    fig = plt.figure(figsize=(W, H), dpi=100); header(fig, 2, "Axon to MRI phase: one simulated two-site measurement")
    ax = fig.add_axes([0.02, 0.5, 0.96, 0.42]); ax.set_xlim(-1.3, 8.4); ax.set_ylim(-1.9, 2.0); ax.axis("off"); axon_band(ax)
    ax.annotate("", xy=(-0.4, 0.1), xytext=(-0.4, 0.9), arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.2)); ax.text(-0.4, 0.95, "stimulus\nt = 0", ha="center", va="bottom", fontsize=11, color="0.35")
    box, ndl, plab = {}, {}, {}
    for k, xs, c in [("A", 3.0, COL["A"]), ("B", 5.0, COL["B"])]:
        box[k] = Rectangle((xs - 0.42, -0.62), 0.84, 1.24, fc=c, alpha=0.08, ec=c, lw=1.2, zorder=0); ax.add_patch(box[k])
        ax.plot([xs, xs], [0.16, 0.75], color=c, lw=1.6); ax.text(xs, -0.72, f"MR region {k}", color=c, ha="center", va="top", fontsize=11)
        ax.add_patch(Circle((xs, 1.35), 0.42, fc="white", ec=c, lw=1.2, zorder=3)); ax.plot([xs, xs + 0.42], [1.35, 1.35], color="0.8", lw=0.8, zorder=4)
        ndl[k], = ax.plot([xs, xs + 0.4], [1.35, 1.35], color=c, lw=2.5, zorder=5); plab[k] = ax.text(xs + 0.5, 1.6, "", color=c, fontsize=11, va="center")
        ax.text(xs - 0.5, 1.35, f"electrode {k}", color=c, fontsize=11, ha="right", va="center")
    ax.annotate("", xy=(5.0, -1.35), xytext=(3.0, -1.35), arrowprops=dict(arrowstyle="<|-|>", lw=1, color="0.3", shrinkA=0, shrinkB=0)); ax.text(4.0, -1.45, "4 cm", ha="center", va="top", fontsize=11)
    ax.text(8.35, 1.95, r"phase dials magnified $\times$20 000", ha="right", va="top", fontsize=11, color="0.4")
    ap = Circle((-0.4, 0), 0.17, fc="#FFD23F", ec="#E07A00", lw=1.5, zorder=6); ax.add_patch(ap)
    glow = Ellipse((7.65, 0), 0, 0, fc=COL["singlet"], alpha=0, zorder=0); ax.add_patch(glow)
    ax.text(-1.25, -1.85, "Schematic, not to scale. Release and postsynaptic response are illustrative: MRI phase does not measure them.", fontsize=10, color="0.4")
    a1 = fig.add_axes([0.06, 0.09, 0.27, 0.3]); a2 = fig.add_axes([0.40, 0.09, 0.27, 0.3]); a3 = fig.add_axes([0.72, 0.06, 0.26, 0.36]); a3.axis("off")
    a1.set_xlim(-1, 9); a1.set_ylim(-0.005, 0.12); a1.set_xlabel("Time after stimulus (ms)"); a1.set_ylabel(r"Field along $B_0$ (nT)"); a1.set_title("Local magnetic field", loc="left", fontsize=14)
    a2.set_xlim(-1, 9); a2.set_ylim(-0.006, 0.038); a2.set_yticks([0, 0.015, 0.03]); a2.set_xlabel("Time after stimulus (ms)"); a2.set_ylabel("Added phase (mrad)")
    a2.set_title(f"MRI phase, mean of {fit['n_repeats']} repeats", loc="left", fontsize=14)
    f1 = {k: a1.plot([], [], color=COL[k], lw=2, ls=ls)[0] for k, ls in (("A", "-"), ("B", "--"))}
    f2 = {k: a2.plot([], [], color=COL[k], lw=1.2, alpha=0.6)[0] for k in "AB"}; d2 = {k: a2.plot([], [], ".", color=COL[k], ms=4)[0] for k in "AB"}
    fl = {k: a2.plot([], [], color=COL[k], lw=2.2)[0] for k in "AB"}
    a1.text(8.8, 0.112, "site A (solid), site B (dashed)", ha="right", fontsize=11, color="0.35")
    a2.text(8.8, 0.002, "dots: noisy measurement; thin: true phase", ha="right", va="bottom", fontsize=10, color="0.35")
    info = a3.text(0, 1, "", va="top", fontsize=13, linespacing=1.55, transform=a3.transAxes)
    clock = fig.text(0.80, 0.925, "", fontsize=15)
    def upd(tc):
        t = tc * 1e-3; ap.set_center((-0.4 + (tc + 0.4) if tc >= 0 else -0.4, 0)); ap.set_visible(0 <= tc <= 6.3)
        for k, tau, xs in (("A", TAU_A, 3.0), ("B", TAU_B, 5.0)):
            box[k].set_alpha(0.08 + 0.5 * field(t, tau, 1.0)); ph = phase_mrad(t, tau); a = ph * 1e-3 * EX
            ndl[k].set_data([xs, xs + 0.4 * np.cos(a)], [1.35, 1.35 + 0.4 * np.sin(a)]); plab[k].set_text(f"{ph:.3f} mrad")
            i = ms <= tc; f1[k].set_data(ms[i], field(tf[i], tau) * 1e9); f2[k].set_data(ms[i], phase_mrad(tf[i], tau))
            j = tr.t_ms <= tc; d2[k].set_data(tr.t_ms[j], tr[f"meas_{k}"][j])
            p = fit[f"fit{k}"]; fl[k].set_data(ms, phase_mrad(tf, p[0], p[1])) if tc >= 8.99 else fl[k].set_data([], [])
        r = np.clip((tc - 6.6) / 0.6, 0, 1); glow.set_width(1.0 * r); glow.set_height(1.3 * r); glow.set_alpha(0.25 * r)
        L = ["Electrode reference:", "   A 3.0 ms,  B 5.0 ms,  delay 2.0 ms", "   velocity 4 cm / 2 ms = 20 m/s", ""]
        L += (["MRI estimate (fit to phase):", f"   A {fit['tauA_ms']:.2f} ms,  B {fit['tauB_ms']:.2f} ms",
               rf"   delay {fit['delay_ms']:.2f} $\pm$ {fit['delay_se_ms']:.2f} ms", f"   velocity {fit['velocity_m_s']:.1f} m/s",
               f"   (Cramer-Rao bound {fit['cramer_rao_ms']:.3f} ms)"] if tc >= 8.99 else ["MRI estimate:", "   acquiring complex FID ..."])
        info.set_text("\n".join(L)); clock.set_text(f"t = {tc:5.2f} ms"); return []
    return save(fig, upd, np.r_[np.linspace(-1, 9, 300), np.full(75, 9.0)], "02_axon_mri")


# ------------------------------------------------------------------ 3. N entangled spins
def seg_ghz():
    gain = pd.read_csv(RES / "ghz_timing_gain.csv").set_index("N")["gain_full_window_T2_70ms"]
    T_RF0, T_RF1, OFF, EX = -4.0, -3.0, 12.0, 5000
    cN = lambda tc: np.exp(-max(tc - T_RF1, 0) * 1e-3 / T2)
    tl = np.linspace(-4.5, 9, 1351)
    fig = plt.figure(figsize=(W, H), dpi=100); header(fig, 3, "N entangled spins (GHZ) per region: preparation, precession and timing")
    clock = fig.text(0.80, 0.925, "", fontsize=15)
    ax = fig.add_axes([0.02, 0.665, 0.96, 0.265]); ax.set_xlim(-1.3, 8.4); ax.set_ylim(-0.85, 2.25); ax.axis("off"); axon_band(ax)
    ax.annotate("", xy=(-0.4, 0.1), xytext=(-0.4, 0.75), arrowprops=dict(arrowstyle="-|>", color="0.35", lw=1.2)); ax.text(-0.4, 0.8, "stimulus, t = 0", ha="center", va="bottom", fontsize=10, color="0.35")
    box, ndl = {}, {}
    for k, xs in (("A", 3.0), ("B", 5.0)):
        c = COL[k]; box[k] = Rectangle((xs - 0.42, -0.5), 0.84, 1.0, fc=c, alpha=0.08, ec=c, lw=1.2, zorder=0); ax.add_patch(box[k])
        ax.text(xs + 0.5, -0.45, f"MR region {k}", color=c, ha="left", va="bottom", fontsize=10)
        for j, N in enumerate(NS):
            cx = xs - 0.66 + 0.44 * j
            ax.add_patch(Circle((cx, 1.3), 0.19, fc="white", ec=NCOL[N], lw=1.2, zorder=3)); ax.plot([cx, cx + 0.19], [1.3, 1.3], color="0.85", lw=0.6, zorder=4)
            ndl[(k, N)], = ax.plot([cx, cx + 0.18], [1.3, 1.3], color=NCOL[N], lw=2.2, zorder=5); ax.text(cx, 1.05, f"N={N}", ha="center", va="top", fontsize=9, color=NCOL[N])
    ax.text(8.35, 2.2, r"dials: axon-induced phase $N\varphi$ ($\times$5000), length = coherence $c^N$", ha="right", va="top", fontsize=10, color="0.4")
    ap = Circle((-0.4, 0), 0.15, fc="#FFD23F", ec="#E07A00", lw=1.5, zorder=6); ax.add_patch(ap)
    vec, trl = {}, {}
    for j, N in enumerate(NS):
        a3 = fig.add_axes([0.005 + 0.19 * j, 0.30, 0.2, 0.33], projection="3d"); u, v = np.mgrid[0:2 * np.pi:30j, 0:np.pi:15j]
        a3.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="0.9", lw=0.35)
        for a in [(1.2, 0, 0), (0, 1.2, 0), (0, 0, 1.2)]: a3.plot([0, a[0]], [0, a[1]], [0, a[2]], color="0.65", lw=0.7)
        a3.text(0, 0, 1.35, r"$|0\cdots0\rangle$" if N > 1 else r"$|0\rangle$", fontsize=10, ha="center", color="0.35")
        a3.text(0, 0, -1.55, r"$|1\cdots1\rangle$" if N > 1 else r"$|1\rangle$", fontsize=10, ha="center", color="0.35")
        a3.set_xlim(-1, 1); a3.set_ylim(-1, 1); a3.set_zlim(-1, 1); a3.set_box_aspect((1, 1, 1)); a3.axis("off"); a3.view_init(22, -60)
        a3.set_title(f"N = {N}" + (" (single spin)" if N == 1 else " (GHZ, logical sphere)"), fontsize=12, color=NCOL[N], pad=-2)
        trl[N], = a3.plot([], [], [], color=NCOL[N], lw=1.3, alpha=0.8); vec[N], = a3.plot([], [], [], color=NCOL[N], lw=3)
    info = fig.text(0.775, 0.61, "", fontsize=12, va="top", linespacing=1.5)
    fig.text(0.775, 0.43, "Rotating frame, 12 Hz offset per spin:\nthe GHZ phase turns N times faster and\nits coherence decays N times faster\n($T_2$ = 70 ms per spin).", fontsize=11, color="0.4", va="top")
    p1 = fig.add_axes([0.06, 0.065, 0.25, 0.19]); p2 = fig.add_axes([0.39, 0.065, 0.25, 0.19]); p3 = fig.add_axes([0.73, 0.065, 0.25, 0.19])
    p1.set_xlim(-4.5, 9); p1.set_ylim(0, 1.05); p1.set_xlabel("Time (ms)"); p1.set_ylabel(r"Coherence $c^N$"); p1.set_title("N-spin coherence", loc="left", fontsize=13)
    p1.axvspan(T_RF0, T_RF1, color="#F3D9C0", lw=0); p1.text(-3.5, 0.06, "prep", ha="center", fontsize=10, color="#A0522D")
    p2.set_xlim(-4.5, 9); p2.set_ylim(-0.004, 0.115); p2.set_xlabel("Time (ms)"); p2.set_ylabel(r"$N c^N \varphi_A$ (mrad)"); p2.set_title("Usable axon phase signal, site A", loc="left", fontsize=13)
    p3.set_xlim(0.4, 4.6); p3.set_ylim(0, 1.2); p3.set_xticks(range(1, 5)); p3.set_xticklabels([str(N) for N in NS]); p3.set_xlabel("Spins N")
    p3.set_ylabel("Timing SD (relative)"); p3.set_title("Delay precision vs N independent spins", loc="left", fontsize=13); p3.axhline(1, color="0.7", lw=0.8)
    cl = {N: p1.plot([], [], color=NCOL[N], lw=2, label=f"N={N}")[0] for N in NS}; p1.legend(loc="lower left", fontsize=10, frameon=False, ncol=2, bbox_to_anchor=(0.0, 0.12))
    sl = {N: p2.plot([], [], color=NCOL[N], lw=2)[0] for N in NS}
    bars = p3.bar(range(1, 5), [0] * 4, color=[NCOL[N] for N in NS], width=0.6); bt = [p3.text(i + 1, 0.02, "", ha="center", va="bottom", fontsize=11) for i in range(4)]
    def logical(N, tc):
        if tc < T_RF0: return np.array([0, 0, 1.0])
        if tc <= T_RF1:
            a = (np.pi / 2) * (tc - T_RF0) / (T_RF1 - T_RF0); return np.array([np.sin(a), 0, np.cos(a)])
        ps = N * (2 * np.pi * OFF * (tc - T_RF1) * 1e-3 + phase_mrad(tc * 1e-3, TAU_A) * 1e-3)
        return cN(tc) ** N * np.array([np.cos(ps), np.sin(ps), 0])
    def stage(tc):
        if tc < T_RF0: return "before RF"
        if tc <= T_RF1: return "RF pulse + entangling gates\n(nutation to the equator)"
        if tc < 0: return "free precession,\nwaiting for the stimulus"
        return "action potential travelling" if tc < 6.3 else "response reached the terminal"
    def upd(tc):
        t = tc * 1e-3; ap.set_center((-0.4 + (tc + 0.4) if tc >= 0 else -0.4, 0)); ap.set_visible(0 <= tc <= 6.3)
        for k, tau, xs in (("A", TAU_A, 3.0), ("B", TAU_B, 5.0)):
            box[k].set_alpha(0.08 + 0.5 * field(t, tau, 1.0)); ph = phase_mrad(t, tau) * 1e-3
            for j, N in enumerate(NS):
                cx = xs - 0.66 + 0.44 * j; L = 0.18 * (cN(tc) ** N if tc > T_RF1 else 1.0); a = N * ph * EX
                ndl[(k, N)].set_data([cx, cx + L * np.cos(a)], [1.3, 1.3 + L * np.sin(a)])
        past = tl[tl <= tc][-60:] if tc >= tl[0] else tl[:1]
        for N in NS:
            P = np.array([logical(N, x) for x in past]).T; trl[N].set_data(P[0], P[1]); trl[N].set_3d_properties(P[2])
            r = logical(N, tc); vec[N].set_data([0, r[0]], [0, r[1]]); vec[N].set_3d_properties([0, r[2]])
            m = tl <= tc; cc = np.array([cN(x) ** N if x > T_RF1 else 1.0 for x in tl[m]]); cl[N].set_data(tl[m], cc)
            sl[N].set_data(tl[m], N * cc * phase_mrad(tl[m] * 1e-3, TAU_A))
        for i, N in enumerate(NS):
            v = 1 / np.sqrt(gain[N]) if tc >= 8.99 else 0
            bars[i].set_height(v); bt[i].set_text(f"{v:.2f}" if v else ""); bt[i].set_position((i + 1, v + 0.02))
        info.set_text(f"Stage: {stage(tc)}\nper-spin coherence c = {cN(tc):.3f}\nN = 8 coherence $c^8$ = {cN(tc) ** 8:.3f}\nphase at A: {phase_mrad(t, TAU_A):.3f} mrad per spin")
        clock.set_text(f"t = {tc:5.2f} ms"); return []
    return save(fig, upd, np.r_[np.linspace(-4.5, 9, 405), np.full(60, 9.0)], "03_ghz")


# ------------------------------------------------------------------ 4. terminals
def seg_terminals():
    d = np.load(RES / "terminal_trials.npz"); R_ind, R_exc, P_IND, P_EXC = d["R_ind"], d["R_exc"], d["P_IND"], d["P_EXC"]; NTR = len(R_ind)
    BR = [(7.4, 1.9), (7.8, 0.0), (7.4, -1.9)]
    def wilson(k, n, z=1.96):
        p = k / n; dd = 1 + z * z / n; c = (p + z * z / (2 * n)) / dd; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / dd; return p, c - h, c + h
    fig = plt.figure(figsize=(W, H), dpi=100); header(fig, 4, "Which terminals release? Per-terminal probabilities over repeated spikes")
    cnt = fig.text(0.80, 0.925, "", fontsize=15); cols = {}
    for ci, (key, title, R, truth) in enumerate([("ind", "Standard model: the spike invades every branch;\neach bouton releases independently", R_ind, P_IND),
                                                  ("exc", "Hypothetical exclusive choice: each spike\nreleases at only one terminal", R_exc, P_EXC)]):
        x0 = 0.03 + 0.5 * ci; fig.text(x0, 0.905, title, fontsize=13, va="top", color="0.15")
        s = fig.add_axes([x0, 0.57, 0.44, 0.28]); s.set_xlim(-0.3, 10); s.set_ylim(-2.8, 2.8); s.axis("off")
        s.plot([0, 4.5], [0, 0], color=AXON, lw=3, solid_capstyle="round")
        for xm in np.arange(0.2, 4.0, 0.75): s.add_patch(FancyBboxPatch((xm, -0.15), 0.6, 0.3, boxstyle="round,pad=0,rounding_size=0.15", fc=MYELIN, ec="0.45", lw=0.7))
        bouts, flashes, dots = [], [], []
        for j, (bx, by) in enumerate(BR):
            s.add_patch(PathPatch(Path([(4.5, 0), (5.8, by * 0.6), (bx - 0.25, by)], [Path.MOVETO, Path.CURVE3, Path.CURVE3]), fc="none", ec=AXON, lw=2))
            s.add_patch(Ellipse((bx + 1.25, by), 1.6, 1.15, fc=CELL, ec="0.4", lw=0.8, zorder=0))
            b_ = Circle((bx, by), 0.3, fc="#C9D9EA", ec="0.3", lw=1, zorder=3); s.add_patch(b_); bouts.append(b_)
            flashes.append(s.plot([], [], "o", color=COL["response"], ms=4, zorder=4)[0]); s.text(bx - 0.05, by + 0.42, f"T{j + 1}", ha="center", va="bottom", fontsize=12)
        s.text(0.0, -0.45, "axon", fontsize=11, va="top", color="0.4"); s.text(4.3, -0.45, "branch point", fontsize=11, va="top", ha="right", color="0.4")
        for _ in range(3): dots.append(s.add_patch(Circle((0, 0), 0.17, fc="#FFD23F", ec="#E07A00", lw=1.2, zorder=6, visible=False)))
        b = fig.add_axes([x0 + 0.05, 0.32, 0.37, 0.18]); b.set_xlim(-0.6, 2.6); b.set_ylim(0, 1.1); b.set_xticks(range(3)); b.set_xticklabels(["T1", "T2", "T3"])
        b.set_ylabel(r"$P(\mathrm{release}\mid\mathrm{spike})$"); b.set_title("Per-terminal probability: estimate and 95% interval", loc="left", fontsize=12)
        b.plot(range(3), truth, "D", color="0.2", mfc="white", ms=8, zorder=5)
        bars = b.bar(range(3), [0] * 3, color=COL["response"], alpha=0.75, width=0.55); eb = [b.plot([], [], color="0.2", lw=1.5)[0] for _ in range(3)]
        vt = [b.text(j, 0.02, "", ha="center", va="bottom", fontsize=11) for j in range(3)]
        if ci == 1: b.text(2.55, 1.08, "diamonds: true value", ha="right", va="top", fontsize=11, color="0.35")
        h = fig.add_axes([x0 + 0.05, 0.1, 0.37, 0.14]); h.set_xlim(-0.6, 3.6); h.set_ylim(0, 1.15); h.set_xticks(range(4))
        h.set_xlabel("Terminals releasing on the same spike"); h.set_ylabel("Fraction")
        hb = h.bar(range(4), [0] * 4, color="0.45", width=0.55); ht = [h.text(k, 0.02, "", ha="center", va="bottom", fontsize=11) for k in range(4)]
        cols[key] = dict(R=R, bouts=bouts, flashes=flashes, dots=dots, bars=bars, eb=eb, vt=vt, hb=hb, ht=ht)
    fig.text(0.5, 0.012, "Regional MRI phase cannot resolve individual terminals; bouton-level glutamate imaging with verified arrival can. Release probabilities are illustrative.", ha="center", fontsize=11, color="0.4")
    SLOW, FPT = 6, 16; sched = [(tr, f) for tr in range(SLOW) for f in range(FPT)]
    sched += [(int(tr), FPT) for tr in np.linspace(SLOW, NTR - 1, 150).astype(int)] + [(NTR - 1, FPT)] * 45
    def pp(j, u):
        bx, by = BR[j]; P0, P1, P2 = np.array([4.5, 0]), np.array([5.8, by * 0.6]), np.array([bx - 0.25, by]); return (1 - u) ** 2 * P0 + 2 * (1 - u) * u * P1 + u ** 2 * P2
    def upd(k):
        tr, f = sched[k]; n = tr + (1 if f >= 12 else 0)
        for key, C in cols.items():
            R = C["R"]
            for d_ in C["dots"]: d_.set_visible(False)
            for j in range(3): C["bouts"][j].set_facecolor("#C9D9EA"); C["flashes"][j].set_data([], [])
            if f < FPT:
                if f < 6: C["dots"][0].set_visible(True); C["dots"][0].set_center((4.5 * f / 5, 0))
                elif f < 11:
                    u = (f - 6) / 4
                    for d_, j in zip(C["dots"], range(3) if key == "ind" else [int(np.argmax(R[tr]))]): d_.set_visible(True); d_.set_center(tuple(pp(j, u)))
                else:
                    for j in range(3):
                        if R[tr, j]:
                            C["bouts"][j].set_facecolor(COL["response"]); bx, by = BR[j]
                            C["flashes"][j].set_data(bx + 0.45 + 0.12 * np.arange(4), by + 0.15 * np.array([0.5, -0.5, 0.3, -0.2]))
            else:
                for j in range(3):
                    if R[tr, j]: C["bouts"][j].set_facecolor(COL["response"])
            if n:
                for j in range(3):
                    p, lo, hi = wilson(R[:n, j].sum(), n); C["bars"][j].set_height(p); C["eb"][j].set_data([j, j], [lo, hi])
                    C["vt"][j].set_text(f"{p:.2f}"); C["vt"][j].set_position((j + 0.33, p))
                fr = np.bincount(R[:n].sum(1), minlength=4) / n
                for kk in range(4): C["hb"][kk].set_height(fr[kk]); C["ht"][kk].set_text(f"{fr[kk]:.2f}"); C["ht"][kk].set_position((kk, fr[kk] + 0.02))
        cnt.set_text(f"spikes: {n} / {NTR}"); return []
    return save(fig, upd, range(len(sched)), "04_terminals")


# ------------------------------------------------------------------ 5. emulated brain map
def seg_brain():
    d = np.load(RES / "brain_map.npz"); X, Y = d["X"], d["Y"]; vox = X[0, 1] - X[0, 0]
    ext = (X.min() - vox / 2, X.max() + vox / 2, Y.min() - vox / 2, Y.max() + vox / 2)
    bg = np.where(d["brain"], np.where(d["ventr"], 0.75, 0.88), 1.0); est, cat, pe = d["est"], d["cat"], d["p_est"]
    fig = plt.figure(figsize=(W, H), dpi=100); header(fig, 5, "Emulated mapping of an axonal set in the brain (synthetic coronal slice)")
    clock = fig.text(0.80, 0.925, "", fontsize=15)
    aL = fig.add_axes([0.02, 0.1, 0.44, 0.78]); aR = fig.add_axes([0.51, 0.1, 0.42, 0.78])
    for a, t in ((aL, "Activation wavefront from MRI arrival times"), (aR, "Response probability map (MLE, 400 trials)")):
        a.imshow(bg, extent=ext, origin="lower", cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([]); a.set_title(t, loc="left", fontsize=14)
        [sp.set_visible(False) for sp in a.spines.values()]
    grey = np.ma.masked_where(~np.isin(cat, [2, 3, 4]), np.ones_like(est))
    aL.imshow(grey, extent=ext, origin="lower", cmap=ListedColormap(["#B8B8B8"]), alpha=0.9)
    lit = aL.imshow(np.ma.masked_all(est.shape), extent=ext, origin="lower", cmap="viridis", vmin=1, vmax=13)
    front = aL.imshow(np.ma.masked_all(est.shape), extent=ext, origin="lower", cmap=ListedColormap(["#FFD23F"]), alpha=0.9)
    cb = fig.colorbar(lit, ax=aL, fraction=0.035, pad=0.01); cb.set_label("arrival (ms)")
    aL.annotate("", xy=(-70, 62), xytext=(-70, 42), arrowprops=dict(arrowstyle="-|>", lw=1.2)); aL.text(-66, 52, "$B_0$", fontsize=13)
    aL.plot([], [], "s", color="#B8B8B8", ms=10, label="not identifiable: parallel to $B_0$,\ncrossing, or timing SD $>$ 0.5 ms"); aL.legend(loc="lower left", fontsize=10, frameon=False)
    imR = aR.imshow(np.ma.masked_all(pe.shape), extent=ext, origin="lower", cmap="cividis", vmin=0, vmax=1)
    cb2 = fig.colorbar(imR, ax=aR, fraction=0.035, pad=0.01); cb2.set_label("response probability")
    s = pd.read_csv(RES / "brain_map_summary.csv").iloc[0]
    fig.text(0.5, 0.03, f"Synthetic data. {int(s.measured)} of {int(s.bundle_voxels)} bundle voxels identifiable; arrival RMSE {s.arrival_rmse_ms:.2f} ms; "
             f"median timing SD {s.median_timing_sd_ms:.2f} ms ({1000} repeats).", ha="center", fontsize=12, color="0.35")
    tt = np.r_[np.linspace(0, 14, 300), np.full(75, 14.0)]
    def upd(i):
        tc = tt[i]
        lit.set_data(np.ma.masked_where(~(est <= tc), est)); front.set_data(np.ma.masked_where(~(np.abs(est - tc) < 0.35), np.ones_like(est)))
        if tc >= 13.99: front.set_data(np.ma.masked_all(est.shape))
        alpha = np.clip((tc - 2) / 10, 0, 1); imR.set_data(np.ma.masked_where(~(est <= tc), pe)); imR.set_alpha(0.3 + 0.7 * alpha)
        clock.set_text(f"t = {tc:5.2f} ms"); return []
    return save(fig, upd, range(len(tt)), "05_brain")


# ------------------------------------------------------------------ 6. key numbers
def seg_close():
    fit = json.loads((RES / "axon_mri_fit.json").read_text()); hz = pd.read_csv(RES / "two_spin_certification_horizon.csv").set_index("shots_per_basis")
    g = pd.read_csv(RES / "ghz_timing_gain.csv").set_index("N"); bestN = int(g.gain_full_window_T2_70ms.idxmax())
    tm = pd.read_csv(RES / "terminal_summary.csv"); ind = tm[tm.model == "independent"].iloc[0]
    s = pd.read_csv(RES / "brain_map_summary.csv").iloc[0]
    lines = [("Signal", f"a 0.10 nT axonal field gives {AMP_MRAD:.3f} mrad of proton phase per region"),
             ("Timing", rf"{fit['n_repeats']} averaged repeats: delay {fit['delay_ms']:.2f} $\pm$ {fit['delay_se_ms']:.2f} ms (true 2.00 ms)"),
             ("Entanglement", f"singlet witness only in a calibrated basis; certifiable for {hz.loc[1000, 'horizon_sim_ms']:.0f} ms at 1k shots ($T_2$ 70 ms)"),
             ("N spins (GHZ)", rf"phase SD $\propto 1/N$; with dephasing best N = {bestN}, timing SD $\times${1 / np.sqrt(g.gain_full_window_T2_70ms.max()):.2f}"),
             ("Terminals", f"joint release statistics separate independent release ({100 * (ind.frac_2 + ind.frac_3):.0f} percent of spikes\nrelease at 2 or more terminals) from exclusive choice (0 percent)"),
             ("Brain map", f"{int(s.measured)}/{int(s.bundle_voxels)} voxels identifiable; fibres parallel to $B_0$ and crossings are blind spots"),
             ("Limits", "simulations only; protons in tissue cannot be prepared in GHZ states by a clinical scanner")]
    fig = plt.figure(figsize=(W, H), dpi=100); fig.text(0.05, 0.88, "Key results", fontsize=26)
    for i, (k, v) in enumerate(lines):
        fig.text(0.05, 0.76 - 0.095 * i, k, fontsize=17, color=COL["singlet"], va="top"); fig.text(0.24, 0.76 - 0.095 * i, v, fontsize=16, va="top", linespacing=1.3)
    fig.text(0.05, 0.06, f"{AUTHOR}.  Code and Qiskit experiments: this repository (run" + r"$\_$" + "all.sh).", fontsize=13, color="0.45")
    return save(fig, lambda i: [], range(int(7 * FPS)), "06_close")


SEGMENTS = {"00_title": seg_title, "01_spin": seg_spin, "02_axon_mri": seg_axon_mri, "03_ghz": seg_ghz,
            "04_terminals": seg_terminals, "05_brain": seg_brain, "06_close": seg_close}


def main(only=None):
    """Render all segments, or only those named (existing segment files are reused), then join them."""
    parts = []
    for name, fn in SEGMENTS.items():
        parts.append(fn() if (not only or name in only or not (SEG / f"{name}.mp4").exists()) else SEG / f"{name}.mp4")
    lst = SEG / "list.txt"; lst.write_text("".join(f"file '{p.name}'\n" for p in parts))
    out = VID / "visual_abstract.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                               capture_output=True, text=True, check=True).stdout)
    for old in VID.glob("still_*.png"):
        old.unlink()
    for i, frac in enumerate((0.02, 0.15, 0.32, 0.53, 0.68, 0.85, 0.97)):   # one still per segment
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{frac * dur:.2f}", "-i", str(out), "-frames:v", "1", str(VID / f"still_{i}.png")], check=True)
    print(f"visual abstract written: {out} ({dur:.1f} s)")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
