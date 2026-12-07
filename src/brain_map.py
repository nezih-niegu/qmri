"""Emulated regional MRI timing map of a set of axonal bundles in a synthetic coronal brain slice.

Everything here is synthetic. Bundles are drawn as curves with a conduction velocity and a response
probability; each voxel's field projection on B0 (vertical, in-plane) depends on fibre orientation
(fibres parallel to B0 give no projection) and on a random partial-volume asymmetry (a voxel centred
on its source averages to zero). Per-voxel timing precision follows the Cramer-Rao bound of the
manuscript for N averaged repeats; response probability is the mixture-model MLE over K trials.

Outputs
  results/brain_map.npz   all maps
  results/brain_map_summary.csv
  figures/brain_map.png
"""
import numpy as np
import pandas as pd
from common import RES, FIG, SEED, timing_sd_pair, style

VOX = 1.5                    # mm
NX, NY = 104, 96             # left-right, inferior-superior
N_REP, SPHI, K_TRIALS = 1000, 0.10, 400
WIDTH = 3.0                  # bundle Gaussian half-width (mm)
LATENCY = 1.0                # ms from stimulus to bundle origin
SD_LIMIT = 0.5               # ms: voxels with a worse timing bound are reported as unidentifiable

BUNDLES = [  # name, polyline generator, velocity (m/s), response probability
    ("corpus callosum", lambda s: np.c_[np.linspace(-58, 58, s), 24 - 0.0055 * np.linspace(-58, 58, s) ** 2], 10.0, 0.80),
    ("left corticospinal", lambda s: np.c_[np.linspace(-32, -9, s), np.linspace(58, -66, s)], 50.0, 0.90),
    ("right corticospinal", lambda s: np.c_[np.linspace(32, 9, s), np.linspace(58, -66, s)], 50.0, 0.90),
    ("right U-fibre arc", lambda s: np.c_[44 + 20 * np.cos(np.linspace(1.9, 4.3, s)), -8 + 20 * np.sin(np.linspace(1.9, 4.3, s))], 5.0, 0.40),
    ("left oblique tract", lambda s: np.c_[np.linspace(-64, -30, s), np.linspace(-26, 44, s)], 20.0, 0.60),
]


def main():
    rng = np.random.default_rng(SEED)
    x = (np.arange(NX) - NX / 2 + 0.5) * VOX; y = (np.arange(NY) - NY / 2 + 0.5) * VOX
    X, Y = np.meshgrid(x, y)
    brain = ((X / 70) ** 2 + ((Y - 6) / 60) ** 2 <= 1) | ((np.abs(X) < 12) & (Y > -72) & (Y < -40))
    ventr = ((np.abs(X) - 9) / 5) ** 2 + ((Y - 4) / 11) ** 2 <= 1
    occ = np.zeros((len(BUNDLES), NY, NX)); arr = np.full((len(BUNDLES), NY, NX), np.nan); sinth = np.zeros_like(occ)
    pts_all = []
    for i, (name, gen, v, p) in enumerate(BUNDLES):
        P = gen(800); seg = np.diff(P, axis=0); s = np.r_[0, np.cumsum(np.hypot(*seg.T))]
        tan = np.gradient(P, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        d2 = (X[..., None] - P[:, 0]) ** 2 + (Y[..., None] - P[:, 1]) ** 2; k = d2.argmin(-1)
        occ[i] = np.exp(-d2.min(-1) / (2 * WIDTH ** 2)) * brain * ~ventr
        arr[i] = LATENCY + s[k] / v                       # mm / (m/s) = ms
        sinth[i] = np.abs(tan[k, 0])                      # B0 along y: |sin angle(fibre, B0)| = |t_x|
        pts_all.append(P)
    order = np.argsort(-occ, axis=0); top, second = order[0], order[1]
    o1 = np.take_along_axis(occ, top[None], 0)[0]; o2 = np.take_along_axis(occ, second[None], 0)[0]
    in_bundle = o1 > 0.3
    arrival = np.where(in_bundle, np.take_along_axis(arr, top[None], 0)[0], np.nan)
    st = np.take_along_axis(sinth, top[None], 0)[0]
    asym = rng.uniform(0.2, 1.0, size=(NY, NX))           # partial-volume asymmetry (symmetric voxel -> 0)
    b_rel = o1 * st * asym
    sd_region = timing_sd_pair(SPHI, N_REP) / np.sqrt(2) * 1e3 / np.maximum(b_rel, 1e-6)   # ms, one region
    cat = np.zeros((NY, NX), int)                         # 0 none, 1 measured, 2 parallel to B0, 3 crossing, 4 low SNR
    cat[in_bundle] = 1
    cat[in_bundle & (st < 0.25)] = 2
    cat[in_bundle & (o2 > 0.3)] = 3
    cat[(cat == 1) & (sd_region > SD_LIMIT)] = 4
    meas = cat == 1
    est = np.full((NY, NX), np.nan); est[meas] = arrival[meas] + rng.normal(0, sd_region[meas])
    sd_map = np.where(meas, sd_region, np.nan)
    # response probability: two-component mixture MLE over K trials per measured voxel, scores in units of noise SD
    p_true_map = np.full((NY, NX), np.nan); p_true_map[in_bundle] = np.array([b[3] for b in BUNDLES])[top[in_bundle]]
    iy, ix = np.where(meas); dprime = 3.0 * b_rel[iy, ix]     # d' = 3 for a full-amplitude voxel (0.030 vs 0.010 mrad)
    Z = rng.random((iy.size, K_TRIALS)) < p_true_map[iy, ix][:, None]
    Ysc = dprime[:, None] * Z + rng.standard_normal((iy.size, K_TRIALS))
    grid = np.linspace(0.005, 0.995, 199)
    f0 = np.exp(-0.5 * Ysc ** 2); f1 = np.exp(-0.5 * (Ysc - dprime[:, None]) ** 2)
    ll = np.stack([np.log((1 - g) * f0 + g * f1).sum(1) for g in grid], 1)
    p_est = np.full((NY, NX), np.nan); p_est[iy, ix] = grid[ll.argmax(1)]
    np.savez(RES / "brain_map.npz", X=X, Y=Y, brain=brain, ventr=ventr, arrival=arrival, est=est, sd=sd_map, cat=cat,
             p_true=p_true_map, p_est=p_est, b_rel=b_rel, bundle=np.where(in_bundle, top, -1),
             **{f"bundle_pts_{i}": P for i, P in enumerate(pts_all)})
    n_in = in_bundle.sum()
    summ = dict(bundle_voxels=int(n_in), measured=int((cat == 1).sum()), parallel_to_B0=int((cat == 2).sum()),
                crossing=int((cat == 3).sum()), low_snr=int((cat == 4).sum()),
                median_timing_sd_ms=float(np.nanmedian(sd_map)), arrival_rmse_ms=float(np.sqrt(np.nanmean((est - arrival) ** 2))),
                p_abs_error_median=float(np.nanmedian(np.abs(p_est - p_true_map))))
    pd.DataFrame([summ]).to_csv(RES / "brain_map_summary.csv", index=False)

    plt = style(10)
    from matplotlib.colors import ListedColormap
    ext = (x[0] - VOX / 2, x[-1] + VOX / 2, y[0] - VOX / 2, y[-1] + VOX / 2)
    fig, axs = plt.subplots(2, 3, figsize=(12, 8.2)); fig.subplots_adjust(wspace=0.25, hspace=0.42)
    bg = np.where(brain, np.where(ventr, 0.75, 0.88), 1.0)
    def base(ax, title):
        ax.imshow(bg, extent=ext, origin="lower", cmap="gray", vmin=0, vmax=1); ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
    ax = axs[0, 0]; base(ax, "a  Synthetic bundles (coronal, $B_0$ vertical)")
    cols5 = ["#0072B2", "#D55E00", "#CC79A7", "#009E73", "#E69F00"]
    for i, P in enumerate(pts_all):
        ax.plot(P[:, 0], P[:, 1], color=cols5[i], lw=2.5, label=f"{BUNDLES[i][0]} ({BUNDLES[i][2]:.0f} m/s)")
        ax.plot(*P[0], "o", color=cols5[i], ms=5)
    ax.annotate("", xy=(-62, 58), xytext=(-62, 38), arrowprops=dict(arrowstyle="-|>", lw=1.2)); ax.text(-58, 48, "$B_0$", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, ncol=1)
    for ax, data, title, cmap, vmin, vmax, lab in [
        (axs[0, 1], arrival, "b  True arrival time", "viridis", 1, 13, "ms"),
        (axs[0, 2], est, f"c  MRI estimate ({N_REP} repeats)", "viridis", 1, 13, "ms"),
        (axs[1, 0], sd_map, "d  Timing SD (Cramer-Rao)", "magma_r", 0, SD_LIMIT, "ms"),
        (axs[1, 1], p_est, f"e  Response probability (MLE, {K_TRIALS} trials)", "cividis", 0, 1, "")]:
        base(ax, title); im = ax.imshow(np.ma.masked_invalid(data), extent=ext, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label(lab)
    ax = axs[1, 2]; base(ax, "f  What the map can report")
    cmap_c = ListedColormap(["#4C9F70", "#B0B0B0", "#E07A5F", "#F2CC8F"])
    cm = np.ma.masked_where(cat == 0, cat - 1)
    ax.imshow(cm, extent=ext, origin="lower", cmap=cmap_c, vmin=-0.5, vmax=3.5, interpolation="nearest")
    for c_, lab in zip(cmap_c.colors, ["timing measured", "parallel to $B_0$ (no projection)", "crossing bundles", r"timing SD $>$ 0.5 ms"]):
        ax.plot([], [], "s", color=c_, ms=8, label=lab)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, ncol=2)
    fig.suptitle("Emulated regional MRI mapping of axonal propagation (synthetic slice; not measured data)", x=0.02, ha="left", fontsize=12)
    fig.savefig(FIG / "brain_map.png"); plt.close(fig)
    print("brain map done;", summ)


if __name__ == "__main__":
    main()
