"""Shared constants, signal model and plotting style for the QMRI visual-abstract repository."""
import pathlib
import numpy as np
from scipy.special import erf

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
VID = ROOT / "video"
for _d in (RES, FIG, VID):
    _d.mkdir(exist_ok=True)

# physical model (values from the manuscript)
GAMMA = 2 * np.pi * 42.577478e6      # proton gyromagnetic ratio, rad s^-1 T^-1
B_PEAK = 0.10e-9                     # peak axonal field along B0, T
SIG_G = 0.45e-3                      # temporal SD of the Gaussian field pulse, s
TAU_A, TAU_B = 3e-3, 5e-3            # arrival at sites A and B, s (4 cm apart -> 20 m/s)
DWELL = 50e-6                        # ADC dwell, s
T2 = 0.070                           # transverse relaxation, s (illustrative)
DETUNING_HZ = 12.0                   # relative / offset detuning, Hz
SEED = 71
AMP_MRAD = GAMMA * B_PEAK * SIG_G * np.sqrt(2 * np.pi) * 1e3   # asymptotic phase, mrad (~0.030)


def field(t, tau, amp=B_PEAK):
    """Gaussian field template along B0 (T)."""
    return amp * np.exp(-(t - tau) ** 2 / (2 * SIG_G ** 2))


def phase_mrad(t, tau, amp_mrad=AMP_MRAD):
    """Accumulated proton phase (mrad) for the Gaussian pulse, integrated from before the trigger."""
    return amp_mrad * 0.5 * (1 + erf((t - tau) / (np.sqrt(2) * SIG_G)))


def timing_sd_pair(sphi_mrad, n_rep=1, b=B_PEAK):
    """Cramer-Rao bound on the A-B delay SD (s), equation 8 of the manuscript."""
    return np.sqrt(2) * sphi_mrad * 1e-3 / (GAMMA * b * np.sqrt(n_rep * np.sqrt(np.pi) * SIG_G / DWELL))


COL = dict(A="#0072B2", B="#D55E00", singlet="#7B3294", mixture="#009E73", local="#7F7F7F",
           response="#E69F00", none="#9E9E9E")
NCOL = {1: "#BFA3D6", 2: "#9466BA", 4: "#7B3294", 8: "#3D1150"}
MYELIN, AXON, CELL = "#DCE6F0", "0.25", "#F4EFE6"


def style(size=13):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                         "font.size": size, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.formatter.use_mathtext": True, "savefig.dpi": 200, "savefig.bbox": "tight"})
    return plt
