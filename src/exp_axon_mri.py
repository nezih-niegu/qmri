"""Two-site axon -> MRI phase measurement: averaged noisy phase traces and delay fit.

Outputs
  results/axon_mri_traces.csv   time, true and measured phase at sites A and B
  results/axon_mri_fit.json     fitted arrival times, delay, SE, Cramer-Rao bound, velocity
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from common import RES, TAU_A, TAU_B, DWELL, SEED, AMP_MRAD, phase_mrad, timing_sd_pair

N_REP, SPHI = 1000, 0.10      # repeats averaged per region; per-sample phase noise (mrad)


def main():
    t = np.arange(-1e-3, 9e-3 + 1e-12, DWELL)
    rng = np.random.default_rng(SEED)
    sd = SPHI / np.sqrt(N_REP)
    meas = {k: phase_mrad(t, tau) + rng.normal(0, sd, t.size) for k, tau in (("A", TAU_A), ("B", TAU_B))}
    model = lambda tt, tau, amp: phase_mrad(tt, tau, amp)
    fits = {}
    for k, tau in (("A", TAU_A), ("B", TAU_B)):
        p, cov = curve_fit(model, t, meas[k], p0=[tau + 0.3e-3, AMP_MRAD * 0.8], sigma=np.full(t.size, sd), absolute_sigma=True)
        fits[k] = (p, np.sqrt(np.diag(cov)))
    delay = fits["B"][0][0] - fits["A"][0][0]; se = np.hypot(fits["A"][1][0], fits["B"][1][0])
    out = dict(n_repeats=N_REP, phase_noise_mrad=SPHI, tauA_ms=fits["A"][0][0] * 1e3, tauB_ms=fits["B"][0][0] * 1e3,
               delay_ms=delay * 1e3, delay_se_ms=se * 1e3, cramer_rao_ms=timing_sd_pair(SPHI, N_REP) * 1e3,
               velocity_m_s=0.04 / delay, amp_mrad=AMP_MRAD,
               fitA=list(fits["A"][0]), fitB=list(fits["B"][0]))
    (RES / "axon_mri_fit.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(dict(t_ms=t * 1e3, true_A=phase_mrad(t, TAU_A), true_B=phase_mrad(t, TAU_B),
                      meas_A=meas["A"], meas_B=meas["B"])).to_csv(RES / "axon_mri_traces.csv", index=False)
    print(f"axon/MRI done; delay {out['delay_ms']:.3f} +/- {out['delay_se_ms']:.3f} ms (CR {out['cramer_rao_ms']:.3f}); {out['velocity_m_s']:.1f} m/s")


if __name__ == "__main__":
    main()
