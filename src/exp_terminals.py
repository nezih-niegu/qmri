"""Per-terminal release over repeated spikes: standard independent-release model vs a hypothetical
exclusive-choice model (one terminal per spike). Release probabilities are illustrative.

Outputs
  results/terminal_trials.npz      trial-by-terminal release matrices for both models
  results/terminal_summary.csv     estimates with 95% Wilson intervals and joint statistics
"""
import numpy as np
import pandas as pd
from common import RES, SEED

P_IND = np.array([0.70, 0.40, 0.20])
P_EXC = P_IND / P_IND.sum()
N_TRIALS = 400


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def main():
    rng = np.random.default_rng(SEED)
    R_ind = rng.random((N_TRIALS, 3)) < P_IND
    choice = rng.choice(3, size=N_TRIALS, p=P_EXC)
    R_exc = np.zeros((N_TRIALS, 3), bool); R_exc[np.arange(N_TRIALS), choice] = True
    np.savez(RES / "terminal_trials.npz", R_ind=R_ind, R_exc=R_exc, P_IND=P_IND, P_EXC=P_EXC)
    rows = []
    for name, R, truth in (("independent", R_ind, P_IND), ("exclusive_choice", R_exc, P_EXC)):
        joint = np.bincount(R.sum(1), minlength=4) / N_TRIALS
        for j in range(3):
            p, lo, hi = wilson(R[:, j].sum(), N_TRIALS)
            rows.append(dict(model=name, terminal=f"T{j+1}", true_p=truth[j], est_p=p, ci_low=lo, ci_high=hi,
                             frac_0=joint[0], frac_1=joint[1], frac_2=joint[2], frac_3=joint[3]))
    pd.DataFrame(rows).to_csv(RES / "terminal_summary.csv", index=False)
    print("terminals done; independent P(>=2 per spike) =", round(float((R_ind.sum(1) >= 2).mean()), 3),
          "; exclusive =", float((R_exc.sum(1) >= 2).mean()))


if __name__ == "__main__":
    main()
