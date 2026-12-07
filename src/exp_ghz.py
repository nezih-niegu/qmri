"""Qiskit experiment 2: N-spin GHZ probes of the axonal phase.

Outputs
  results/ghz_fringes.csv          readout fringes P(0) vs phase for N = 1, 2, 4, 8 (exact Aer)
  results/ghz_phase_precision.csv  phase SD x sqrt(M) vs N, no dephasing (Aer distribution + sampling)
  results/ghz_coherence.csv        fringe visibility vs time with T2 dephasing (Aer density matrix)
  results/ghz_timing_gain.csv      timing-information gain over N independent spins (best readout time and full window)
  figures/qiskit_ghz.png
"""
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Kraus
from qiskit_aer import AerSimulator
from common import RES, FIG, T2, SEED, GAMMA, B_PEAK, SIG_G, TAU_A, NCOL, COL, style

SIM = AerSimulator(method="density_matrix")
NS = [1, 2, 4, 8]


def ghz_circ(N, phi, lam=0.0, offset=0.0):
    """encode GHZ -> phase phi on every spin -> optional dephasing -> decode -> interferometric readout of spin 0"""
    qc = QuantumCircuit(N)
    qc.h(0)
    for q in range(1, N):
        qc.cx(0, q)
    for q in range(N):
        qc.rz(phi, q)
    if lam > 0:
        K = Kraus([np.diag([1, np.sqrt(1 - lam)]), np.diag([0, np.sqrt(lam)])])
        for q in range(N):
            qc.append(K, [q])
    for q in reversed(range(1, N)):
        qc.cx(0, q)
    qc.rz(offset, 0); qc.h(0)
    qc.save_probabilities_dict(qubits=[0])
    return qc


def p0(N, phi, lam=0.0, offset=0.0):
    d = SIM.run(transpile(ghz_circ(N, phi, lam, offset), SIM)).result().data(0)["probabilities"]
    return d.get(0, d.get("0x0", 0.0))


def timing_gain(N, T2_, t_rf_end_ms=-3.0, window=False):
    t = np.arange(-1e-3, 9e-3 + 1e-12, 50e-6) if window else np.linspace(-1e-3, 9e-3, 4001)
    g = GAMMA * B_PEAK * np.exp(-(t - TAU_A) ** 2 / (2 * SIG_G ** 2))
    c = np.exp(-(t * 1e3 - t_rf_end_ms) * 1e-3 / T2_)
    I_ghz, I_ind = (N * c ** N * g) ** 2, N * (c * g) ** 2
    return I_ghz.sum() / I_ind.sum() if window else I_ghz.max() / I_ind.max()


def main():
    phis = np.linspace(0, np.pi, 61)
    fr = pd.DataFrame({"phi": phis, **{f"P0_N{N}": [p0(N, p) for p in phis] for N in NS}})
    fr.to_csv(RES / "ghz_fringes.csv", index=False)
    err = max(np.abs(fr[f"P0_N{N}"] - (1 + np.cos(N * phis)) / 2).max() for N in NS)

    rng = np.random.default_rng(SEED); M = 2000; phi0 = 0.01; prec = []
    for N in range(1, 9):
        k = rng.binomial(M, p0(N, phi0, offset=np.pi / 2), 4000)
        prec.append(dict(N=N, phase_sd_times_sqrtM=(-np.arcsin(np.clip(2 * k / M - 1, -1, 1)) / N).std() * np.sqrt(M)))
    prec = pd.DataFrame(prec); prec.to_csv(RES / "ghz_phase_precision.csv", index=False)

    tg = np.linspace(0, 0.08, 41); coh = {"t_ms": tg * 1e3}
    for N in NS:
        coh[f"visibility_N{N}"] = [p0(N, 0.0, 1 - np.exp(-2 * t / T2)) - p0(N, np.pi / N, 1 - np.exp(-2 * t / T2)) for t in tg]
    coh = pd.DataFrame(coh); coh.to_csv(RES / "ghz_coherence.csv", index=False)

    Nr = np.arange(1, 21)
    gain = pd.DataFrame({"N": Nr, **{f"gain_best_readout_T2_{int(T*1e3)}ms": [timing_gain(n, T) for n in Nr] for T in (0.070, 0.030, 0.010)},
                         "gain_full_window_T2_70ms": [timing_gain(n, 0.070, window=True) for n in Nr]})
    gain.to_csv(RES / "ghz_timing_gain.csv", index=False)

    plt = style(10)
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.4)); fig.subplots_adjust(hspace=0.5, wspace=0.3)
    ax = axs[0, 0]
    for N in NS:
        ax.plot(phis, fr[f"P0_N{N}"], color=NCOL[N], lw=1.8, label=f"N={N}")
    ax.set(xlabel=r"Phase per spin $\varphi$ (rad)", ylabel="P(0)", title="a  GHZ fringes oscillate N times faster"); ax.legend(fontsize=8, frameon=False)
    ax = axs[0, 1]; n = np.arange(1, 9)
    ax.loglog(n, 1 / np.sqrt(n), "--", color="0.5", label=r"N independent, $1/\sqrt{N}$"); ax.loglog(n, 1 / n, color="0.2", label=r"$1/N$")
    ax.plot(prec.N, prec.phase_sd_times_sqrtM, "o", color=COL["singlet"], label="GHZ (Qiskit)")
    ax.set(xlabel="N", ylabel=r"Phase SD $\times\sqrt{M}$", title="b  Heisenberg scaling, no dephasing"); ax.legend(fontsize=8, frameon=False)
    ax = axs[1, 0]
    for N in NS:
        ax.plot(coh.t_ms, coh[f"visibility_N{N}"], color=NCOL[N], lw=1.8, label=f"N={N}")
        ax.plot(coh.t_ms, np.exp(-N * coh.t_ms / 1e3 / T2), color="0.3", lw=0.6, ls=":")
    ax.set(xlabel="Time (ms)", ylabel="Fringe visibility", title=r"c  Coherence decays as $e^{-Nt/T_2}$"); ax.legend(fontsize=8, frameon=False)
    ax = axs[1, 1]
    for T, ls in zip((70, 30, 10), ("-", "--", ":")):
        ax.plot(Nr, gain[f"gain_best_readout_T2_{T}ms"], color="0.2", ls=ls, label=fr"$T_2$ = {T} ms")
    ax.axhline(1, color="0.7", lw=0.8)
    ax.set(xlabel="Spins N", ylabel="Timing information gain", title="d  Optimum N with dephasing"); ax.legend(fontsize=8, frameon=False)
    fig.savefig(FIG / "qiskit_ghz.png"); plt.close(fig)
    print("GHZ done; max fringe error", f"{err:.1e}", "; precision", prec.phase_sd_times_sqrtM.round(3).tolist(),
          "; best N (70 ms, window)", int(gain.N[gain.gain_full_window_T2_70ms.idxmax()]))


if __name__ == "__main__":
    main()
