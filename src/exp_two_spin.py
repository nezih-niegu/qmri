"""Qiskit experiment 1: two-spin singlet vs separable mixture under differential detuning.

Outputs
  results/two_spin_witness_timecourse.csv   correlators and singlet overlap F_S per time, state and frame
  results/two_spin_certification_horizon.csv  time until the 95% lower bound on F_S falls to 1/2, vs shots
  results/ramsey_phase_sd.csv                single-spin phase-readout SD vs shots
  figures/qiskit_two_spin.png
"""
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Kraus
from qiskit_aer import AerSimulator
from common import RES, FIG, T2, DETUNING_HZ, SEED, AMP_MRAD, COL, style

SIM = AerSimulator(method="density_matrix")
_seed = itertools.count(1000)
SHOTS = 2000


def pd_kraus(lam):
    return Kraus([np.diag([1, np.sqrt(1 - lam)]), np.diag([0, np.sqrt(lam)])])


def build(state, t, corot, basis, t2=T2, save_probs=False):
    th = 2 * np.pi * DETUNING_HZ * t
    qc = QuantumCircuit(2)
    if state == "singlet":
        qc.h(0); qc.cx(0, 1); qc.x(1); qc.z(0)
    elif state == "01":
        qc.x(0)
    elif state == "10":
        qc.x(1)
    qc.rz(th, 0)                                   # U = exp(-i theta Z/2) on spin 1
    if t2 is not None and t > 0:
        lam = 1 - np.exp(-2 * t / t2)              # coherence factor exp(-t/T2) per spin
        for q in (0, 1):
            qc.append(pd_kraus(lam), [q])
    if corot:
        qc.rz(-th, 0)                              # calibrated co-rotating analysis basis
    if basis == "XX":
        qc.h([0, 1])
    elif basis == "YY":
        qc.sdg([0, 1]); qc.h([0, 1])
    if save_probs:
        qc.save_probabilities_dict()
    else:
        qc.measure_all()
    return qc


def counts(circs, shots):
    res = SIM.run(transpile(circs, SIM), shots=shots, seed_simulator=next(_seed)).result()
    return [res.get_counts(i) for i in range(len(circs))]


def corr(cnt, local=False):
    n = sum(cnt.values()); s = 0
    for bits, c in cnt.items():
        b = bits.replace(" ", "")[-2:]
        s += ((-1) ** int(b[-1]) if local else (-1) ** b.count("1")) * c
    return s / n


def measure(state, t, corot, shots, t2):
    out = {}
    for B in ("XX", "YY", "ZZ"):
        if state == "mixture":
            c1, c2 = counts([build("01", t, corot, B, t2), build("10", t, corot, B, t2)], shots // 2)
            cnt = {k: c1.get(k, 0) + c2.get(k, 0) for k in set(c1) | set(c2)}
        else:
            cnt = counts([build(state, t, corot, B, t2)], shots)[0]
        out[B] = corr(cnt)
        if B == "XX":
            out["X1"] = corr(cnt, local=True)
    F = (1 - out["XX"] - out["YY"] - out["ZZ"]) / 4
    se = np.sqrt(sum((1 - out[B] ** 2) / shots for B in ("XX", "YY", "ZZ"))) / 4
    return out, F, se


def wilson_free_horizon(N):
    c = brentq(lambda c: c / 2 - 1.645 * np.sqrt(2 * (1 - c ** 2) / N) / 4, 1e-12, 1)
    return -T2 / 2 * np.log(c)


def main():
    rows = []
    for t in np.arange(0, 0.1601, 0.004):
        for state, corot, t2 in [("singlet", False, None), ("mixture", False, None), ("singlet", False, T2),
                                 ("singlet", True, T2), ("mixture", True, T2)]:
            o, F, se = measure(state, t, corot, SHOTS, t2)
            rows.append(dict(t_ms=t * 1e3, state=state, frame="co-rotating" if corot else "lab",
                             T2_ms=t2 * 1e3 if t2 else np.inf, XX=o["XX"], YY=o["YY"], ZZ=o["ZZ"], X1=o["X1"],
                             F=F, se=se, F_lower95=F - 1.645 * se))
    df = pd.DataFrame(rows); df.to_csv(RES / "two_spin_witness_timecourse.csv", index=False)

    # certification horizon: exact Aer distributions, then repeated finite-shot experiments
    tg = np.arange(0, 0.3001, 0.003); sign = np.array([1, -1, -1, 1])
    circs = [build("singlet", t, True, B, T2, save_probs=True) for t in tg for B in ("XX", "YY", "ZZ")]
    res = SIM.run(transpile(circs, SIM)).result()
    probs = np.zeros((len(tg), 3, 4))
    for i in range(len(tg)):
        for j in range(3):
            for k, v in res.data(3 * i + j)["probabilities"].items():
                probs[i, j, int(k, 16) if isinstance(k, str) else int(k)] = v
    probs = np.clip(probs, 0, None); probs /= probs.sum(-1, keepdims=True)
    rng = np.random.default_rng(SEED); hz = []
    for N in (100, 300, 1000, 3000, 10000, 30000, 100000):
        pc = []
        for i in range(len(tg)):
            E = np.zeros((2000, 3)); V = np.zeros((2000, 3))
            for j in range(3):
                e = (rng.multinomial(N, probs[i, j], size=2000) * sign).sum(1) / N
                E[:, j] = e; V[:, j] = (1 - e ** 2) / N
            pc.append((((1 - E.sum(1)) / 4 - 1.645 * np.sqrt(V.sum(1)) / 4) > 0.5).mean())
        idx = np.where(np.array(pc) < 0.5)[0]
        hz.append(dict(shots_per_basis=N, horizon_sim_ms=tg[idx[0]] * 1e3, horizon_analytic_ms=wilson_free_horizon(N) * 1e3))
    hzdf = pd.DataFrame(hz); hzdf.to_csv(RES / "two_spin_certification_horizon.csv", index=False)

    # single-spin Ramsey readout: H - Rz(phi) - Sdg - H
    phi0 = 0.05
    qc = QuantumCircuit(1); qc.h(0); qc.rz(phi0, 0); qc.sdg(0); qc.h(0); qc.save_probabilities_dict()
    d = SIM.run(transpile(qc, SIM)).result().data(0)["probabilities"]; p0 = d.get(0, d.get("0x0"))
    Nr = np.unique(np.round(np.logspace(2, 6, 9)).astype(int)); rr = np.random.default_rng(SEED + 1)
    sds = [np.arcsin(np.clip(2 * rr.binomial(N, p0, 3000) / N - 1, -1, 1)).std() for N in Nr]
    pd.DataFrame(dict(readouts=Nr, phase_sd_rad=sds)).to_csv(RES / "ramsey_phase_sd.csv", index=False)
    n_snr1 = (1 / (AMP_MRAD * 1e-3)) ** 2

    plt = style(10)
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.4)); fig.subplots_adjust(hspace=0.5, wspace=0.3)
    tt = np.linspace(0, 160, 800); th = 2 * np.pi * DETUNING_HZ * tt / 1e3; c = np.exp(-2 * tt / 1e3 / T2)
    s = df[(df.state == "singlet") & (df.frame == "lab") & np.isinf(df.T2_ms)]
    m = df[(df.state == "mixture") & (df.frame == "lab")]
    ax = axs[0, 0]; ax.plot(tt, -np.cos(th), color=COL["singlet"], lw=0.8)
    ax.plot(s.t_ms, s.XX, "o", ms=3, color=COL["singlet"], label=r"singlet $\langle XX\rangle$")
    ax.plot(m.t_ms, m.XX, "s", ms=3, color=COL["mixture"], label=r"mixture $\langle XX\rangle$")
    ax.plot(s.t_ms, s.X1, "^", ms=3, color=COL["local"], label=r"local $\langle XI\rangle$")
    ax.set(xlabel="Time (ms)", ylabel="Expectation", title="a  Sampled correlations (2000 shots)"); ax.legend(fontsize=8, frameon=False)
    ax = axs[0, 1]; ax.axhspan(0, 0.5, color="0.92")
    for st, fr, col, mf in [("singlet", "co-rotating", COL["singlet"], None), ("singlet", "lab", COL["singlet"], "white"), ("mixture", "co-rotating", COL["mixture"], None)]:
        d_ = df[(df.state == st) & (df.frame == fr) & (df.T2_ms == T2 * 1e3)]
        ax.errorbar(d_.t_ms, d_.F, yerr=d_.se, fmt="o", ms=3, color=col, mfc=mf or col, label=f"{st}, {fr}")
    ax.plot(tt, (1 + c) / 2, color=COL["singlet"], lw=0.8); ax.plot(tt, (1 + c * np.cos(th)) / 2, color=COL["singlet"], lw=0.8, ls=":")
    ax.set(xlabel="Time (ms)", ylabel=r"$F_S$", title=r"b  Witness, $T_2$ = 70 ms"); ax.legend(fontsize=8, frameon=False)
    ax = axs[1, 0]; Nl = np.logspace(2, 5, 60)
    ax.semilogx(Nl, [wilson_free_horizon(n) * 1e3 for n in Nl], color="0.3"); ax.plot(hzdf.shots_per_basis, hzdf.horizon_sim_ms, "o", color=COL["singlet"])
    ax.set(xlabel="Shots per basis", ylabel="Certification horizon (ms)", title="c  Entanglement certifiable until")
    ax = axs[1, 1]; NN = np.logspace(2, 11, 50)
    ax.loglog(NN, 1 / np.sqrt(NN), "--", color="0.3"); ax.loglog(Nr, sds, "o", color=COL["A"])
    ax.axhline(AMP_MRAD * 1e-3, color=COL["B"]); ax.axvline(n_snr1, color="0.5", ls=":")
    ax.set(xlabel="Single-spin readouts", ylabel="Phase SD (rad)", title="d  Projection-noise limit")
    fig.savefig(FIG / "qiskit_two_spin.png"); plt.close(fig)
    print("two-spin done; horizons (ms):", dict(zip(hzdf.shots_per_basis, hzdf.horizon_sim_ms.round(1))), "N for SNR 1:", f"{n_snr1:.3g}")


if __name__ == "__main__":
    main()
