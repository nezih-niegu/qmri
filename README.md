# Phase-resolved MR sensing of axonal propagation — visual abstract and Qiskit experiments

Companion repository to the manuscript *Phase-resolved magnetic resonance sensing of axonal propagation:
adaptive acquisition and limits of entanglement inference* (Nezih Nieto Gutierrez).

Everything here is **simulated or synthetic**. No MRI, electrophysiology or animal data were acquired.

![Visual abstract still](video/still_3.png)

`video/visual_abstract.mp4` (about 73 s, 1400 x 800) strings together six segments rendered from the
results in this repository:

| # | Segment | Built from |
|---|---------|------------|
| 1 | Spin physics: RF nutation (lab and rotating frame), free precession, dephasing | Bloch equations (analytic, checked against ODE integration) |
| 2 | Axon to MRI phase: action potential, field at two MR regions, averaged phase, delay fit | `exp_axon_mri.py` |
| 3 | N entangled spins (GHZ, N = 1, 2, 4, 8): preparation, precession, coherence, timing gain | `exp_ghz.py` (Qiskit Aer) |
| 4 | Per-terminal release over repeated spikes: independent release vs hypothetical exclusive choice | `exp_terminals.py` |
| 5 | Emulated brain map: arrival-time wavefront and response-probability map in a synthetic slice | `brain_map.py` |
| 6 | Key numbers | all `results/` files |

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # ffmpeg must be on PATH for the video
./run_all.sh                             # about 10-12 min; the video is most of it
```

To re-render only some video segments after a change: `PYTHONPATH=src python src/visual_abstract.py 05_brain 06_close`.

`run_all.sh` sets `PYTHONPATH=src` and runs, in order: `exp_two_spin.py`, `exp_ghz.py`,
`exp_axon_mri.py`, `exp_terminals.py`, `brain_map.py`, `visual_abstract.py`. All random draws use seed 71.

## Qiskit experiments

**`exp_two_spin.py`** — two-qubit circuits (Qiskit 2.6, Aer density-matrix simulator).
Singlet `H, CX, X, Z` or the equal mixture of |01> and |10>; differential rotation `Rz(2*pi*12 Hz*t)` on
spin 1; phase-damping Kraus channels for T2 = 70 ms; readout of XX, YY, ZZ with 2000 shots per basis.

* Local readout is zero for both states; only the joint correlation separates them.
* The singlet witness F_S > 1/2 is certified only in a basis that co-rotates with the known detuning.
* Certification horizon (95% one-sided bound) vs shots per basis: 75 ms (100), 117 ms (1k), 156 ms (10k), 198 ms (100k).
* Single-spin Ramsey readout reaches SD = 1/sqrt(N); resolving the modelled 0.030 mrad phase needs about 1.1e9 readouts.

![two-spin](figures/qiskit_two_spin.png)

**`exp_ghz.py`** — N-qubit GHZ probes (encode, phase on every spin, dephase, decode, interferometric readout).

* Fringes oscillate N times faster (max deviation from (1 + cos N phi)/2: 1e-15).
* Phase SD x sqrt(M) = 0.998, 0.491, 0.245, 0.121 for N = 1, 2, 4, 8 (Heisenberg 1/N).
* Coherence decays as exp(-N t / T2), so the timing gain over N independent spins peaks at N = 6
  (information x2.55) for T2 = 70 ms, N = 2-3 for 30 ms, and vanishes for 10 ms.

![ghz](figures/qiskit_ghz.png)

## Classical models

* **`exp_axon_mri.py`** — two-site Gaussian field (0.10 nT, SD 0.45 ms, 3 and 5 ms), 1000 averaged repeats at
  0.10 mrad per-sample phase noise: delay 2.04 +/- 0.04 ms (Cramer-Rao 0.042 ms), 19.6 m/s.
* **`exp_terminals.py`** — three terminals, release probabilities 0.70 / 0.40 / 0.20 (illustrative), 400 spikes.
  Independent release gives about 38% of spikes with two or more releasing terminals; an exclusive-choice
  model gives 0%. Joint statistics, not single-terminal rates, discriminate the models; this needs bouton
  imaging, not regional MRI.
* **`brain_map.py`** — synthetic coronal slice (1.5 mm voxels, B0 vertical) with five bundles
  (callosal, two corticospinal, a U-fibre arc, an oblique tract; 5-50 m/s). Field projection depends on
  fibre orientation and partial-volume asymmetry; timing SD from the Cramer-Rao bound; response probability
  by mixture MLE over 400 trials. 731 of 1884 bundle voxels are identifiable: fibres parallel to B0
  and crossings are blind spots.

![brain map](figures/brain_map.png)

## Limits

These are idealized simulations. Protons in tissue are thermal, nearly unpolarized ensembles; a clinical
scanner cannot prepare them in GHZ states or read N-spin coherence directly. The GHZ results are an upper
bound on what entanglement could add, not a prediction for MRI. The brain map uses an isolated-current field
model without return currents, physiological phase or motion.

## Layout

```
src/        experiment, model and rendering scripts (common.py holds shared constants)
results/    CSV / JSON / NPZ outputs
figures/    PNG figures
video/      visual_abstract.mp4, per-segment videos, stills
```
