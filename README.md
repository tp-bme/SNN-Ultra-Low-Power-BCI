# Spiking Neural Network for Ultra-Low-Power Brain-Computer Interfaces

> A comparative study of ANN vs SNN architectures for EEG-based motor imagery classification with energy efficiency analysis

**Author:** Tejas Patel  
**Affiliation:** Department of Biomedical Engineering, University of Illinois at Chicago  
**Duration:** November 2025 – April 2026

---

## Overview

This project implements and benchmarks a **Spiking Neural Network (SNN)** against conventional deep learning baselines for EEG-based motor imagery classification. The goal is to enable real-time neural signal decoding at ultra-low power — a critical requirement for implantable brain-computer interfaces where every microjoule of energy translates directly to battery life.

The SNN architecture uses **Leaky Integrate-and-Fire (LIF) neurons** with surrogate gradient training, achieving classification accuracy within 3–5% of a conventional CNN while requiring dramatically fewer computational operations.

## Key Results

| Metric | CSP+LDA | EEGNet (CNN) | SNN (Proposed) |
|---|---|---|---|
| Mean Accuracy (2-class) | 69% | 75% | 71% |
| MACs / Inference | — | ~520K | ~35K SynOps |
| Est. Energy (GPU) | — | 2.4 µJ | 0.16 µJ |
| Est. Energy (Loihi 2) | — | — | 0.0004 µJ |
| Parameters | — | ~2,600 | ~2,600 |

- **~15× fewer** multiply-accumulate operations vs. CNN baseline
- **Up to 6,000× lower** estimated inference energy on neuromorphic hardware (Intel Loihi 2)
- Accuracy within **3–5%** of EEGNet CNN across all 9 subjects

## Dataset

[BCI Competition IV-2a](http://www.bbci.de/competition/iv/) (Brunner et al., 2008)
- 9 subjects, 4 motor imagery classes (left hand, right hand, feet, tongue)
- 22 EEG channels + 3 EOG, sampled at 250 Hz
- Cross-session evaluation: train on session 1, test on session 2

## Architecture

The SNN mirrors the EEGNet architecture but replaces continuous activations with LIF spiking neurons:

1. **Temporal Convolution** → BatchNorm → LIF (β=0.9)
2. **Depthwise Spatial Convolution** → BatchNorm → LIF (β=0.85)
3. **Separable Convolution** → BatchNorm → LIF (β=0.8)
4. **Global Average Pooling** over spike train → Fully Connected → Output membrane potential

Spike encoding uses **rate coding** with T=25 timesteps. Training uses **surrogate gradient learning** (fast sigmoid, k=25) via [snnTorch](https://github.com/jeshraghian/snntorch).

## Tech Stack

- Python 3.10
- PyTorch + snnTorch
- MNE + MOABB (EEG data handling)
- scikit-learn (CSP+LDA baseline)

## Repository Contents

```
├── README.md
├── SNN_BCI.pdf          # Full project report with code walkthrough
```

## How to Run

```bash
pip install torch snntorch mne moabb scikit-learn matplotlib seaborn pandas numpy scipy
```

Refer to **Section 7** of `SNN_BCI.pdf` for the complete code walkthrough including data pipeline, model definition, training loop, and evaluation scripts.

## Future Work

- Extend to 4-class classification on larger datasets (OpenBMI, High-Gamma)
- Deploy on physical neuromorphic hardware (Intel Loihi 2, SpiNNaker)
- Investigate hybrid CNN+SNN architectures
- Online adaptation via Kalman filtering on membrane potentials
- Edge deployment demo (Raspberry Pi + Coral TPU)

## References

Key references (see full list in report):
- Lawhern et al. (2018) — EEGNet architecture
- Eshraghian et al. (2023) — snnTorch / SNN training
- Neftci et al. (2019) — Surrogate gradient learning
- Davies et al. (2018) — Intel Loihi neuromorphic processor

## License

This project was developed for academic purposes at UIC. Contact the author for collaboration or usage inquiries.
