# PhysioMamba-MoE

**Physiology-guided state-space fusion for cross-cohort, cross-configuration wearable metabolic rate estimation**

Official PyTorch implementation, custom CUDA Kalman-gate scan kernel, evaluation split manifest, and paired perturbation replay toolkit for **PhysioMamba-MoE**.

---

## Overview

**PhysioMamba-MoE** causally estimates trailing 60-s gross metabolic power together with underlying oxygen uptake ($\dot{V}\mathrm{O}_2$) and carbon dioxide production ($\dot{V}\mathrm{CO}_2$) every 5 s from up to 6 min of heterogeneous wearable cardiac and multi-site inertial histories (`chest`, `thigh`, `wrist`, `ankle`) without local target-cohort calibration.

Key components:
1. **Dual-stream multiscale Mamba-2 encoders** (`models/physiomamba_moe.py`): Six selective state-space duality heads partitioned across three bounded physiological time-constant bands—fast (5–30 s), intermediate (30–150 s), and slow (150–480 s)—paired with a coherence-gated Kalman HR filter (`models/hr_scan_kernel.cu`) and an $SO(3)$-invariant inertial waveform encoder with masked site attention.
2. **Availability-aware four-expert Weir MoE** (`models/physiomamba_moe.py`): Hard coverage-gated routing across four specialized experts—cardiac unimodal (`E0`), motion unimodal (`E1`), joint + auxiliary (`E2`), and decoupled joint (`E3`)—where each expert outputs basal-metabolic-rate-anchored $\dot{V}\mathrm{O}_2$ and bounded $\mathrm{RER} \in [0.68, 1.30]$ aggregated via the non-protein Weir equation.
3. **Weir-consistent gated physiological residual & adaptive modality masking** (`models/residual_and_masking.py`): Jointly rescales $(\dot{V}\mathrm{O}_2, \dot{V}\mathrm{CO}_2, \hat{P})$ under sparse-motion or chest-only sensing while provably preserving both the Weir algebraic identity and exact RER invariance.

---

## Benchmark Summary (Verified Paper Results)

| Evaluation Protocol | Metric | Strongest External Baseline | **PhysioMamba-MoE** |
| :--- | :--- | :---: | :---: |
| Zero-shot LODO transfer (8 cohorts, $n=883$) | Participant-weighted MAE | 137.8 W (TimeXer) | **123.5 W** (-10.4%) |
| Zero-shot LODO transfer (8 cohorts, $n=883$) | Cohort-weighted macro MAE | 123.8 W (TimeXer) | **97.6 W** (-21.1%) |
| Joint 5-fold cross-validation ($n=863$) | Participant-weighted MAE | 85.8 W (VanillaMamba2) | **83.7 W** |
| Matched dual-stream fusion ($n=185$) | Dual-stream MAE | 135.7 W (TimeXer) | **100.0 W** |
| Eight stream-interruption scenarios ($n=185$) | Mean post-interruption MAE | 157.4 W (S-Mamba) | **130.7 W** |
| Multisite-to-single-site retention ($n=40$) | Default / Random / Worst 1-site | 147.0 / 197.3 / 207.2 W | **78.6 / 80.6 / 93.0 W** |
| Frozen external holdout: OpenMetabolics ($n=28$) | Outdoor MAE vs. smartwatch | 131.4 W (Smartwatch) | **56.4 W** (-57.1%) |
| Frozen external holdout: CATSE3 official ($n=20$) | Steady-state MAE / MAPE | 45.1 W / 10.9% | **34.6 W / 8.1%** |

---

## Repository Structure

```text
PhysioMamba-MoE/
├── config.py                         # Physical constants, sensor topology, env-configurable paths
├── models/
│   ├── physiomamba_moe.py            # Dual-stream multiscale Mamba-2 + 4-expert Weir MoE
│   ├── residual_and_masking.py       # Gated physiological residual + adaptive modality masking
│   ├── hr_scan_kernel.cu             # Custom warp-level CUDA kernel for causal Kalman HR gate
│   ├── kalman_scan_cuda.py           # PyTorch autograd wrapper with analytic reverse scan
│   ├── cuda_kernel_runtime.py        # Dynamic NVRTC compiler & CUDA launcher
│   ├── streaming.py                  # Causal 5-s rolling inference wrapper
│   ├── dataset_gpu.py                # GPU multimodal window store
│   ├── baselines_deep.py             # Causal deep baselines
│   ├── baselines_tabular.py          # Physiological & GBDT baselines
│   └── modern_baselines.py           # Modern time-series architectures (TimeXer, S-Mamba, etc.)
├── data_pipeline/
│   ├── gas_target.py                 # Breath-by-breath VO2/VCO2/Weir target construction
│   ├── kinematics.py                 # SO(3)-invariant inertial spectral & waveform features
│   ├── make_splits.py                # Participant-disjoint LODO, joint CV, and LOAO splits
│   └── verify_zero_leakage.py        # Automated zero-leakage partition verifier
├── training/
│   ├── trainer_core.py               # Multi-task physiological supervision & SSL objectives
│   └── train_physiomamba.py          # Reproducible LODO / Joint CV training entrypoint
├── evaluation/
│   ├── metrics_bootstrap.py          # Paired participant bootstrap (10,000 resamples)
│   ├── perturbations.py              # Sensor-configuration & signal-interruption replay protocol
│   └── gas_and_uncertainty.py        # VO2/VCO2/RER, Weir invariant, and 90% PI / CRPS evaluation
├── splits/
│   └── master_splits.json            # Anonymous participant-level split manifest (LODO, Joint CV, LOAO)
└── tests/
    ├── test_smoke_model.py           # Architecture, Weir/RER invariant, & hard-routing verification
    ├── test_kalman_scan.py           # Custom CUDA kernel vs. PyTorch reference equivalence test
    └── test_streaming.py             # Causal rolling-window streaming invariance test
```

---

## Installation & Quick Verification

```bash
pip install -r requirements.txt

# 1. Verify architecture, Weir/RER invariants, hard routing fallback, and gradient flow
python tests/test_smoke_model.py

# 2. Verify causal 5-s streaming invariance
python tests/test_streaming.py

# 3. Verify custom CUDA Kalman HR scan kernel (requires CUDA GPU + NVRTC)
python tests/test_kalman_scan.py
```

---

## Data Access & Training

Public calorimetry and wearable datasets used in this study are listed in Table 1 of the manuscript and are governed by their respective repository access policies (PhysioNet, 4TU.ResearchData, Zenodo, and institutional repositories). Raw participant recordings are not redistributed in this repository.

Once datasets are downloaded and cached under `PHYSIOMAMBA_DATA_ROOT`, training a LODO or Joint CV fold runs via:

```bash
export PHYSIOMAMBA_DATA_ROOT=/path/to/data
python training/train_physiomamba.py --task lodo --fold agh --seed 20261204
```

---

## License

Released under the MIT License (see `LICENSE`).
