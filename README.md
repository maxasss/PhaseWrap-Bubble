# Overcoming Aperture-Driven Motion Degradation in Causal Near-Field Sound Bubbles

Official code and pretrained model checkpoint for:

> **Overcoming Aperture-Driven Motion Degradation in Causal Near-Field Sound Bubbles**  
> Weiman Sun (Beijing University of Posts and Telecommunications, `sunwm@bupt.edu.cn`)

*(This package contains only the model/training/evaluation/diagnostic source code, configs, verified evaluation metrics, and the trained `Dyn→Stat (Ours)` checkpoint — datasets and the room acoustics simulator are intentionally excluded.)*

---

## Repository Structure

```text
code/
├── README.md
├── requirements.txt
├── checkpoints/
│   └── dyn_to_stat_24p5cm/              # Trained 24.5 cm Dyn->Stat model (epoch 106 best val-loss)
│       ├── config.json
│       └── checkpoints/best.pt          # 7.3 MB causal 12 ms TF-GridNet weights
├── configs/
│   ├── e1_m0m7_ft_static.json           # Stage-2 dynamic-to-static fine-tuning config (15 ep, lr=2e-4)
│   └── ood_fast_yaw.json                # OOD fast-yaw stress-test specification (0.4 m/s, 45° yaw)
├── results/
│   └── verified_metrics.json            # Full 8-aperture, 24.5 cm 3-seed, Oracle, & OOD metrics ledger
├── scripts/
│   ├── step0_oracle_derotate.py         # Inference-time oracle TDOA phase-derotation diagnostic
│   └── generate_paper_figures.py        # Reproduces all 6 publication vector figures (Figs. 1–6)
└── src/
    ├── train_pt.py                      # PyTorch training & Stage-2 resume entry point
    ├── test_soundbubble_match_simulator.py  # Evaluation script (SI-SDRi, SNRi, PESQ, STOI, Decay)
    ├── utils.py                         # Config & pretrained checkpoint loader
    ├── datasets/syn_aperture_dataset.py # Dual-microphone aperture dataset loader
    ├── hl_modules/distance_based_hl_module.py
    ├── losses/                          # SNR + negative-sample log-power loss (SNRLP)
    ├── metrics/metrics.py               # SI-SDRi, SNRi, PESQ, STOI, Decay
    ├── models/tfgridnet_realtime_clean_optim/
    │   ├── net.py                       # 12 ms causal streaming TF-GridNet wrapper
    │   └── tfgridnet_causal.py          # Causal TF-GridNet backbone (B=6, D=32, H=64)
    └── training/tain_val.py             # Train/validation epoch loops
```

---

## Trained Model Summary (`checkpoints/dyn_to_stat_24p5cm`)

- **Architecture**: 12 ms causal streaming 2-mic TF-GridNet (`B=6, D=32, H=64`, 24 kHz, hop 192, lookahead pad 96, aperture `d = 24.5 cm`).
- **Training Schedule**: Stage-1 converged `Dyn-Only` checkpoint (epoch 97) fine-tuned for 15 epochs (epochs 97–111) on static mixtures at `lr = 2e-4`; best validation-loss checkpoint saved at **epoch 106**.
- **3-Test-Seed Performance (`seed43 / 2027 / 2028`)**:
  - **Static SI-SDRi**: `7.73 ± 0.08 dB` (`+0.68 dB` vs. `Dyn-Only`, matching `Static-Only` `7.75 ± 0.14 dB`)
  - **Dynamic SI-SDRi**: `7.86 ± 0.06 dB` (`+0.32 dB` vs. `Dyn-Only`, `+0.41 dB` vs. `Static-Only`)
  - **Out-of-Bubble Decay**: `38.58 ± 0.64 dB` (Static) / `38.86 ± 1.15 dB` (ID Dynamic) / `34.20 dB` (OOD `0.4 m/s, 45° yaw`)

---

## Quick Start

### 1. Load Pretrained Model for Causal Dual-Mic Inference

```python
import torch
import src.utils as utils

run_dir = "checkpoints/dyn_to_stat_24p5cm"
module = utils.load_torch_pretrained(run_dir).eval()

# Dual-microphone waveform at 24 kHz: shape [B, 2, T] (mic_0 reference, mic_1 spaced by 24.5 cm)
mixture = torch.randn(1, 2, 24000 * 5)
with torch.no_grad():
    out = module.model({"mixture": mixture})
    extracted = out["output"] if isinstance(out, dict) else out  # [B, 1, T]
```

### 2. Stage-2 Dynamic-to-Static Curriculum Fine-Tuning

Update `train_data_args.dataset_dirs[0].path` and `val_data_args.dataset_dirs[0].path` in `configs/e1_m0m7_ft_static.json` to point to your local static Sound Bubble dataset, place your Stage-1 `Dyn-Only` checkpoint as `<run_dir>/checkpoints/last.pt`, and run:

```bash
PYTHONPATH=. WANDB_MODE=disabled python -m src.train_pt \
  --run_dir runs/dyn_to_stat_24p5cm \
  --config configs/e1_m0m7_ft_static.json
```

### 3. Evaluation (SI-SDRi, SNRi, PESQ, STOI, Decay)

```bash
PYTHONPATH=. python -m src.test_soundbubble_match_simulator \
  --run_dir checkpoints/dyn_to_stat_24p5cm \
  --test_dir /path/to/test_split \
  --mic_indices 0 7 \
  --output_dir eval_out
```

### 4. Inference-Time Oracle Derotation Diagnostic

```bash
PYTHONPATH=. python scripts/step0_oracle_derotate.py
```
