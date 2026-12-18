import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

import src.utils as utils
from src.test_soundbubble_match_simulator import (
     
    read_sample,
    Metrics,
)

C_SOUND = 343.0
F_ALIAS = 700.0
SR = 24000
N_FFT = 384
HOP = 192

def compute_oracle_delta_tau(traj_path):
    d = np.load(traj_path)
    mic_pos = d['mic_positions_m']        # (T_f, 8, 3)
    spk_pos = d['speaker_positions_m']    # (T_f, 4, 3)
    inside = d['inside']                  # (T_f, 4)
    # Pick primary inside speaker (most frames inside)
    spk_idx = int(np.argmax(inside.sum(axis=0)))
    if inside[:, spk_idx].sum() == 0:
        return None, False
    p_s = spk_pos[:, spk_idx, :]          # (T_f, 3)
    p_m0 = mic_pos[:, 0, :]
    p_m7 = mic_pos[:, 7, :]
    d0 = np.linalg.norm(p_s - p_m0, axis=-1)
    d7 = np.linalg.norm(p_s - p_m7, axis=-1)
    tau = (d7 - d0) / C_SOUND             # (T_f,)
    # Check pure-motion: |delta_d| <= 0.05m
    dist_xy = d['distance_xy_m'][:, spk_idx]
    is_pure_motion = (np.max(dist_xy) - np.min(dist_xy)) <= 0.05
    delta_tau = tau - tau[0]
    return delta_tau, is_pure_motion

def derotate_mic7(wav_m7, delta_tau, mode='full'):
    # wav_m7: (T,) tensor on cpu
    win = torch.hann_window(N_FFT)
    X = torch.stft(wav_m7, n_fft=N_FFT, hop_length=HOP, window=win, return_complex=True) # (F, T_stft)
    F_bins, T_stft = X.shape
    freqs = torch.linspace(0, SR / 2.0, F_bins) # (F,)
    # Interpolate delta_tau to T_stft frames
    t_orig = np.linspace(0, 1, len(delta_tau))
    t_new = np.linspace(0, 1, T_stft)
    dt_interp = torch.from_numpy(np.interp(t_new, t_orig, delta_tau)).float() # (T_stft,)
    phase = -2.0 * np.pi * freqs[:, None] * dt_interp[None, :] # (F, T_stft)
    if mode == 'hf':
        phase = phase * (freqs[:, None] > F_ALIAS).float()
    elif mode == 'lf':
        phase = phase * (freqs[:, None] <= F_ALIAS).float()
    X_derot = X * torch.exp(1j * phase)
    wav_out = torch.istft(X_derot, n_fft=N_FFT, hop_length=HOP, window=win, length=wav_m7.shape[0])
    return wav_out

def main():
    sb_root = Path('/work/zhanghc/swm/Sound_Bubble')
    run_dir = sb_root / 'runs/syn_aperture/F0_4'
    test_dir = sb_root / 'aaa_simulated_data/paired_e0/dynamic/test'
    device = torch.device('cuda:0')

    ckpt_path = run_dir / 'checkpoints/best.pt'
    if not ckpt_path.exists():
        ckpt_path = run_dir / 'checkpoints/last.pt'
    model = utils.load_torch_pretrained(str(run_dir)).model.to(device)
    model.eval()

    sisdr = Metrics('si_sdr')
    folders = sorted([p for p in test_dir.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))

    results = {k: [] for k in ['A_none', 'B_full', 'C_hf', 'D_lf']}
    pure_results = {k: [] for k in ['A_none', 'B_full', 'C_hf', 'D_lf']}

    for idx, sdir in enumerate(folders[:250]):
        dt, is_pm = compute_oracle_delta_tau(sdir / 'trajectory.npz')
        if dt is None:
            continue
        mix, _ = sf.read(sdir / 'mixture.wav', dtype='float32') # (T, 8)
        m0 = torch.from_numpy(mix[:, 0])
        m7 = torch.from_numpy(mix[:, 7])
        gt_path = sdir / 'mic00_voice00.wav'
        # Sum all inside voices as target gt
        d = np.load(sdir / 'trajectory.npz')
        inside_any = d['inside'].any(axis=0)
        gt = np.zeros_like(mix[:, 0])
        for v_i, ins in enumerate(inside_any):
            if ins:
                v_wav, _ = sf.read(sdir / f'mic00_voice{v_i:02d}.wav', dtype='float32')
                gt += v_wav
        gt_t = torch.from_numpy(gt).to(device)
        m0_t = m0.to(device)
         

        for mode_key, mode_arg in [('A_none', None), ('B_full', 'full'), ('C_hf', 'hf'), ('D_lf', 'lf')]:
            m7_mod = m7 if mode_arg is None else derotate_mic7(m7, dt, mode=mode_arg)
            inp = torch.stack([m0, m7_mod], dim=0).unsqueeze(0).to(device) # (1, 2, T)
            with torch.no_grad():
                out = model({"mixture": inp}); est = (out["output"] if isinstance(out, dict) and "output" in out else out)[0, 0] # (T,)
            delta = sisdr(est.unsqueeze(0), gt_t.unsqueeze(0), m0_t.unsqueeze(0)).item()
             
            results[mode_key].append(delta)
            if is_pm:
                pure_results[mode_key].append(delta)

    print(f'Evaluated {len(results["A_none"])} samples ({len(pure_results["A_none"])} pure-motion):')
    for k in ['A_none', 'B_full', 'C_hf', 'D_lf']:
        arr = np.array(results[k])
        parr = np.array(pure_results[k])
        print(f'{k:8s} | All mean={arr.mean():.3f} med={np.median(arr):.3f} | PureMotion mean={parr.mean():.3f} med={np.median(parr):.3f}')

if __name__ == '__main__':
    main()
