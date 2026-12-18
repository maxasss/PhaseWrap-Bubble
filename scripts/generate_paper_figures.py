import json
import pathlib
import numpy as np
import soundfile as sf
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.gridspec import GridSpec

import src.utils as utils
from src.test_soundbubble_match_simulator import Metrics

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 8.5,
    'axes.titlesize': 8.8,
    'axes.labelsize': 8.3,
    'xtick.labelsize': 7.6,
    'ytick.labelsize': 7.6,
    'legend.fontsize': 6.8,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.35,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.03,
})

C_BLUE = '#1f5a99'
C_RED = '#c0392b'
C_TEAL = '#16877a'
C_ORANGE = '#d97706'
C_GRAY = '#5c6670'
C_PURPLE = '#6c4ab6'

C_SOUND = 343.0
MIC_OFFSETS_X = (np.arange(8) - 3.5) * 0.035

SB_ROOT = pathlib.Path('/work/zhanghc/swm/Sound_Bubble')
PW_ROOT = pathlib.Path('/work/zhanghc/swm/PhaseWrap_Bubble')
AN_ROOT = PW_ROOT / 'analysis'
FIG_DIR = AN_ROOT / 'figures_8p'
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA = json.loads((AN_ROOT / 'data' / 'verified_metrics.json').read_text())


def get_mic_pos(center, yaw, mic_idx):
    pos = center.copy()
    pos[:, 0] += MIC_OFFSETS_X[mic_idx] * np.cos(yaw)
    pos[:, 1] += MIC_OFFSETS_X[mic_idx] * np.sin(yaw)
    return pos


def compute_ipd_grid(traj_path, mic_a, mic_b, f_max_khz=8.0, n_f=320):
    z = np.load(traj_path)
    t = z['time_s']
    inside = z['inside']
    idx = int(np.where(inside.any(axis=0))[0][0])
    center = z['array_center_m']
    yaw = z['array_yaw_rad_track']
    spk = z['speaker_positions_m'][:, idx, :]
    pa = get_mic_pos(center, yaw, mic_a)
    pb = get_mic_pos(center, yaw, mic_b)
    tau = (np.linalg.norm(spk - pb, axis=-1) - np.linalg.norm(spk - pa, axis=-1)) / C_SOUND
    freqs = np.linspace(0.0, f_max_khz * 1000.0, n_f)
    phase = -2.0 * np.pi * freqs[:, None] * tau[None, :]
    ipd = (phase + np.pi) % (2.0 * np.pi) - np.pi
    return t, freqs / 1000.0, ipd


# Sample 00678 static & dynamic trajectories for Fig 1 & Fig 2
S678_STAT = SB_ROOT / 'aaa_simulated_data/paired_e0/static/test/00678/trajectory.npz'
S678_DYN  = SB_ROOT / 'aaa_simulated_data/paired_e0/dynamic/test/00678/trajectory.npz'


# ------------------------------------------------------------------
# Fig 1: Page-1 1x3 Compact Golden Teaser (~10% shorter so Intro opens on Page 1)
# ------------------------------------------------------------------
def make_fig1():
    t, f, ipd_stat_24 = compute_ipd_grid(S678_STAT, 0, 7)
    _, _, ipd_dyn_24  = compute_ipd_grid(S678_DYN,  0, 7)

    fig = plt.figure(figsize=(7.0, 1.92))
    gs = GridSpec(1, 5, width_ratios=[1.0, 1.0, 0.055, 0.44, 1.38], wspace=0.08)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    cax = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])

    ax0.imshow(ipd_stat_24, aspect='auto', origin='lower',
               extent=[t[0], t[-1], f[0], f[-1]], cmap='twilight', vmin=-np.pi, vmax=np.pi)
    ax0.axhline(0.7, color='white', ls='--', lw=1.0)
    ax0.text(0.18, 1.05, r'$f_{\mathrm{alias}}\approx 0.7$ kHz' + '\n(FLAT over time)',
             color='white', fontsize=6.1, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.20', facecolor='black', alpha=0.62, edgecolor='none'))
    ax0.set_title(r'(a) Static ($d{=}24.5$ cm)', fontsize=8.1)
    ax0.set_xlabel('Time (s)', fontsize=7.9)
    ax0.set_ylabel('Frequency (kHz)', fontsize=7.9)
    ax0.set_yticks([0, 2, 4, 6, 8])

    im1 = ax1.imshow(ipd_dyn_24, aspect='auto', origin='lower',
                     extent=[t[0], t[-1], f[0], f[-1]], cmap='twilight', vmin=-np.pi, vmax=np.pi)
    ax1.axhline(0.7, color='white', ls='--', lw=1.0)
    ax1.text(0.18, 1.05, r'$f_{\mathrm{alias}}\approx 0.7$ kHz' + '\n(oblique $\pm\pi$ wraps)',
             color='white', fontsize=6.1, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.20', facecolor='black', alpha=0.62, edgecolor='none'))
    ax1.set_title(r'(b) Moving ($|\Delta\theta|{=}40.1^\circ$)', fontsize=8.1)
    ax1.set_xlabel('Time (s)', fontsize=7.9)
    plt.setp(ax1.get_yticklabels(), visible=False)

    cb = fig.colorbar(im1, cax=cax, ticks=[-np.pi, 0, np.pi])
    cb.ax.set_yticklabels([r'$-\pi$', '0', r'$+\pi$'], fontsize=6.6)
    cax.set_title('IPD\n(rad)', fontsize=6.2, pad=2.0)

    # Panel (c): Pareto frontier with zero label/arrow collision
    models = DATA['models']
    pts = [
        ('F0_4', 'Static-Only', C_BLUE, 'o', (-2, -13)),
        ('E1_m0m7', 'Dyn-Only', C_ORANGE, 's', (3, -12)),
        ('ft_e1_m0m7_static', 'Dyn→Stat (Ours)', C_TEAL, '*', (-2, 10)),
    ]
    for key, lbl, col, mk, offset in pts:
        st_m = models[key]['static']['sisdri_mean']
        st_s = models[key]['static']['sisdri_std']
        dy_m = models[key]['dynamic']['sisdri_mean']
        dy_s = models[key]['dynamic']['sisdri_std']
        ms = 9.0 if mk == '*' else 5.8
        ax2.errorbar(st_m, dy_m, xerr=st_s, yerr=dy_s, fmt=mk, color=col, ms=ms,
                     capsize=2.0, elinewidth=1.0, label=lbl, zorder=4)
        ax2.annotate(f'({st_m:.2f}, {dy_m:.2f})', (st_m, dy_m), textcoords='offset points',
                     xytext=offset, fontsize=6.1, color=col, fontweight='bold', ha='center',
                     bbox=dict(boxstyle='round,pad=0.06', facecolor='white', alpha=0.80, edgecolor='none'), zorder=5)

    ax2.annotate('', xy=(models['E1_m0m7']['static']['sisdri_mean'] + 0.04, models['E1_m0m7']['dynamic']['sisdri_mean'] - 0.005),
                 xytext=(models['F0_4']['static']['sisdri_mean'] - 0.04, models['F0_4']['dynamic']['sisdri_mean'] + 0.005),
                 arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.1, ls='--'), zorder=3)
    ax2.text(7.37, 7.345, '-0.69 dB static', color=C_RED, fontsize=6.0, ha='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.10', facecolor='white', alpha=0.90, edgecolor='none'), zorder=5)

    ax2.annotate('', xy=(models['ft_e1_m0m7_static']['static']['sisdri_mean'] - 0.035, models['ft_e1_m0m7_static']['dynamic']['sisdri_mean'] - 0.015),
                 xytext=(models['E1_m0m7']['static']['sisdri_mean'] + 0.035, models['E1_m0m7']['dynamic']['sisdri_mean'] + 0.015),
                 arrowprops=dict(arrowstyle='->', color=C_TEAL, lw=1.35), zorder=3)
    ax2.text(7.39, 7.66, '+0.68 Stat\n+0.32 Dyn', color=C_TEAL, fontsize=6.0, ha='center', va='center', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.10', facecolor='white', alpha=0.92, edgecolor='none'), zorder=5)

    ax2.set_xlabel('Static SI-SDRi (dB)', fontsize=7.9)
    ax2.set_ylabel('Dynamic SI-SDRi (dB)', fontsize=7.9, labelpad=2)
    ax2.set_xlim(6.88, 7.98)
    ax2.set_ylim(7.29, 8.20)
    ax2.grid(True, linestyle='--')
    ax2.legend(loc='upper left', frameon=True, framealpha=0.95, edgecolor='#cccccc', fontsize=5.9, handletextpad=0.3)
    ax2.set_title(r'(c) Closing the Gap ($24.5$ cm)', fontsize=8.1)
    fig.savefig(FIG_DIR / 'fig1_teaser_1x3.pdf')
    plt.close(fig)


# ------------------------------------------------------------------
# Fig 2: Consolidated 1x3 Physics Banner (3.5 cm Static/Dynamic + Aliasing Cliff)
# Eliminates 24.5 cm duplication with Fig. 1 and absorbs Table 1
# ------------------------------------------------------------------
def make_fig2():
    t, f, ipd_s_35 = compute_ipd_grid(S678_STAT, 3, 4)
    _, _, ipd_d_35 = compute_ipd_grid(S678_DYN,  3, 4)

    fig = plt.figure(figsize=(7.0, 2.08))
    gs = GridSpec(1, 5, width_ratios=[1.0, 1.0, 0.055, 0.48, 1.46], wspace=0.08)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1], sharey=ax0)
    cax = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])

    ax0.imshow(ipd_s_35, aspect='auto', origin='lower',
               extent=[t[0], t[-1], f[0], f[-1]], cmap='twilight', vmin=-np.pi, vmax=np.pi)
    ax0.axhline(4.9, color='white', ls='--', lw=1.0)
    ax0.text(0.18, 3.65, r'$f_{\mathrm{alias}}\approx 4.9$ kHz' + '\n(smooth, flat)',
             color='white', fontsize=6.1, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.20', facecolor='black', alpha=0.60, edgecolor='none'))
    ax0.set_title(r'(a) Static ($d{=}3.5$ cm)', fontsize=8.1)
    ax0.set_xlabel('Time (s)', fontsize=7.9)
    ax0.set_ylabel('Frequency (kHz)', fontsize=7.9)
    ax0.set_yticks([0, 2, 4, 6, 8])

    im1 = ax1.imshow(ipd_d_35, aspect='auto', origin='lower',
                     extent=[t[0], t[-1], f[0], f[-1]], cmap='twilight', vmin=-np.pi, vmax=np.pi)
    ax1.axhline(4.9, color='white', ls='--', lw=1.0)
    ax1.text(0.18, 3.65, r'$f_{\mathrm{alias}}\approx 4.9$ kHz' + '\n(smooth transition)',
             color='white', fontsize=6.1, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.20', facecolor='black', alpha=0.60, edgecolor='none'))
    ax1.set_title(r'(b) Moving ($d{=}3.5$ cm)', fontsize=8.1)
    ax1.set_xlabel('Time (s)', fontsize=7.9)
    plt.setp(ax1.get_yticklabels(), visible=False)

    cb = fig.colorbar(im1, cax=cax, ticks=[-np.pi, 0, np.pi])
    cb.ax.set_yticklabels([r'$-\pi$', '0', r'$+\pi$'], fontsize=6.6)
    cax.set_title('IPD\n(rad)', fontsize=6.2, pad=2.0)

    # Panel (c): Aliasing Cliff (strictly inside axes borders!)
    phys = DATA['pure_motion_and_physics']['apertures']
    aps = [3.5, 10.5, 17.5, 24.5]
    drifts = [phys[str(a)]['delta_phi_4khz_rad'] for a in aps]
    pm_med = [phys[str(a)]['pure_motion_med_db'] for a in aps]
    f_alias = [phys[str(a)]['f_alias_hz'] / 1000.0 for a in aps]

    ax2.axvspan(14.2, 26.5, color='#fdecea', alpha=0.70, zorder=0)
    ax2.text(20.3, 0.45, 'Aliasing Cliff\n' + r'($f_{\mathrm{alias}}<1$ kHz)',
             fontsize=5.8, color=C_RED, ha='center', va='bottom', fontweight='bold')

    l1 = ax2.plot(aps, drifts, 'o-', color=C_BLUE, lw=1.6, ms=4.8, label=r'Cum. 4 kHz $|\Delta\phi|$ (rad)')
    ax2.set_xlabel('Microphone Aperture $d$ (cm)', fontsize=7.9)
    ax2.set_ylabel('4 kHz Drift (rad)', color=C_BLUE, fontsize=7.6, labelpad=2)
    ax2.tick_params(axis='y', labelcolor=C_BLUE, labelsize=7.2)
    ax2.set_xticks(aps)
    ax2.set_xlim(1.8, 26.5)
    ax2.set_ylim(0, 9.4)
    ax2.grid(True, linestyle='--')

    ax2b = ax2.twinx()
    l2 = ax2b.plot(aps, pm_med, 's--', color=C_RED, lw=1.5, ms=4.6, label=r'Pure-Motion Med. $\Delta$SI-SDR')
    ax2b.axhline(0.0, color=C_GRAY, lw=0.7, ls=':')
    ax2b.set_ylabel(r'Pure-Mot. $\Delta$SI-SDR (dB)', color=C_RED, fontsize=7.6, labelpad=2)
    ax2b.tick_params(axis='y', labelcolor=C_RED, labelsize=7.2)
    ax2b.set_ylim(-0.78, 0.38)

    for a, fa, dr in zip(aps, f_alias, drifts):
        dx = 12 if a < 5 else 0
        dy = 6
        ax2.annotate(f'{fa:.2f}k', (a, dr), textcoords='offset points', xytext=(dx, dy),
                     ha='center', fontsize=6.1, color=C_BLUE)

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc='upper left',
               frameon=True, framealpha=0.94, edgecolor='#cccccc', fontsize=5.8, handlelength=1.6)
    ax2.set_title('(c) Phase Drift vs. Pure-Motion Drop', fontsize=8.1)

    fig.savefig(FIG_DIR / 'fig2_physics_1x3.pdf')
    plt.close(fig)


# ------------------------------------------------------------------
# Fig 3: (a) Inference-Time Oracle Derotation + (b) Training Paradigms
# ------------------------------------------------------------------
def make_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.42), gridspec_kw={'width_ratios': [1.05, 1.15]})

    conds = DATA['step0_oracle_derotation']['conditions']
    keys = ['A_none', 'B_full', 'C_hf', 'D_lf']
    labels = ['Unmodified\n(Baseline)', 'Oracle\nFull-Band', 'Oracle\nHF >700Hz', 'Oracle\nLF ≤700Hz']
    means = [conds[k]['all_mean'] for k in keys]
    meds = [conds[k]['all_med'] for k in keys]
    deltas = [conds[k]['delta_vs_A'] for k in keys]

    x = np.arange(len(keys))
    w = 0.34
    ax1.bar(x - w/2, means, width=w, color=[C_BLUE, C_RED, C_ORANGE, C_PURPLE], alpha=0.90, label='Mean SI-SDRi')
    ax1.bar(x + w/2, meds, width=w, color=[C_BLUE, C_RED, C_ORANGE, C_PURPLE], alpha=0.42, hatch='///', edgecolor='black', lw=0.4, label='Median SI-SDRi')

    for i, (m, d, md) in enumerate(zip(means, deltas, meds)):
        if i == 0:
            ax1.text(i - w/2, m + 0.16, f'{m:.2f}', ha='center', va='bottom', fontsize=6.6, color=C_BLUE, fontweight='bold')
            ax1.text(i + w/2, md + 0.16, f'{md:.2f}', ha='center', va='bottom', fontsize=6.4, color='#333333')
        else:
            ax1.text(i - w/2 - 0.06, m + 0.70, f'{m:.2f}\n({d:+.2f})', ha='center', va='bottom', fontsize=6.3, fontweight='bold', color=C_RED)
            ax1.text(i + w/2 + 0.05, md + 0.14, f'{md:.2f}', ha='center', va='bottom', fontsize=6.3, color='#333333')

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.9)
    ax1.set_ylabel('Dynamic SI-SDRi (dB)')
    ax1.set_ylim(0, 10.9)
    ax1.grid(True, axis='y', linestyle='--')
    ax1.legend(loc='upper center', ncol=2, frameon=True, framealpha=0.95, edgecolor='#cccccc', fontsize=6.6)
    ax1.set_title('(a) Inference-Time Oracle Derotation (24.5 cm)', fontsize=8.1)

    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 6.2)
    ax2.axis('off')
    ax2.set_title('(b) Training Paradigms (12 ms Causal Backbone)', fontsize=8.1)

    def draw_box(ax, x, y, w, h, text, fc, ec, tc='black', fs=6.1, bold=False):
        box = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.10,rounding_size=0.16',
                             facecolor=fc, edgecolor=ec, lw=1.1)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
                color=tc, fontweight='bold' if bold else 'normal')

    draw_box(ax2, 0.1, 4.45, 3.20, 1.15, 'Static Training\n(100% Static, 100 ep)', '#e8f1fa', C_BLUE, C_BLUE, 5.95, True)
    ax2.annotate('', xy=(3.92, 5.02), xytext=(3.42, 5.02), arrowprops=dict(arrowstyle='->', color=C_BLUE, lw=1.2))
    draw_box(ax2, 4.02, 4.45, 5.88, 1.15, 'Static-Only: 7.75 Stat / 7.45 Dyn dB\nPure-motion drop (-0.49 dB); Decay 36.6 dB', '#f7f9fb', '#99a8b8', '#222222', 5.6)

    draw_box(ax2, 0.1, 2.50, 3.20, 1.15, 'Dynamic Training\n(100% Dynamic, 97 ep)', '#fef3e2', C_ORANGE, '#9a5200', 5.95, True)
    ax2.annotate('', xy=(3.92, 3.07), xytext=(3.42, 3.07), arrowprops=dict(arrowstyle='->', color=C_ORANGE, lw=1.2))
    draw_box(ax2, 4.02, 2.50, 5.88, 1.15, 'Dyn-Only: 7.05 Stat / 7.54 Dyn dB\nStatic penalty (-0.69 dB); Decay 40.2 dB', '#fffaf2', '#d9a45b', '#222222', 5.6)

    draw_box(ax2, 0.1, 0.40, 2.35, 1.30, 'Stage 1\nDyn-Only\n(Ep 97 Init)', '#fef3e2', C_ORANGE, '#9a5200', 5.95, True)
    ax2.annotate('', xy=(3.05, 1.05), xytext=(2.58, 1.05), arrowprops=dict(arrowstyle='->', color=C_TEAL, lw=1.4))
    draw_box(ax2, 3.15, 0.40, 2.85, 1.30, 'Stage 2: Static FT\n15 ep, lr=2e-4\n(Zero Overhead)', '#e3f5f2', C_TEAL, C_TEAL, 5.95, True)
    ax2.annotate('', xy=(6.58, 1.05), xytext=(6.12, 1.05), arrowprops=dict(arrowstyle='->', color=C_TEAL, lw=1.4))
    draw_box(ax2, 6.68, 0.40, 3.20, 1.30, 'Dyn→Stat (Ours)\n7.73 Stat / 7.86 Dyn\nDecay 38.6 / 38.9 dB', '#d8f3ee', C_TEAL, '#0c4f47', 5.95, True)

    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / 'fig3_oracle_and_pipeline.pdf')
    plt.close(fig)


# ------------------------------------------------------------------
# Fig 4: 8-Aperture Scaling (FIXED panel (b) legend headroom & zero label collision)
# ------------------------------------------------------------------
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.40))
    models = DATA['models']
    f0_keys = ['F0_tiny_0p5cm', 'F0_tiny_1p0cm', 'F0_tiny_2p0cm', 'F0_1', 'F0_m0m2', 'F0_2', 'F0_3', 'F0_4']
    e1_keys = ['E1_tiny_0p5cm', 'E1_tiny_1p0cm', 'E1_tiny_2p0cm', 'E1', 'E1_m0m2', 'E1_m2m5', 'E1_m1m6', 'E1_m0m7']
    aps = [models[k]['aperture_cm'] for k in f0_keys]

    f0_st = [models[k]['static']['sisdri_mean'] for k in f0_keys]
    f0_st_e = [models[k]['static']['sisdri_std'] for k in f0_keys]
    f0_dy = [models[k]['dynamic']['sisdri_mean'] for k in f0_keys]
    f0_dy_e = [models[k]['dynamic']['sisdri_std'] for k in f0_keys]

    e1_st_aps, e1_st, e1_st_e = [], [], []
    for k in e1_keys:
        if models[k]['static'].get('n_seeds', 0) > 0:
            e1_st_aps.append(models[k]['aperture_cm'])
            e1_st.append(models[k]['static']['sisdri_mean'])
            e1_st_e.append(models[k]['static']['sisdri_std'])
    e1_dy = [models[k]['dynamic']['sisdri_mean'] for k in e1_keys]
    e1_dy_e = [models[k]['dynamic']['sisdri_std'] for k in e1_keys]

    ax1.errorbar(aps, f0_st, yerr=f0_st_e, fmt='o-', color=C_BLUE, lw=1.4, ms=4.2, capsize=2, label='Static-Only on Static')
    ax1.errorbar(aps, f0_dy, yerr=f0_dy_e, fmt='o--', color='#6ba3d6', lw=1.2, ms=3.8, capsize=2, label='Static-Only on Dynamic')
    ax1.errorbar(e1_st_aps, e1_st, yerr=e1_st_e, fmt='s-', color=C_RED, lw=1.4, ms=4.2, capsize=2, label='Dyn-Only on Static')
    ax1.errorbar(aps, e1_dy, yerr=e1_dy_e, fmt='s--', color=C_ORANGE, lw=1.2, ms=3.8, capsize=2, label='Dyn-Only on Dynamic')

    ours = models['ft_e1_m0m7_static']
    ax1.scatter([24.5], [ours['static']['sisdri_mean']], marker='*', s=88, color=C_TEAL, zorder=6, label='Dyn→Stat (Ours, 24.5 cm)')
    ax1.scatter([24.5], [ours['dynamic']['sisdri_mean']], marker='*', s=88, color=C_TEAL, edgecolor='black', lw=0.4, zorder=6)

    ax1.set_xlabel('Microphone Aperture $d$ (cm)')
    ax1.set_ylabel('SI-SDRi (dB, test-seed mean)')
    ax1.set_xlim(-0.5, 26.0)
    ax1.set_ylim(4.1, 8.25)
    ax1.grid(True, linestyle='--')
    ax1.legend(loc='lower right', frameon=True, framealpha=0.95, edgecolor='#cccccc', fontsize=6.3)
    ax1.set_title('(a) Eight-Aperture Scaling Curve (0.5–24.5 cm)', fontsize=8.2)

    paired_aps, stat_gap, dyn_gap = [], [], []
    for fk, ek in zip(f0_keys, e1_keys):
        if models[ek]['static'].get('n_seeds', 0) > 0:
            paired_aps.append(models[fk]['aperture_cm'])
            shared_st = [s for s in models[ek]['static']['seeds'] if s in models[fk]['static']['seeds']]
            st_e1 = np.mean([models[ek]['static']['seeds'][s]['sisdri'] for s in shared_st])
            st_f0 = np.mean([models[fk]['static']['seeds'][s]['sisdri'] for s in shared_st])
            stat_gap.append(st_e1 - st_f0)
            dyn_gap.append(models[ek]['dynamic']['sisdri_mean'] - models[fk]['dynamic']['sisdri_mean'])

    x = np.arange(len(paired_aps))
    w = 0.36
    ax2.bar(x - w/2, stat_gap, width=w, color=C_RED, alpha=0.85, label='Static Cost (Dyn-Only − Static-Only)')
    ax2.bar(x + w/2, dyn_gap, width=w, color=C_TEAL, alpha=0.85, label='Dynamic Gain (Dyn-Only − Static-Only)')
    ax2.axhline(0.0, color='black', lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f'{a:g}' + ('*' if a == 3.5 else '') for a in paired_aps])
    ax2.set_xlabel('Microphone Aperture $d$ (cm; *2-seed stat)')
    ax2.set_ylabel(r'$\Delta$ SI-SDRi (Dyn $-$ Stat, dB)')
    ax2.set_ylim(-0.92, 1.12)
    ax2.grid(True, axis='y', linestyle='--')
    for i, (sg, dg) in enumerate(zip(stat_gap, dyn_gap)):
        y_sg = sg - 0.035 if sg < 0 else sg + 0.035
        y_dg = dg - 0.035 if dg < 0 else dg + 0.035
        x_sg = i - w/2
        x_dg = i + w/2 + (0.06 if i == 0 else 0.0)
        # Keep 3.5* teal (+0.15) and 10.5 red (+0.15) completely separated vertically
        if i == 3:
            y_dg = dg + 0.14
            x_dg = i + w/2 - 0.06
        if i == 4:
            x_sg = i - w/2 + 0.02
            y_sg = sg + 0.030
        ax2.text(x_sg, y_sg, f'{sg:+.2f}', ha='center', va='top' if sg < 0 else 'bottom', fontsize=5.8, color=C_RED, fontweight='bold')
        ax2.text(x_dg, y_dg, f'{dg:+.2f}', ha='center', va='top' if dg < 0 else 'bottom', fontsize=5.8, color=C_TEAL, fontweight='bold')
    ax2.legend(loc='upper left', frameon=True, framealpha=0.95, edgecolor='#cccccc', fontsize=6.1)
    ax2.set_title('(b) Aperture-Dependent Static–Dynamic Gap', fontsize=8.2)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / 'fig4_aperture_scaling.pdf')
    plt.close(fig)


# ------------------------------------------------------------------
# Fig 5: Curriculum Convergence & OOD Fast-Yaw Decay
# ------------------------------------------------------------------
def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.30))
    curve = DATA['ft_val_curve']
    eps = [c['epoch'] for c in curve]
    v_sisdr = [c['val_sisdri'] for c in curve]
    v_snr = [c['val_snri'] for c in curve]

    ax1.plot(eps, v_sisdr, 'o-', color=C_TEAL, lw=1.6, ms=4.2, label='Val SI-SDRi (dB)')
    ax1.plot(eps, v_snr, 's--', color=C_BLUE, lw=1.4, ms=3.8, label='Val SNRi (dB)')
    sel_idx = eps.index(106)
    ax1.scatter([106], [v_sisdr[sel_idx]], marker='*', s=95, color=C_RED, zorder=6,
                label=f'Selected Ep 106 (Val SI-SDRi {v_sisdr[sel_idx]:.2f} dB)')
    ax1.set_xlabel('Training Epoch (Resumed from Dyn-Only Ep 97)')
    ax1.set_ylabel('Static Validation Metric (dB)')
    ax1.set_xlim(96.5, 111.5)
    ax1.set_ylim(7.65, 9.35)
    ax1.grid(True, linestyle='--')
    ax1.legend(loc='center right', frameon=True, framealpha=0.95, edgecolor='#cccccc', fontsize=6.4)
    ax1.set_title('(a) Dynamic→Static Curriculum Convergence', fontsize=8.2)

    models = DATA['models']
    ood = DATA['ood_fast_yaw_decay']
    names = ['Static-Only', 'Dyn-Only', 'Dyn→Stat\n(Ours)']
    id_dec = [models['F0_4']['dynamic']['decay_mean'], models['E1_m0m7']['dynamic']['decay_mean'], models['ft_e1_m0m7_static']['dynamic']['decay_mean']]
    ood_dec = [ood['F0_4']['decay_mean'], ood['E1_m0m7']['decay_mean'], ood['ft_static']['decay_mean']]
    x = np.arange(3)
    w = 0.34
    ax2.bar(x - w/2, id_dec, width=w, color=C_BLUE, alpha=0.88, label=r'ID Dynamic (0.1 m/s, yaw=$0^\circ$)')
    ax2.bar(x + w/2, ood_dec, width=w, color=C_ORANGE, alpha=0.88, label=r'OOD Fast-Yaw (0.4 m/s, yaw=$45^\circ$)')
    for i, (iv, ov) in enumerate(zip(id_dec, ood_dec)):
        ax2.text(i - w/2, iv + 0.5, f'{iv:.1f}', ha='center', va='bottom', fontsize=6.6, color=C_BLUE, fontweight='bold')
        ax2.text(i + w/2, ov + 0.5, f'{ov:.1f}\n({ov-iv:+.1f})', ha='center', va='bottom', fontsize=6.4, color=C_RED, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=7.4)
    ax2.set_ylabel('Out-of-Bubble Decay (dB)')
    ax2.set_ylim(25, 48.5)
    ax2.grid(True, axis='y', linestyle='--')
    ax2.legend(loc='upper center', frameon=True, framealpha=0.95, edgecolor='#cccccc', fontsize=6.4)
    ax2.set_title('(b) ID vs. OOD Fast-Yaw Out-of-Bubble Decay', fontsize=8.2)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(FIG_DIR / 'fig5_curriculum_and_ood.pdf')
    plt.close(fig)


# ------------------------------------------------------------------
# Fig 6: Qualitative Spectrogram & Residual Error with Active-Speech Callout Boxes
# ------------------------------------------------------------------
def make_fig6():
    sdir = SB_ROOT / 'aaa_simulated_data/paired_e0/dynamic/test/00022'
    device = torch.device('cuda:0')
    sisdr = Metrics('si_sdr')
    z = np.load(sdir / 'trajectory.npz')
    tgts = np.where(z['inside'].any(axis=0))[0]
    mix, sr = sf.read(sdir / 'mixture.wav', dtype='float32')
    gt = sum(sf.read(sdir / f'mic00_voice{i:02d}.wav', dtype='float32')[0] for i in tgts)
    inp = torch.from_numpy(mix[:, [0, 7]].T).unsqueeze(0).to(device)
    m0 = torch.from_numpy(mix[:, 0]).unsqueeze(0).to(device)
    gt_t = torch.from_numpy(gt).unsqueeze(0).to(device)

    ckpts = [
        ('Static-Only', SB_ROOT / 'runs/syn_aperture/F0_4'),
        ('Dyn-Only',    SB_ROOT / 'runs/syn_aperture/E1_m0m7'),
        ('Dyn→Stat (Ours)', PW_ROOT / 'runs/e1_m0m7_ft_static'),
    ]
    ests, scores = {}, {}
    for name, rdir in ckpts:
        m = utils.load_torch_pretrained(str(rdir)).model.to(device).eval()
        with torch.no_grad():
            out = m({'mixture': inp})
            est = (out['output'] if isinstance(out, dict) and 'output' in out else out)[:, 0]
        scores[name] = sisdr(est, gt_t, m0).item()
        ests[name] = est[0].cpu().numpy()

    def log_mag(wav):
        w = torch.from_numpy(wav)
        win = torch.hann_window(512)
        S = torch.stft(w, n_fft=512, hop_length=128, window=win, return_complex=True).abs().numpy()
        max_bin = int(round(8000 / (sr / 2) * (S.shape[0] - 1)))
        S = S[:max_bin+1, :]
        return 20.0 * np.log10(S + 1e-5)

    S_mix = log_mag(mix[:, 0])
    S_gt  = log_mag(gt)
    S_st  = log_mag(ests['Static-Only'])
    S_dy  = log_mag(ests['Dyn-Only'])
    S_ou  = log_mag(ests['Dyn→Stat (Ours)'])

    E_st = np.abs(S_st - S_gt)
    E_dy = np.abs(S_dy - S_gt)
    E_ou = np.abs(S_ou - S_gt)

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.05), sharex=True, sharey=True)
    ext = [0.0, 5.0, 0.0, 8.0]
    vmin_s, vmax_s = -65, 5

    # Two active-speech formant windows guiding attention away from silent margins
    roi_boxes = [
        (1.15, 1.0, 1.20, 4.6),   # Active burst 1: 1.15-2.35 s, 1.0-5.6 kHz
        (2.48, 1.2, 1.37, 5.0),   # Active burst 2: 2.48-3.85 s, 1.2-6.2 kHz
    ]

    top_items = [
        (axes[0, 0], S_mix, '(a) Noisy Mixture', False),
        (axes[0, 1], S_gt,  '(b) Ground Truth', True),
        (axes[0, 2], S_st,  f'(c) Static-Only ({scores["Static-Only"]:.2f} dB)', True),
        (axes[0, 3], S_ou,  f'(d) Ours ({scores["Dyn→Stat (Ours)"]:.2f} dB)', True),
    ]
    for ax, mat, ttl, draw_roi in top_items:
        im_top = ax.imshow(mat, aspect='auto', origin='lower', extent=ext, cmap='magma', vmin=vmin_s, vmax=vmax_s)
        ax.set_title(ttl, fontsize=7.4)
        ax.set_yticks([0, 2, 4, 6, 8])
        if draw_roi:
            for (rx, ry, rw, rh) in roi_boxes:
                ax.add_patch(Rectangle((rx, ry), rw, rh, fill=False, edgecolor='white', ls='--', lw=0.95, alpha=0.92))

    axes[1, 0].imshow(S_dy, aspect='auto', origin='lower', extent=ext, cmap='magma', vmin=vmin_s, vmax=vmax_s)
    axes[1, 0].set_title(f'(e) Dyn-Only ({scores["Dyn-Only"]:.2f} dB)', fontsize=7.4)
    for (rx, ry, rw, rh) in roi_boxes:
        axes[1, 0].add_patch(Rectangle((rx, ry), rw, rh, fill=False, edgecolor='white', ls='--', lw=0.95, alpha=0.92))

    err_items = [
        (axes[1, 1], E_st, '(f) |Static-Only − GT|'),
        (axes[1, 2], E_dy, '(g) |Dyn-Only − GT|'),
        (axes[1, 3], E_ou, '(h) |Ours − GT| (Cleanest)'),
    ]
    for idx_e, (ax, mat, ttl) in enumerate(err_items):
        im_err = ax.imshow(mat, aspect='auto', origin='lower', extent=ext, cmap='inferno', vmin=0, vmax=28)
        ax.set_title(ttl, fontsize=7.4)
        for (rx, ry, rw, rh) in roi_boxes:
            ax.add_patch(Rectangle((rx, ry), rw, rh, fill=False, edgecolor='#00f0ff', ls='--', lw=1.15, alpha=0.95))
        if idx_e == 2:
            ax.text(2.50, 6.75, 'Active speech ROIs', color='#00f0ff', fontsize=5.8, ha='center', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.14', facecolor='black', alpha=0.65, edgecolor='none'))

    axes[0, 0].set_ylabel('Freq. (kHz)')
    axes[1, 0].set_ylabel('Freq. (kHz)')
    for c in range(4):
        axes[1, c].set_xlabel('Time (s)')

    fig.subplots_adjust(right=0.91, wspace=0.14, hspace=0.30)
    c1 = fig.add_axes([0.925, 0.54, 0.015, 0.34])
    cb1 = fig.colorbar(im_top, cax=c1)
    cb1.set_label('Mag (dB)', fontsize=6.9)
    cb1.ax.tick_params(labelsize=6.6)

    c2 = fig.add_axes([0.925, 0.12, 0.015, 0.34])
    cb2 = fig.colorbar(im_err, cax=c2)
    cb2.set_label('|Err| (dB)', fontsize=6.9)
    cb2.ax.tick_params(labelsize=6.6)

    fig.savefig(FIG_DIR / 'fig6_qualitative_spectrogram.pdf')
    plt.close(fig)
    print('Fig 6 Sample 00022 scores:', scores)


if __name__ == '__main__':
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print('ALL_6_FIGURES_DONE')
