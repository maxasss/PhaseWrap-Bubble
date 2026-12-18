
"""Evaluate Sound Bubble paired static/dynamic simulator samples.

Matches the new Dataset's input dictionary and sample-wise GT construction.
Supports MG-SMA E1 (mg_sma) in addition to legacy feature modes.
Run from the Sound_Bubble project root: python test_soundbubble_new.py TEST_DIR RUN_DIR ...
Python >=3.8.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from src.metrics.metrics import Metrics, compute_decay
import src.utils as utils


METRICS = {
    'input_snr': 'snr',
    'snri': 'snr_i',
    'input_sisnr': 'si_snr',
    'sisnri': 'si_snr_i',
    'input_sisdr': 'si_sdr',
    'sisdri': 'si_sdr_i',
    'pesq_in': 'PESQ',
    'pesq': 'PESQ',
    'stoi_in': 'STOI',
    'stoi': 'STOI',
}

FIELDS = [
    'sample', 'seed', 'n_speakers',
    'n_tgt_speakers', 'n_interfering_speakers',
    'has_region_change', 'target_active_fraction',
    'near_distance_initial_m', 'far_distance_initial_m',
    'array_displacement_m',
    'input_snr', 'snri',
    'input_sisnr', 'sisnri',
    'input_sisdr', 'sisdri',
    'pesq_in', 'pesq',
    'stoi_in', 'stoi', 'decay',
]


def read_sample(sample_dir, args):
    """Return inference-ready inputs and mask-derived reference GT."""

    meta = json.loads((sample_dir / 'metadata.json').read_text())

    if int(meta['sample_rate']) != args.sr:
        raise ValueError(f'Sample rate mismatch: {sample_dir}')

    if abs(float(meta['bubble']['radius_m']) - args.radius_m) > 1e-6:
        raise ValueError(f'Bubble radius mismatch: {sample_dir}')

    # Mixture: [N, 8]
    mix, mix_sr = sf.read(
        str(sample_dir / 'mixture.wav'),
        dtype='float32',
        always_2d=True,
    )

    if mix_sr != args.sr:
        raise ValueError(f'Mixture sample rate mismatch: {sample_dir}')

    n, m = mix.shape

    if m != args.expected_mics:
        raise ValueError(
            f'Expected {args.expected_mics} mics, got {m}: {sample_dir}'
        )

    if any(not (0 <= i < m) for i in args.mic_indices):
        raise ValueError(f'Invalid mic indices: {args.mic_indices}')

    # Reference index within selected microphones
    ref_idx = args.mic_indices.index(args.reference_mic)

    # Model input: [M, N]
    x = torch.from_numpy(
        mix[:, args.mic_indices].T.copy()
    )

    # Load trajectory
    with np.load(
        str(sample_dir / 'trajectory.npz'),
        allow_pickle=False,
    ) as traj:

        if 'target_mask_samples' not in traj.files:
            raise KeyError(
                f'Missing target_mask_samples: {sample_dir}'
            )

        # [S, N], True means target at this sample
        masks = np.asarray(
            traj['target_mask_samples'],
            dtype=bool,
        )

        needs_motion = args.feature_mode in ('sa13', 'motion10')
        needs_pose = args.feature_mode == 'mg_sma'

        if needs_motion:
            # Preserve the original Motion10 / SA13 feature pipeline.
            centers = np.asarray(
                traj['array_center_m'],
                dtype=np.float32,
            )
            times = np.asarray(
                traj['time_s'],
                dtype=np.float32,
            )
        elif needs_pose:
            # Reuse the exact trajectory reader from the MG-SMA E1 training
            # Dataset, including yaw-key aliases and float64 interpolation.
            from src.datasets.syn_aperture_dataset_mg_sma import Dataset
            centers, times, yaw = Dataset._read_trajectory(
                traj, sample_dir, need_pose=True
            )
        else:
            centers = times = None

        # Optional geometry for CSV
        dkey = (
            'distance_xy_m'
            if meta['bubble'].get('distance_metric', 'xy') == 'xy'
            else 'distance_3d_m'
        )

        distances = (
            np.asarray(traj[dkey])
            if dkey in traj.files
            else None
        )

        all_centers = (
            np.asarray(traj['array_center_m'])
            if 'array_center_m' in traj.files
            else None
        )

    source_ids = meta['source_ids']

    if masks.shape != (len(source_ids), n):
        raise ValueError(
            f'Mask shape {masks.shape} != '
            f'({len(source_ids)}, {n}): {sample_dir}'
        )

    # Construct GT using sample-level target masks
    gt = np.zeros(n, dtype=np.float32)

    for s in range(len(source_ids)):

        voice_path = sample_dir / (
            f'mic{args.reference_mic:02d}_voice{s:02d}.wav'
        )

        voice, voice_sr = sf.read(
            str(voice_path),
            dtype='float32',
            always_2d=True,
        )

        if voice_sr != args.sr or voice.shape != (n, 1):
            raise ValueError(f'Invalid source track: {voice_path}')

        gt += voice[:, 0] * masks[s]

    # Same input structure as training Dataset + batch dimension
    inputs = {
        'mixture': x.unsqueeze(0),  # [1, M, N]

        'reference_channels': torch.tensor(
            [[ref_idx]], dtype=torch.long
        ),  # [1, 1]

        'dis_embed': torch.tensor(
            [[0.0, 0.0, 1.0]], dtype=torch.float32
        ),  # [1, 3]
    }

    # Motion features for sa13 / motion10
    if needs_motion:

        if times.ndim != 1 or centers.shape != (len(times), 3):
            raise ValueError(
                f'Invalid array_center_m/time_s: {sample_dir}'
            )

        if len(times) < 2 or not np.all(np.diff(times) > 0):
            raise ValueError(
                f'time_s must be strictly increasing: {sample_dir}'
            )

        n_frames = (
            n + args.stft_chunk_size - 1
        ) // args.stft_chunk_size

        frame_times = (
            np.arange(n_frames)
            * args.stft_chunk_size
            / args.sr
        )

        history_delay = int(np.ceil(
            args.history_displacement_m
            / args.motion_speed_m_s
            * args.sr
            / args.stft_chunk_size
        ))

        past_times = (
            frame_times
            - history_delay * args.stft_chunk_size / args.sr
        )

        current = np.stack([
            np.interp(frame_times, times, centers[:, i])
            for i in range(3)
        ], axis=-1)

        past = np.stack([
            np.interp(
                np.maximum(past_times, times[0]),
                times,
                centers[:, i],
            )
            for i in range(3)
        ], axis=-1)

        motion = current - past

        # No valid history at the beginning
        motion[past_times < times[0]] = 0.0

        inputs['motion_features'] = torch.from_numpy(
            motion.astype(np.float32).T.copy()
        ).unsqueeze(0)  # [1, 3, T_frames]

    # MG-SMA E1: reproduce its training Dataset's STFT-aligned pose.
    # [x_center, y_center, yaw], NOT [dx, dy, dz] or QR-MIC's 7-D pose.
    if needs_pose:
        n_frames = (n + args.stft_chunk_size - 1) // args.stft_chunk_size
        frame_times = (
            np.arange(n_frames, dtype=np.float64)
            * args.stft_chunk_size / args.sr
        )
        tol = 1e-6
        if (
            frame_times[0] < times[0] - tol
            or frame_times[-1] > times[-1] + tol
        ):
            raise ValueError(
                f'Trajectory does not cover STFT frame times: {sample_dir}'
            )
        xy = np.stack([
            np.interp(frame_times, times, centers[:, i]) for i in (0, 1)
        ], axis=-1)
        yaw_frames = np.interp(frame_times, times, np.unwrap(yaw))
        pose = np.column_stack((xy, yaw_frames)).astype(np.float32)
        if not np.isfinite(pose).all():
            raise ValueError(f'Non-finite array_pose: {sample_dir}')
        inputs['array_pose'] = torch.from_numpy(pose.copy()).unsqueeze(0)
        # [1, T_frames, 3]

    # Speaker counts
    n_tgt = int(masks.any(axis=1).sum())

    # A crossing speaker may count as both target and interferer
    n_int = int((~masks).any(axis=1).sum())

    row = {
        'sample': sample_dir.name,
        'seed': meta.get('seed', ''),
        'n_speakers': len(source_ids),
        'n_tgt_speakers': n_tgt,
        'n_interfering_speakers': n_int,
        'has_region_change': int(
            np.any(masks != masks[:, :1])
        ),
        'target_active_fraction': float(
            np.mean(masks.any(axis=0))
        ),
    }

    # Initial source distance statistics
    if distances is not None:

        if distances.ndim != 2 or distances.shape[1] != len(source_ids):
            raise ValueError(
                f'Distance track shape mismatch: {sample_dir}'
            )

        initial_near = masks[:, 0]

        row['near_distance_initial_m'] = (
            float(np.mean(distances[0, initial_near]))
            if initial_near.any()
            else None
        )

        row['far_distance_initial_m'] = (
            float(np.mean(distances[0, ~initial_near]))
            if (~initial_near).any()
            else None
        )

    if all_centers is not None:
        row['array_displacement_m'] = float(
            np.linalg.norm(all_centers[-1] - all_centers[0])
        )

    # Raw reference microphone from full mixture
    ref = mix[:, args.reference_mic].copy()

    return inputs, gt, ref, row


def scalar(metric, est, gt, mix):
    return float(
        metric(
            est=est[None],
            gt=gt[None],
            mix=mix[None],
        ).item()
    )


def get_metric(row, name, metrics, est, gt, ref, args):
    try:
        return scalar(
            metrics[METRICS[name]],
            est,
            gt,
            ref,
        )

    except Exception as exc:

        if args.strict_metrics:
            raise

        print(
            f'[metric warning] sample={row["sample"]} '
            f'{name}: {exc}'
        )

        return float('nan')


def main(args):

    # Validate arguments
    if args.sr <= 0 or args.stft_chunk_size <= 0:
        raise ValueError('sr/stft_chunk_size must be positive')

    if args.motion_speed_m_s <= 0:
        raise ValueError('motion_speed_m_s must be positive')

    if args.history_displacement_m < 0:
        raise ValueError('history_displacement_m must be nonnegative')

    if not args.mic_indices:
        raise ValueError('mic_indices cannot be empty')

    if len(set(args.mic_indices)) != len(args.mic_indices):
        raise ValueError('mic_indices must be unique')

    if args.reference_mic not in args.mic_indices:
        raise ValueError('reference_mic must be in mic_indices')

    # Load model
    device = torch.device(
        'cuda' if args.use_cuda and torch.cuda.is_available()
        else 'cpu'
    )

    if args.use_cuda and device.type != 'cuda':
        raise RuntimeError('CUDA requested but unavailable')

    model = utils.load_torch_pretrained(args.run_dir).model
    model = model.to(device)
    model.eval()

    # Check feature mode
    mode_in_ckpt = getattr(model, 'feature_mode', None)

    if (
        mode_in_ckpt is not None
        and args.feature_mode is not None
        and str(mode_in_ckpt) != args.feature_mode
    ):
        raise ValueError(
            f'Model feature_mode={mode_in_ckpt} '
            f'vs CLI feature_mode={args.feature_mode}'
        )

    if args.feature_mode is None:
        args.feature_mode = mode_in_ckpt

    if args.feature_mode == 'mg_sma' and len(args.mic_indices) != 2:
        raise ValueError('MG-SMA E1 expects two selected microphones')

    print(
        f'Device={device}, '
        f'feature_mode={args.feature_mode}, '
        f'mics={args.mic_indices}, '
        f'reference_mic={args.reference_mic}, '
        f'reference_index={args.mic_indices.index(args.reference_mic)}'
    )

    # Find sample directories
    folders = sorted(
        (
            p for p in Path(args.test_dir).iterdir()
            if p.is_dir() and p.name.isdigit()
        ),
        key=lambda p: int(p.name),
    )

    if args.save_id >= 0:
        folders = [
            p for p in folders
            if int(p.name) == args.save_id
        ]

    if args.max_samples > 0:
        folders = folders[:args.max_samples]

    if not folders:
        raise RuntimeError(
            f'No numeric sample directories: {args.test_dir}'
        )

    # Initialize metrics
    metric_objs = {
        name: Metrics(name)
        for name in set(METRICS.values())
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.save_audio:
        (output_dir / 'audio').mkdir(exist_ok=True)

    rows = []

    for i, sample_dir in enumerate(folders, 1):

        inputs, gt, ref, row = read_sample(
            sample_dir, args
        )

        if i == 1 and args.feature_mode == 'mg_sma':
            print('MG-SMA input shapes:', {
                key: tuple(value.shape) for key, value in inputs.items()
            })

        # Inference
        with torch.no_grad():
            result = model({
                key: value.to(device)
                for key, value in inputs.items()
            })

        output = (
            result['output']
            if isinstance(result, dict)
            else result
        )

        if (
            not isinstance(output, torch.Tensor)
            or output.numel() != gt.size
        ):
            raise ValueError(
                f'Model output shape mismatch: '
                f'{getattr(output, "shape", type(output))}, '
                f'expected N={gt.size}'
            )

        est = (
            output.detach()
            .cpu()
            .numpy()
            .reshape(-1)
            .astype(np.float32)
        )

        # 0-target: evaluate decay
        if row['n_tgt_speakers'] == 0:

            try:
                row['decay'] = float(
                    compute_decay(
                        est=est[None],
                        mix=ref[None],
                    ).item()
                )

            except Exception as exc:

                if args.strict_metrics:
                    raise

                print(
                    f'[metric warning] '
                    f'sample={row["sample"]} decay: {exc}'
                )

                row['decay'] = float('nan')

        # Target present but signal silent
        elif np.max(np.abs(gt)) <= args.silence_threshold:

            print(
                f'[metric warning] {sample_dir}: '
                'target waveform is silent, skipping metrics'
            )

        # Target present: evaluate speech enhancement
        else:

            for name in METRICS:

                if name.startswith('input_') or name.endswith('_in'):
                    metric_est = ref
                else:
                    metric_est = est

                row[name] = get_metric(
                    row,
                    name,
                    metric_objs,
                    metric_est,
                    gt,
                    ref,
                    args,
                )

        # Optional audio saving
        if args.save_audio:

            for label, wav in (
                ('mix', ref),
                ('gt', gt),
                ('est', est),
            ):
                sf.write(
                    str(
                        output_dir / 'audio'
                        / f'{sample_dir.name}_{label}.wav'
                    ),
                    wav,
                    args.sr,
                )

        rows.append(row)

        print(
            f'[{i}/{len(folders)}] '
            f'{sample_dir.name} '
            f'n_tgt={row["n_tgt_speakers"]} '
            f'SI-SDRi={row.get("sisdri", "-")} '
            f'Decay={row.get("decay", "-")}'
        )

    # Save per-sample results
    with (output_dir / 'results.csv').open(
        'w', newline=''
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS,
        )

        writer.writeheader()
        writer.writerows(rows)

    # Aggregate summary
    summary = {
        'config': {
            'test_dir': str(args.test_dir),
            'run_dir': str(args.run_dir),
            'mic_indices': args.mic_indices,
            'reference_mic': args.reference_mic,
            'feature_mode': args.feature_mode,
            'sr': args.sr,
            'radius_m': args.radius_m,
            'stft_chunk_size': args.stft_chunk_size,
            'history_displacement_m': args.history_displacement_m,
            'motion_speed_m_s': args.motion_speed_m_s,
        },
        'n_samples': len(rows),
        'n_with_target': sum(
            row['n_tgt_speakers'] > 0 for row in rows
        ),
        'n_without_target': sum(
            row['n_tgt_speakers'] == 0 for row in rows
        ),
        'metrics': {},
    }

    for name in (
        'input_snr', 'snri',
        'input_sisnr', 'sisnri',
        'input_sisdr', 'sisdri',
        'pesq_in', 'pesq',
        'stoi_in', 'stoi',
        'decay',
    ):

        values = np.array([
            row.get(name, np.nan)
            for row in rows
        ], dtype=float)

        values = values[np.isfinite(values)]

        summary['metrics'][name] = {
            'mean': float(values.mean()) if len(values) else None,
            'n': int(len(values)),
        }

    # Save summary
    with (output_dir / 'summary.json').open('w') as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    ))

    print(
        f'Saved: {output_dir / "results.csv"} '
        f'and {output_dir / "summary.json"}'
    )


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument('test_dir', type=str)
    parser.add_argument('run_dir', type=str)

    parser.add_argument(
        '--mic_indices',
        type=int,
        nargs='+',
        default=[0, 7],
    )

    parser.add_argument(
        '--reference_mic',
        type=int,
        default=0,
    )

    parser.add_argument(
        '--feature_mode',
        default=None,
    )

    parser.add_argument('--sr', type=int, default=24000)
    parser.add_argument('--radius_m', type=float, default=1.0)
    parser.add_argument('--expected_mics', type=int, default=8)

    parser.add_argument(
        '--stft_chunk_size',
        type=int,
        default=192,
    )

    parser.add_argument(
        '--history_displacement_m',
        type=float,
        default=0.035,
    )

    parser.add_argument(
        '--motion_speed_m_s',
        type=float,
        default=0.1,
    )

    parser.add_argument('--use_cuda', action='store_true')
    parser.add_argument('--save_id', type=int, default=-1)
    parser.add_argument('--max_samples', type=int, default=0)
    parser.add_argument('--save_audio', action='store_true')
    parser.add_argument('--output_dir', default='test_results')
    parser.add_argument('--silence_threshold', type=float, default=1e-7)
    parser.add_argument('--strict_metrics', action='store_true')

    main(parser.parse_args())
