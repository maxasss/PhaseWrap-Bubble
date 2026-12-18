"""Dataset for paired Sound Bubble samples; legacy and SpatialMemoryInterRNN compatible."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


class Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        split="train",
        sr=24000,
        mic_indices=(0, 7),
        reference_mic=0,
        radius_m=1.0,
        feature_mode=None,
        stft_chunk_size=192,
        history_displacement_m=0.035,
        motion_speed_m_s=0.1,
        spatial_memory=False,
    ):
        super().__init__()
        self.split = split
        self.sr = int(sr)
        self.mic_indices = tuple(int(i) for i in mic_indices)
        self.reference_mic = int(reference_mic)
        self.radius_m = float(radius_m)
        self.feature_mode = feature_mode
        self.hop = int(stft_chunk_size)
        self.spatial_memory = bool(spatial_memory)

        if self.reference_mic not in self.mic_indices:
            raise ValueError("reference_mic must be in mic_indices")
        if self.sr <= 0 or self.hop <= 0:
            raise ValueError("sr and stft_chunk_size must be positive")
        if motion_speed_m_s <= 0:
            raise ValueError("motion_speed_m_s must be positive")

        self.history_delay = int(np.ceil(
            history_displacement_m / motion_speed_m_s * self.sr / self.hop
        ))
        self.ref_index = self.mic_indices.index(self.reference_mic)

        self.dirs = []
        for entry in dataset_dirs:
            root = Path(entry["path"])
            paths = sorted(
                p for p in root.iterdir() if p.is_dir() and p.name.isdigit()
            )
            limit = entry.get("max_samples")
            self.dirs.extend(paths if limit is None else paths[:int(limit)])
        if not self.dirs:
            raise ValueError("No samples found in dataset_dirs")

    def __len__(self):
        return len(self.dirs)

    @staticmethod
    def _read_trajectory(traj, path, need_pose):
        """Load trajectory arrays while the .npz file is still open.

        Supports the simulator's `array_yaw_rad_track` and the alternate
        `array_yaw_rad` field. Does not synthesize an unknown yaw value.
        """
        centers = np.asarray(traj["array_center_m"], dtype=np.float64).copy()
        times = np.asarray(traj["time_s"], dtype=np.float64).copy()

        if times.ndim != 1 or len(times) < 2 or centers.shape != (len(times), 3):
            raise ValueError(f"Invalid trajectory centers/times: {path}")
        if not np.isfinite(times).all() or not np.isfinite(centers).all():
            raise ValueError(f"Non-finite trajectory: {path}")
        if not np.all(np.diff(times) > 0):
            raise ValueError(f"Non-increasing trajectory times: {path}")

        yaw = None
        if need_pose:
            if "array_yaw_rad_track" in traj.files:
                yaw_key = "array_yaw_rad_track"
            elif "array_yaw_rad" in traj.files:
                yaw_key = "array_yaw_rad"
            else:
                raise KeyError(
                    f"Missing yaw trajectory in {path}. "
                    f"Expected array_yaw_rad_track or array_yaw_rad; "
                    f"available keys: {traj.files}"
                )
            yaw = np.asarray(traj[yaw_key], dtype=np.float64).reshape(-1).copy()
            if yaw.shape != times.shape or not np.isfinite(yaw).all():
                raise ValueError(f"Invalid {yaw_key}: {path}")

        return centers, times, yaw

    def __getitem__(self, index):
        path = self.dirs[index]
        meta = json.loads((path / "metadata.json").read_text())
        if int(meta["sample_rate"]) != self.sr:
            raise ValueError(f"Sample rate mismatch: {path}")
        if abs(float(meta["bubble"]["radius_m"]) - self.radius_m) > 1e-6:
            raise ValueError(f"Bubble radius mismatch: {path}")

        mix, mix_sr = sf.read(
            str(path / "mixture.wav"), dtype="float32", always_2d=True
        )
        if mix_sr != self.sr:
            raise ValueError(f"Sample rate mismatch: {path}")
        if mix.shape[1] < 2:
            raise ValueError(f"Expected at least 2 channels, got {mix.shape[1]}: {path}")
        if any(i < 0 or i >= mix.shape[1] for i in self.mic_indices):
            raise ValueError(f"Invalid mic_indices: {self.mic_indices}")

        x = torch.from_numpy(mix[:, list(self.mic_indices)].T.copy())
        n = mix.shape[0]

        need_motion = self.feature_mode in ("sa13", "motion10")
        need_pose = self.spatial_memory

        # IMPORTANT: read all .npz arrays inside this with block. Do not
        # access `traj[...]` after the block exits (NpzFile is then closed).
        with np.load(str(path / "trajectory.npz"), allow_pickle=False) as traj:
            if "target_mask_samples" not in traj.files:
                raise KeyError(f"Missing target_mask_samples: {path}")
            masks = np.asarray(traj["target_mask_samples"], dtype=bool).copy()
            if need_motion or need_pose:
                centers, times, yaw = self._read_trajectory(traj, path, need_pose)

        source_ids = meta["source_ids"]
        if masks.shape != (len(source_ids), n):
            raise ValueError(f"Target mask shape mismatch: {path}: {masks.shape}")

        gt = np.zeros(n, dtype=np.float32)
        for s in range(len(source_ids)):
            voice_path = path / f"mic{self.reference_mic:02d}_voice{s:02d}.wav"
            voice, voice_sr = sf.read(
                str(voice_path), dtype="float32", always_2d=True
            )
            if voice_sr != self.sr or voice.shape != (n, 1):
                raise ValueError(f"Invalid source track: {voice_path}")
            gt += voice[:, 0] * masks[s]

        num_target = int(masks.any(axis=1).sum())
        inputs = {
            "mixture": x,
            "reference_channels": torch.tensor(
                [self.ref_index], dtype=torch.long
            ),
            "dis_embed": torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
        }

        if need_motion or need_pose:
            n_frames = (n + self.hop - 1) // self.hop
            frame_times = (
                np.arange(n_frames, dtype=np.float64) * self.hop / self.sr
            )

        if need_motion:
            # Preserve the legacy Motion10 / SA13 fixed-delay displacement.
            past_times = (
                frame_times - self.history_delay * self.hop / self.sr
            )
            current = np.stack(
                [np.interp(frame_times, times, centers[:, i]) for i in range(3)],
                axis=-1,
            )
            past = np.stack(
                [
                    np.interp(
                        np.maximum(past_times, times[0]), times, centers[:, i]
                    )
                    for i in range(3)
                ],
                axis=-1,
            )
            motion = current - past
            motion[past_times < times[0]] = 0.0
            inputs["motion_features"] = torch.from_numpy(
                motion.astype(np.float32).T.copy()
            )  # [3, T]

        if need_pose:
            # New model expects [T, 3] = [array-center x, array-center y, yaw].
            # Note: z is NOT yaw. Yaw is obtained from the .npz yaw track.
            tol = 1e-6
            if (
                frame_times[0] < times[0] - tol
                or frame_times[-1] > times[-1] + tol
            ):
                raise ValueError(
                    f"Trajectory does not cover STFT frame times: {path}"
                )

            xy = np.stack(
                [np.interp(frame_times, times, centers[:, i]) for i in (0, 1)],
                axis=-1,
            )
            # Unwrap angles before interpolating across the -pi/pi boundary.
            yaw_frames = np.interp(frame_times, times, np.unwrap(yaw))
            pose = np.column_stack((xy, yaw_frames)).astype(np.float32)
            if not np.isfinite(pose).all():
                raise ValueError(f"Non-finite array_pose: {path}")
            inputs["array_pose"] = torch.from_numpy(pose.copy())  # [T, 3]

        targets = {
            "target": torch.from_numpy(gt[None, :]),
            "targets_outside": torch.zeros((1, n), dtype=torch.float32),
            "num_target_speakers": num_target,
            "num_interfering_speakers": len(source_ids) - num_target,
            "num_noises": int(bool(meta.get("noise_files"))),
        }
        return inputs, targets
