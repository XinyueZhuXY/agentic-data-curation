"""Opt-in ACT observation-only noise/lag/gripper-pad reading; no simulator or action dependencies (real-cell v3 values)."""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import zlib
import numpy as np

CAMERAS = ('zed_left', 'left_wrist', 'right_wrist')
_TAG = 0x53545544

class StudentSensors:
    """One student's episode. State order: qL6, OPEN-left, qR6, OPEN-right.

    Explicit step indices make demo conversion and rollout readings identical.
    Images must be resampled onto the control timeline before this wrapper.
    Missing pre-episode history repeats frame 0. Even seed 0 is noisy when this
    opt-in wrapper is used; it never changes seed-0 simulation physics.
    """
    def __init__(self, seed):
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError('seed must be nonnegative')
        offset = self._rng('episode_offsets')
        joint = offset.uniform(-.005, .005, (2, 6))
        # joint calibration bias of the twin (real_arm_a1.joint_bias, true = reported + bias): the reading is true - bias
        try:
            from .real_arm_a1 import joint_bias
            jb = joint_bias(self.seed);joint = joint - np.stack([jb['left'], jb['right']])
        except Exception as e:   # the bias is part of the sensor model, so its absence is an error
            raise RuntimeError(f"StudentSensors: joint calibration bias unavailable ({e!r})") from e
        grip = offset.uniform(-.02, .02, 2)
        lag = self._rng('episode_camera_lag')
        # measured real latency. In every real ACT run the runner waits for
        # frames newer than the state read (run_rss_act.py feed.frames(newer_than=tq)); capture times relative to the state
        # read, from chunks.jsonl frame_age_ms (age = t_query - host frame time) corrected by the camera->host latency of
        # the 11-16 recordings (ZED image timestamp 31 ms, D405 global timestamp 8.5 ms before host time, X Mini 't' already
        # capture-based): zed_left +31 ms, left_wrist +18 ms, right_wrist +52 ms (medians, lead-0 runs; lead-3 runs
        # +47/+25/+71 ms). All are within one 50 ms control step and AFTER the state, so the typical delay is 0 steps.
        # Small jitter only: each camera is one step stale in 10 % of episodes. No frame hold (fresh frame each query).
        lags = {c: int(lag.random() < .1) for c in CAMERAS}
        grip_comp = np.clip(self._rng('episode_grip_compression').normal(.065, .01), .04, .09)
        self.draws = {
            'schema': 'yam-real-student-sensors/1', 'seed': self.seed,
            'stream_tag': _TAG, 'joint_encoder_offset_rad': joint.tolist(),
            'joint_step_noise_std_rad': .003,
            'gripper_open_offset': grip.tolist(), 'gripper_step_noise_std': .003,
            'gripper_hold_compression': float(grip_comp),
            'gripper_hold_compression_note': 'real fingertip pads/held object compress: real tape hold reads 0.06 OPEN vs 0.12-0.13 in the twin; reading r in (0.02,0.3) is lowered by comp*clip((0.3-r)/0.1,0,1), never below 0.02',
            'camera_lag_steps': lags,
            'camera_hold_steps': {'zed_left': 1, 'left_wrist': 1, 'right_wrist': 1},
            'frame_schedule': 'source=max(0,floor((step-lag)/hold)*hold); phase=0',
            'bootstrap': 'repeat first frame before history is available',
            'state_order': 'left q6, left OPEN fraction, right q6, right OPEN fraction',
            'scope': 'student observation only; actions and physical state untouched',
        }
        self._offset = np.r_[joint[0], grip[0], joint[1], grip[1]]
        self.steps = {}
        self._buffers = {c: deque(maxlen=self.draws['camera_lag_steps'][c] +
                                        self.draws['camera_hold_steps'][c] + 1) for c in CAMERAS}
        self._last_image_step = -1
        self._cached_images = None
        self._next_step = 0

    def _rng(self, name, step=0):
        return np.random.default_rng([self.seed, _TAG, zlib.crc32(name.encode()), int(step)])

    def _record(self, step):
        step = int(step)
        if step < 0:
            raise ValueError('step must be nonnegative')
        return self.steps.setdefault(step, {'step': step})

    def noisy_state(self, state, *, step):
        """Copy/noise one 14-D state. Re-reading a control step reuses its noise."""
        x = np.asarray(state, dtype=np.float64)
        if x.shape != (14,) or not np.isfinite(x).all():
            raise ValueError('state must contain 14 finite values in OPEN convention')
        record = self._record(step)
        noise = self._rng('state_noise', step).normal(0, .003, 14)
        record['reading_noise'] = noise.tolist()
        result = x.copy()
        for j in (6, 13):
            r = result[j]
            if .02 < r < .3:
                result[j] = max(.02, r - self.draws['gripper_hold_compression'] * float(np.clip((.3 - r) / .1, 0, 1)))
        result = result + self._offset + noise
        result[[6, 13]] = np.clip(result[[6, 13]], 0, 1)
        return result.astype(np.float32)

    def state_track(self, states, *, start_step=0):
        """Copy/rewrite recorded observation.state columns; no action argument."""
        values = np.asarray(states)
        if values.ndim != 2 or values.shape[1] != 14:
            raise ValueError('states must have shape (T,14)')
        return np.stack([self.noisy_state(v, step=start_step + i) for i, v in enumerate(values)]) if len(values) else np.empty((0,14), np.float32)

    def lag_images(self, images, *, step):
        """Copy RGB images through per-camera ring buffers on consecutive steps.

        Dict camera blocks also work: their RGB/depth/metadata travel together.
        Each supplied frame is copied, as is the returned frame, avoiding aliasing
        a recorder/renderer buffer. Duplicate reads of the last step are cached.
        """
        step = int(step)
        if set(images) != set(CAMERAS):
            raise ValueError('images must contain exactly zed_left, left_wrist, right_wrist')
        if step == self._last_image_step and self._cached_images is not None:
            return deepcopy(self._cached_images)
        if step != self._last_image_step + 1:
            raise ValueError('image steps must start at 0 and advance by one control step')
        result = {}
        sources = {}
        for camera in CAMERAS:
            buffer = self._buffers[camera]
            buffer.append((step, deepcopy(images[camera])))
            lag = self.draws['camera_lag_steps'][camera]
            hold = self.draws['camera_hold_steps'][camera]
            source = max(0, ((step - lag) // hold) * hold)
            result[camera] = deepcopy(next(value for index, value in buffer if index == source))
            sources[camera] = source
        self._record(step)['camera_source_steps'] = sources
        self._last_image_step = step
        self._cached_images = deepcopy(result)
        return result

    def observe(self, state, images, *, step=None):
        """Return the student's state/images; preserves caller inputs and targets."""
        step = self._next_step if step is None else int(step)
        output = {'state': self.noisy_state(state, step=step),
                  'images': self.lag_images(images, step=step)}
        self._next_step = step + 1
        return output

    def save_log(self, path):
        """Log every episode draw, reading-noise sample and delivered frame index."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'draws': self.draws,
                                    'steps': [self.steps[k] for k in sorted(self.steps)]}, indent=2) + '\n')
