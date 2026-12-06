"""Turn a WA1 teaching JSON into timed actuator targets for any simulation loop."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

PHASES = ("Approach", "Grasp", "Lift", "Hold")
DEFAULT_DURATIONS = (2.0, 1.2, 1.6, 2.0)
ARM_PREFIXES = ("Shoulder_", "Elbow_", "Wrist_")
HAND_PREFIXES = ("thumb_", "index_", "middle_", "ring_", "little_")


def _vector(values, length, field):
    vector = np.asarray(values, dtype=float)
    if vector.shape != (length,) or not np.isfinite(vector).all():
        raise ValueError(f"{field} must contain {length} finite values.")
    return vector


@dataclass(frozen=True)
class Demo:
    phase_ends: tuple[float, ...]
    frame_count: int
    initial_qpos: np.ndarray | None
    sample_action: Callable[[float], np.ndarray]


def _frame_sampler(rollout, order, lift_end):
    if not rollout:
        raise ValueError("No rollout frames in the JSON. Use --source markers for a saved timeline.")
    if any(frame.get("box_locked", False) for frame in rollout):
        raise ValueError("The recorded rollout used the box fixture. Use --source markers to run with a free box.")
    times = _vector([frame.get("t") for frame in rollout], len(rollout), "rollout.t")
    if times[0] != 0 or np.any(np.diff(times) <= 0) or times[-1] < lift_end - 1e-9:
        raise ValueError("Rollout times must start at zero and increase through the end of Lift.")
    controls = np.stack([_vector(f.get("ctrl"), len(order), "rollout.ctrl")[order] for f in rollout])

    def sample(t):
        # Zero-order hold: reuse the most recent recorded target at each physics step.
        index = max(0, np.searchsorted(times, t, side="right") - 1)
        return controls[index].copy()

    return sample


def _marker_sampler(markers, names, phase_ends, home):
    if not isinstance(markers, list) or not markers:
        raise ValueError("Expected a nonempty markers list.")
    arm = np.flatnonzero([name.startswith(ARM_PREFIXES) for name in names])
    hand = np.flatnonzero([name.startswith(HAND_PREFIXES) for name in names])
    groups = (arm, hand, arm)
    tracks = [{} for _ in groups]
    for mark in markers:
        time = float(mark["t"])
        if not np.isfinite(time) or not 0 < time <= phase_ends[2]:
            raise ValueError(f"Marker time {time} is outside Approach, Grasp and Lift.")
        phase = int(np.searchsorted(phase_ends, time, side="left"))
        keys = [names[index] for index in groups[phase]]
        ctrl = mark["ctrl"]
        if mark["phase"] != PHASES[phase] or set(ctrl) != set(keys) or time in tracks[phase]:
            raise ValueError(f"Invalid phase, actuator targets or repeated time for marker at {time} s.")
        tracks[phase][time] = _vector([ctrl[name] for name in keys], len(keys), "marker.ctrl")

    tracks = [sorted(track.items()) for track in tracks]

    def sample(t):
        ctrl = home.copy()
        start = 0.0
        for end, indices, track in zip(phase_ends[:3], groups, tracks, strict=True):
            if t <= start:
                break
            last_time, last = start, ctrl[indices]
            for next_time, target in track:
                if t <= next_time:
                    u = (t - last_time) / (next_time - last_time)
                    weight = u**3 * (10 - 15*u + 6*u**2)
                    ctrl[indices] = last + weight * (target - last)
                    return ctrl
                last_time, last = next_time, target
            ctrl[indices] = last
            start = end
        return ctrl

    return sample


def load_demo(path: Path, actuator_names: Sequence[str], home_ctrl: np.ndarray, source="frames") -> Demo:
    """Load a JSON file and return controls in the receiving simulator's name order."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("Expected a JSON object.")
        names = document.get("actuators")
        if names is None and source == "markers":
            names = list(actuator_names)  # Old timelines may only have named markers.
        if not isinstance(names, list) or len(names) != len(actuator_names) or set(names) != set(actuator_names):
            raise ValueError("The JSON actuator names do not match this scene.")
        order = [names.index(name) for name in actuator_names]

        durations = document.get("phase_durations", DEFAULT_DURATIONS)
        if len(durations) == 3:
            durations = (*durations, DEFAULT_DURATIONS[-1])
        durations = _vector(durations, 4, "phase_durations")
        phase_ends = tuple(np.round(np.cumsum(durations), 9))
        if not np.isfinite(phase_ends).all() or np.any(np.diff((0.0, *phase_ends)) <= 0):
            raise ValueError("All four phases need positive durations.")

        rollout = document.get("rollout", [])
        if not isinstance(rollout, list) or any(not isinstance(frame, dict) for frame in rollout):
            raise ValueError("rollout must be a list of frames.")
        first = rollout[0] if rollout and rollout[0].get("t") == 0 else {}
        qpos = np.asarray(first["qpos"], dtype=float) if "qpos" in first else None
        if source == "frames":
            if document.get("rollout_mode") not in (None, "position"):
                raise ValueError("The rollout is not position control. Use --source markers.")
            sample = _frame_sampler(rollout, order, phase_ends[2])
        elif source == "markers":
            home = _vector(home_ctrl, len(actuator_names), "scene home ctrl")
            sample = _marker_sampler(document.get("markers"), actuator_names, phase_ends, home)
        else:
            raise ValueError(f"Unknown replay source: {source}.")
        return Demo(phase_ends, len(rollout), qpos, sample)
    except (OSError, TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
