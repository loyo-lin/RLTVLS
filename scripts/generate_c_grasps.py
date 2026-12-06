"""Compare f1 with box-aligned keyframes and save the nine MuJoCo replays."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .scene import BoxConfig, ROOT

# WA1 and the interactive teaching tools also run directly from test/.
sys.path.insert(0, str(ROOT / "test"))
try:
    from arm_drag import LeftArmIK
    from replay_f1 import load_f1
    from teach_timeline import box_metadata, rollout_frame, sample_controls
    from WA1 import data as home
    from WA1 import model
finally:
    sys.path.pop(0)


POSITIONS = ((0.70, 0.10), (0.75, 0.10), (0.70, 0.15))
YAWS = (-20, 0, 20)
HOLD_CLEARANCE_M = 0.002


def align_keyframes(arm, groups, markers, reference, box_pose):
    """Move the near-box and lift targets rigidly with the box."""
    aligned = [track.copy() for track in markers]
    rotation = (
        Rotation.from_quat(box_pose[3:], scalar_first=True)
        * Rotation.from_quat(reference[3:], scalar_first=True).inv()
    )
    local_ids = [groups["arm"].tolist().index(i) for i in arm.actuator_ids]
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = home.qpos
    tcp = scratch.site("ik_tcp")
    approach = sorted(markers[0].items())
    previous = approach[1][1][local_ids]
    errors = []

    # The first two Approach marks move the arm out from home and above the
    # table. Move the remaining Approach marks and all Lift marks with the box.
    for stage, targets in ((0, approach[2:]), (2, sorted(markers[2].items()))):
        for time, targets_at_mark in targets:
            seed = targets_at_mark[local_ids]
            scratch.qpos[arm.qpos_ids] = seed
            mujoco.mj_kinematics(model, scratch)
            target_pos = box_pose[:3] + rotation.apply(tcp.xpos - reference[:3])
            target_rot = rotation.as_matrix() @ tcp.xmat.reshape(3, 3)
            solution = solve_mark(arm, scratch, target_pos, target_rot, seed, previous)
            scratch.qpos[arm.qpos_ids] = solution
            mujoco.mj_kinematics(model, scratch)
            pos_error = np.linalg.norm(target_pos - tcp.xpos)
            rot_error = Rotation.from_matrix(target_rot @ tcp.xmat.reshape(3, 3).T).magnitude()
            if pos_error > 0.001 or rot_error > 0.01:
                raise ValueError(f"IK at {time}s residual {pos_error:.4f} m, {np.degrees(rot_error):.2f} deg")
            errors.append({"t": time, "position_error_m": pos_error, "rotation_error_deg": np.degrees(rot_error)})
            values = targets_at_mark.copy()
            values[local_ids] = solution
            aligned[stage][time] = values
            previous = solution
    return aligned, errors


def solve_mark(arm, scratch, target_pos, target_rot, seed, previous):
    solution = arm.solve(target_pos, target_rot, home.qpos, seed, iterations=90, tolerance=(1e-4, 1e-3))
    if solution is not None:
        return solution

    # Bounded optimisation can converge when the damped step clips a joint at its stop.
    tcp = scratch.site("ik_tcp")

    def residual(joints):
        scratch.qpos[arm.qpos_ids] = joints
        mujoco.mj_kinematics(model, scratch)
        rotation = Rotation.from_matrix(tcp.xmat.reshape(3, 3) @ target_rot.T)
        return np.r_[tcp.xpos - target_pos, 0.25 * rotation.as_rotvec()]

    fits = [
        least_squares(residual, np.clip(start, arm.lower, arm.upper), bounds=(arm.lower, arm.upper),
                      ftol=1e-10, gtol=1e-10, xtol=1e-10, max_nfev=180)
        for start in (seed, previous)
    ]
    return min(fits, key=lambda fit: np.linalg.norm(fit.fun)).x


def replay(phases, markers, groups, box_pose, record=False):
    data = mujoco.MjData(model)
    data.qpos[:] = home.qpos
    data.ctrl[:] = home.ctrl
    box = data.joint("pick_box_free")
    box.qpos[:] = box_pose
    data.eq_active[model.equality("hold_box").id] = False
    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    bins = [round(end / dt) for _, end, _, _ in phases]
    approach, grasp, lift, end = bins
    sample_every = max(1, round(1 / (60 * dt)))
    frame_ticks = set(bins) | {round(t / dt) for track in markers for t in track}
    table = home.geom("table_top").xpos[2] + model.geom("table_top").size[2]
    box_geom = model.geom("parcel_shell")
    half_size = box_geom.size
    hold_ctrl = sample_controls(phases[2][1], home.ctrl, phases, markers, groups)
    rotation = np.empty(9)
    gaps = np.empty(end + 1)
    frames = []

    for tick in range(end + 1):
        if tick:
            data.ctrl[:] = hold_ctrl if tick > lift else sample_controls(
                round((tick - 1) * dt, 9), home.ctrl, phases, markers, groups,
            )
            mujoco.mj_step(model, data)
        mujoco.mju_quat2Mat(rotation, box.qpos[3:])
        gaps[tick] = box.qpos[2] - np.abs(rotation[6:]) @ half_size - table
        if tick == approach:
            approach_shift = np.linalg.norm(box.qpos[:2] - box_pose[:2])
        if record and (tick % sample_every == 0 or tick in frame_ticks):
            frames.append(rollout_frame(model, data, round(tick * dt, 9), box_geom.id,
                                        box_locked=False, include_wrist=True))

    if not np.isfinite(gaps).all():
        raise ValueError("MuJoCo returned a non-finite box pose during replay.")
    hold_gap = float(gaps[lift:].min())
    return {
        "passed": hold_gap > HOLD_CLEARANCE_M,
        "approach_box_xy_shift_m": float(approach_shift),
        "grasp_end_clearance_m": float(gaps[grasp]),
        "lift_max_clearance_m": float(gaps[grasp:lift + 1].max()),
        "lift_end_clearance_m": float(gaps[lift]),
        "hold_min_clearance_m": hold_gap,
        "hold_end_clearance_m": float(gaps[-1]),
    }, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "save_json")
    args = parser.parse_args()
    paths = [args.output_dir / f"c{i}.json" for i in range(1, 10)]
    if not args.output_dir.is_dir():
        parser.error("The output directory must exist.")
    existing = [path.name for path in paths if path.exists()]
    if existing:
        parser.error(f"Choose another output directory. Already exists: {', '.join(existing)}")

    phases, markers, groups = load_f1()
    names = [model.actuator(i).name for i in range(model.nu)]
    arm = LeftArmIK(model)
    reference = home.joint("pick_box_free").qpos.copy()
    durations = np.round(np.diff([0, *(phase[1] for phase in phases)]), 2).tolist()
    table_z = home.geom("table_top").xpos[2] + model.geom("table_top").size[2]
    box_size = tuple(2 * model.geom("parcel_shell").size)
    documents = []

    for path, (pos, yaw) in zip(paths, product(POSITIONS, YAWS), strict=True):
        box = BoxConfig(pos=pos, size=box_size, yaw=yaw)
        xyz, quat = box.pose(table_z)
        box_pose = np.r_[xyz, quat]
        try:
            aligned, errors = align_keyframes(arm, groups, markers, reference, box_pose)
            baseline, _ = replay(phases, markers, groups, box_pose)
            result, frames = replay(phases, aligned, groups, box_pose, record=True)
        except ValueError as exc:
            parser.error(f"{path.stem}: {exc}")
        documents.append({
            "actuators": names,
            "box": box_metadata(model, box_pose),
            "box_initial_pose": box_pose.tolist(),
            "box_yaw_deg": yaw,
            "phase_durations": durations,
            "markers": [
                {"t": time, "phase": name, "ctrl": {
                    names[i]: float(value) for i, value in zip(groups[group], target, strict=True)
                }}
                for (name, _, group, _), track in zip(phases, aligned, strict=True)
                for time, target in sorted(track.items())
            ],
            "rollout_mode": "position",
            "hold_min_clearance_m": result["hold_min_clearance_m"],
            "comparison": {"f1_as_recorded": baseline, "box_aligned": result},
            "aligned_keyframe_errors": errors,
            "rollout": frames,
        })
        print(f"{path.stem} ({xyz[0]:.2f}, {xyz[1]:.2f}) yaw {yaw:+}°  "
              f"f1 {baseline['hold_min_clearance_m'] * 100:+.2f} cm  "
              f"aligned {result['hold_min_clearance_m'] * 100:+.2f} cm", flush=True)

    for path, document in zip(paths, documents, strict=True):
        with path.open("x", encoding="utf-8") as file:
            json.dump(document, file, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()
