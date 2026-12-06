"""Load a WA1 teaching JSON and replay it in Isaac Lab."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic, sleep

import numpy as np

from .json_replay import load_demo
from .scene import BoxConfig, FACE_ROTATIONS, ROOT


def replay(env, demo, view):
    dt = env.dt
    render_interval = env.sim.cfg.render_interval
    _, grasp_end, lift_end, hold_end = (round(t / dt) for t in demo.phase_ends)
    if lift_end >= hold_end:
        raise ValueError("Hold must span at least one physics step.")
    gaps = [env.clearance(env.box_pose())]
    started = monotonic()
    for tick in range(hold_end):
        render = view and ((tick + 1) % render_interval == 0 or tick + 1 == hold_end)
        pose = env.step(demo.sample_action(round(tick * dt, 9)), render=render)
        gaps.append(env.clearance(pose))
        if render:
            if not env.sim.is_running():
                return None
            sleep(max(0.0, started + (tick + 1) * dt - monotonic()))

    hold_min = min(gaps[lift_end:])
    threshold = 0.002
    return {
        "physics_step_s": dt,
        "hold_duration_s": round((hold_end - lift_end) * dt, 9),
        "box_clearance_at_grasp_end_m": gaps[grasp_end],
        "box_clearance_at_lift_end_m": gaps[lift_end],
        "box_min_clearance_during_hold_m": hold_min,
        "box_clearance_at_hold_end_m": gaps[-1],
        "hold_pass_threshold_m": threshold,
        "passed": all(math.isfinite(gap) for gap in gaps) and hold_min > threshold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=ROOT / "save_json/f1.json")
    parser.add_argument("--source", choices=("frames", "markers"), default="frames")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--viz", choices=("none", "newton_gl"), default="none")
    parser.add_argument("--box-pos", type=float, nargs="+", metavar="M", help="X Y or X Y Z in world meters")
    parser.add_argument("--box-size", type=float, nargs=3, metavar=("X", "Y", "Z"), help="Full local dimensions in meters")
    parser.add_argument("--box-yaw", type=float, help="World yaw in degrees, applied after setting the up face")
    parser.add_argument("--box-up", choices=FACE_ROTATIONS, help="Local face pointing up, e.g. --box-up=-y")
    args = parser.parse_args()

    from .isaac_replay_env import Wa1ReplayEnv

    box_kwargs = {
        name: value for name, value in (
            ("pos", tuple(args.box_pos) if args.box_pos else None),
            ("size", tuple(args.box_size) if args.box_size else None),
            ("yaw", args.box_yaw), ("up_face", args.box_up),
        ) if value is not None
    }
    try:
        env = Wa1ReplayEnv(box=BoxConfig(**box_kwargs) if box_kwargs else None, device=args.device, viz=args.viz)
        try:
            demo = load_demo(args.json, env.actuator_names, env.home_ctrl, source=args.source)
            recorded_box_matches = None
            if demo.initial_qpos is not None:
                qpos = demo.initial_qpos
                robot = np.ones(env.home_qpos.shape, dtype=bool)
                robot[env.box_qpos] = False
                if qpos.shape != env.home_qpos.shape or not np.allclose(qpos[robot], env.home_qpos[robot], atol=1e-6, rtol=0):
                    raise ValueError("The JSON's initial WA1 joint positions differ from the scene home position.")
                recorded_box_matches = bool(np.allclose(qpos[env.box_qpos], env.home_qpos[env.box_qpos], atol=1e-6, rtol=0))
            metrics = replay(env, demo, view=args.viz != "none")
        finally:
            env.close()
    except ValueError as exc:
        parser.error(str(exc))

    if metrics is None:
        return 130  # Viewer closed during playback.
    print(json.dumps({
        "json": str(args.json), "source": args.source, "device": args.device,
        "recorded_frames": demo.frame_count, "box_start_matches_recording": recorded_box_matches,
        **metrics,
    }, indent=2))
    return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
