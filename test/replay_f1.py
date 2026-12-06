"""Run the original f1 grasp with a free box and measure the two-second hold."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from teach_timeline import PHASES, actuator_groups, sample_controls
from WA1 import data, model


def load_f1():
    path = Path(__file__).resolve().parents[1] / "save_json" / "f1.json"
    demo = json.loads(path.read_text(encoding="utf-8"))
    names = [model.actuator(i).name for i in range(model.nu)]
    initial = demo["rollout"][0]
    if (
        demo["actuators"] != names
        or not np.allclose(initial["qpos"], data.qpos, rtol=0, atol=1e-9)
        or not np.allclose(initial["ctrl"], data.ctrl, rtol=0, atol=1e-9)
        or initial["box_locked"]
    ):
        raise ValueError("The WA1 scene does not match f1's initial state.")
    groups = actuator_groups(names)
    ends = np.round(np.cumsum(demo["phase_durations"]), 2)
    phases = [(name, end, group, locked)
              for (name, _, group, locked), end in zip(PHASES, ends, strict=True)]
    markers = []
    for name, _, group, _ in phases:
        markers.append({
            row["t"]: np.array([row["ctrl"][names[i]] for i in groups[group]])
            for row in demo["markers"] if row["phase"] == name
        })
    return phases, markers, groups


def mujoco_rollout(commands):
    box = data.joint("pick_box_free")
    for ctrl in commands:
        data.ctrl[:] = ctrl
        mujoco.mj_step(model, data)
        yield box.qpos.copy()


def isaaclab_rollout(commands, device):
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
    from isaaclab_newton.physics.newton_manager_cfg import NewtonBuilderCfg

    class ReplayCPUManager(NewtonMJWarpManager):
        @classmethod
        def _initialize_contacts(cls):
            # The CPU solver resolves its own contacts. It has no Warp
            # contact export buffer, which this pose-only replay doesn't use.
            pass

    options = model.opt
    solver = MJWarpSolverCfg(
        use_mujoco_cpu=device == "cpu",
        integrator="implicitfast",
        cone="elliptic",
        impratio=options.impratio,
        iterations=options.iterations,
        ls_iterations=options.ls_iterations,
        ccd_iterations=options.ccd_iterations,
        enable_multiccd=not bool(options.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD),
        nconmax=256,
        njmax=1024,
    )
    if device == "cpu":
        solver.class_type = ReplayCPUManager
    physics = NewtonCfg(solver_cfg=solver)
    sim = SimulationContext(SimulationCfg(
        device=device, dt=options.timestep, gravity=tuple(options.gravity), physics=physics,
    ))
    builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=physics))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "f1.xml"
        mujoco.mj_saveLastXML(str(path), model)
        # The two mocap bodies are teaching widgets. Only the live robot,
        # its mimic constraints, the table and the free box enter this replay.
        scene = ET.parse(path)
        world = scene.getroot().find("worldbody")
        for body in world.findall("body[@mocap='true']"):
            world.remove(body)
        equality = scene.getroot().find("equality")
        equality.remove(equality.find("weld[@name='hold_box']"))
        scene.write(path, encoding="unicode")
        builder.begin_world()
        builder.add_mjcf(str(path), ctrl_direct=True)
        builder.end_world()

    joint_names = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(builder.joint_label)}
    for joint in range(model.njnt):
        name = model.joint(joint).name
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE:
            builder.joint_q[builder.joint_q_start[joint_names[name]]] = data.joint(name).qpos[0]
    # Reflect each actuator's armature into the joint since the importer reads
    # joint armature only. These are single-axis joint transmissions.
    for actuator in range(model.nu):
        source_joint = model.actuator_trnid[actuator, 0]
        joint = joint_names[model.joint(source_joint).name]
        ratio = model.actuator_gear[actuator, 0]
        dof = builder.joint_qd_start[joint]
        builder.joint_armature[dof] += model.actuator_armature[actuator] * ratio**2
    sim.reset()
    box = next(i for i, label in enumerate(builder.body_label) if label.rsplit("/", 1)[-1] == "pick_box")
    state = NewtonManager.get_state_0()
    start_pose = state.body_q.numpy()[box][[0, 1, 2, 6, 3, 4, 5]]
    if not np.allclose(start_pose, data.joint("pick_box_free").qpos, rtol=0, atol=1e-6):
        raise ValueError("The imported box pose differs from f1.")
    control = NewtonManager.get_control().mujoco.ctrl
    if control.shape != (model.nu,):
        raise ValueError("The imported actuator count differs from the f1 model.")

    for ctrl in commands:
        control.assign(ctrl.astype(np.float32))
        sim.step(render=False)
        pose = state.body_q.numpy()[box]
        yield pose[[0, 1, 2, 6, 3, 4, 5]]  # Newton xyzw to MuJoCo wxyz.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("isaaclab", "mujoco"), default="isaaclab")
    parser.add_argument("--device", default="cpu", help="Isaac Lab device, e.g. cpu or cuda:0")
    args = parser.parse_args()

    phases, markers, groups = load_f1()
    dt = model.opt.timestep
    hold_start, end = phases[2][1], phases[3][1]
    hold_tick = round(hold_start / dt)
    end_tick = round(end / dt)
    home = data.ctrl.copy()
    commands = [
        sample_controls(min(round(tick * dt, 9), hold_start), home, phases, markers, groups)
        for tick in range(end_tick)
    ]
    assert not data.eq_active[model.equality("hold_box").id]
    table = model.geom("table_top")
    table_z = data.geom_xpos[table.id, 2] + table.size[2]
    half_size = model.geom("parcel_shell").size
    poses = (mujoco_rollout(commands) if args.backend == "mujoco"
             else isaaclab_rollout(commands, args.device))

    gaps = np.empty(end_tick + 1)
    gaps[0] = data.joint("pick_box_free").qpos[2] - half_size[2] - table_z
    rotation = np.empty(9)
    for tick, pose in enumerate(poses, start=1):
        mujoco.mju_quat2Mat(rotation, np.asarray(pose[3:], dtype=np.float64))
        gaps[tick] = pose[2] - np.abs(rotation[6:]) @ half_size - table_z

    grasp_tick = round(phases[1][1] / dt)
    hold_minimum = gaps[hold_tick:].min()
    hold_threshold = 0.002
    passed = bool(np.isfinite(gaps).all() and hold_minimum > hold_threshold)
    print(json.dumps({
        "backend": args.backend,
        "device": args.device if args.backend == "isaaclab" else "cpu",
        "physics_step_s": dt,
        "hold_duration_s": round(end - hold_start, 9),
        "hold_pass_threshold_m": hold_threshold,
        "box_clearance_at_grasp_end_m": gaps[grasp_tick],
        "box_clearance_at_lift_end_m": gaps[hold_tick],
        "box_min_clearance_during_hold_m": hold_minimum,
        "box_clearance_at_hold_end_m": gaps[-1],
        "passed": passed,
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
