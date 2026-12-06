"""Single WA1 world in Isaac Lab's Newton backend with position control."""

import mujoco
import numpy as np
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonManager
from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
from isaaclab_newton.physics.newton_manager_cfg import NewtonBuilderCfg

from .scene import BoxConfig, scene_file


class NewtonReplayCPUManager(NewtonMJWarpManager):
    @classmethod
    def _initialize_contacts(cls):
        # The CPU solver computes contacts internally without a Warp contact export buffer.
        pass


class Wa1ReplayEnv:
    """Reset and step one physical WA1/box scene at the original MuJoCo timestep."""

    def __init__(self, box: BoxConfig | None = None, device="cpu", viz="none"):
        if SimulationContext.instance() is not None:
            raise RuntimeError("Close the active Isaac Lab SimulationContext before opening another world.")
        if device.startswith("cuda"):
            import torch

            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable in this Isaac Lab Python environment. Use --device cpu.")
        try:
            with scene_file(box) as path:
                self._build(path, device, viz)
            self.reset()
        except Exception:
            SimulationContext.clear_instance()
            raise

    def _build(self, path, device, viz):
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        self.home_ctrl = data.ctrl.copy()
        self.home_qpos = data.qpos.copy()
        self.actuator_names = tuple(model.actuator(i).name for i in range(model.nu))
        box_start = model.jnt_qposadr[model.joint("pick_box_free").id]
        self.box_qpos = slice(box_start, box_start + 7)
        self.half_size = model.geom("parcel_shell").size.copy()
        table = model.geom("table_top")
        self.table_z = data.geom_xpos[table.id, 2] + table.size[2]
        self.dt = model.opt.timestep

        options = model.opt
        use_cpu = device == "cpu"
        physics = NewtonCfg(solver_cfg=MJWarpSolverCfg(
            use_mujoco_cpu=use_cpu,
            integrator="implicitfast",
            cone="elliptic",
            impratio=options.impratio,
            iterations=options.iterations,
            ls_iterations=options.ls_iterations,
            ccd_iterations=options.ccd_iterations,
            enable_multiccd=not bool(options.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD),
            nconmax=256,
            njmax=1024,
        ))
        if use_cpu:
            physics.solver_cfg.class_type = NewtonReplayCPUManager
            physics.class_type = NewtonReplayCPUManager

        visualizers = []
        if viz == "newton_gl":
            from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

            visualizers.append(NewtonGLVisualizerCfg(
                eye=(1.8, 1.7, 1.55), lookat=(0.65, 0.10, 1.08), enable_picking=False,
            ))
        self.sim = SimulationContext(SimulationCfg(
            device=device, dt=self.dt, gravity=tuple(options.gravity), physics=physics,
            render_interval=16, visualizer_cfgs=visualizers,
        ))
        builder = self.sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=physics))
        builder.begin_world()
        builder.add_mjcf(str(path), ctrl_direct=True)
        builder.end_world()

        joint_ids = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(builder.joint_label)}
        for joint in range(model.njnt):
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE:
                name = model.joint(joint).name
                builder.joint_q[builder.joint_q_start[joint_ids[name]]] = data.joint(name).qpos[0]
        self._actuator_dofs = [
            builder.joint_qd_start[joint_ids[model.joint(joint).name]]
            for joint in model.actuator_trnid[:, 0]
        ]
        self._box_id = next(i for i, label in enumerate(builder.body_label) if label.rsplit("/", 1)[-1] == "pick_box")

    def reset(self):
        """Reset joints, velocities, contacts and the free box to the scene's starting state."""
        self.sim.reset()
        self._state = NewtonManager.get_state_0()
        self._control = NewtonManager.get_control().mujoco.ctrl
        dofs = NewtonManager.get_model().mujoco.actuator_trnid.numpy()[:, 0]
        if self._control.shape != self.home_ctrl.shape or not np.array_equal(dofs, self._actuator_dofs):
            raise ValueError("The Newton actuator mapping does not match the fixed scene.")
        self._control.assign(self.home_ctrl.astype(np.float32))
        pose = self.box_pose()
        if not np.allclose(pose, self.home_qpos[self.box_qpos], atol=1e-6, rtol=0):
            raise ValueError("The Newton box pose does not match the fixed scene.")
        return pose

    def box_pose(self):
        """Return [x, y, z, qw, qx, qy, qz] in world coordinates."""
        return self._state.body_q.numpy()[self._box_id, [0, 1, 2, 6, 3, 4, 5]]

    def step(self, targets, render=False):
        """Apply position targets in actuator_names order for one physics step."""
        targets = np.asarray(targets, dtype=np.float32)
        if targets.shape != self.home_ctrl.shape or not np.isfinite(targets).all():
            raise ValueError(f"Expected {len(self.actuator_names)} finite position targets.")
        self._control.assign(targets)
        self.sim.step(render=render)
        return self.box_pose()

    def clearance(self, pose):
        """Distance in meters from the lowest box corner to the table plane."""
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(pose[3:], dtype=np.float64))
        return float(pose[2] - np.abs(rotation[6:]) @ self.half_size - self.table_z)

    def close(self):
        if SimulationContext.instance() is self.sim:
            SimulationContext.clear_instance()
