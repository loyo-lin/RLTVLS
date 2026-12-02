import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import mujoco.viewer
import time
from scipy.spatial.transform import Rotation

def add_drag_target(scene):
    world=scene.find("worldbody")
    palm=world.find(".//body[@name='HAND_L']")

    ET.SubElement(
        palm,"site",name="ik_tcp",
        pos="0 0 0.07",size="0.005",
        rgba="1 0.85 0 1"
    )

    goal=ET.SubElement(world,"body",name="ik_goal",mocap="true")
    ET.SubElement(goal,"geom",type="box",size="0.03 0.02 0.01",
                  rgba="0 0.75 0.95 0.85",contype="0",conaffinity="0")
    #注意初始位置

def launch_arm_drag(model,data):
    tcp_id=model.site("ik_tcp").id
    goal_id=model.body("ik_goal").mocapid[0]

    names=(
        "Shoulder_X_L","Shoulder_Y_L","Shoulder_Z_L",
        "Wrist_X_L","Wrist_Y_L","Wrist_Z_L",
        "Elbow_L"
    )
    joint_ids = [model.joint(name).id for name in names]
    actuator_ids=[model.actuator(name).id for name in names]
    qpos_ids=model.jnt_qposadr[joint_ids]
    dof_ids=model.jnt_dofadr[joint_ids]
    lower,upper=model.jnt_range[joint_ids].T

    scratch = mujoco.MjData(model)
    jac_p=np.zeros((3,model.nv))#位置
    jac_r=np.zeros((3,model.nv))#姿态

    def solve_ik(target_pos,target_rot):
        scratch.qpos[:]=data.qpos #[:] 表示“原地赋值所有元素”，不是把变量指向新数组；
        scratch.qpos[qpos_ids]=data.ctrl[actuator_ids]

        for _ in range(30):
            mujoco.mj_kinematics(model,scratch)
            mujoco.mj_comPos(model,scratch)

            pos_error=target_pos-scratch.site_xpos[tcp_id]
            current_rot=scratch.site_xmat[tcp_id].reshape(3,3)
            rot_error=Rotation.from_matrix(
                target_rot @ current_rot.T
            ).as_rotvec()

            if np.linalg.norm(pos_error)<0.001 and np.linalg.norm(rot_error)<0.01:
                return scratch.qpos[qpos_ids].copy()

            mujoco.mj_jacSite(model,scratch,jac_p,jac_r,tcp_id)
            jac = np.vstack((jac_p[:,dof_ids],0.25*jac_r[:,dof_ids]))
            error = np.r_[pos_error,0.25*rot_error]#拼接

            dq=jac.T @ np.linalg.solve(jac @jac.T + 0.015**2 *np.eye(6),error)
            scratch.qpos[qpos_ids]=np.clip(
                scratch.qpos[qpos_ids]+np.clip(dq,-0.1,0.1),
                lower,upper,
            )
        return None

    goal_pos=data.site_xpos[tcp_id].copy()
    goal_quat=np.zeros(4)
    mujoco.mju_mat2Quat(goal_quat,data.site_xmat[tcp_id])
    data.mocap_pos[goal_id]=goal_pos
    data.mocap_quat[goal_id]=goal_quat
    mujoco.mj_forward(model,data)

    mode="translate"

    views = {
        ord("1"): (90, -90),    # 俯视，从 +Z 看
        ord("2"): (180, -25),     # 正视，从 +X 看
        ord("3"): (-90, 0),      # 侧视，从 -Y 看
        ord("4"): (-135, -25),   # 斜视，从前侧上方看
    }
    pending_view = None

    def on_key(key):
        nonlocal pending_view
        if key in views:
            pending_view = views[key]

    dt=model.opt.timestep
    steps=max(1,round(1/(60*dt)))

    with mujoco.viewer.launch_passive(model,data,key_callback=on_key)as viewer:
        while viewer.is_running():
            start=time.perf_counter()

            with viewer.lock():
                if pending_view is not None:
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                    viewer.cam.lookat[:] = [0.4, 0, 0.8]
                    viewer.cam.distance = 2.6
                    viewer.cam.azimuth, viewer.cam.elevation = pending_view
                    pending_view = None
                # if mode=="translate":
                #     goal_pos[:]=data.mocap_pos[goal_id]
                # else:
                #     goal_quat[:]=data.mocap_quat[goal_id]

                goal_pos[:]=data.mocap_pos[goal_id]
                goal_quat[:]=data.mocap_quat[goal_id]
                # data.mocap_pos[goal_id]=goal_pos
                # data.mocap_quat[goal_id]=goal_quat

                rotation=Rotation.from_quat(goal_quat[[1,2,3,0]])#xyzw->wxyz
                target=solve_ik(goal_pos,rotation.as_matrix())
                if target is not None:
                    previous=data.ctrl[actuator_ids]
                    data.ctrl[actuator_ids]=previous+np.clip(
                        target-previous,-0.1,0.1
                    )
                mujoco.mj_step(model,data,nstep=steps)

            rpy=rotation.as_euler("xyz",degrees=True)
            xyz_text = " ".join(f"{v:.3f}" for v in goal_pos)
            rpy_text = " ".join(f"{v:.1f}" for v in rpy)
            status = "Tracking" if target is not None else "Holding last target"
            viewer.set_texts((None, None, "Mode\nXYZ (m)\nRPY (deg)\nIK",
                              f"{mode}\n{xyz_text}\n{rpy_text}\n{status}"))
            viewer.sync()
            time.sleep(max(0, steps * dt - (time.perf_counter() - start)))
    



