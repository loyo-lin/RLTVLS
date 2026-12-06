import json
import tkinter as tk
from tkinter import filedialog, messagebox
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT_HOLD_S = 2.0
# 每段依次是 名称、结束时间、可编辑的关节组、示教时是否锁住纸盒。
PHASES = (
    ("Approach", 2.0, "arm", True),
    ("Grasp", 3.2, "hand", True),
    ("Lift", 4.8, "arm", False),
    ("Hold", 4.8 + DEFAULT_HOLD_S, "fixed", False),
)
TIMELINE_MARGIN = 22
FINGERS = ("thumb", "index", "middle", "ring", "little")


def actuator_groups(names):
    finger_prefixes = tuple(f"{finger}_" for finger in FINGERS)
    return {
        "arm": np.array([i for i, n in enumerate(names)
                         if n.startswith(("Shoulder_", "Elbow_", "Wrist_"))]),
        "hand": np.array([i for i, n in enumerate(names)
                          if n.startswith(finger_prefixes)]),
        "fixed": np.empty(0, dtype=int),
    }


def sample_controls(t, home, phases, markers, groups):
    ctrl = home.copy()
    start = 0.0
    for (_, end, group, _), marks in zip(phases, markers):
        if t <= start:
            break
        ids = groups[group]
        last_t, last = start, ctrl[ids]
        for next_t, target in sorted(marks.items()):
            if t <= next_t:
                u = (t - last_t) / (next_t - last_t)
                w = u**3 * (10 - 15*u + 6*u**2)
                ctrl[ids] = last + w * (target - last)
                return ctrl
            last_t, last = next_t, target
        ctrl[ids] = last
        start = end
    return ctrl


def add_box_lock(scene):
    world = scene.find("worldbody")
    ET.SubElement(world, "body", name="box_fixture", mocap="true")
    equality = scene.find("equality")
    if equality is None:
        equality = ET.SubElement(scene, "equality")
    ET.SubElement(
        equality, "weld", name="hold_box", body1="pick_box",
        body2="box_fixture", active="false", relpose="0 0 0 1 0 0 0",
        solref="0.004 1", solimp="0.99 0.999 0.001",
    )


def wrist_fk(data):
    """Left wrist flange pose in world coordinates, after forward kinematics."""
    wrist = data.body("WRIST_FLANGE_L")
    rotation = Rotation.from_quat(wrist.xquat, scalar_first=True)
    return {
        "xyz_m": wrist.xpos.tolist(),
        "rpy_deg": rotation.as_euler("xyz", degrees=True, suppress_warnings=True).tolist(),
        "quat_wxyz": wrist.xquat.tolist(),
    }


def box_metadata(model, initial_pose):
    """Describe the physical box and its pose before replay starts."""
    geom = model.geom("parcel_shell")
    sliding, torsional, rolling = geom.friction.tolist()
    return {
        "size_m": (2 * geom.size).tolist(),
        "initial_pos_m": initial_pose[:3].tolist(),
        "initial_quat_wxyz": initial_pose[3:].tolist(),
        "mass_kg": float(model.body("pick_box").mass[0]),
        "friction": {"sliding": sliding, "torsional": torsional, "rolling": rolling},
    }


def box_contact_loads(model, data, box_geom):
    box_force = np.zeros(3)
    finger_forces = dict.fromkeys(FINGERS, 0.0)
    wrench = np.zeros(6)
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        if contact.efc_address < 0 or box_geom not in (a, b):
            continue
        mujoco.mj_contactForce(model, data, i, wrench)
        # MuJoCo 的接触力从 geom[0] 指向 geom[1]，先转换到世界坐标。
        sign = 1 if b == box_geom else -1
        box_force += sign * (contact.frame.reshape(3, 3).T @ wrench[:3])
        other = b if a == box_geom else a
        name = model.body(model.geom_bodyid[other]).name
        finger = name.partition("_")[0]
        if name.endswith("_L") and finger in finger_forces:
            finger_forces[finger] += float(wrench[0])
    return box_force, finger_forces


def rollout_frame(model, data, t, box_geom, box_locked, include_wrist=False):
    _, finger_forces = box_contact_loads(model, data, box_geom)
    frame = {
        "t": t, "sim_t": round(data.time, 9),
        "qpos": data.qpos.tolist(), "ctrl": data.ctrl.tolist(),
        "box_locked": box_locked,
        **{f"{finger}_n": force for finger, force in finger_forces.items()},
    }
    if include_wrist:
        mujoco.mj_kinematics(model, data)
        frame["wrist_fk"] = wrist_fk(data)
    return frame


class TeachTimeline:
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.names = [model.actuator(i).name for i in range(model.nu)]
        self.groups = actuator_groups(self.names)
        self.qadr = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        self.mimics = []
        for i, kind in enumerate(model.eq_type):
            if kind == mujoco.mjtEq.mjEQ_JOINT:
                joint_ids = [model.eq_obj1id[i], model.eq_obj2id[i]]
                follower, driver = model.jnt_qposadr[joint_ids]
                self.mimics.append((follower, driver, model.eq_data[i, :5]))

        self.home = data.ctrl.copy()
        self.sig = mujoco.mjtState.mjSTATE_INTEGRATION
        self.initial = np.empty(mujoco.mj_stateSize(model, self.sig))
        mujoco.mj_getState(model, data, self.initial, self.sig)
        self.box = data.joint("pick_box_free")
        self.default_box_pose = self.box.qpos.copy()
        self.box_initial_pose = None
        self.box_geom = model.geom("parcel_shell").id
        table = model.geom("table_top").id
        self.table_z = data.geom_xpos[table, 2] + model.geom_size[table, 2]
        self.weld = model.equality("hold_box").id
        self.fixture = model.body("box_fixture").mocapid[0]
        self.ik_goal = model.body("ik_goal").mocapid[0]
        self.tcp = model.site("ik_tcp").id

        self.dt = model.opt.timestep
        self.alive = True

        self.root = tk.Tk()
        self.root.title("WA1 Teach")
        self.root.protocol("WM_DELETE_WINDOW", self.stop_window)
        self.cursor = tk.DoubleVar(master=self.root, value=0)
        timing = tk.Frame(self.root)
        timing.pack()
        self.duration_entries = []
        for name, _, _, _ in PHASES:
            value = tk.StringVar(master=self.root)
            self.duration_entries.append(value)
            tk.Label(timing, text=f"{name} (s)").pack(side="left")
            entry = tk.Entry(timing, textvariable=value, width=6)
            entry.pack(side="left", padx=(2, 8))
            entry.bind("<Return>", self.apply_phase_times)
        tk.Button(timing, text="Apply times", command=self.apply_phase_times).pack(side="left")
        self.drag_marks = tk.BooleanVar(master=self.root, value=False)
        tk.Checkbutton(
            timing, text="Drag marks", variable=self.drag_marks, command=self.end_mark_drag
        ).pack(side="left", padx=(8, 0))

        self.timeline = tk.Canvas(self.root, height=76, width=600, highlightthickness=0, takefocus=True)
        self.timeline.pack(fill="x")
        self.timeline.bind("<Configure>", self.draw_timeline)
        self.timeline.bind("<Button-1>", self.click_timeline)
        self.timeline.bind("<B1-Motion>", self.drag_timeline)
        self.timeline.bind("<ButtonRelease-1>", self.end_mark_drag)
        for key, delta in (("<Left>", -0.01), ("<Right>", 0.01)):
            self.timeline.bind(key, lambda _, delta=delta: self.scrub(self.cursor.get() + delta))

        self.keys = tk.Listbox(self.root, height=5, exportselection=False)
        self.keys.pack(fill="x")
        self.keys.bind("<<ListboxSelect>>", self.jump_to_mark)
        self.replace_timeline(PHASES, [{} for _ in PHASES], [], 0.0)
        self.cursor.trace_add("write", self.draw_cursor)

        buttons = tk.Frame(self.root)
        buttons.pack()
        tk.Button(buttons, text="Save mark", command=self.request_mark).pack(side="left")
        tk.Button(buttons, text="Delete mark", command=self.delete_mark).pack(side="left")
        tk.Button(buttons, text="Play from start", command=self.request_play).pack(side="left")
        tk.Button(buttons, text="Pause / Edit", command=self.request_pause).pack(side="left")
        tk.Button(buttons, text="Load JSON", command=self.load_json).pack(side="left")
        tk.Button(buttons, text="Save JSON", command=self.save_json).pack(side="left")

    def stop_window(self):
        self.alive = False

    def poll(self):
        self.root.update()
        return self.alive

    def request_mark(self):
        self.action = "mark"

    def request_play(self):
        self.action = "play"

    def request_pause(self):
        self.action = "pause"

    def phase(self, t, editing=False, phases=None):
        phases = self.phases if phases is None else phases
        for i, (_, end, _, _) in enumerate(phases):
            if t < end or (editing and t == end):
                return i
        return len(phases) - 1

    def phase_schedule(self, durations):
        if not isinstance(durations, (list, tuple)) or len(durations) != len(PHASES):
            raise ValueError("Enter a duration for Approach, Grasp, Lift and Hold.")
        phases = []
        end = 0.0
        for (name, _, group, locked), value in zip(PHASES, durations):
            duration = round(float(value), 2)
            next_end = round(end + duration, 2)
            if duration < 0.01 or not np.isfinite(next_end / self.dt) or next_end <= end:
                raise ValueError(f"{name} needs a finite duration of at least 0.01 s.")
            phases.append((name, next_end, group, locked))
            end = next_end
        return tuple(phases)

    def replace_timeline(self, phases, markers, trace, cursor):
        self.phases, self.markers, self.trace = phases, markers, trace
        self.recorded_box = None
        self.end = phases[-1][1]
        self.hold_tick = round(phases[2][1] / self.dt)
        self.end_tick = round(self.end / self.dt)
        self.playing = False
        self.action = None
        self.tick = 0
        self.edit_time = None
        self.paused_ctrl = None
        self.dragged_mark = None
        self.rollout_mode = None
        self.hold_min_gap = None
        start = 0.0
        for value, (_, end, _, _) in zip(self.duration_entries, phases):
            value.set(f"{end - start:.2f}")
            start = end
        self.cursor.set(cursor)
        self.show_marks()

    def clear_recording(self):
        self.trace.clear()
        self.recorded_box = None
        self.rollout_mode = None
        self.hold_min_gap = None

    def apply_phase_times(self, _event=None):
        try:
            phases = self.phase_schedule([value.get() for value in self.duration_entries])
        except (ValueError, TypeError, OverflowError) as exc:
            messagebox.showerror("Phase times", str(exc), parent=self.root)
            return
        if phases == self.phases:
            return

        old_ends = [0.0] + [end for _, end, _, _ in self.phases]
        new_ends = [0.0] + [end for _, end, _, _ in phases]

        def retime(t, phase):
            old_start, old_end = old_ends[phase:phase + 2]
            start, end = new_ends[phase:phase + 2]
            if t == old_end:
                return end
            return start + (t - old_start) / (old_end - old_start) * (end - start)

        markers = [
            {retime(t, phase): ctrl for t, ctrl in track.items()}
            for phase, track in enumerate(self.markers)
        ]
        t = self.cursor.get()
        self.replace_timeline(phases, markers, [], retime(t, self.phase(t, editing=True)))

    def sample(self, t):
        return sample_controls(t, self.home, self.phases, self.markers, self.groups)

    def show_marks(self):
        self.keys.delete(0, tk.END)
        self.mark_times = [0.0] + sorted(t for marks in self.markers for t in marks)
        for t in self.mark_times:
            name = self.phases[self.phase(t, editing=True)][0]
            self.keys.insert(tk.END, f"{t:.3f} s   {name}")
        self.draw_timeline()

    def timeline_width(self):
        width = self.timeline.winfo_width()
        if width == 1:
            width = self.timeline.winfo_reqwidth()
        return max(1, width - 2 * TIMELINE_MARGIN)

    def timeline_x(self, t):
        return TIMELINE_MARGIN + t / self.end * self.timeline_width()

    def timeline_time(self, x):
        return (x - TIMELINE_MARGIN) / self.timeline_width() * self.end

    def draw_timeline(self, _event=None):
        canvas = self.timeline
        canvas.delete("all")
        start_x = self.timeline_x(0.0)
        for (name, end, _, _), color in zip(self.phases, ("#d6e7fb", "#dff0e0", "#ece0f3", "#f5e7cf")):
            x = self.timeline_x(end)
            canvas.create_rectangle(start_x, 10, x, 34, fill=color, outline="")
            canvas.create_line(x, 10, x, 34, fill="#64748b")
            if x - start_x >= 56:
                canvas.create_text((start_x + x) / 2, 22, text=name, fill="#263547")
            start_x = x

        self.marker_items = {}
        last_x, lane = -10, 0
        for index, t in enumerate(self.mark_times[1:], start=1):
            x = self.timeline_x(t)
            lane = 1 - lane if x - last_x < 10 else 0
            y = 41 + 11 * lane
            canvas.create_line(x, 34, x, y, fill="#577391")
            item = canvas.create_oval(x - 4, y - 4, x + 4, y + 4, fill="#245780", outline="#245780")
            self.marker_items[item] = index
            last_x = x

        canvas.create_line(0, 0, 0, 0, fill="#b54022", width=2, tags="playhead")
        canvas.create_text(TIMELINE_MARGIN, 65, anchor="w", tags="time_readout")
        self.draw_cursor()

    def draw_cursor(self, *_):
        t = self.cursor.get()
        x = self.timeline_x(t)
        self.timeline.coords("playhead", x, 6, x, 57)
        self.timeline.itemconfigure("time_readout", text=f"{t:.3f} / {self.end:.2f} s")

    def click_timeline(self, event):
        self.dragged_mark = None
        if self.playing:
            return
        self.timeline.focus_set()
        x, y = event.x, event.y
        for item in reversed(self.timeline.find_overlapping(x - 2, y - 2, x + 2, y + 2)):
            if item in self.marker_items:
                index = self.marker_items[item]
                self.select_mark(index)
                if self.drag_marks.get():
                    t = self.mark_times[index]
                    self.dragged_mark = (t, self.timeline_time(x) - t)
                return
        self.drag_timeline(event)

    def drag_timeline(self, event):
        if self.playing:
            return
        pointer_time = self.timeline_time(event.x)
        if self.dragged_mark is None or not self.drag_marks.get():
            self.scrub(pointer_time)
            return

        t, offset = self.dragged_mark
        phase = self.phase(t, editing=True)
        start = self.phases[phase - 1][1] if phase else 0.0
        end = self.phases[phase][1]
        target = pointer_time - offset
        if abs(target - t) < self.dt / 2:
            return
        target = round(round(target / self.dt) * self.dt, 9)
        # 阶段边界上的标记属于前一段，限制拖动后仍留在原阶段。
        target = min(end, max(round(start + self.dt, 9), target))
        track = self.markers[phase]
        if target in track:
            return
        track[target] = track.pop(t)
        self.dragged_mark = (target, offset)
        self.clear_recording()
        self.edit_time = None
        self.show_marks()
        self.select_mark(self.mark_times.index(target))

    def end_mark_drag(self, _event=None):
        self.dragged_mark = None

    def select_mark(self, index):
        self.keys.selection_clear(0, tk.END)
        self.keys.selection_set(index)
        self.keys.see(index)
        self.cursor.set(self.mark_times[index])

    def scrub(self, t):
        if not self.playing:
            self.keys.selection_clear(0, tk.END)
            self.cursor.set(round(min(self.end, max(0.0, t)), 2))

    def jump_to_mark(self, _event):
        selected = self.keys.curselection()
        if selected and not self.playing:
            self.cursor.set(self.mark_times[selected[0]])

    def delete_mark(self):
        selected = self.keys.curselection()
        if self.playing or not selected or selected[0] == 0:
            return

        t = self.mark_times[selected[0]]
        del self.markers[self.phase(t, editing=True)][t]
        self.dragged_mark = None
        self.clear_recording()
        self.edit_time = None
        self.show_marks()

    def lock_box(self, enabled):
        if bool(self.data.eq_active[self.weld]) == enabled:
            return
        if enabled:
            self.data.mocap_pos[self.fixture] = self.box.qpos[:3]
            self.data.mocap_quat[self.fixture] = self.box.qpos[3:7]
        self.box.qvel[:] = 0
        self.data.eq_active[self.weld] = enabled

    def align_drag_target(self):
        mujoco.mj_kinematics(self.model, self.data)
        self.data.mocap_pos[self.ik_goal] = self.data.site_xpos[self.tcp]
        mujoco.mju_mat2Quat(
            self.data.mocap_quat[self.ik_goal], self.data.site_xmat[self.tcp],
        )

    def seek(self, t):
        # 编辑预览从初始场景摆到插值姿态，正式回放从零开始步进。
        mujoco.mj_setState(self.model, self.data, self.initial, self.sig)
        ctrl = self.sample(t)
        self.data.ctrl[:] = ctrl
        self.data.qpos[self.qadr] = ctrl
        q0 = self.model.qpos0
        for follower, driver, coef in self.mimics:
            x = self.data.qpos[driver] - q0[driver]
            self.data.qpos[follower] = q0[follower] + np.polynomial.polynomial.polyval(x, coef)
        self.align_drag_target()
        mujoco.mj_forward(self.model, self.data)

    def prepare(self):
        """重放时独占 ctrl。编辑时只允许当前阶段的组接收新目标。"""
        action, self.action = self.action, None
        if action == "play":
            mujoco.mj_setState(self.model, self.data, self.initial, self.sig)
            mujoco.mj_forward(self.model, self.data)
            self.tick, self.playing = 0, True
            self.paused_ctrl = None
            self.dragged_mark = None
            self.rollout_mode = "position"
            self.hold_min_gap = None
            self.lock_box(False)
            self.cursor.set(0)
            self.recorded_box = box_metadata(self.model, self.box.qpos)
            self.trace = [self.record_frame(0.0)]
        elif action == "pause" and self.playing:
            self.playing = False
            self.paused_ctrl = self.data.ctrl.copy()
            self.align_drag_target()

        if self.playing:
            return False

        t = self.cursor.get()
        if t != self.edit_time:
            self.seek(t)
            self.edit_time = t
            self.paused_ctrl = None
        phase_id = self.phase(t, editing=True)
        _, _, group, locked = self.phases[phase_id]
        ids = self.groups[group]
        inactive = np.ones(self.model.nu, dtype=bool)
        inactive[ids] = False
        ctrl = self.paused_ctrl
        if ctrl is None:
            ctrl = self.sample(t)
        self.data.ctrl[inactive] = ctrl[inactive]
        self.lock_box(locked)
        if action == "mark" and t > 0 and group != "fixed":
            self.markers[phase_id][t] = self.data.ctrl[ids].copy()
            self.clear_recording()
            self.show_marks()
        return group == "arm"

    def physics_step(self):
        mujoco.mj_step(self.model, self.data)
        if self.data.eq_active[self.weld]:
            # The weld supplies reaction forces. Keep the editing fixture exact
            # by clearing the small pose error of the solver after each step.
            self.box.qpos[:3] = self.data.mocap_pos[self.fixture]
            self.box.qpos[3:7] = self.data.mocap_quat[self.fixture]
            self.box.qvel[:] = 0

    def check_hold_clearance(self):
        center_z = self.data.geom_xpos[self.box_geom, 2]
        vertical = self.data.geom_xmat[self.box_geom].reshape(3, 3)[2]
        gap = float(center_z - np.abs(vertical) @ self.model.geom_size[self.box_geom] - self.table_z)
        self.hold_min_gap = gap if self.hold_min_gap is None else min(gap, self.hold_min_gap)

    def step(self, steps):
        if not self.playing:
            for _ in range(steps):
                self.physics_step()
            return

        start_tick = self.tick
        for _ in range(steps):
            t = round(self.tick * self.dt, 9)
            holding = self.tick >= self.hold_tick
            self.data.ctrl[:] = self.hold_ctrl if holding else self.sample(t)
            self.physics_step()
            if self.tick == self.end_tick:
                continue
            if holding:
                self.check_hold_clearance()
            self.tick += 1
            if self.tick == self.hold_tick:
                hold_start = self.phases[2][1]
                self.hold_ctrl = self.sample(hold_start)
                self.check_hold_clearance()
                self.trace.append(self.record_frame(hold_start))
            elif self.tick == self.end_tick:
                self.trace.append(self.record_frame(self.end))

        if self.tick != start_tick:
            t = round(self.tick * self.dt, 9)
            if t > self.trace[-1]["t"]:
                self.trace.append(self.record_frame(t))
            self.cursor.set(t)
            self.edit_time = t

    def box_contact_loads(self):
        return box_contact_loads(self.model, self.data, self.box_geom)

    def hud(self, contact_loads=None):
        box_force, finger_forces = self.box_contact_loads() if contact_loads is None else contact_loads
        t = round(self.tick * self.dt, 9) if self.playing else self.cursor.get()
        phase = self.phases[self.phase(t, editing=not self.playing)][0]
        locked = bool(self.data.eq_active[self.weld])
        box_size_cm = 2 * self.model.geom_size[self.box_geom] * 100
        box_pose = self.box.qpos
        box_rpy = Rotation.from_quat(box_pose[3:], scalar_first=True).as_euler(
            "xyz", degrees=True, suppress_warnings=True,
        )
        labels = [
            "Time (s)", "Phase", "Box fixture", "Box size XYZ (cm)",
            "Box XYZ (m)", "Box RPY (deg)", "Box contact XYZ (N)",
        ]
        values = [
            f"{t:.2f}", phase, "Locked" if locked else "Free",
            " ".join(f"{v:.1f}" for v in box_size_cm),
            " ".join(f"{v:+.3f}" for v in box_pose[:3]),
            " ".join(f"{v:+.1f}" for v in box_rpy),
            " ".join(f"{v:+.2f}" for v in box_force),
        ]
        for finger, force in finger_forces.items():
            labels.append(f"{finger.title()} normal (N)")
            values.append(f"{force:.2f}")
        return "\n".join(labels), "\n".join(values)

    def record_frame(self, t):
        return rollout_frame(
            self.model, self.data, t, self.box_geom, bool(self.data.eq_active[self.weld]),
            include_wrist=self.box_initial_pose is not None,
        )

    def load_json(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("JSON", "*.json")])
        if not path:
            return

        try:
            saved = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(saved, dict) or not isinstance(saved.get("markers"), list):
                raise ValueError("Expected a JSON file with a markers list.")

            phases = PHASES
            if "phase_durations" in saved:
                durations = saved["phase_durations"]
                if isinstance(durations, list) and len(durations) == 3:
                    durations = [*durations, DEFAULT_HOLD_S]
                phases = self.phase_schedule(durations)
            markers = [{} for _ in phases]
            for row, mark in enumerate(saved["markers"], start=1):
                t = mark.get("t") if isinstance(mark, dict) else None
                if type(t) not in (int, float) or not 0 < t <= phases[-1][1]:
                    raise ValueError(f"Marker {row} has an invalid time.")
                phase = self.phase(t, editing=True, phases=phases)
                name, _, group, _ = phases[phase]
                if group == "fixed":
                    raise ValueError(f"Marker {row} is in Hold, which keeps the Lift targets.")
                names = [self.names[i] for i in self.groups[group]]
                ctrl = mark.get("ctrl")
                if mark.get("phase") != name or not isinstance(ctrl, dict) or set(ctrl) != set(names):
                    raise ValueError(f"Marker {row} must have the {name} actuator targets.")
                if t in markers[phase]:
                    raise ValueError(f"Marker {row} repeats time {t} s.")
                values = np.array([ctrl[n] for n in names], dtype=float)
                if values.shape != (len(names),) or not np.isfinite(values).all():
                    raise ValueError(f"Marker {row} has invalid actuator targets.")
                markers[phase][t] = values

            # 已录制的数组使用原执行器顺序，回放则从标记重新生成。
            trace = saved.get("rollout", []) if saved.get("actuators") == self.names else []
            if not isinstance(trace, list) or any(
                not isinstance(frame, dict) or type(frame.get("t")) not in (int, float)
                for frame in trace
            ):
                raise ValueError("Expected a rollout with timestamps.")
            rollout_mode = saved.get("rollout_mode")
            if rollout_mode not in (None, "force_tuning", "position"):
                raise ValueError("Unknown rollout mode.")
            hold_gap = saved.get("hold_min_clearance_m")
            if hold_gap is not None:
                hold_gap = float(hold_gap)
                if not np.isfinite(hold_gap):
                    raise ValueError("Invalid Hold clearance.")
            box_pose = saved.get("box_initial_pose")
            if box_pose is not None:
                box_pose = np.asarray(box_pose, dtype=float)
                if (box_pose.shape != (7,) or not np.isfinite(box_pose).all()
                        or not np.isclose(np.linalg.norm(box_pose[3:]), 1, rtol=0, atol=1e-6)):
                    raise ValueError("Box pose needs world XYZ and a unit quaternion in wxyz order.")

        except (OSError, ValueError, TypeError, OverflowError) as exc:
            messagebox.showerror("Load JSON", f"Could not load {Path(path).name}.\n{exc}", parent=self.root)
            return

        initial = mujoco.MjData(self.model)
        mujoco.mj_setState(self.model, initial, self.initial, self.sig)
        initial.joint("pick_box_free").qpos[:] = self.default_box_pose if box_pose is None else box_pose
        mujoco.mj_getState(self.model, initial, self.initial, self.sig)
        self.box_initial_pose = box_pose
        self.replace_timeline(phases, markers, trace, 0.0)
        if trace:
            # The loaded trace describes the scene it was recorded in.
            self.recorded_box = saved.get("box")
        self.root.title(f"WA1 Teach · {Path(path).stem}")
        self.rollout_mode = rollout_mode
        self.hold_min_gap = hold_gap

    def save_json(self):
        path = filedialog.asksaveasfilename(
            parent=self.root, defaultextension=".json", filetypes=[("JSON", "*.json")],
        )
        if path:
            marks = [
                {
                    "t": t, "phase": name,
                    "ctrl": {self.names[i]: float(v) for i, v in zip(self.groups[group], values)},
                }
                for (name, _, group, _), track in zip(self.phases, self.markers)
                for t, values in sorted(track.items())
            ]
            rollout = [
                {key: value for key, value in frame.items() if key != "box_contact_force_n"}
                for frame in self.trace
            ]
            if rollout:
                box = self.recorded_box
            else:
                pose = self.default_box_pose if self.box_initial_pose is None else self.box_initial_pose
                box = box_metadata(self.model, pose)
            saved = {"actuators": self.names}
            if box is not None:
                saved["box"] = box
            saved.update(markers=marks, rollout=rollout)
            ends = [0.0] + [end for _, end, _, _ in self.phases]
            saved["phase_durations"] = [round(end - start, 2) for start, end in zip(ends, ends[1:])]
            saved["rollout_mode"] = self.rollout_mode
            saved["hold_min_clearance_m"] = self.hold_min_gap
            if self.box_initial_pose is not None:
                saved["box_initial_pose"] = self.box_initial_pose.tolist()
            Path(path).write_text(json.dumps(saved, indent=2), encoding="utf-8")
