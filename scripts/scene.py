"""The fixed scene and the four parameters that vary the parcel at reset."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "models" / "wa1_d6_replay.xml"
FACE_ROTATIONS = {
    "+x": ("y", -90), "-x": ("y", 90),
    "+y": ("x", 90), "-y": ("x", -90),
    "+z": ("x", 0), "-z": ("x", 180),
}


def xml_numbers(values):
    return " ".join(format(float(value), ".16g") for value in values)


@dataclass(frozen=True)
class BoxConfig:
    """World center (m), full local XYZ dimensions (m), world yaw (deg), local face up."""

    pos: tuple[float, ...] = (0.7, 0.1)  # Omit Z to rest the box on the table.
    size: tuple[float, float, float] = (0.20, 0.04, 0.10)
    yaw: float = 0.0
    up_face: str = "+z"

    def pose(self, table_z):
        if len(self.pos) not in (2, 3) or not np.isfinite(self.pos).all():
            raise ValueError("Box pos needs two or three finite coordinates in meters.")
        if len(self.size) != 3 or not np.isfinite(self.size).all() or min(self.size) <= 0:
            raise ValueError("Box size needs three positive dimensions in meters.")
        if self.up_face not in FACE_ROTATIONS or not np.isfinite(self.yaw):
            raise ValueError("Box up_face must be ±x, ±y or ±z, and yaw must be finite.")
        axis, angle = FACE_ROTATIONS[self.up_face]
        rotation = Rotation.from_euler("z", self.yaw, degrees=True) * Rotation.from_euler(axis, angle, degrees=True)
        half_height = self.size["xyz".index(self.up_face[1])] / 2
        pos = self.pos if len(self.pos) == 3 else (*self.pos, table_z + half_height)
        return pos, rotation.as_quat(scalar_first=True)


@contextmanager
def scene_file(box: BoxConfig | None = None):
    """Yield the fixed MJCF or a temporary copy with just the parcel changed."""
    if box is None:
        yield SCENE_PATH
        return

    scene = ET.parse(SCENE_PATH)
    table = scene.find("worldbody/geom[@name='table_top']")
    table_z = float(table.attrib["pos"].split()[2]) + float(table.attrib["size"].split()[2])
    pos, quat = box.pose(table_z)
    parcel = scene.find("worldbody/body[@name='pick_box']")
    parcel.set("pos", xml_numbers(pos))
    parcel.set("quat", xml_numbers(quat))
    hx, hy, hz = np.asarray(box.size) / 2
    parcel.find("geom[@name='parcel_shell']").set("size", xml_numbers((hx, hy, hz)))
    label = parcel.find("geom[@name='parcel_label']")
    label.set("pos", xml_numbers((0, -hy, 0)))
    label.set("size", xml_numbers((hx * 0.45, 0.0001, hz * 0.48)))

    # The home key stores the WA1 joints followed by the parcel free joint (xyz + wxyz).
    home = scene.find("keyframe/key[@name='home']")
    joint_positions = home.attrib["qpos"].split()[:-7]
    home.set("qpos", " ".join(joint_positions + [xml_numbers((*pos, *quat))]))
    for mesh in scene.findall("asset/mesh[@file]"):
        mesh.set("file", str((SCENE_PATH.parent / mesh.attrib["file"]).resolve()))

    with TemporaryDirectory() as directory:
        path = Path(directory) / SCENE_PATH.name
        scene.write(path, encoding="utf-8")
        yield path
