"""Freeze the WA1 MuJoCo teaching scene as a portable MJCF for Isaac Lab."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco

from .scene import SCENE_PATH, xml_numbers


def main():
    # WA1.py and its teaching modules already work as scripts with test/ on sys.path.
    sys.path.insert(0, str(SCENE_PATH.parents[1] / "test"))
    try:
        from WA1 import data, model
    finally:
        sys.path.pop(0)

    with TemporaryDirectory(dir=SCENE_PATH.parent) as directory:
        path = Path(directory) / SCENE_PATH.name
        mujoco.mj_saveLastXML(str(path), model)
        scene = ET.parse(path)
        world = scene.find("worldbody")
        for widget in world.findall("body[@mocap='true']"):
            world.remove(widget)
        equality = scene.find("equality")
        equality.remove(equality.find("weld[@name='hold_box']"))

        # Newton's MJCF importer reads joint armature. For a joint transmission,
        # rotor inertia reflected to the joint is actuator armature × gear².
        for actuator in scene.findall("actuator/*"):
            armature = float(actuator.attrib.pop("armature", "0"))
            joint = world.find(f".//joint[@name='{actuator.attrib['joint']}']")
            gear = float(actuator.get("gear", "1").split()[0])
            total = float(joint.get("armature", "0")) + armature * gear**2
            joint.set("armature", xml_numbers([total]))

        for mesh in scene.findall("asset/mesh[@file]"):
            mesh.set("file", os.path.relpath(mesh.attrib["file"], SCENE_PATH.parent))

        keyframe = ET.SubElement(scene.getroot(), "keyframe")
        ET.SubElement(keyframe, "key", name="home", qpos=xml_numbers(data.qpos), ctrl=xml_numbers(data.ctrl))
        ET.indent(scene, space="  ")
        scene.write(path, encoding="utf-8", xml_declaration=True)
        path.replace(SCENE_PATH)
    print(SCENE_PATH)


if __name__ == "__main__":
    main()
