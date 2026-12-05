from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer

import numpy as np
from scipy.spatial import ConvexHull

from arm_drag import add_drag_target, launch_arm_drag
from teach_timeline import add_box_lock

project=Path(__file__).resolve().parent.parent 
robot=ET.parse(project/"models"/"WA1_D6_Merged.urdf").getroot()

big_meshes={"BASE.STL","BODY.STL","CHEST.STL","NECK.STL"}

face_type=np.dtype([
    ("normal","<f4",3),("xyz","<f4",(3,3)),("attr","<u2")
])#STL的一个三角形面数据类型 法向量、三个顶点、属性
#文件头80字节，三角形数量N 4字节，每个三角形50字节 一共50×N字节

def hull_obj(obj_path,path):
    #读取STL文件，解析数据
    # if Path(path.parent[1]/"hull_obj"/filename).exists():
    points=np.frombuffer(
        path.read_bytes(),dtype=face_type,offset=84
    )["xyz"].reshape(-1,3)#偏移84字节，读取所有三角形的顶点坐标
    hull=ConvexHull(points)#计算凸包
    faces=hull.simplices#得到凸包的点索引（F，3）

    a,b,c=points[faces].transpose(1,0,2)
    #a：所有面的第 1 个顶点，形状 (F, 3)
    #b：所有面的第 2 个顶点，形状 (F, 3)
    #c：所有面的第 3 个顶点，形状 (F, 3)
    flip=(np.cross(b-a,c-a)*hull.equations[:,:3]).sum(axis=1)<0
    #axis=0：跨行求和（按列）
    #axis=1：跨列求和（按行）沿着（F，3）的3求和
    faces[flip]=faces[flip,::-1]#倒序。start：stop：step，::-1表示倒序

    used, indices = np.unique(faces, return_inverse=True)#顶点去重，并返回索引 return_inverse=True 是多返回一个 indices
    lines = ["v %.9g %.9g %.9g" % tuple(p) for p in points[used]]#从points中取出去重后的顶点坐标，写入obj文件的顶点行，把p从set变成tuple
    lines += ["f %d %d %d" % tuple(f) for f in indices + 1]

    data="\n".join(lines).encode()#str.join（）把分隔符加载相邻元素间

    obj_path.parent.mkdir(parents=True, exist_ok=True)
    #parents=True 递归创建缺失的父目录，existok= true 允许已经存在目录，不报错
    obj_path.write_bytes(data)#写入obj文件
        

#1.加载mesh
for mesh in robot.findall(".//mesh"):
    path=Path(mesh.attrib["filename"].removeprefix("package://"))
    filename=path.name
    if filename in big_meshes:
        filename=filename.replace(".STL",".obj")
        obj_path=project/"models"/path.parents[1]/"hull_obj"/filename
        # print(str(obj_path))
        if not Path(obj_path).exists():
            hull_obj(obj_path,project/"models"/path)
            
        mesh.set("filename",str(obj_path))
            
    else:
        mesh.set("filename",str(project/"models"/path))
        # assets[filename]=(project/"models"/path).read_bytes()

# print(assets.keys())

actuators=ET.Element("actuator")
equality=ET.Element("equality")

#2.加载joint
fingers=("thumb","index","middle","ring","little")

#把lifting_z关节往上移动0.15米
lift = robot.find("joint[@name='Lifting_Z']")
lifting_z = lift.find("origin").get("xyz").split()
# print(lift_z[0],lift_z[1],float(lift_z[2])+0.15)
lift.find("origin").set("xyz",f"{lifting_z[0]} {lifting_z[1]} {float(lifting_z[2])+0.15}") # 0.492 + 0.15

#设置固定关节
for name in ("Lifting_Z", "Waist_Z", "Waist_Y", "Neck_Z", "Neck_Y"):
    robot.find(f"joint[@name='{name}']").set("type", "fixed")

#防止静态融合
settings=ET.SubElement(robot,"mujoco")
ET.SubElement(settings,"compiler",fusestatic="false")

for joint in robot.findall("joint"):
    name=joint.attrib["name"]
    # if joint.get("type") != "revolute":
    #     continue
    if joint.attrib["type"] != "revolute":
            continue

    mimic=joint.find("mimic")
    if mimic is None:
        kp,kv,armature=("3","0.12","0.0002") if name.startswith(fingers) else ("1200","90","0.025")
        limit=joint.find("limit").attrib
        # limit=joint.attrib["limit"].attrib
        ET.SubElement(
            actuators,"position",name=name,joint=name,kp=kp,kv=kv,
            ctrlrange=f"{limit['lower']} {limit['upper']}",
            armature=armature
        )
    else:
        offset=mimic.get("offset","0")
        scale=mimic.get("multiplier","1")
        ET.SubElement(equality,"joint",joint1=name,joint2=mimic.attrib["joint"],
            polycoef=f"{offset} {scale} 0 0 0"
        )

ground=robot.find("link[@name='Ground']")
ground.remove(ground.find("inertial"))

#3.格式转换得到model
spec=mujoco.MjSpec.from_string(ET.tostring(robot,encoding="unicode"))
scene=ET.fromstring(spec.to_xml())
scene.find("worldbody/body[@name='BASE']").set("pos", "0 0 0.25")
scene.append(actuators)
scene.append(equality)

def add_pick_scene(scene):
    world=scene.find("worldbody")

    ET.SubElement(world, "geom", name="floor", type="plane",
                  pos="0 0 0", size="2 2 0.1", rgba="0.27 0.30 0.34 1")

    ET.SubElement(world,"geom",name="table_top",type="box",
                  pos="0.8 0 1",
                  size="0.3 0.3 0.02",
                  rgba="0.62 0.62 0.62 1",
                  friction="0.45 0.005 0.0001",)
    
    for x in (0.54,1.06):
        for y in (-0.26,0.26):
            ET.SubElement(
                world,"geom",type="cylinder",
                pos=f"{x} {y} 0.49",
                size="0.02 0.49",
                rgba="0.5 0.5 0.5 1",
            )

    parcel=ET.SubElement(
        world,"body",name="pick_box",
        pos="0.7 0.1 1.07",
    )
    ET.SubElement(parcel,"freejoint",name="pick_box_free")
    ET.SubElement(parcel,"geom",name="parcel_shell",type="box",
        size="0.1 0.02 0.05",
        mass="0.18",
        rgba="0.70 0.48 0.27 1",
        friction="1.4 0.005 0.0001",
        )
    ET.SubElement(
        parcel, "geom", name="parcel_label", type="box",
        pos="0 -0.02 0",
        size="0.045 0.0001 0.024",
        rgba="0.97 0.97 0.94 1",
        contype="0", conaffinity="0", mass="0",
    )

add_pick_scene(scene)

#排除胸壳与左右肩座的碰撞
contact = ET.SubElement(scene, "contact")
for side in ("L", "R"):
    ET.SubElement(contact, "exclude", body1="CHEST", body2=f"SCAPULA_{side}")

add_drag_target(scene)
add_box_lock(scene)
model=mujoco.MjModel.from_xml_string(ET.tostring(scene,encoding="unicode"))
model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
model.opt.timestep=0.001
model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
model.opt.impratio = 10.0
# model.opt.gravity[:]=0
# model.opt.disableflags |=int(mujoco.mjtDisableBit.mjDSBL_CONTACT)


#调整初始位置
home={
    "Shoulder_X_L": 0.5,
    "Shoulder_X_R": -0.5,
    # "Elbow_L": -0.7,
    # "Elbow_R": -0.7,
}

data=mujoco.MjData(model)
for name,angle in home.items():
    data.joint(name).qpos[0]=angle
    data.actuator(name).ctrl[0]=angle

mujoco.mj_forward(model,data)
launch_arm_drag(model,data)
# mujoco.viewer.launch(model,data)
