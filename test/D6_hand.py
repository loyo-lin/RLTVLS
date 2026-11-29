#测试用的，生成d6手然后独立控制各关节
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import mujoco.viewer


project=Path(__file__).resolve().parent #指向test
hand_dir=project.parent/"models"/"D6_L_LEFT_HAND"
source=hand_dir/"urdf"/"D6_L_LEFT_HAND.urdf"

robot=ET.parse(source).getroot()#1.从urdf这个文件里读取根节点

assets={}

for mesh in robot.findall(".//mesh"):#2.从robot节点找mesh并添加到assets中
    #print(mesh.attrib)
    filename=Path(mesh.attrib["filename"]).name
    assets[filename]=(hand_dir/"meshes"/filename).read_bytes()
    #mesh.set("filename",filename)

actuators=ET.Element("actuator")
equality=ET.Element("equality")

for joint in robot.findall("joint"):#3.从robot节点中找joint区分主动和跟随
    if joint.get("type")!="revolute":
        continue
    name=joint.attrib["name"]
    mimic=joint.find("mimic")
    if mimic is None:
        limit=joint.find("limit").attrib
        ET.SubElement(#对urdf的主动关节转换到MJCF的actuator，采用位置伺服
            actuators,"position",name=name,joint=name,kp="5",kv="0.12",
            ctrlrange=f"{limit['lower']} {limit['upper']}",
            armature="0.0002"
        )

    else:
        offset=mimic.get("offset","0")
        scale=mimic.get("multiplier","1")
        ET.SubElement(equality,"joint",joint1=name,joint2=mimic.attrib["joint"],
        polycoef=f"{offset} {scale} 0 0 0")#完成urdf的mimic到MJCF等式约束的转换）
        # joint.remove(mimic)

settings=ET.SubElement(robot,"mujoco")
ET.SubElement(settings,"compiler",fusestatic="false")#关闭静态融合，使得手掌body依旧独立，后面才可以排除contact

#4.将robot（elem）转换到MJCF并加入actuator和equality之后生成model进行测试
spec=mujoco.MjSpec.from_string(ET.tostring(robot,encoding="unicode"),assets=assets)
scene=ET.fromstring(spec.to_xml())
scene.append(actuators)
scene.append(equality) 

#5.关闭碰撞测试（11.28）
contact=ET.SubElement(scene,"contact")
for finger in("thumb","index","middle","ring","little"):
    ET.SubElement(contact,"exclude",body1="HAND_L",body2=f"{finger}_Link1_L")

# for joint in scene.findall(".//body/joint"):
#     joint.set("armature","0.0002")#设置电枢惯量，增加稳定

model=mujoco.MjModel.from_xml_string(ET.tostring(scene,encoding="unicode"),assets=assets)
model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
model.opt.timestep=0.001
# model.opt.gravity[:]=0
# model.opt.disableflags |=int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
mujoco.viewer.launch(model)