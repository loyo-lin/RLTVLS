from pathlib import Path
import xml.etree.ElementTree as ET

models=Path(__file__).parent.parent / "models"
robot=ET.parse(models/"WA1_0303"/"urdf"/"URDF_WA1.urdf").getroot()

for side, dir in(("L","LEFT"),("R","RIGHT")):
    package=f"D6_L_{dir}_HAND"
    hand=ET.parse(models/package/"urdf"/f"{package}.urdf").getroot()
    robot.remove(robot.find(f'link[@name="HAND_{side}"]'))#去掉原来的hand link
    robot.extend(hand.findall("link")+hand.findall("joint"))

output=models/"WA1_D6_Merged.urdf"
ET.ElementTree(robot).write(output,encoding="utf-8",xml_declaration=True)
print(output)