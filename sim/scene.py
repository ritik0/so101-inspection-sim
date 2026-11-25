import random
import math
from pathlib import Path

file_path = Path("sim/inspection_template.xml")
template_xml = file_path.read_text()
print("<!-- PARTS_PLACEHOLDER -->" in template_xml)

parts_xml = ""
part_positions = []
num_parts = random.randint(4, 6)
for i in range(num_parts):
    attempts = 0
    while True:
        attempts += 1
        part_x = random.uniform(0.28, 0.40)
        part_y = random.uniform(-0.07, 0.07)
        part_z = 0.12
        part_yaw = random.uniform(-math.pi, math.pi)
        is_valid = True
        for part_position in part_positions:
            if math.dist((part_x, part_y), (part_position)) < 0.05:
                print("Too Close!")
                is_valid = False
        if is_valid:
            print("Accepted")
            part_positions.append((part_x,part_y))
            break
        if attempts >= 200:
            raise RuntimeError("Too many attempts")
    body_xml = f"""<body name = "part_{i+1}" pos = "{part_x} {part_y} {part_z}" euler = "0 0 {part_yaw}">
    <freejoint/>
    <geom type = "box" size = "0.015 0.015 0.015" rgba = "0.2 0.4 0.9 1"/>
    </body> """
    parts_xml += body_xml + "\n"
print(f"Generated {num_parts} parts")
generated_xml = template_xml.replace("<!-- PARTS_PLACEHOLDER -->", parts_xml)
Path("sim/generated_scene.xml").write_text(generated_xml)