import random
import math
from pathlib import Path
import json
seed = 42
SIM_DIR = Path(__file__).resolve().parent

def generate_scene(seed):
    file_path = SIM_DIR / "inspection_template.xml"
    template_xml = file_path.read_text()
    print("<!-- PARTS_PLACEHOLDER -->" in template_xml)
    parts_xml = ""
    part_positions = []
    num_parts = 1
    random.seed(seed)
    for i in range(num_parts):
        attempts = 0
        is_defective = random.random() < 0.3
        if is_defective:
            defect_type = random.choice(["wrong_color", "stain"])
        else:
            defect_type = "good"
        print(defect_type)
        if defect_type == "wrong_color":
            part_color = "0.9 0.2 0.2 1"
        else:
            part_color = "0.2 0.2 0.9 1"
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
        stain_xml = ""
        if defect_type =="stain":
            stain_xml = f"""<geom type = "box" size = "0.004 0.004 0.0002" pos = "0 0 0.0152 " rgba = "0.08 0.08 0.08 1" contype ="0" conaffinity="0" mass="0"/>"""
                        
        body_xml = f"""<body name = "part_{i+1}" pos = "{part_x} {part_y} {part_z}" euler = "0 0 {part_yaw}">
        <freejoint/>
        <geom type = "box" size = "0.015 0.015 0.015" rgba = "{part_color}"/>
        {stain_xml}
        </body> """
        parts_xml += body_xml + "\n"
    generated_xml = template_xml.replace("<!-- PARTS_PLACEHOLDER -->", parts_xml)
    (SIM_DIR / "generated_scene.xml").write_text(generated_xml)
    scene_info = {"defect_type" : defect_type,
                "position" : [part_x, part_y, part_z],
                "yaw" : part_yaw
    }
    with (SIM_DIR / "generated_scene.json").open("w") as file:
        json.dump(scene_info, file, indent=4)

if __name__ == "__main__":
    generate_scene(42)