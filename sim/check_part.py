import mujoco
from pathlib import Path

model_path = Path(__file__).resolve().parent / "inspection_scene.xml"
model = mujoco.MjModel.from_xml_path(str(model_path))

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print(data.body("part_1").xpos[2])

for i in range (200):
    mujoco.mj_step(model, data)
print(data.body("part_1").xpos[2])