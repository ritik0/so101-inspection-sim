import mujoco

model_path = "/home/ritik/so101-inspection-sim/sim/inspection_scene.xml"
model = mujoco.MjModel.from_xml_path(model_path)

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

print(data.body("part_1").xpos[2])

for i in range (200):
    mujoco.mj_step(model, data)
print(data.body("part_1").xpos[2])