import mujoco
import mujoco.viewer
model_path = "/home/ritik/so101-inspection-sim/sim/generated_scene.xml"
model = mujoco.MjModel.from_xml_path(model_path)

data = mujoco.MjData(model)
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()

print(model.nbody)
for i in range(model.nbody):
    body_name = model.body(i).name
    if body_name.startswith("part_"):
        print(body_name)