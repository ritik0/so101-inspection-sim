import mujoco
import time
import mujoco.viewer
from pathlib import Path

model_path = Path(__file__).resolve().parents[2] / "mujoco_menagerie" / "robotstudio_so101" / "scene.xml"

model = mujoco.MjModel.from_xml_path(str(model_path))
print (f"Number of Joints are {model.njnt}")
print (f"Number of Actuators are {model.nu}")

for i in range(6):
    print(f"Name of the joints are {model.joint(i).name}")
    print(f"Range of the {model.joint(i).name} is {model.jnt_range[i]}")

data = mujoco.MjData(model)
with mujoco.viewer.launch_passive(model, data) as viewer:
    print(f"Initial positions:{data.qpos}")

    data.ctrl[0] = 0.5
    data.ctrl[1] = -0.3
    for i in range(500):
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)
        if i % 50 == 0:
            print(f"{data.time}")
            print(f"{data.qpos[0]}")
            print(f"{data.qpos[1]}")

    print(f"Final positions:{data.qpos}")