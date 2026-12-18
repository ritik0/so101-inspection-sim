import mujoco
import cv2
import numpy as np 
from pathlib import Path

sim_dir = Path(__file__).resolve().parent
model_path = sim_dir / "inspection_scene.xml"
model = mujoco.MjModel.from_xml_path(str(model_path))

for i in range (model.ncam):
    print(f"camera name : {model.camera(i).name}")

data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model=model, height=480, width=640)
renderer.update_scene(data, camera="top")

rgb_image = renderer.render() #numpy image will be stored as (h, w, c)
print(rgb_image.shape)

bgr_img = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
cv2.imwrite(str(sim_dir / "top_rgb.png"),bgr_img)

renderer.enable_depth_rendering()
renderer.update_scene(data=data,camera="top")
depth_image = renderer.render()
depth_normalized = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
np.save(sim_dir / "top_depth.npy", depth_image)

depth_coloured = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_TURBO)
cv2.imwrite(str(sim_dir / "top_depth.png"),depth_coloured)
print(depth_coloured.shape)