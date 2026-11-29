import mujoco
from sim.scene import generate_scene
import numpy as np

class SortEnv():
    def __init__(self):
        model_path = "/home/ritik/so101-inspection-sim/sim/generated_scene.xml"
        self.model = mujoco.MjModel.from_xml_path(model_path)   
        self.data = mujoco.MjData(self.model)
        
    def reset(self, seed):
        if hasattr(self, "renderer"):
            self.renderer.close()
        generate_scene(seed)
        model_path = "/home/ritik/so101-inspection-sim/sim/generated_scene.xml"
        self.model = mujoco.MjModel.from_xml_path(model_path)  
        self.data = mujoco.MjData(self.model)
        for i in range(100):
            mujoco.mj_step(self.model,self.data)
    
        joint_positions = self.data.qpos[:6].copy()
        self.renderer = mujoco.Renderer(self.model, height=128, width=128)
        self.renderer.update_scene(self.data, camera = "top")
        rgb_image = self.renderer.render()
        observation = {
        "image" : rgb_image,
        "joint_positions" : joint_positions
        }
        return observation

    def step(self, action):
        action = np.asarray(action)
        if action.shape != (6,):
            raise ValueError("Invalid Shape")
        self.data.ctrl[:] = action
        for i in range(7):
            mujoco.mj_step(self.model, self.data)
        joint_positions = self.data.qpos[:6].copy()
        self.renderer.update_scene(self.data, camera = "top")
        rgb_image = self.renderer.render()
        observation = {
            "image" : rgb_image,
            "joint_positions" : joint_positions
        }
        return observation

if __name__ == "__main__":
    env = SortEnv()
    obs = env.reset(seed=42)
    action = [0.5, 0, 0, 0, 0, 0]

    obs1 = env.step(action)
    print("Step 1:", obs1["joint_positions"][0], env.data.time)

    obs2 = env.step(action)
    print("Step 2:", obs2["joint_positions"][0], env.data.time)