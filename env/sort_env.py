import mujoco
import mujoco.viewer
from sim.scene import generate_scene
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path

class SortEnv():
    def __init__(self,max_episode_steps = 600):
        self.project_root = Path(__file__).resolve().parent.parent
        self.max_episode_steps = max_episode_steps
        
    def reset(self, seed):
        if hasattr(self, "renderer"):
            self.renderer.close()
        generate_scene(seed)
        self.terminated = False
        self.truncated = False
        self.success_streak = 0
        self.episode_steps = 0
        self.ever_lifted = False
        self.possible_drop = False
        with open(self.project_root / "sim" / "generated_scene.json", "r") as file:
            scene_info = json.load(file)
        self.defect_type = scene_info["defect_type"]
        model_path = str(self.project_root / "sim" / "generated_scene.xml")
        self.model = mujoco.MjModel.from_xml_path(model_path)  
        self.data = mujoco.MjData(self.model)
        self.prediction_data = mujoco.MjData(self.model)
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
        self.data.ctrl[:] = action # actuator control commands
        self.gripper_cube_contact = False
        for i in range(7):
            mujoco.mj_step(self.model, self.data)
            if self.has_gripper_cube_contact(self.data):
                self.gripper_cube_contact = True

        on_table = 0.06 <= self.data.qpos[8] <= 0.07
        self.possible_drop = self.ever_lifted and on_table
        if self.data.qpos[8] > 0.10:
            self.ever_lifted = True
        self.episode_steps += 1
        if self.check_success():
            self.success_streak += 1
        else:
            self.success_streak = 0
        print("Success streak", self.success_streak)
        if self.success_streak >=10:
            self.terminated = True
        if self.episode_steps >= self.max_episode_steps and self.terminated is False:
            self.truncated = True
        joint_positions = self.data.qpos[:6].copy()
        self.renderer.update_scene(self.data, camera = "top")
        rgb_image = self.renderer.render()
        observation = {
            "image" : rgb_image,
            "joint_positions" : joint_positions
        }
        return observation

    def check_success(self):
        pos = self.data.qpos[6:9]
        x_pos = pos[0]
        y_pos = pos[1]
        z_pos = pos[2]
        
        inside_good_bin = (0.185 <= x_pos <= 0.215) and (-0.080 <= y_pos <= -0.050)
        inside_reject_bin = (0.185 <= x_pos <= 0.215) and (0.050 <= y_pos <= 0.080)
        gripper_open = self.data.qpos[5] > 1.5

        if self.defect_type == "good":
            correct_bin = inside_good_bin
            wrong_bin  = inside_reject_bin
        else:
            correct_bin = inside_reject_bin
            wrong_bin = inside_good_bin   
        self.wrong_bin = wrong_bin
        height_ok = (0.07 <= z_pos <= 0.08)
        cube_velocity = self.data.qvel[6:9]
        speed = np.linalg.norm(cube_velocity)
        speed_ok = (0.01 > speed)
        cube_ang_velocity = self.data.qvel[9:12]
        ang_speed = np.linalg.norm(cube_ang_velocity)
        ang_speed_ok = (0.1 > ang_speed)
        
        episode_success = correct_bin and height_ok and speed_ok and ang_speed_ok and gripper_open
        return episode_success

    def has_gripper_cube_contact(self, data):
        for j in range(data.ncon):
            contact = data.contact[j]
            geom1_name = self.model.geom(contact.geom[0]).name
            geom2_name = self.model.geom(contact.geom[1]).name
            body1_name = self.model.body(self.model.geom_bodyid[contact.geom[0]]).name
            body2_name = self.model.body(self.model.geom_bodyid[contact.geom[1]]).name
            if (geom1_name == "worktable" and body2_name == "part_1") or \
                (geom2_name == "worktable" and body1_name == "part_1"):
                    continue
            bodies = {body1_name, body2_name}
            if "part_1" in bodies and bodies.intersection({"gripper", "moving_jaw_so101_v1"}):
                    return True
        return False

    def predict_gripper_cube_contact(self, action):
        mujoco.mj_copyData(self.prediction_data, self.model, self.data)
        self.prediction_data.ctrl[:] = action
        for i in range(7):
            mujoco.mj_step(self.model, self.prediction_data)
            if self.has_gripper_cube_contact(self.prediction_data):
                return True
        return False

    def is_state_valid(self, data, allow_gripper_cube = False, allowed_cube_bin = None):
        qpos = data.qpos[:6]
        lower_limits = self.model.jnt_range[:6, 0]
        upper_limits = self.model.jnt_range[:6, 1]
        if not np.all((qpos >= lower_limits) & (qpos <= upper_limits)):
            return False

        for i in range(data.ncon):
            contact = data.contact[i]
            geom1_name = self.model.geom(contact.geom1).name
            geom2_name = self.model.geom(contact.geom2).name
            body1_name = self.model.body(self.model.geom_bodyid[contact.geom1]).name
            body2_name = self.model.body(self.model.geom_bodyid[contact.geom2]).name
            if allow_gripper_cube:
                bodies = {body1_name, body2_name}
                gripper_cube_contact = "part_1" in bodies and bool(bodies.intersection({"gripper", "moving_jaw_so101_v1"}))
                if allow_gripper_cube and gripper_cube_contact:
                    continue
                if (geom1_name == "gripper" and body2_name == "part_1") or (geom2_name == "gripper" and body1_name == "part_1"):
                    continue
            cube_table_contact = (
                geom1_name == "worktable" and body2_name == "part_1"
            ) or (
                geom2_name == "worktable" and body1_name == "part_1"
            )
            if cube_table_contact:
                continue
            if allowed_cube_bin is not None:
                if (
                    geom1_name.startswith(allowed_cube_bin + "_") and body2_name == "part_1"
                ) or (
                    geom2_name.startswith(allowed_cube_bin + "_") and body1_name == "part_1"
                ):
                    continue
            return False
        return True
    
    def get_jaw_contact(self, data):
        fixed_jaw_contact = False
        moving_jaw_contact = False
        for i in range(data.ncon):
            contact = data.contact[i]
            body1_name = self.model.body(self.model.geom_bodyid[contact.geom[0]]).name
            body2_name = self.model.body(self.model.geom_bodyid[contact.geom[1]]).name
            bodies = {body1_name, body2_name}
            if "moving_jaw_so101_v1" in bodies and "part_1" in bodies:
                moving_jaw_contact = True
            if "gripper" in bodies and "part_1" in bodies:
                fixed_jaw_contact = True
        return { "fixed_jaw_contact": fixed_jaw_contact, "moving_jaw_contact": moving_jaw_contact }