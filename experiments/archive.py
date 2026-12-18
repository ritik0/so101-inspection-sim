import mujoco
import mujoco.viewer
from sim.scene import generate_scene
import numpy as np
import json
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

class SortEnv():
    def __init__(self):
        model_path = PROJECT_ROOT / "sim" / "generated_scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        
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
        with (PROJECT_ROOT / "sim" / "generated_scene.json").open("r") as file:
            scene_info = json.load(file)
        self.defect_type = scene_info["defect_type"]
        model_path = PROJECT_ROOT / "sim" / "generated_scene.xml"
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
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
        on_table = 0.06 <= self.data.qpos[8] <= 0.07
        self.possible_drop = self.ever_lifted and on_table
        if self.data.qpos[8] > 0.10:
            self.ever_lifted = True
        self.episode_steps += 1
        if self.check_success():
            self.success_streak += 1
        else:
            self.success_streak = 0
        if self.success_streak >=10:
            self.terminated = True
        if self.episode_steps >= 600 and self.terminated is False:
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


if __name__ == "__main__":
    env = SortEnv()
    obs = env.reset(seed=42)

    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    print("Site ID:", site_id)
    print("World position:", env.data.site_xpos[site_id])

    print("Before:", env.data.site_xpos[site_id].copy())
    env.step([0.5, 0, 0, 0, 0, 0])
    print("After:", env.data.site_xpos[site_id])

    print("Defect:", env.defect_type)
    print("Image shape:", obs["image"].shape)

    obs = env.step(np.zeros(6))
    print("Joint positions:", obs["joint_positions"])
    print("Episode steps:", env.episode_steps)
    print("Position coordinates:", env.model.nq)
    print("Velocity DOFs:", env.model.nv)
    jacp = np.zeros((3, env.model.nv))
    jacr = np.zeros((3, env.model.nv))
    mujoco.mj_jacSite(env.model, env.data, jacp, jacr, site_id)
    print(jacp.shape)
    print(jacp[:, :5])
    print(jacr.shape)
    print(jacr[:, :5])
    p_gripper = env.data.site_xpos[site_id]
    p_target = env.data.qpos[6:9].copy()
    p_target[2] = p_target[2] + 0.05
    e = p_target - p_gripper
    distance = np.linalg.norm(e)
    max_step = 0.01
    s = min(1, max_step / max(distance, 1e-12))
    e_step = e * s
    J = jacp[:, :5]
    damping = 0.05
    A = J @ J.T + ((damping ** 2) * np.eye(3))
    y = np.linalg.solve(A, e_step)
    delta_q = J.T @ y
    q_target = env.data.qpos[:5] + delta_q
    print(q_target)
    print(env.model.jnt_range[:5])
    print(env.model.jnt_range[0, 0])
    for i in range(5):
        if (env.model.jnt_range[i, 0]) <= q_target[i] <= (env.model.jnt_range[i, 1]):
            print("within limits")
        else:
            print("outside limits")

    action = env.data.ctrl.copy()
    print(action)
    action[:5] = q_target
    print(action)

    before = env.data.site_xpos[site_id].copy()
    distance_before = np.linalg.norm(p_target - before)

    env.step(action)

    after = env.data.site_xpos[site_id].copy()
    distance_after = np.linalg.norm(p_target - after)

    print("Gripper moved:", np.linalg.norm(after - before))
    print("Distance before:", distance_before)
    print("Distance after:", distance_after)
    print("Requested movement", e_step)
    print("Actual movement", after - before)

    e = p_target - after
    mujoco.mj_jacSite(env.model, env.data, jacp, jacr, site_id)
    print("Updated error:", e)
    print("Updated Jacobian:", jacp[:, :5])
    print("Updated Jacobian (rotational):", jacr[:, :5])

    J_stack = np.vstack((jacp[:, :5], jacr[:, :5]))
    print("Stacked Jacobian shape:", J_stack.shape)
    print("Stacked Jacobian:", J_stack)

    distance = np.linalg.norm(e)
    s = min(1, max_step / max(distance, 1e-12))
    e_step = e * s
    A = J @ J.T + ((damping ** 2) * np.eye(3))
    y = np.linalg.solve(A, e_step)
    delta_q = J.T @ y
    q_target = env.data.qpos[:5] + delta_q
    action[:5] = q_target
    env.step(action)
    distance = np.linalg.norm(p_target - env.data.site_xpos[site_id])
    print("Final distance to target:", distance)

    tolerance = 0.005
    if distance < tolerance:
        print("Target reached!")
    else:
        print("Target not reached.")

    for i in range(100):
        e = p_target - env.data.site_xpos[site_id]
        distance = np.linalg.norm(e)

        if distance < tolerance:
            print("Target reached! at step", i)
            break
        s = min(1, max_step / max(distance, 1e-12))
        e_step = e * s
        mujoco.mj_jacSite(env.model, env.data, jacp, jacr, site_id)
        A = J @ J.T + ((damping ** 2) * np.eye(3))
        y = np.linalg.solve(A, e_step)
        delta_q = J.T @ y
        q_target = env.data.qpos[:5] + delta_q
        np.clip(q_target, env.model.jnt_range[:5, 0], env.model.jnt_range[:5, 1], out=q_target)
        action[:5] = q_target
        env.step(action)
    final_error = p_target - env.data.site_xpos[site_id]
    print("Final error (mm):", final_error * 1000)
    print("Final distance to target (mm):", np.linalg.norm(final_error) * 1000)

    R = env.data.site_xmat[site_id].reshape(3, 3)
    d_current = R[:, 0]
    P = np.eye(3) - np.outer(d_current, d_current)
    print("Projection matrix P:\n", P)
    print("Projection matrix shape:", P.shape)
    print("P @ d_current:", P @ d_current)
    print("Rank of P:", np.linalg.matrix_rank(P))
    d_desired = np.array([0, 0, -1])
    print("Gripper position:", env.data.site_xpos[site_id])
    print("Arm joints:", env.data.qpos[:5])
    print("Current direction:", d_current)
    dot_product = np.clip(np.dot(d_current, d_desired), -1.0, 1.0)
    angle = np.arccos(dot_product)
    print("Angle between gripper's X-axis and desired direction (degrees):", np.degrees(angle))

    print("Cube center:", env.data.qpos[6:9])
    print("Gripper frame:", env.data.site_xpos[site_id])
    print("Approach target:", p_target)

    print("Gripper Orientation:", env.data.site_xmat[site_id].reshape(3, 3))

    e_orientation = np.cross(d_current, d_desired)
    print("Orientation alignment vector:", e_orientation)
    print("Magnitude:", np.linalg.norm(e_orientation))

    fixed_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_sph_tip1")
    moving_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_sph_tip1")
    print("Fixed jaw position:", env.data.geom_xpos[fixed_id])
    print("Moving jaw position:", env.data.geom_xpos[moving_id])
    print("GripperFrame:", env.data.site_xpos[site_id])

    p1 = env.data.geom_xpos[fixed_id]
    p2 = env.data.geom_xpos[moving_id]
    midpoint = (p1 + p2) / 2
    print("Midpoint between jaws:", midpoint)
    fingertip_seperation = np.linalg.norm(p1 - p2)
    print("Fingertip separation (mm):", fingertip_seperation * 1000)
    refernce_point_offset = np.linalg.norm(midpoint - env.data.site_xpos[site_id])
    print("Reference point offset (mm):", refernce_point_offset * 1000)

    env.reset(seed=42)
    gripper_orientation = env.data.site_xmat[site_id].reshape(3, 3)
    action = [0, 0, 0, 0, 0, -1.7453]

    for i in range(50):
        env.step(action)
    print("Gripper position:", env.data.qpos[5])
    distance = np.linalg.norm(env.data.geom_xpos[fixed_id] - env.data.geom_xpos[moving_id])
    print("Fingertip separation (mm):", distance * 1000)

    seperation = env.data.geom_xpos[fixed_id] - env.data.geom_xpos[moving_id]
    print("Fingertip separation (mm):", seperation * 1000)

    v_local = gripper_orientation.T @ seperation
    print("Fingertip separation in gripper close frame (mm):", v_local * 1000)

    action = [0, 0, 0, 0, 0, 0.3]
    for i in range(50):
        env.step(action)
    print("Gripper position:", env.data.qpos[5])
    distance = np.linalg.norm(env.data.geom_xpos[fixed_id] - env.data.geom_xpos[moving_id])
    print("Fingertip separation (mm):", distance * 1000)

    seperation = env.data.geom_xpos[fixed_id] - env.data.geom_xpos[moving_id]
    print("Fingertip separation (mm):", seperation * 1000)

    v_local = gripper_orientation.T @ seperation
    print("Fingertip separation in gripper open frame (mm):", v_local * 1000)

    fixed_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_box4")
    moving_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_box2")

    print("Fixed Box center:", env.data.geom_xpos[fixed_id])
    print("Moving Box center:", env.data.geom_xpos[moving_id])
    print("Fixed box rotation:\n", env.data.geom_xmat[fixed_id].reshape(3, 3))
    print("Moving box rotation:\n", env.data.geom_xmat[moving_id].reshape(3, 3))

    fixed_x = env.data.geom_xmat[fixed_id].reshape(3, 3)[:, 0]  
    moving_x = env.data.geom_xmat[moving_id].reshape(3, 3)[:, 0]
    print("Dot Product of X axes:", np.dot(fixed_x, moving_x))

    print("fixed_jaw_box4 position:", env.data.geom_xpos[fixed_id]) 
    print("moving_jaw_box2 position:", env.data.geom_xpos[moving_id])

    R_relative = env.data.geom_xmat[moving_id].reshape(3, 3).T @ env.data.geom_xmat[fixed_id].reshape(3, 3)
    print("Relative rotation matrix:\n", R_relative)

    h_projected = np.sum(np.abs(R_relative[0, :] * env.model.geom_size[moving_id]))
    print("Projected height (mm):", h_projected * 1000)

    jacp = np.zeros((3, env.model.nv))
    jacr = np.zeros((3, env.model.nv))
    mujoco.mj_jacSite(env.model, env.data, jacp, jacr, site_id)
    J_orientation = P @ jacr[:, :5]
    print("Projected Jacobian (rotational):", J_orientation)
    print("Projected Jacobian shape:", J_orientation.shape)