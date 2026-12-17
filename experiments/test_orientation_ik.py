import mujoco
import numpy as np
from env.sort_env import SortEnv
import mujoco.viewer
import time
def orientation_ik(Env, 
                   target_position, 
                   target_direction, 
                   max_position_step = 0.01,
                   max_orientation_step = 0.1, 
                   lambda_dls = 0.05, 
                   position_tolerance = 0.005,
                   orientation_tolerance = np.radians(5), 
                   max_iterations = 100, 
                   orientation_weight = 0.1,
                   viewer=None):
    
    site_id = mujoco.mj_name2id(Env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

    direction_norm = np.linalg.norm(target_direction)
    if direction_norm == 0:
        raise ValueError("Target direction cannot be a zero vector.")

    d_desired = target_direction / direction_norm
    jacp = np.zeros((3, Env.model.nv))
    jacr = np.zeros((3, Env.model.nv))
    action = Env.data.ctrl[:].copy()
    
    lower_limits = Env.model.jnt_range[:5, 0]
    upper_limits = Env.model.jnt_range[:5, 1]
    joint_limit_tolerance = 0.001
    iterations = 0
    collision__detected = False
    collision_predicted = False
    for i in range(max_iterations):
        current_position = Env.data.site_xpos[site_id].copy()
        gripper_orientation = Env.data.site_xmat[site_id].reshape(3, 3)
        d_current = gripper_orientation[:, 0] #x-axis
        pos_error = target_position - current_position
        pos_error_norm = np.linalg.norm(pos_error)

        d_product = np.dot(d_current, d_desired)
        angle_error = np.arccos(np.clip(d_product, -1.0, 1.0))

        print(f"Step {iterations} | Position error: {pos_error_norm * 1000:.2f} mm | Orientation error: {np.degrees(angle_error):.2f}°")
        if pos_error_norm < position_tolerance and angle_error < orientation_tolerance:
            print("Target position reached within tolerance.")
            break
        d_cross = np.cross(d_current, d_desired)
        mujoco.mj_jacSite(Env.model, Env.data, jacp, jacr, site_id)

        J_p = jacp[:, :5]
        J_r = jacr[:, :5]
        
        d_current_norm = d_current / np.linalg.norm(d_current)
        P = np.eye(3) - np.outer(d_current_norm, d_current_norm)
        J_o = P @ J_r
        J_o = orientation_weight * J_o
        J_combined = np.vstack((J_p, J_o))

        s_p = min(1, max_position_step / np.linalg.norm(pos_error)) if np.linalg.norm(pos_error) > 0 else 1.0
        e_p_step = s_p * pos_error
        s_o = min(1, max_orientation_step / np.linalg.norm(d_cross)) if np.linalg.norm(d_cross) > 0 else 1.0
        e_o_step = s_o * d_cross
        e_o_step = e_o_step * orientation_weight

        e_combined_step = np.concatenate((e_p_step, e_o_step))
        A = J_combined @ J_combined.T + (lambda_dls ** 2) * np.eye(6)
        y = np.linalg.solve(A, e_combined_step)
        delta_q = J_combined.T @ y

        q_current = Env.data.qpos[:5].copy()
        blocked_upper = (q_current >= upper_limits - joint_limit_tolerance) & (delta_q > 0)
        blocked_lower = (q_current <= lower_limits + joint_limit_tolerance) & (delta_q < 0)
        blocked_joints = blocked_upper | blocked_lower
        if np.any(blocked_joints):
            J_available = J_combined.copy()
            J_available[:, blocked_joints] = 0
            A = J_available @ J_available.T + (lambda_dls ** 2) * np.eye(6)
            y = np.linalg.solve(A, e_combined_step)
            delta_q = J_available.T @ y
        q_target = q_current + delta_q
        q_target_clipped = np.clip(q_target, lower_limits, upper_limits)
        if i == max_iterations - 1:
            print("delta q:", delta_q)
            print("q_target:", q_target)
            print("q_target_clipped", q_target_clipped)
            print("Blocked upper:", blocked_upper)
            print("Blocked lower:", blocked_lower)
            print("Blocked joints:", blocked_joints)
            
        action[:5] = q_target_clipped
        if Env.predict_gripper_cube_contact(action):
            collision_predicted = True
            print("Predicted collision. Action rejected.")
            break
        Env.step(action)
        if viewer is not None:
            viewer.sync()
            time.sleep(0.05)
        iterations += 1
        if Env.gripper_cube_contact:
            collision__detected = True
            print("Collision detected between gripper and cube.")
            break

    position_after = Env.data.site_xpos[site_id].copy()
    final_error = np.linalg.norm(target_position - position_after)
    gripper_orientation_after = Env.data.site_xmat[site_id].reshape(3, 3)
    d_after = gripper_orientation_after[:, 0]
    d_product_after = np.dot(d_after, d_desired)
    final_angle_error = np.arccos(np.clip(d_product_after, -1.0, 1.0))    
    return {"success": bool(final_error < position_tolerance and final_angle_error < orientation_tolerance and 
                            not collision__detected and not collision_predicted),
            "iterations": iterations,
            "position_error": float(final_error),
            "orientation_error": float(final_angle_error),
            "final_position": position_after.tolist(),
            "final_direction":d_after.tolist(),
            "collision_detected": collision__detected,
            "collision_predicted": collision_predicted
            }

Env = SortEnv()
Env.reset(seed=1)
with mujoco.viewer.launch_passive(Env.model, Env.data) as viewer:
    
    action = Env.data.ctrl[:].copy()
    action[5] = 0.5
    for i in range(30):
        Env.step(action)
        viewer.sync()
        time.sleep(0.05)
    print("Actual gripper angle:", Env.data.qpos[5])
    print("Commanded gripper angle:", Env.data.ctrl[5])
    p_cube = Env.data.qpos[6:9]
    p_cube_initial = p_cube.copy()
    target_position = p_cube.copy()
    target_position[2] += 0.025
    target_direction = np.array([0, 0, -1])
    result = orientation_ik(Env=Env, target_position=target_position, target_direction=target_direction, viewer=viewer)
    if result["success"]:
        grasp_position = target_position.copy()
        grasp_position[2] -= 0.01
        grasp_result = orientation_ik(Env=Env, target_position=grasp_position, target_direction=target_direction, viewer=viewer)
        for key, value in grasp_result.items():
            print(f"{key}: {value}")
        if grasp_result["success"]:
            p_cube_before_grasp = Env.data.qpos[6:9].copy()
            close_action = Env.data.ctrl[:].copy()
            close_action[5] = -0.174533
            for i in range(30):
                viewer.sync()
                time.sleep(0.05)
                Env.step(close_action)
            print("Actual gripper angle:", Env.data.qpos[5])
            print("Commanded gripper angle:", Env.data.ctrl[5])
            print("Cube before grasp:", p_cube_before_grasp)
            print("Cube after grasp:", Env.data.qpos[6:9])
            time.sleep(3)

    print("Final joint positions:", Env.data.qpos[:5])
    print("Joint limits:", Env.model.jnt_range[:5])
    for key, value in result.items():
        print(f"{key}: {value}")
    print("Initial cube position:", p_cube_initial)
    print("Final cube position:", Env.data.qpos[6:9])

    while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)