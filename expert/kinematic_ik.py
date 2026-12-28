import mujoco
import numpy as np


def kinematic_orientation_ik(Env,
                             target_position,
                             target_direction,
                             initial_q,
                             verbose=False,
                             joint_margin=0.0):
    nv = Env.model.nv
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    orientation_tolerance = np.radians(5.0)
    orientation_weight = 0.1
    max_orientation_step = 0.1
    max_position_step = 0.01
    lambda_dls = 0.05
    joint_limit_tolerance = 0.001

    lower_limits = Env.model.jnt_range[:5, 0] + joint_margin
    upper_limits = Env.model.jnt_range[:5, 1] - joint_margin
    scratch_data = mujoco.MjData(Env.model)
    mujoco.mj_copyData(scratch_data, Env.model, Env.data)
    scratch_data.qpos[:5] = np.clip(initial_q, lower_limits, upper_limits)
    mujoco.mj_forward(Env.model, scratch_data)
    site_id = mujoco.mj_name2id(Env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    direction_norm = np.linalg.norm(target_direction)
    if direction_norm == 0:
        raise ValueError("Target direction cannot be a zero vector.")


    iterations = 0
    initial_error = np.linalg.norm(scratch_data.site_xpos[site_id] - target_position)
    if verbose:
        print("Initial error:", initial_error)
    for i in range(100):
        current_position = scratch_data.site_xpos[site_id].copy()
        gripper_orientation = scratch_data.site_xmat[site_id].reshape(3, 3)
        d_current = gripper_orientation[:, 0]
        pos_error = target_position - current_position
        pos_error_norm = np.linalg.norm(pos_error)
        d_product = np.dot(d_current, target_direction)
        angle_error = np.arccos(np.clip(d_product, -1.0, 1.0))
        if verbose and i % 10 == 0:
            print(f"Iteration {i}: {pos_error_norm * 1000:.2f} mm, {np.degrees(angle_error):.2f}°")
        if pos_error_norm < 0.005 and angle_error < orientation_tolerance:
            break
        d_cross = np.cross(d_current, target_direction)
        mujoco.mj_jacSite(Env.model, scratch_data, jacp, jacr, site_id)
        J_p = jacp[:, :5]
        J_r = jacr[:, :5]
        d_current_norm = d_current / np.linalg.norm(d_current)
        P = np.eye(3) - np.outer(d_current_norm, d_current_norm)
        J_o = orientation_weight * (P @ J_r)
        J_combined = np.vstack((J_p, J_o))

        s_p = min(1, max_position_step / pos_error_norm) if pos_error_norm > 0 else 1.0
        e_p_step = s_p * pos_error
        d_cross_norm = np.linalg.norm(d_cross)
        s_o = min(1, max_orientation_step / d_cross_norm) if d_cross_norm > 0 else 1.0
        e_o_step = orientation_weight * s_o * d_cross

        e_combined_step = np.concatenate((e_p_step, e_o_step))
        A = J_combined @ J_combined.T + (lambda_dls ** 2) * np.eye(6)
        y = np.linalg.solve(A, e_combined_step)
        delta_q = J_combined.T @ y

        q_current = scratch_data.qpos[:5].copy()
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
        scratch_data.qpos[:5] = np.clip(q_target, lower_limits, upper_limits)
        mujoco.mj_forward(Env.model, scratch_data)
        iterations += 1

    final_position = scratch_data.site_xpos[site_id].copy()
    final_orientation = scratch_data.site_xmat[site_id].reshape(3, 3)
    final_direction = final_orientation[:, 0]
    pos_error_norm = np.linalg.norm(target_position - final_position)
    d_product = np.dot(final_direction, target_direction)
    angle_error = np.arccos(np.clip(d_product, -1.0, 1.0))

    return {
        "success": bool(pos_error_norm < 0.005 and angle_error < orientation_tolerance),
        "iterations": iterations,
        "final_position": final_position,
        "final_orientation": final_orientation,
        "final_direction": final_direction,
        "position_error": pos_error_norm,
        "angle_error": angle_error,
        "final_qpos": scratch_data.qpos[:5].copy(),
        "scratch_data": scratch_data,
    }
