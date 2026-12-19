import mujoco
import numpy as np
from env.sort_env import SortEnv
def test_kinematic_ik():
    Env = SortEnv()
    Env.reset(seed=42)
    
    p_cube = Env.data.qpos[6:9]
    p_target = p_cube.copy()
    p_target[2] += 0.05        
        
    max_step = 0.01
    
    nv = Env.model.nv
    jacp = np.zeros((3, nv))
    
    scratch_data = mujoco.MjData(Env.model)
    mujoco.mj_copyData(scratch_data, Env.model, Env.data)
    site_id = mujoco.mj_name2id(Env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    
    lower_limits = Env.model.jnt_range[:5, 0]
    upper_limits = Env.model.jnt_range[:5, 1]
    iterations = 0
    initial_error = np.linalg.norm(Env.data.site_xpos[site_id] - p_target)
    for i in range(100):
        p_before = scratch_data.site_xpos[site_id].copy()
        p_err = p_target - p_before
        len_p_err = np.linalg.norm(p_err)
        if len_p_err < 0.005:
            break

        s = min(1, max_step / len_p_err) if len_p_err > 0 else 1.0
        e_step = s * p_err

        mujoco.mj_jacSite(Env.model, scratch_data, jacp, None, site_id)
        J = jacp[:, :5]
        A = J @ J.T + (0.05 ** 2) * np.eye(3)
        y = np.linalg.solve(A, e_step)
        delta_q = J.T @ y

        q_current = scratch_data.qpos[:5].copy()
        q_target = q_current + delta_q
        
        q_target_clipped = np.clip(q_target, lower_limits, upper_limits)

        scratch_data.qpos[:5] = q_target_clipped
        mujoco.mj_forward(Env.model, scratch_data)
        iterations += 1
    p_after = scratch_data.site_xpos[site_id].copy()
    final_error = np.linalg.norm(p_after - p_target)

    print("Iterations:", iterations)

    print("Error before (mm):", initial_error * 1000)
    print("Error after (mm):", final_error * 1000)

    print("Original position:", Env.data.qpos[0])
    print("Scratch position:", scratch_data.qpos[0])
    print("Final IK configuration:", scratch_data.qpos[:5])

    print("Original simulation time:", Env.data.time)
    print("Scratch simulation time:", scratch_data.time)

    print("Original gripper position:", Env.data.site_xpos[site_id])
    print("Scratch gripper position:", scratch_data.site_xpos[site_id])
    print("Success:", bool(final_error < 0.005))

    scratch_gripper_rotation = scratch_data.site_xmat[site_id].reshape(3, 3)
    print("Scratch gripper rotation matrix:\n", scratch_gripper_rotation)

    local_x = scratch_gripper_rotation[:, 0]
    desired_direction = np.array([0.0, 0.0, -1.0])
    angle_error = np.arccos(np.clip(np.dot(local_x, desired_direction), -1.0, 1.0))
    print("Angle error (degrees):", np.degrees(angle_error))

    print("Scratch gripper direction (local x-axis):", local_x)
    print("Desired direction:", desired_direction)
    
if __name__ == "__main__":
    test_kinematic_ik()