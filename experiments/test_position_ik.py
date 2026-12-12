from env.sort_env import SortEnv
import mujoco
import numpy as np

Env = SortEnv()
Env.reset(seed=42)
p_cube = Env.data.qpos[6:9]
p_target = p_cube.copy()
p_target[2] += 0.05

site_id = mujoco.mj_name2id(Env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

max_step = 0.01
nv = Env.model.nv
jacp = np.zeros((3, nv))

# DLS - Damped Least Squares
lambda_dls = 0.05
tolerance = 0.005
max_iterations = 100
lower_limits = Env.model.jnt_range[:5, 0]
upper_limits = Env.model.jnt_range[:5, 1]

action = Env.data.ctrl[:].copy()

for i in range(max_iterations):
    p_before = Env.data.site_xpos[site_id].copy()
    pos_err = p_target - p_before
    len_pos_err = np.linalg.norm(pos_err)
    if len_pos_err < tolerance:
        print("Target position reached within tolerance.")
        break
    s = min(1, max_step / len_pos_err)
    e_step = s * pos_err
    mujoco.mj_jacSite(Env.model, Env.data, jacp, None, site_id)
    J = jacp[:, :5]
    A = J @ J.T + (lambda_dls ** 2) * np.eye(3)
    y = np.linalg.solve(A, e_step)
    delta_q = J.T @ y
    q_current = Env.data.qpos[:5].copy()
    q_target = q_current + delta_q
    q_target_clipped = np.clip(q_target, lower_limits, upper_limits)
    action[:5] = q_target_clipped
    Env.step(action)
    p_after = Env.data.site_xpos[site_id].copy()
    print(f"Step {i+1}: Gripper moved from {p_before} to {p_after}, distance to target: {np.linalg.norm(p_after - p_target) * 1000:.2f} mm")