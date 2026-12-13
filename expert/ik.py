import numpy as np
import mujoco

def position_ik(env, target_position, max_step=0.01, lambda_dls=0.05, tolerance=0.005, max_iterations=100):
    
    site_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    nv = env.model.nv
    jacp = np.zeros((3, nv))
    
    lower_limits = env.model.jnt_range[:5, 0]
    upper_limits = env.model.jnt_range[:5, 1]
    
    action = env.data.ctrl[:].copy()
    iterations = 0
    for i in range(max_iterations):
        p_before = env.data.site_xpos[site_id].copy()
        pos_err = target_position - p_before
        len_pos_err = np.linalg.norm(pos_err)
        
        if len_pos_err < tolerance:
            print("Target position reached within tolerance.")
            break
        s = min(1, max_step / len_pos_err)
        e_step = s * pos_err
        
        mujoco.mj_jacSite(env.model, env.data, jacp, None, site_id)
        J = jacp[:, :5]
        
        A = J @ J.T + (lambda_dls ** 2) * np.eye(3)
        y = np.linalg.solve(A, e_step)
        delta_q = J.T @ y
        
        q_current = env.data.qpos[:5].copy()
        q_target = q_current + delta_q
        q_target_clipped = np.clip(q_target, lower_limits, upper_limits)
        
        action[:5] = q_target_clipped
        env.step(action)
        iterations += 1
    p_after = env.data.site_xpos[site_id].copy()
    final_error = np.linalg.norm(target_position - p_after)
    return {"success": bool(final_error < tolerance),
            "iterations": iterations,
            "error": float(final_error),
            "final_position": p_after.tolist(),}



    
