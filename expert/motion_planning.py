import mujoco
import numpy as np

def validate_path(Env, path, gripper_angle=0.5):
    scratch_data = mujoco.MjData(Env.model)
    mujoco.mj_copyData(scratch_data, Env.model, Env.data)
    scratch_data.qpos[5] = gripper_angle
    failed_at = None
    for i, q in enumerate(path):
        scratch_data.qpos[:5] = q
        mujoco.mj_forward(Env.model, scratch_data)
        if not Env.is_state_valid(scratch_data):
            failed_at = i + 1
            print(f"Invalid path contacts at {failed_at}/{len(path)}:")
            for j in range(scratch_data.ncon):
                contact = scratch_data.contact[j]
                geom1_name = mujoco.mj_id2name(
                    Env.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1
                ) or ""
                geom2_name = mujoco.mj_id2name(
                    Env.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2
                ) or ""
                body1_name = Env.model.body(
                    Env.model.geom_bodyid[contact.geom1]
                ).name
                body2_name = Env.model.body(
                    Env.model.geom_bodyid[contact.geom2]
                ).name
                print(
                    f"Contact {j + 1}/{scratch_data.ncon}: "
                    f"geom1={geom1_name}, geom2={geom2_name}, "
                    f"body1={body1_name}, body2={body2_name}"
                )
            break
    return { "valid": failed_at is None, 
            "failed_at": failed_at, 
            "total_states": len(path) 
            }