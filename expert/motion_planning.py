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

def validate_dynamic_path(Env, path, gripper_command, allow_gripper_cube=False):
    scratch_data = mujoco.MjData(Env.model)
    mujoco.mj_copyData(scratch_data, Env.model, Env.data)
    initial_cube_position = scratch_data.qpos[6:9].copy()
    scratch_data.ctrl[5] = gripper_command
    failed_at = None
    for i, q in enumerate(path):
        scratch_data.ctrl[:5] = q
        for _ in range(7):
            mujoco.mj_step(Env.model, scratch_data)
            if not Env.is_state_valid(scratch_data, allow_gripper_cube=allow_gripper_cube):
                failed_at = i + 1
                break
        if failed_at is not None:
            break
    cube_height_gain = scratch_data.qpos[8] - initial_cube_position[2]
    return { "valid": failed_at is None,
            "cube_height_gain": cube_height_gain,
            "failed_at": failed_at, 
            "total_states": len(path),
            "final_contacts": Env.get_jaw_contact(scratch_data) 
            }