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

def validate_dynamic_path(Env, path, gripping_command, allow_gripper_cube=False):
    scratch_data = mujoco.MjData(Env.model)
    mujoco.mj_copyData(scratch_data, Env.model, Env.data)
    initial_cube_position = scratch_data.qpos[6:9].copy()
    site_id = mujoco.mj_name2id(Env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    initial_gripper_height = scratch_data.site_xpos[site_id][2]
    min_cube_bottom_height = np.inf
    for contact_id, contact in enumerate(scratch_data.contact[:scratch_data.ncon]):
        body1_name = Env.model.body(
            Env.model.geom_bodyid[contact.geom1]
        ).name
        body2_name = Env.model.body(
            Env.model.geom_bodyid[contact.geom2]
        ).name
        wrench = np.zeros(6)
        mujoco.mj_contactForce(
            Env.model, scratch_data, contact_id, wrench
        )
        print(
            f"Initial contact: {body1_name} <-> {body2_name} | "
            f"Normal force: {wrench[0]:.6f} N"
        )
    scratch_data.ctrl[5] = gripping_command
    failed_at = None
    for i, q in enumerate(path):
        scratch_data.ctrl[:5] = q
        for substep in range(7):
            mujoco.mj_step(Env.model, scratch_data)
            current_cube_bottom_height = scratch_data.geom_xpos[62, 2] - (np.abs(scratch_data.geom_xmat[62].reshape(3, 3)[2, :]) @ scratch_data.model.geom_size[62])
            min_cube_bottom_height = min(min_cube_bottom_height, current_cube_bottom_height)
            if not Env.is_state_valid(scratch_data, allow_gripper_cube=allow_gripper_cube):
                failed_at = i + 1
                print(f"Invalid state at waypoint {failed_at}, substep {substep + 1}")
                current_robot_position = scratch_data.qpos[:6].copy()
                lower_limit = Env.model.jnt_range[:6, 0]
                upper_limit = Env.model.jnt_range[:6, 1]
                for j in range(6):
                    if current_robot_position[j] < lower_limit[j]:
                        print(f"Joint {j} below lower limit: {current_robot_position[j]} < {lower_limit[j]}")
                    elif current_robot_position[j] > upper_limit[j]:
                        print(f"Joint {j} above upper limit: {current_robot_position[j]} > {upper_limit[j]}")
                print("Number of contacts:", scratch_data.ncon)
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
                        f"body1={body1_name}, body2={body2_name}, "
                        f"geom1={geom1_name}, geom2={geom2_name}, "
                        f"distance={contact.dist * 1000:.2f} mm"
                    )
                break
        cube_gain_height = scratch_data.qpos[8] - initial_cube_position[2]
        gripper_gain_height = scratch_data.site_xpos[site_id][2] - initial_gripper_height
        contacts = Env.get_jaw_contact(scratch_data)
        print(f"Waypoint {i + 1}/{len(path)}, substep {substep + 1}: cube height gain = {cube_gain_height * 1000:.4f} mm, gripper height gain = {gripper_gain_height * 1000:.4f} mm, contacts = {contacts}")
        if failed_at is not None:
            break
    cube_height_gain = scratch_data.qpos[8] - initial_cube_position[2]
    gripper_height_gain = scratch_data.site_xpos[site_id][2] - initial_gripper_height
    cube_geometry_rotation = scratch_data.geom_xmat[62].reshape(3, 3)
    cube_half_dimensions = scratch_data.model.geom_size[62]
    cube_vertical_half_extent = (
        np.abs(cube_geometry_rotation[2, :]) @ cube_half_dimensions
    )
    cube_xy_half_extent = (
        np.abs(cube_geometry_rotation[:2, :]) @ cube_half_dimensions
    )
    cube_center_height = scratch_data.geom_xpos[62, 2]
    cube_bottom_height = cube_center_height - cube_vertical_half_extent
    return { "valid": failed_at is None,
            "cube_height_gain": cube_height_gain,
            "gripper_height_gain": gripper_height_gain,
            "failed_at": failed_at, 
            "total_states": len(path),
            "final_contacts": Env.get_jaw_contact(scratch_data),
            "final_cube_bottom_height": cube_bottom_height,
            "min_cube_bottom_height": min_cube_bottom_height,
            "final_cube_position": scratch_data.qpos[6:9].copy(),
            "final_cube_center_height": cube_center_height,
            "final_cube_vertical_half_extent": cube_vertical_half_extent,
            "final_cube_xy_half_extent": cube_xy_half_extent,
            }

def validate_release(Env, release_commands, allowed_cube_bin=None):
    scratch_data = mujoco.MjData(Env.model)
    mujoco.mj_copyData(scratch_data, Env.model, Env.data)
    failed_at = None
    for i, release_command in enumerate(release_commands):
        scratch_data.ctrl[5] = release_command
        for substep in range(7):
            mujoco.mj_step(Env.model, scratch_data)
            if not Env.is_state_valid(scratch_data, allow_gripper_cube=True, allowed_cube_bin=allowed_cube_bin):
                failed_at = i + 1
                print(f"Invalid state at release command {failed_at}, substep {substep + 1}")
                break
        if failed_at is not None:
            break
    return { "valid": failed_at is None,
            "failed_at": failed_at,
            "total_states": len(release_commands),
            "final_cube_position": scratch_data.qpos[6:9].copy(),
            "final_gripper_position": scratch_data.qpos[5],
            "final_contacts": Env.get_jaw_contact(scratch_data),
            "final_cube_speed": np.linalg.norm(scratch_data.qvel[6:9]),
            "final_cube_ang_speed": np.linalg.norm(scratch_data.qvel[9:12]),
            "final_cube_bottom_height": scratch_data.geom_xpos[62, 2] - np.abs(scratch_data.geom_xmat[62].reshape(3, 3)[2, :]) @ scratch_data.model.geom_size[62],
            }