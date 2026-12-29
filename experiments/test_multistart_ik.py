import numpy as np
from env.sort_env import SortEnv
from expert.kinematic_ik import kinematic_orientation_ik
import mujoco
from expert.motion_planning import validate_path
import mujoco.viewer
import time
from expert.motion_planning import validate_dynamic_path, validate_path, validate_release

execute_placement = False

Env = SortEnv(max_episode_steps=800)
Env.reset(seed=42)

action = Env.data.ctrl.copy()
action[5] = 0.5
for i in range(30):
    Env.step(action)
print("Actual gripper angle:", Env.data.qpos[5])
print("Commanded gripper angle:", Env.data.ctrl[5])

p_cube = Env.data.qpos[6:9]
p_target = p_cube.copy()
p_target[2] += 0.025

d_desired = np.array([0.0, 0.0, -1.0])
lower_limits = Env.model.jnt_range[:5, 0]
upper_limits = Env.model.jnt_range[:5, 1]

original_q = Env.data.qpos[:5].copy()
initial_q = [0.1206004, -0.61874359, 0.75084172, 0.58642139, -0.00815594]
random_configurations = []
results = []
valid_candidates = []
rng = np.random.default_rng(seed=42)
for i in range(18):
    random_q = rng.uniform(lower_limits, upper_limits)
    random_configurations.append(random_q)
initial_configurations = np.stack([original_q, initial_q, *random_configurations])

for i, q in enumerate(initial_configurations):
    result = kinematic_orientation_ik(Env, p_target, d_desired, q)
    print(
        f"Attempt {i + 1}/{len(initial_configurations)} | "
        f"Success: {result['success']} | "
        f"Position: {result['position_error'] * 1000:.2f} mm | "
        f"Orientation: {np.degrees(result['angle_error']):.2f}°"
    )
    results.append(result)
print("Total attempts:", len(results))
successful_attempts = [r for r in results if r["success"]]
print("Successful gripper configurations:", [r["scratch_data"].qpos[5] for r in successful_attempts])

for candidate_index, r in enumerate(successful_attempts, start=1):
    scratch_data = r["scratch_data"]
    scratch_data.qpos[5] = 0.5
    mujoco.mj_forward(Env.model, scratch_data)
    valid = Env.is_state_valid(scratch_data)
    if valid:
        valid_candidates.append(r)
    print(f"Candidate {candidate_index} | Valid state: {valid}")
    print("Number of contacts:", scratch_data.ncon)
    for i in range(scratch_data.ncon):
        contact = scratch_data.contact[i]
        geom1_name = mujoco.mj_id2name(Env.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or ""
        geom2_name = mujoco.mj_id2name(Env.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or ""
        body1_name = Env.model.body(Env.model.geom_bodyid[contact.geom1]).name
        body2_name = Env.model.body(Env.model.geom_bodyid[contact.geom2]).name
        print(
            f"{body1_name}/{geom1_name} <-> {body2_name}/{geom2_name} | "
            f"Distance: {contact.dist * 1000:.2f} mm"
        )
    collision = Env.has_gripper_cube_contact(scratch_data)
    print("Gripper opening angle:", scratch_data.qpos[5], "Collision with cube:", collision)
    print("Position error:", r["position_error"], "Orientation error:", r["angle_error"])
print("Home state valid:", Env.is_state_valid(Env.data))
print("Valid candidates:", len(valid_candidates))

invalid_state = mujoco.MjData(Env.model)
mujoco.mj_copyData(invalid_state, Env.model, Env.data)
invalid_state.qpos[0] = upper_limits[0] + 0.1
mujoco.mj_forward(Env.model, invalid_state)
print("Invalid state valid:", Env.is_state_valid(invalid_state))

sample_data = mujoco.MjData(Env.model)
valid_count = 0
invalid_count = 0
for i in range(len(random_configurations)):
    mujoco.mj_copyData(sample_data, Env.model, Env.data)
    sample_data.qpos[:5] = random_configurations[i]
    sample_data.qpos[5] = 0.5
    mujoco.mj_forward(Env.model, sample_data)
    valid = Env.is_state_valid(sample_data)
    if valid:
        valid_count += 1
    else:
        invalid_count += 1
    print(f"Sample state {i + 1}/{len(random_configurations)} | Valid: {valid}")

print("Total sampled states:", len(random_configurations))
print("Valid states:", valid_count)
print("Invalid states:", invalid_count)

q_start = Env.data.qpos[:5].copy()
valid_path_count = 0
for candidate_index, r in enumerate(valid_candidates, start=1):
    q_goal = r["final_qpos"]
    path = np.linspace(q_start, q_goal, num=101)
    validation = validate_path(Env, path)
    path_valid = validation["valid"]
    failed_at = validation["failed_at"]
    if path_valid:
        valid_path_count += 1
    failed_at_text = f"{failed_at}/{len(path)}" if failed_at is not None else "None"
    print(
        f"Candidate {candidate_index} | Path valid: {path_valid} | "
        f"Failed at: {failed_at_text}"
    )
print(f"Valid paths: {valid_path_count}/{len(valid_candidates)}")

q_waypoint = np.array(initial_q)
waypoint_data = mujoco.MjData(Env.model)
mujoco.mj_copyData(waypoint_data, Env.model, Env.data)
waypoint_data.qpos[:5] = q_waypoint
waypoint_data.qpos[5] = 0.5
mujoco.mj_forward(Env.model, waypoint_data)
waypoint_valid = Env.is_state_valid(waypoint_data)
if waypoint_valid and valid_candidates:
    print("Waypoint state is valid.")
    q_goal = valid_candidates[0]["final_qpos"]
    path_1 = np.linspace(q_start, q_waypoint, num=101)
    path_2 = np.linspace(q_waypoint, q_goal, num=101)
    result_1 = validate_path(Env, path_1)
    result_2 = validate_path(Env, path_2)
    print("Validation result for path 1:", result_1)
    print("Validation result for path 2:", result_2)
    complete_path_valid = result_1["valid"] and result_2["valid"]
    print("Complete path valid:", complete_path_valid)
    direct_path = np.linspace(q_start, q_goal, num=101)
    direct_path_result = validate_path(Env, direct_path)
    print("Validation result for direct path:", direct_path_result)
    complete_path = np.concatenate([path_1, path_2[1:]], axis=0)
    complete_path_result = validate_path(Env, complete_path)
    print("Validation result for complete path:", complete_path_result)
    if complete_path_result["valid"]:
        with mujoco.viewer.launch_passive(Env.model, Env.data) as viewer:
            action = Env.data.ctrl.copy()
            cube_before = Env.data.qpos[6:9].copy()
            print("Executing complete path...")
            for q in complete_path:
                if not viewer.is_running():
                    break
                action[:5] = q
                action[5] = 0.5
                if Env.predict_gripper_cube_contact(action):
                    print("Predicted contact with cube at q:", q, "Action reejected.")
                    break
                Env.step(action)
                viewer.sync()
                time.sleep(0.035)
                tracking_error = q - Env.data.qpos[:5]
                print("Max tracking error (degrees):", np.max(np.abs(np.degrees(tracking_error))))
                if Env.gripper_cube_contact:
                    print("Actual contact with cube at q:", q, "Stopping execution.")
                    break
            cube_after = Env.data.qpos[6:9].copy()
            displacement = np.linalg.norm(cube_after - cube_before)
            print("Cube displacement after execution (mm):", displacement * 1000, "mm")
            site_id = mujoco.mj_name2id(Env.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
            print("Actual gripper site position:", Env.data.site_xpos[site_id])
            print("Actual cube center position:", Env.data.qpos[6:9])
            print("Vertical distance between gripper and cube:", Env.data.qpos[6:9][2] - Env.data.site_xpos[site_id][2])
            for i in range(Env.model.ngeom):
                geom_name = mujoco.mj_id2name(Env.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
                body_name = Env.model.body(Env.model.geom_bodyid[i]).name
                print(f"Geom {i}: {body_name}/{geom_name} | Position: {Env.data.geom_xpos[i]} | Size: {Env.model.geom_size[i]}")
            cube_rotation = Env.data.geom_xmat[62].reshape(3, 3)
            cube_yaw = np.arctan2(cube_rotation[1, 0], cube_rotation[0, 0])
            print("Cube yaw angle (degrees):", np.degrees(cube_yaw))

            fixed_tip = Env.data.geom_xpos[39]
            moving_tip = Env.data.geom_xpos[57]
            vector_tip_fixed_to_moving = moving_tip - fixed_tip
            distance_tip_to_tip = np.linalg.norm(vector_tip_fixed_to_moving[:2])
            print("Distance between gripper tips (mm):", distance_tip_to_tip * 1000)
            angle_in_horizontal_plane = np.arctan2(vector_tip_fixed_to_moving[1], vector_tip_fixed_to_moving[0])
            print("Angle between gripper tips in horizontal plane (degrees):", np.degrees(angle_in_horizontal_plane))
            difference = np.degrees(angle_in_horizontal_plane - cube_yaw)
            alignment_error = abs((difference + 45) % 90 - 45)
            print("Alignment error between gripper and cube (degrees):", alignment_error)

            grasp_target = Env.data.site_xpos[site_id].copy()
            grasp_target[2] -= 0.015

            grasp_result = kinematic_orientation_ik(Env, grasp_target, d_desired, Env.data.qpos[:5].copy())
            print("Grasp IK success:", grasp_result["success"])
            print("Position error (mm):", grasp_result["position_error"] * 1000)
            print("Orientation error (degrees):", np.degrees(grasp_result["angle_error"]))

            grasp_data = grasp_result["scratch_data"]
            print("grasp state valid:", Env.is_state_valid(grasp_data))
            print("Grasp_data for fixed tip:", grasp_data.geom_xpos[39])
            print("Grasp_data for moving tip:", grasp_data.geom_xpos[57])

            if grasp_result["success"] and Env.is_state_valid(grasp_data):
                q_descent_start = Env.data.qpos[:5].copy()
                q_descent_goal = grasp_result["final_qpos"]
                descent_path = np.linspace(q_descent_start, q_descent_goal, num=51)
                descent_validation = validate_path(Env, descent_path)
                print("Descent validation:", descent_validation)
                if descent_validation["valid"]:
                    print("Executing grasp descent...")
                    descent_completed = False
                    for q in descent_path:
                        if not viewer.is_running():
                            break
                        action[:5] = q
                        action[5] = 0.5
                        if Env.predict_gripper_cube_contact(action):
                            print("Predicted contact with cube at q:", q, "Action rejected.")
                            break
                        Env.step(action)
                        viewer.sync()
                        time.sleep(0.035)
                        tracking_error = q - Env.data.qpos[:5]
                        print("Max tracking error (degrees):", np.max(np.abs(np.degrees(tracking_error))))
                        if Env.gripper_cube_contact:
                            print("Actual contact with cube at q:", q, "Stopping execution.")
                            break
                        print("cube displacement after grasp descent (mm):", np.linalg.norm(Env.data.qpos[6:9] - cube_after) * 1000, "mm")
                    else:
                        descent_completed = True
                        print("Grasp descent completed successfully.")
                    if descent_completed and viewer.is_running():
                        print("Closing gripper...")
                        close_action = Env.data.ctrl.copy()
                        close_action[:5] = q_descent_goal
                        closing_angle = np.linspace(0.5, -0.174533, num=51)
                        cube_before_closing = Env.data.qpos[6:9].copy()
                        bilateral_contact_reached = False
                        for angle in closing_angle:
                            if not viewer.is_running():
                                break
                            close_action[5] = angle
                            Env.step(close_action)
                            viewer.sync()
                            time.sleep(0.035)
                            if not Env.is_state_valid(Env.data, allow_gripper_cube=True):
                                print("State became invalid during gripper closing at angle:", angle)
                                break
                            contacts = Env.get_jaw_contact(Env.data)
                            if contacts["fixed_jaw_contact"] and contacts["moving_jaw_contact"]:
                                print("Both jaws are in contact with the cube.")
                                print(contacts)
                                print ("Commanded angle:", close_action[5], 
                                       "Actual angle:", Env.data.qpos[5])
                                bilateral_contact_reached = True
                                break
                        if bilateral_contact_reached and viewer.is_running():
                            hold_completed = False
                            print("Holding stationary for 20 environment steps...")
                            for _ in range(20):
                                if not viewer.is_running():
                                    break
                                Env.step(close_action)
                                viewer.sync()
                                time.sleep(0.035)
                                if not Env.is_state_valid(Env.data, allow_gripper_cube=True):
                                    print("State became invalid during bilateral-contact hold.")
                                    break
                            else:
                                hold_completed = True
                                contacts = Env.get_jaw_contact(Env.data)
                            if hold_completed and all(contacts.values()) and viewer.is_running():
                                print("Jaw contacts after stationary hold:", contacts)
                                cube_before_lift = Env.data.qpos[6:9].copy()

                                lift_target = Env.data.site_xpos[site_id].copy()
                                lift_target[2] += 0.020
                                lift_result = kinematic_orientation_ik(Env, lift_target, d_desired, Env.data.qpos[:5].copy(), joint_margin=0.005)
                                print("Lift IK success:", lift_result["success"])
                                print("Position error (mm):", lift_result["position_error"] * 1000)
                                print("Orientation error (degrees):", np.degrees(lift_result["angle_error"]))
                                if lift_result["success"]:
                                    lift_path = np.linspace(
                                        Env.data.qpos[:5].copy(),
                                        lift_result["final_qpos"],
                                        num=51,
                                    )
                                    last_lift_config = lift_path[-1].copy()
                                    repeated_last_config = np.tile(last_lift_config, (20, 1))
                                    lift_path = np.vstack([lift_path, repeated_last_config])
                                    gripping_command = close_action[5] - 0.02
                                    lift_validation = validate_dynamic_path(
                                        Env,
                                        lift_path,
                                        gripping_command,
                                        allow_gripper_cube=True,
                                    )
                                    print("Lift path validation:", lift_validation)
                                    print(
                                        "Predicted cube height gain (mm):",
                                        lift_validation["cube_height_gain"] * 1000,
                                    )
                                    if (
                                        lift_validation["valid"]
                                        and lift_validation["cube_height_gain"] > 0.010
                                        and lift_validation["final_contacts"]["fixed_jaw_contact"]
                                        and lift_validation["final_contacts"]["moving_jaw_contact"]
                                        and viewer.is_running()
                                    ):
                                        print("Executing validated lift...")
                                        lift_completed = False
                                        lift_action = Env.data.ctrl.copy()
                                        for q in lift_path:
                                            if not viewer.is_running():
                                                break
                                            lift_action[:5] = q
                                            lift_action[5] = gripping_command
                                            Env.step(lift_action)
                                            viewer.sync()
                                            time.sleep(0.035)
                                            state_valid = Env.is_state_valid(
                                                Env.data, allow_gripper_cube=True
                                            )
                                            actual_contacts = Env.get_jaw_contact(Env.data)
                                            actual_cube_height_gain = (
                                                Env.data.qpos[8] - cube_before_lift[2]
                                            )
                                            print(
                                                "Actual cube height gain (mm):",
                                                actual_cube_height_gain * 1000,
                                            )
                                            if not state_valid:
                                                print("Lift stopped: state became invalid.")
                                                break
                                            if not (
                                                actual_contacts["fixed_jaw_contact"]
                                                and actual_contacts["moving_jaw_contact"]
                                            ):
                                                print("Lift stopped: lost jaw contact.")
                                                break
                                        else:
                                            lift_completed = True
                                        if lift_completed and viewer.is_running():
                                            cube_geometry_rotation = Env.data.geom_xmat[62].reshape(3, 3)
                                            cube_half_dimensions = Env.model.geom_size[62]
                                            cube_vertical_half_extent = (
                                                np.abs(cube_geometry_rotation[2, :]) @ cube_half_dimensions
                                            )
                                            cube_center_height = Env.data.geom_xpos[62, 2]
                                            cube_bottom_height = cube_center_height - cube_vertical_half_extent
                                            
                                            print("Cube center height after lift (mm):", cube_center_height * 1000)
                                            print("Cube bottom height after lift (mm):", cube_bottom_height * 1000)
                                            green_bin_wall_id = mujoco.mj_name2id(
                                                Env.model,
                                                mujoco.mjtObj.mjOBJ_GEOM,
                                                "good_bin_wall_x",
                                            )
                                            green_bin_rim_height = (
                                                Env.data.geom_xpos[green_bin_wall_id, 2]
                                                + Env.model.geom_size[green_bin_wall_id, 2]
                                            )
                                            current_clearance = cube_bottom_height - green_bin_rim_height
                                            print("Current clearance above green bin rim (mm):", current_clearance * 1000)
                                            req_clearance = green_bin_rim_height + 0.005                                        
                                            print("Required clearance (mm):", req_clearance * 1000)
                                            print("Green bin rim height (mm):", green_bin_rim_height * 1000)

                                            additional_clearance = req_clearance - cube_bottom_height
                                            transport_target = Env.data.site_xpos[site_id].copy()
                                            transport_target[2] += additional_clearance
                                            transport_target[2] += 0.016
                                            theta = np.radians(15)
                                            d_transport = np.array([np.sin(theta), 0.0, -np.cos(theta)])
                                            kinematic_transport_result = kinematic_orientation_ik(
                                                Env,
                                                transport_target,
                                                d_transport,
                                                Env.data.qpos[:5].copy(),
                                                joint_margin=0.005,
                                            )
                                            if kinematic_transport_result["success"]:
                                                transport_path = np.linspace(
                                                    Env.data.qpos[:5].copy(),
                                                    kinematic_transport_result["final_qpos"],
                                                    num=51,
                                                )
                                                repeated_last_config = np.tile(
                                                    transport_path[-1], (20, 1)
                                                )
                                                transport_path = np.vstack(
                                                    [transport_path, repeated_last_config]
                                                )
                                                gripping_command = close_action[5] - 0.02
                                                transport_validation = validate_dynamic_path(
                                                    Env,
                                                    transport_path,
                                                    gripping_command,
                                                    allow_gripper_cube=True,
                                                )
                                                print("Transport path validation:", transport_validation)
                                                print("Transport Validation:", transport_validation["final_cube_bottom_height"] * 1000)
                                                if (
                                                    transport_validation["valid"]
                                                    and transport_validation["final_contacts"]["fixed_jaw_contact"]
                                                    and transport_validation["final_contacts"]["moving_jaw_contact"]
                                                    and transport_validation["final_cube_bottom_height"] > req_clearance
                                                    and viewer.is_running()
                                                ):
                                                    print("Executing validated transport...")
                                                    for q in transport_path:
                                                        if not viewer.is_running():
                                                            break
                                                        lift_action[:5] = q
                                                        lift_action[5] = gripping_command
                                                        Env.step(lift_action)
                                                        viewer.sync()
                                                        time.sleep(0.035)
                                                        state_valid = Env.is_state_valid(
                                                            Env.data, allow_gripper_cube=True
                                                        )
                                                        actual_contacts = Env.get_jaw_contact(Env.data)
                                                        if not state_valid:
                                                            print("Transport stopped: state became invalid.")
                                                            break
                                                        if not (
                                                            actual_contacts["fixed_jaw_contact"]
                                                            and actual_contacts["moving_jaw_contact"]
                                                        ):
                                                            print("Transport stopped: lost jaw contact.")
                                                            break
                                                    else:
                                                        print("Transport completed successfully.")
                                                        actual_cube_bottom_height = Env.data.geom_xpos[62, 2] - (np.abs(Env.data.geom_xmat[62].reshape(3, 3)[2, :]) @ Env.model.geom_size[62])
                                                        print("Predicted cube bottom height after transport (mm):", transport_validation["final_cube_bottom_height"] * 1000)
                                                        actual_clearance = actual_cube_bottom_height - green_bin_rim_height
                                                        print("Actual clearance above green bin rim after transport (mm):", actual_clearance * 1000)
                                                        prediction_error = actual_cube_bottom_height - transport_validation["final_cube_bottom_height"]
                                                        print("Difference between predicted and actual cube bottom height after transport (mm):", prediction_error * 1000)
                                                        print("Actual cube bottom height (mm):", actual_cube_bottom_height * 1000)
                                                        cube_after_transport = Env.data.qpos[6:9].copy()
                                                        displacement_transport = np.linalg.norm(cube_after_transport - cube_before_lift)
                                                        print("Cube displacement after transport (mm):", displacement_transport * 1000, "mm")
                                                        if actual_clearance > 0.005 and viewer.is_running():
                                                            good_bin_id = mujoco.mj_name2id(Env.model, mujoco.mjtObj.mjOBJ_GEOM, "good_bin_base")
                                                            good_bin_world_position = Env.data.geom_xpos[good_bin_id]
                                                            current_cube_position = Env.data.qpos[6:9].copy()
                                                            req_xy_displacement = good_bin_world_position[:2] - current_cube_position[:2]
                                                            print("Required XY displacement to reach good bin (mm):", req_xy_displacement * 1000)
                                                            print("bin center position:", good_bin_world_position)
                                                            print("cube center position:", current_cube_position)
                                                            horizontal_target = Env.data.site_xpos[site_id].copy()
                                                            horizontal_target[:2] += req_xy_displacement
                                                            p_correction = np.array([-6.201, -7.143]) / 1000
                                                            horizontal_target[:2] += p_correction
                                                            theta_horizontal = np.radians(20)
                                                            radial_xy = horizontal_target[:2] / np.linalg.norm(horizontal_target[:2])
                                                            d_horizontal = np.array([np.sin(theta_horizontal) * radial_xy[0], np.sin(theta_horizontal) * radial_xy[1], -np.cos(theta_horizontal)])
                                                            horizontal_result = kinematic_orientation_ik(
                                                                Env,
                                                                horizontal_target,
                                                                d_horizontal,
                                                                Env.data.qpos[:5].copy(),
                                                                joint_margin=0.005,
                                                            )
                                                            print("Horizontal transport IK success:", horizontal_result["success"])
                                                            print("Horizontal transport position error (mm):", horizontal_result["position_error"] * 1000)
                                                            print("Horizontal transport orientation error (degrees):", np.degrees(horizontal_result["angle_error"]))
                                                            print("Final joint angles for horizontal transport:", horizontal_result["final_qpos"])
                                                            if horizontal_result["success"]:
                                                                horizontal_path = np.linspace(
                                                                    Env.data.qpos[:5].copy(),
                                                                    horizontal_result["final_qpos"],
                                                                    num=51,
                                                                )
                                                                repeated_last_config = np.tile(
                                                                    horizontal_path[-1], (20, 1)
                                                                )
                                                                horizontal_path = np.vstack(
                                                                    [horizontal_path, repeated_last_config]
                                                                )
                                                                horizontal_gripping_command = gripping_command - 0.01
                                                                horizontal_validation = validate_dynamic_path(
                                                                    Env,
                                                                    horizontal_path,
                                                                    horizontal_gripping_command,
                                                                    allow_gripper_cube=True,
                                                                )
                                                                print("Horizontal path validation:", horizontal_validation)
                                                                predicted_cube_xy_error = np.linalg.norm(
                                                                    horizontal_validation["final_cube_position"][:2]
                                                                    - good_bin_world_position[:2]
                                                                )
                                                                print(
                                                                    "Predicted final cube XY error to bin center (mm):",
                                                                    predicted_cube_xy_error * 1000,
                                                                )
                                                                horizontal_execution_enabled = True
                                                                if not horizontal_execution_enabled:
                                                                    print("Horizontal motion disabled; prediction only.")
                                                                if (
                                                                    horizontal_execution_enabled
                                                                    and horizontal_validation["valid"]
                                                                    and horizontal_validation["final_contacts"]["fixed_jaw_contact"]
                                                                    and horizontal_validation["final_contacts"]["moving_jaw_contact"]
                                                                    and horizontal_validation["min_cube_bottom_height"] >= req_clearance
                                                                    and viewer.is_running()
                                                                ):
                                                                    print("Executing validated horizontal transport...")
                                                                    for q in horizontal_path:
                                                                        if not viewer.is_running():
                                                                            break
                                                                        lift_action[:5] = q
                                                                        lift_action[5] = horizontal_gripping_command
                                                                        Env.step(lift_action)
                                                                        viewer.sync()
                                                                        time.sleep(0.035)
                                                                        actual_cube_bottom_height = (
                                                                            Env.data.geom_xpos[62, 2]
                                                                            - (
                                                                                np.abs(
                                                                                    Env.data.geom_xmat[62].reshape(3, 3)[2, :]
                                                                                )
                                                                                @ Env.model.geom_size[62]
                                                                            )
                                                                        )
                                                                        state_valid = Env.is_state_valid(
                                                                            Env.data, allow_gripper_cube=True
                                                                        )
                                                                        actual_contacts = Env.get_jaw_contact(Env.data)
                                                                        if not state_valid:
                                                                            print("Horizontal transport stopped: state became invalid.")
                                                                            break
                                                                        if not (
                                                                            actual_contacts["fixed_jaw_contact"]
                                                                            and actual_contacts["moving_jaw_contact"]
                                                                        ):
                                                                            print("Horizontal transport stopped: lost jaw contact.")
                                                                            break
                                                                        if actual_cube_bottom_height < req_clearance:
                                                                            print(
                                                                                "Horizontal transport stopped: cube bottom fell below required clearance."
                                                                            )
                                                                            break
                                                                    else:
                                                                        print("Horizontal transport completed successfully.")
                                                                        actual_cube_position = Env.data.qpos[6:9].copy()
                                                                        displacement_horizontal = np.linalg.norm(actual_cube_position - cube_before_lift)
                                                                        print("Cube displacement after horizontal transport (mm):", displacement_horizontal * 1000, "mm")
                                                                        final_cube_bottom_height = (
                                                                            Env.data.geom_xpos[62, 2]
                                                                            - (
                                                                                np.abs(
                                                                                    Env.data.geom_xmat[62].reshape(3, 3)[2, :]
                                                                                )
                                                                                @ Env.model.geom_size[62]
                                                                            )
                                                                        )
                                                                        actual_xy_error = np.linalg.norm(
                                                                            actual_cube_position[:2]
                                                                            - good_bin_world_position[:2]
                                                                        )
                                                                        actual_clearance = final_cube_bottom_height - green_bin_rim_height
                                                                        print("Actual cube position (mm):", actual_cube_position * 1000)
                                                                        print("Actual XY error to bin center (mm):", actual_xy_error * 1000)
                                                                        print("Actual clearance above green bin rim (mm):", actual_clearance * 1000)
                                                                        green_bin_base_z = Env.data.geom_xpos[good_bin_id, 2]
                                                                        green_bin_inner_floor_height = (
                                                                            green_bin_base_z
                                                                            + Env.model.geom_size[good_bin_id, 2]
                                                                        )
                                                                        cube_bottom_distance_from_inner_floor = (
                                                                            final_cube_bottom_height
                                                                            - green_bin_inner_floor_height
                                                                        )
                                                                        print(
                                                                            "Cube bottom distance above green bin inner floor (mm):",
                                                                            cube_bottom_distance_from_inner_floor * 1000,
                                                                        )
                                                                        release_commands = np.linspace(Env.data.ctrl[5], 1.65, num=51)
                                                                        release_commands = np.concatenate(
                                                                            [release_commands, np.repeat(release_commands[-1], 60)]
                                                                        )
                                                                        print("Release command count:", len(release_commands))
                                                                        release_validation = validate_release(
                                                                            Env,
                                                                            release_commands,
                                                                            allowed_cube_bin="good_bin",
                                                                        )
                                                                        print("Release validation:", release_validation)
                                                                        release_final_position = release_validation["final_cube_position"]
                                                                        release_inside_good_bin = (
                                                                            0.185 <= release_final_position[0] <= 0.215
                                                                            and -0.080 <= release_final_position[1] <= -0.050
                                                                        )
                                                                        release_inside_reject_bin = (
                                                                            0.185 <= release_final_position[0] <= 0.215
                                                                            and 0.050 <= release_final_position[1] <= 0.080
                                                                        )
                                                                        release_in_correct_bin = (
                                                                            release_inside_good_bin
                                                                            if Env.defect_type == "good"
                                                                            else release_inside_reject_bin
                                                                        )
                                                                        release_execution_condition = (
                                                                            release_validation["valid"]
                                                                            and not release_validation["final_contacts"]["fixed_jaw_contact"]
                                                                            and not release_validation["final_contacts"]["moving_jaw_contact"]
                                                                            and release_validation["final_gripper_position"] > 1.5
                                                                            and release_in_correct_bin
                                                                            and 0.07 <= release_final_position[2] <= 0.08
                                                                            and release_validation["final_cube_speed"] < 0.01
                                                                            and release_validation["final_cube_ang_speed"] < 0.1
                                                                        )
                                                                        print("Release execution condition:", release_execution_condition)
                                                                        print("Current episode steps:", Env.episode_steps)
                                                                        print("Projected total steps:", Env.episode_steps + len(release_commands))

                                                                        if (
                                                                            release_execution_condition
                                                                            and Env.episode_steps + len(release_commands)
                                                                            <= Env.max_episode_steps
                                                                            and viewer.is_running()
                                                                            and not Env.terminated
                                                                            and not Env.truncated
                                                                        ):
                                                                            release_action = Env.data.ctrl.copy()
                                                                            for command in release_commands:
                                                                                if not viewer.is_running():
                                                                                    break
                                                                                release_action[5] = command
                                                                                Env.step(release_action)
                                                                                viewer.sync()
                                                                                release_state_valid = Env.is_state_valid(
                                                                                    Env.data,
                                                                                    allow_gripper_cube=True,
                                                                                    allowed_cube_bin="good_bin",
                                                                                )
                                                                                if not release_state_valid:
                                                                                    print("Release stopped: state became invalid.")
                                                                                    break
                                                                                if Env.truncated:
                                                                                    print("Release stopped: episode truncated.")
                                                                                    break
                                                                                if Env.terminated:
                                                                                    print("Release completed successfully: episode terminated.")
                                                                                    break
                                                                                time.sleep(0.035)
                                                                            print("Success", Env.check_success())
                                                                            print("Terminated", Env.terminated)
                                                                            print("Truncated", Env.truncated)
                                                                            print("Success streak", Env.success_streak)
                                                                            print("Number of steps in episode:", Env.episode_steps)
                                                                            print("Final cube position (mm):", Env.data.qpos[6:9] * 1000)

                                                                        if execute_placement:
                                                                            placement_target = Env.data.site_xpos[site_id].copy()
                                                                            placement_target[2] -= 0.01
                                                                            placement_result = kinematic_orientation_ik(
                                                                                Env,
                                                                                placement_target,
                                                                                d_horizontal,
                                                                                Env.data.qpos[:5].copy(),
                                                                                joint_margin=0.005,
                                                                            )
                                                                            print("Placement IK success:", placement_result["success"])
                                                                            print("Placement position error (mm):", placement_result["position_error"] * 1000)
                                                                            print("Placement orientation error (degrees):", np.degrees(placement_result["angle_error"]))
                                                                            if placement_result["success"]:
                                                                                placement_path = np.linspace(
                                                                                    Env.data.qpos[:5].copy(),
                                                                                    placement_result["final_qpos"],
                                                                                    num=51,
                                                                                )
                                                                                repeated_last_config = np.tile(
                                                                                    placement_path[-1], (20, 1)
                                                                                )
                                                                                placement_path = np.vstack(
                                                                                    [placement_path, repeated_last_config]
                                                                                )
                                                                                placement_gripping_command = horizontal_gripping_command
                                                                                placement_validation = validate_dynamic_path(
                                                                                    Env,
                                                                                    placement_path,
                                                                                    placement_gripping_command,
                                                                                    allow_gripper_cube=True,
                                                                                )
                                                                                print("Placement path validation:", placement_validation)
                                                                                if (
                                                                                    placement_validation["valid"]
                                                                                    and placement_validation["final_contacts"]["fixed_jaw_contact"]
                                                                                    and placement_validation["final_contacts"]["moving_jaw_contact"]
                                                                                    and viewer.is_running()
                                                                                ):
                                                                                    print("Executing validated placement...")
                                                                                    for q in placement_path:
                                                                                        if not viewer.is_running():
                                                                                            break
                                                                                        lift_action[:5] = q
                                                                                        lift_action[5] = placement_gripping_command
                                                                                        Env.step(lift_action)
                                                                                        viewer.sync()
                                                                                        time.sleep(0.035)
                                                                                        state_valid = Env.is_state_valid(
                                                                                            Env.data, allow_gripper_cube=True
                                                                                        )
                                                                                        actual_contacts = Env.get_jaw_contact(Env.data)
                                                                                        if not state_valid:
                                                                                            print("Placement stopped: state became invalid.")
                                                                                            break
                                                                                        if not (
                                                                                            actual_contacts["fixed_jaw_contact"]
                                                                                            and actual_contacts["moving_jaw_contact"]
                                                                                        ):
                                                                                            print("Placement stopped: lost jaw contact.")
                                                                                            break
                                                                                    else:
                                                                                        print("Placement completed successfully.")
                                                                                        final_cube_position = Env.data.qpos[6:9].copy()
                                                                                        displacement_placement = np.linalg.norm(final_cube_position - cube_before_lift)
                                                                                        print("Cube displacement after placement (mm):", displacement_placement * 1000, "mm")
                                                                                        final_cube_bottom_height = (
                                                                                            Env.data.geom_xpos[62, 2]
                                                                                            - (
                                                                                                np.abs(
                                                                                                    Env.data.geom_xmat[62].reshape(3, 3)[2, :]
                                                                                                )
                                                                                                @ Env.model.geom_size[62]
                                                                                            )
                                                                                        )
                            
                        print("Cube displacement after gripper closing (mm):", np.linalg.norm(Env.data.qpos[6:9] - cube_before_closing) * 1000, "mm")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)

else:
    print("Waypoint state is invalid.")