import numpy as np
from env.sort_env import SortEnv
from expert.kinematic_ik import kinematic_orientation_ik
import mujoco
from expert.motion_planning import validate_path
import mujoco.viewer
import time

Env = SortEnv()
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
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)

else:
    print("Waypoint state is invalid.")