import numpy as np
from env.sort_env import SortEnv
from expert.kinematic_ik import kinematic_orientation_ik
import mujoco

Env = SortEnv()
Env.reset(seed=42)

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
