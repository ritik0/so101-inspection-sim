import numpy as np
from env.sort_env import SortEnv
from expert.kinematic_ik import kinematic_orientation_ik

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
