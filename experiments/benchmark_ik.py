from env.sort_env import SortEnv
from expert.ik import position_ik
import numpy as np

Env = SortEnv()
result = []

for seed in range(50):
    Env.reset(seed=seed)
    p_cube = Env.data.qpos[6:9]
    p_target = p_cube.copy()
    p_target[2] += 0.05

    ik_result = position_ik(Env, p_target, max_step=0.01, lambda_dls=0.05, tolerance=0.005, max_iterations=100)
    result.append(ik_result)
    result[-1]["seed"] = seed

total_attempts = len(result)
successes = sum(1 for r in result if r["success"])

success_rate = successes / total_attempts * 100 if total_attempts > 0 else 0
print(f"Success rate: {success_rate:.2f}% ({successes}/{total_attempts})")
mean_final_error = np.mean([r["error"] for r in result])
print(f"Mean final error: {mean_final_error:.6f}")
max_final_error = np.max([r["error"] for r in result])
print(f"Max final error: {max_final_error:.6f}")
mean_control_steps = np.mean([r["iterations"] for r in result])
print(f"Mean control steps: {mean_control_steps:.2f}")
max_control_steps = np.max([r["iterations"] for r in result])
print(f"Max control steps: {max_control_steps}")