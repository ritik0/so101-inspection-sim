from env.sort_env import SortEnv
from expert.ik import position_ik

Env = SortEnv()
Env.reset(seed=42)
p_cube = Env.data.qpos[6:9]
p_target = p_cube.copy()
p_target[2] += 0.05

result = position_ik(Env, p_target, max_step=0.01, lambda_dls=0.05, tolerance=0.005, max_iterations=100)
print("IK Result:", result)
