import numpy as np
from env.sort_env import SortEnv
from expert.kinematic_ik import kinematic_orientation_ik


def test_kinematic_ik():
    Env = SortEnv()
    Env.reset(seed=42)
    
    p_cube = Env.data.qpos[6:9]
    p_target = p_cube.copy()
    p_target[2] += 0.05
    
    target_direction = np.array([0.0, 0.0, -1.0])
    initial_q = [0.1206004, -0.61874359, 0.75084172, 0.58642139, -0.00815594]
    result = kinematic_orientation_ik(Env, p_target, target_direction, initial_q)
    for key, value in result.items():
        print(f"{key}: {value}")

if __name__ == "__main__":
    test_kinematic_ik()