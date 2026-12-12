from env.sort_env import SortEnv

Env = SortEnv()
obs = Env.reset(seed=42)
print("Image shape:", obs["image"].shape)
print("Joint Positions:", obs["joint_positions"])
print("Defect Type:", Env.defect_type)

test_list = [0.5, 0, 0, 0, 0, 0]
action_obs = Env.step(test_list)
print("Joint position after action :", action_obs["joint_positions"])

for i in range(50):
    action_obs = Env.step(test_list)
    print("Joint position of first joint after action :", action_obs["joint_positions"][0])