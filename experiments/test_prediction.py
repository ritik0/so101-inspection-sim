import mujoco
import numpy as np
from env.sort_env import SortEnv

Env = SortEnv()
Env.reset(seed=1)

prediction_data = mujoco.MjData(Env.model)
mujoco.mj_copyData(prediction_data, Env.model, Env.data)

prediction_data.ctrl[0] = 0.5
for i in range(7):
    mujoco.mj_step(Env.model, prediction_data)
    print(Env.data.qpos[0], prediction_data.qpos[0], Env.data.time, prediction_data.time)