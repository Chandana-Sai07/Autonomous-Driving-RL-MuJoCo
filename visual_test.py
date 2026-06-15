import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

from driving_env import DrivingEnv

env = DrivingEnv()

model = PPO.load("ppo_driving")

obs, _ = env.reset()

with mujoco.viewer.launch_passive(
        env.model,
        env.data
) as viewer:

    while viewer.is_running():

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        obs, reward, done, _, _ = env.step(
            action
        )
        print(
            f"x={env.data.qpos[0]:.2f}",
            f"y={env.data.qpos[1]:.2f}",
            f"action={action}"
        )

        viewer.sync()
        if done:

            if env.data.qpos[0] > 40:
                print("SUCCESS")

            else:
                print("COLLISION")

            break