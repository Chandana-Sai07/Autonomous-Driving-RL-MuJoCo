from stable_baselines3 import PPO
from driving_env import DrivingEnv
import mujoco.viewer
import cv2
import time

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

        obs, reward, done, _, _ = env.step(action)

        # Front camera image
        img = env._get_obs()
        img = cv2.resize(
            img,
            (800, 450)
        )

        cv2.imshow(
            "Front Camera",
            cv2.cvtColor(
                img,
                cv2.COLOR_RGB2BGR
            )
        )

        viewer.sync()

        time.sleep(0.1)

        if cv2.waitKey(1) == 27:
            break

        if done:

            if env.data.qpos[0] > 60:
                print("SUCCESS")
            else:
                print("COLLISION")

            break

cv2.destroyAllWindows()