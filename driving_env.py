import gymnasium as gym
from gymnasium import spaces
import mujoco
import cv2
import numpy as np
import random


class DrivingEnv(gym.Env):

    def __init__(self):

        super().__init__()

        self.model = mujoco.MjModel.from_xml_path("scene.xml")
        self.data = mujoco.MjData(self.model)

        self.renderer = mujoco.Renderer(
            self.model,
            240,
            320
        )

        self.action_space = spaces.Discrete(3)

        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(84, 84, 3),
            dtype=np.uint8
        )

        

    def _get_obs(self):

        self.renderer.update_scene(
            self.data,
            camera="front_cam"
        )

        img = self.renderer.render()

        img = cv2.resize(
            img,
            (84, 84)
        )

        return img

    def reset(self, seed=None, options=None):

        mujoco.mj_resetData(
            self.model,
            self.data
        )

        self.data.qpos[0] = 0
        self.data.qpos[1] = 0

        self.passed_cones = set()

        choices = [-0.5, 0.0, 0.5]

        y1 = random.choice(choices)
        y2 = random.choice(choices)
        y3 = random.choice(choices)
        y4 = random.choice(choices)

        self.cones = [
            (10, y1),
            (18, y2),
            (26, y3),
            (35, y4)
        ]

        cone1 = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "cone1"
        )

        cone2 = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "cone2"
        )

        cone3 = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "cone3"
        )

        cone4 = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            "cone4"
        )

        self.model.body_pos[cone1] = [10, y1, 0]
        self.model.body_pos[cone2] = [18, y2, 0]
        self.model.body_pos[cone3] = [26, y3, 0]
        self.model.body_pos[cone4] = [35, y4, 0]

        mujoco.mj_forward(
            self.model,
            self.data
        )

        return self._get_obs(), {}
    def step(self, action):

        if action == 0:
            self.data.qpos[1] -= 0.1

        elif action == 2:
            self.data.qpos[1] += 0.1

        self.data.qpos[0] += 0.1

        mujoco.mj_forward(
            self.model,
            self.data
        )

        reward = 1.0
        terminated = False

        y = self.data.qpos[1]

        reward -= abs(y) * 0.2
        nearest = min(
            np.sqrt(
                (self.data.qpos[0] - cx) ** 2 +
                (self.data.qpos[1] - cy) ** 2
            )
            for cx, cy in self.cones
        )

        reward -= max(0, 1.0 - nearest)

        if abs(y) > 2.5:

            reward = -100
            terminated = True

        for cx, cy in self.cones:

            if (
                self.data.qpos[0] > cx
                and cx not in self.passed_cones
            ):

                reward += 20
                self.passed_cones.add(cx)

            dist = np.sqrt(
                (self.data.qpos[0] - cx) ** 2 +
                (self.data.qpos[1] - cy) ** 2
            )

            if dist < 0.4:

                reward = -100
                terminated = True

        if self.data.qpos[0] > 60:

            reward += 200
            terminated = True

        obs = self._get_obs()

        return obs, reward, terminated, False, {}