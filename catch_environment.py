
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random


class CatchGameEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.width = 600
        self.height = 700

        self.basket_width = 100
        self.object_size = 25

        # Actions: 0 = Left, 1 = Stay, 2 = Right
        self.action_space = spaces.Discrete(3)

        # State: basket position, object x, object y
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0], dtype=np.float32),
            high=np.array([500, 575, 700], dtype=np.float32),
            dtype=np.float32
        )

        self.basket_speed = 15
        self.object_speed = 5

        self.reset()

    def _get_state(self):
        return np.array([
            self.basket_x,
            self.object_x,
            self.object_y
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.basket_x = 250
        self.object_x = random.randint(
            0, self.width - self.object_size
        )
        self.object_y = 0

        self.score = 0
        self.missed = 0

        return self._get_state(), {}

    def step(self, action):

        # Move basket
        if action == 0:
            self.basket_x -= self.basket_speed

        elif action == 2:
            self.basket_x += self.basket_speed

        self.basket_x = np.clip(
            self.basket_x,
            0,
            self.width - self.basket_width
        )

        # Move falling object
        self.object_y += self.object_speed

        reward = -0.01

        # Check catching
        if (
            self.object_y + self.object_size >= 630
            and self.object_y <= 675
            and self.object_x + self.object_size >= self.basket_x
            and self.object_x <= self.basket_x + self.basket_width
        ):

            reward = 10
            self.score += 1

            self.object_x = random.randint(
                0, self.width - self.object_size
            )
            self.object_y = 0

        # Check missing
        elif self.object_y > self.height:

            reward = -5
            self.missed += 1

            self.object_x = random.randint(
                0, self.width - self.object_size
            )
            self.object_y = 0

        terminated = self.missed >= 5
        truncated = False

        info = {
            "score": self.score,
            "missed": self.missed
        }

        return (
            self._get_state(),
            reward,
            terminated,
            truncated,
            info
        )
