import numpy as np
import gymnasium as gym

class EnergyShaping(gym.Wrapper):
    """Potential-based reward shaping for MountainCar using mechanical energy."""
    def __init__(self, env, scale=10.0, gamma=0.99):
        super().__init__(env)
        self.scale, self.gamma = scale, gamma
        self.phi = 0.0

    def _phi(self, obs):
        x, v = obs
        # v <- v + 0.001·(action − 1) − 0.0025·cos(3x)
        # potential energy (from the track's slope) + kinetic energy, normalized
        return self.scale * (np.sin(3 * x) / 3 + 200 * v ** 2)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.phi = self._phi(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        new_phi = 0.0 if terminated else self._phi(obs)
        info["raw_reward"] = reward  # keep the real reward for logging
        shaped = reward + self.gamma * new_phi - self.phi
        self.phi = new_phi
        return obs, shaped, terminated, truncated, info