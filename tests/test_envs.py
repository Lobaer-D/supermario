"""小型真实Gymnasium环境用于验证我们自己的回合与观察语义。"""
import unittest
import gymnasium as gym
import numpy as np


class PixelEnv(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (90, 90, 3), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, end_at=100, success_at=100, advance=True):
        self.end_at, self.success_at, self.advance = end_at, success_at, advance
        self.t = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.zeros((90, 90, 3), np.uint8), {'x_pos': 40}

    def step(self, action):
        self.t += 1
        return (np.full((90, 90, 3), self.t, np.uint8), 1.0,
                self.t == self.end_at, False,
                {'x_pos': 40 + self.t if self.advance else 40,
                 'flag_get': self.t == self.success_at})


class WrapperTests(unittest.TestCase):
    def wrap(self, **kwargs):
        from mario_rl.envs import MarioObservation
        return MarioObservation(PixelEnv(**kwargs), frame_skip=4, frame_stack=4,
                                image_size=84, max_episode_steps=20, stuck_steps=3)

    def test_repeat_stops_at_terminal_and_reset_clears_frames(self):
        env = self.wrap(end_at=2)
        obs, _ = env.reset()
        self.assertEqual(obs.shape, (4, 84, 84))
        self.assertTrue(env.observation_space.contains(obs))
        obs, reward, terminated, truncated, _ = env.step(0)
        self.assertEqual(reward, 2.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(env.unwrapped.t, 2)
        obs, _ = env.reset()
        self.assertTrue(np.all(obs == 0))

    def test_flag_success_ends_before_more_actions(self):
        env = self.wrap(success_at=1)
        env.reset()
        _, reward, terminated, truncated, info = env.step(1)
        self.assertEqual(reward, 1.0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info['is_success'])
        self.assertEqual(env.unwrapped.t, 1)

    def test_stuck_is_truncation_and_resets_each_episode(self):
        env = self.wrap(advance=False)
        env.reset()
        for _ in range(2):
            self.assertFalse(env.step(0)[3])
        _, _, terminated, truncated, info = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['termination_reason'], 'stuck')
        self.assertEqual(info['failure_type'], 'stuck')
        env.reset()
        self.assertFalse(env.step(0)[3])

    def test_time_limit_counts_decisions_not_raw_frames(self):
        env = self.wrap()
        env.max_episode_steps = 2
        env.reset()
        self.assertFalse(env.step(0)[3])
        _, _, terminated, truncated, info = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info['termination_reason'], 'time_limit')
        self.assertEqual(info['failure_type'], 'time_limit')
        self.assertEqual(env.unwrapped.t, 8)
