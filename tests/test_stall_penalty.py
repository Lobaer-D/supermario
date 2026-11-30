import unittest

import gymnasium as gym
import numpy as np

from mario_rl.config import TrainConfig
from mario_rl.envs import ProgressReward
from mario_rl.evaluation import ensure_resume_compatible


class Positions(gym.Env):
    action_space = gym.spaces.Discrete(2)
    observation_space = gym.spaces.Box(0,255,(4,84,84),np.uint8)
    def reset(self, *, seed=None, options=None):
        self.x = 40
        return np.zeros((4,84,84),np.uint8), {'x_pos':40}
    def step(self, action):
        self.x += int(action)
        return np.zeros((4,84,84),np.uint8), 0., False, False, {'x_pos':self.x}


class StallPenaltyTests(unittest.TestCase):
    def test_grace_ramp_cap_progress_and_reset(self):
        config = TrainConfig(stall_grace_steps=2, stall_ramp_steps=2, stall_penalty_max=0.03)
        env = ProgressReward(Positions(), config)
        env.reset()
        infos = [env.step(0)[-1] for _ in range(6)]
        np.testing.assert_allclose([i['reward_stall'] for i in infos], [0,0,-.015,-.03,-.03,-.03])
        _, reward, _, _, info = env.step(1)
        self.assertAlmostEqual(reward,.04)
        self.assertEqual(info['stall_steps'],0)
        env.reset()
        self.assertEqual(env.step(0)[-1]['reward_stall'],0)

    def test_old_config_no_stall_penalty_and_resume_rejects_changed_reward(self):
        env = ProgressReward(Positions(),TrainConfig())
        env.reset()
        for _ in range(200):
            self.assertAlmostEqual(env.step(0)[1],-.01)
        with self.assertRaises(ValueError):
            ensure_resume_compatible(TrainConfig(reward_mode='progress'),
                                     TrainConfig(reward_mode='progress',stall_penalty_max=.03))

    def test_invalid_penalty_parameters(self):
        for values in [dict(stall_grace_steps=-1),dict(stall_ramp_steps=0),
                       dict(stall_penalty_max=float('nan')),dict(stall_penalty_max=-1)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrainConfig(**values).validate()

    def test_failure_curriculum_parameters_are_validated(self):
        for values in [dict(curriculum_failure_backtrack_min=0),
                       dict(curriculum_failure_backtrack_min=100,curriculum_failure_backtrack_max=50),
                       dict(curriculum_allow_failures='yes')]:
            with self.subTest(values=values),self.assertRaises(ValueError):
                TrainConfig(**values).validate()
