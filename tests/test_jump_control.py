import unittest
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np

from mario_rl.config import TrainConfig


ACTIONS = [['NOOP'], ['right'], ['right', 'A'], ['right', 'B'], ['right', 'A', 'B']]


class ControlEnv(gym.Env):
    action_space = gym.spaces.Discrete(5)
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)

    def reset(self, *, seed=None, options=None):
        return np.zeros((4, 84, 84), np.uint8), {}

    def step(self, action):
        self.action = action
        return np.zeros((4, 84, 84), np.uint8), 0.0, False, False, {}


class JumpControlTests(unittest.TestCase):
    def test_continued_jump_eventually_releases_a_while_preserving_run(self):
        from mario_rl.envs import JumpRelease
        base = ControlEnv()
        env = JumpRelease(base, ACTIONS, max_hold_steps=2)
        env.reset()
        actual = []
        for action in [4, 2, 4, 4]:
            info = env.step(action)[-1]
            actual.append(info['effective_action'])
            self.assertEqual(base.action, info['effective_action'])
        self.assertEqual(actual, [4, 2, 3, 4])

    def test_natural_release_and_reset_clear_held_duration(self):
        from mario_rl.envs import JumpRelease
        env = JumpRelease(ControlEnv(), ACTIONS, max_hold_steps=2)
        env.reset()
        actual = [env.step(a)[-1]['effective_action'] for a in [2, 2, 1, 2]]
        self.assertEqual(actual, [2, 2, 1, 2])
        env.reset()
        self.assertEqual(env.step(2)[-1]['effective_action'], 2)

    def test_control_semantics_cannot_silently_change_during_resume(self):
        from mario_rl.evaluation import ensure_resume_compatible
        old = TrainConfig()
        new = TrainConfig(jump_hold_steps=6)
        with self.assertRaises(ValueError):
            ensure_resume_compatible(old, new)
        with self.assertRaises(ValueError):
            TrainConfig(jump_hold_steps=-1).validate()

    def test_weight_initialization_rejects_narrowing_or_reordering_actions(self):
        from mario_rl.evaluation import ensure_initialization_compatible
        ensure_initialization_compatible(TrainConfig(), TrainConfig(jump_hold_steps=6))
        # 末尾追加动作允许（旧编号不变）；减少动作或改变旧编号顺序必须拒绝。
        ensure_initialization_compatible(TrainConfig(actions='right'), TrainConfig(actions='right_left'))
        with self.assertRaises(ValueError):
            ensure_initialization_compatible(TrainConfig(actions='simple'), TrainConfig(actions='right'))

    def test_weight_initialization_preserves_new_seed_optimizer_and_counter(self):
        import torch
        import random
        from stable_baselines3 import PPO
        from mario_rl.train import initialize_from_checkpoint
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            source = PPO('MlpPolicy', 'CartPole-v1', n_steps=8, batch_size=8,
                         n_epochs=1, seed=7, device='cpu', verbose=0)
            target = PPO('MlpPolicy', 'CartPole-v1', n_steps=8, batch_size=8,
                         n_epochs=1, seed=123, device='cpu', verbose=0)
            try:
                source.learn(16)
                checkpoint = Path(folder) / 'source.zip'
                source.save(checkpoint)
                initialize_from_checkpoint(target, checkpoint, seed=123)
                self.assertEqual(torch.initial_seed(), 123)
                self.assertAlmostEqual(random.random(), random.Random(123).random())
                self.assertAlmostEqual(np.random.random(), np.random.RandomState(123).random_sample())
                self.assertEqual(target.num_timesteps, 0)
                self.assertEqual(len(target.policy.optimizer.state), 0)
                self.assertTrue(all(torch.equal(v, source.policy.state_dict()[k])
                                    for k, v in target.policy.state_dict().items()))
            finally:
                source.get_env().close()
                target.get_env().close()
