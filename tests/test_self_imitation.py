import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from mario_rl.config import TrainConfig


class Episode(gym.Env):
    action_space = gym.spaces.Discrete(5)

    def reset(self, *, seed=None, options=None):
        self.obs = np.zeros((4, 84, 84), np.uint8)
        return self.obs, {}

    def step(self, action):
        self.last_action = action
        self.obs[:] = 200  # 模拟复用观察内存，采集时必须拷贝执行前观察。
        return self.obs, 20.0, True, False, {
            'max_x': 3161, 'is_success': True, 'effective_action': 3,
            'termination_reason': 'success'}


class ToyPolicy:
    def obs_to_tensor(self, obs):
        return torch.as_tensor(obs)[None], False

    def get_distribution(self, obs):
        return SimpleNamespace(distribution=torch.distributions.Categorical(
            probs=torch.tensor([[0., 0., 0., 0., 1.]])))


class SelfImitationTests(unittest.TestCase):
    def test_collection_aligns_executed_action_with_observation_before_step(self):
        from mario_rl.self_imitation import collect_episode
        with patch('mario_rl.self_imitation.make_env', return_value=Episode()):
            episode = collect_episode(SimpleNamespace(policy=ToyPolicy()), TrainConfig(), seed=123, temperature=0.5)
        self.assertTrue(episode['success'])
        self.assertEqual(episode['actions'].tolist(), [3])
        self.assertEqual(int(episode['observations'][0].max()), 0)

    def test_success_dataset_rejects_failed_episode(self):
        from mario_rl.self_imitation import combine_successes
        failed = {'success': False, 'observations': np.zeros((1, 4)), 'actions': np.array([0])}
        with self.assertRaises(ValueError):
            combine_successes([failed])

    def test_known_safe_prefix_executes_without_policy_sampling(self):
        from mario_rl.self_imitation import collect_episode
        env = Episode()
        with patch('mario_rl.self_imitation.make_env', return_value=env):
            episode = collect_episode(SimpleNamespace(), TrainConfig(), seed=123, temperature=0.5,
                                      prefix_actions=[1], reset_seed=456)
        self.assertEqual(env.last_action, 1)
        self.assertEqual(episode['seed'], 456)
        self.assertEqual(episode['policy_seed'], 123)

    def test_behavior_cloning_actually_increases_probability_of_success_actions(self):
        from stable_baselines3 import PPO
        from mario_rl.self_imitation import behavior_clone_epoch
        torch.set_num_threads(2)
        model = PPO('MlpPolicy', 'CartPole-v1', n_steps=8, batch_size=8, seed=42,
                    device='cpu', learning_rate=0.01, verbose=0)
        try:
            observations = np.array([[0, 0, 0, -1], [0, 0, 0, 1]] * 16, np.float32)
            actions = np.array([0, 1] * 16, np.int64)
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.zero_()
            def accuracy():
                return float(np.mean(model.predict(observations, deterministic=True)[0] == actions))
            self.assertEqual(accuracy(), 0.5)
            for _ in range(8):
                behavior_clone_epoch(model, observations, actions, batch_size=16)
            self.assertGreaterEqual(accuracy(), 0.95)
        finally:
            model.get_env().close()
