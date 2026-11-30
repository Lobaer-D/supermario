import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

from test_randomization import Frames
from mario_rl.envs import MarioObservation
from mario_rl.randomization import StickyActions


class ActionMemoryTests(unittest.TestCase):
    def test_identical_pixels_expose_actual_action_and_reset_to_noop(self):
        env = MarioObservation(Frames(), frame_skip=4, frame_stack=4, image_size=84,
                               max_episode_steps=100, stuck_steps=30, include_previous_action=True)
        initial, _ = env.reset(seed=42)
        obs, *_ = env.step(4)
        self.assertEqual(obs.shape, (9, 84, 84))
        self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(np.array_equal(initial[:4], obs[:4]))
        self.assertTrue(np.all(initial[4] == 255))
        self.assertTrue(np.all(obs[8] == 255))
        self.assertEqual(int(obs[4:8].sum()), 0)
        sticky = StickyActions(env, probability=1.0)
        sticky.reset(seed=42)
        obs, *_ = sticky.step(4)
        self.assertTrue(np.all(obs[4] == 255))
        self.assertEqual(int(obs[5:].sum()), 0)

    def test_expanded_cnn_preserves_predictions_and_fresh_optimizer(self):
        from mario_rl.train import initialize_from_checkpoint
        torch.set_num_threads(2)
        class Pixels(gym.Env):
            action_space = gym.spaces.Discrete(5)
            def __init__(self, channels):
                self.observation_space = gym.spaces.Box(0, 255, (channels,84,84), np.uint8)
        source = PPO('CnnPolicy', Pixels(4), n_steps=8, batch_size=8, device='cpu', seed=7)
        target = PPO('CnnPolicy', Pixels(9), n_steps=8, batch_size=8, device='cpu', seed=123)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            checkpoint = Path(folder)/'model.zip'
            source.save(checkpoint)
            initialize_from_checkpoint(target, checkpoint, seed=123)
        old = np.random.default_rng(5).integers(0,256,(4,84,84),dtype=np.uint8)
        new = np.concatenate([old, np.zeros((5,84,84),np.uint8)])
        new[8] = 255
        with torch.no_grad():
            p = source.policy.get_distribution(source.policy.obs_to_tensor(old)[0]).distribution.probs
            q = target.policy.get_distribution(target.policy.obs_to_tensor(new)[0]).distribution.probs
        self.assertTrue(torch.allclose(p,q,atol=1e-6))
        self.assertEqual(target.num_timesteps, 0)
        self.assertEqual(len(target.policy.optimizer.state), 0)
        self.assertEqual(torch.initial_seed(), 123)
        for key, value in target.policy.state_dict().items():
            if key.endswith('cnn.0.weight'):
                self.assertEqual(int(torch.count_nonzero(value[:,4:])), 0)
