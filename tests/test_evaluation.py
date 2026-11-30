import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

from mario_rl.config import TrainConfig
from mario_rl.evaluation import evaluate_policy


class OneStepEnv(gym.Env):
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        self.t = 0
        self.rendered = []
        return np.zeros((4, 84, 84), np.uint8), {}

    def step(self, action):
        self.t = 1
        return np.zeros((4, 84, 84), np.uint8), 1.0, True, False, {
            'max_x': 3000, 'is_success': True, 'termination_reason': 'success'}

    def render(self):
        self.rendered.append(self.t)
        return np.full((64, 64, 3), 200 * self.t, np.uint8)


class EvaluationTests(unittest.TestCase):
    def test_stochastic_policy_seeds_are_independent_per_episode(self):
        import torch
        class Policy:
            def __init__(self):
                self.seeds = []
            def predict(self, obs, deterministic):
                self.seeds.append(torch.initial_seed())
                torch.rand(100)  # 上一局消耗随机数不应改变下一局策略种子。
                return 0, None
        model = Policy()
        with patch('mario_rl.evaluation.make_env', return_value=OneStepEnv()):
            result = evaluate_policy(model, TrainConfig(seed=42), episodes=2,
                                     deterministic=False, policy_seed_offset=1000000)
        self.assertEqual(model.seeds, [1010042, 1010043])
        self.assertEqual([e['policy_seed'] for e in result['episodes']], model.seeds)

    def test_stochastic_mode_is_used_and_reported(self):
        class Policy:
            def predict(self, obs, deterministic):
                self.deterministic = deterministic
                return 0, None
        model = Policy()
        with patch('mario_rl.evaluation.make_env', return_value=OneStepEnv()):
            result = evaluate_policy(model, TrainConfig(), episodes=1, deterministic=False)
        self.assertFalse(model.deterministic)
        self.assertFalse(result['deterministic'])

    def test_human_render_is_explicitly_called_including_terminal(self):
        env = OneStepEnv()
        frames = []
        class Viewer:
            def show(self, frame):
                frames.append(frame)
                return True
            def close(self):
                self.closed = True
        viewer = Viewer()
        def factory(config, *, render_mode):
            # human会进入与Python3.13不兼容的Pyglet路径，必须用RGB显示。
            self.assertEqual(render_mode, 'rgb_array')
            return env
        with patch('mario_rl.evaluation.make_env', side_effect=factory), \
             patch('mario_rl.evaluation.FrameViewer', create=True, return_value=viewer):
            result = evaluate_policy(None, TrainConfig(), episodes=1, render=True)
        self.assertEqual(env.rendered, [0, 1])
        self.assertEqual([int(frame[0, 0, 0]) for frame in frames], [0, 200])
        self.assertTrue(viewer.closed)
        self.assertEqual(result['success_rate'], 1.0)

    def test_closing_viewer_stops_without_fabricating_completed_episode(self):
        class ClosedViewer:
            def show(self, frame):
                return False
            def close(self):
                pass
        with patch('mario_rl.evaluation.make_env', return_value=OneStepEnv()), \
             patch('mario_rl.evaluation.FrameViewer', create=True, return_value=ClosedViewer()):
            result = evaluate_policy(None, TrainConfig(), episodes=5, render=True)
        self.assertTrue(result['stopped_by_user'])
        self.assertEqual(result['episodes'], [])
        self.assertEqual(result['success_rate'], 0.0)

    def test_video_contains_terminal_frame(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path = Path(folder) / 'episode.mp4'
            with patch('mario_rl.evaluation.make_env', return_value=OneStepEnv()):
                evaluate_policy(None, TrainConfig(), episodes=1, video_path=path)
            frames = imageio.mimread(path)
            self.assertEqual(len(frames), 2)
            self.assertGreater(float(np.asarray(frames[-1]).mean()), 190)
