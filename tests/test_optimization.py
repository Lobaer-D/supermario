import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import imageio.v2 as imageio

from mario_rl.config import TrainConfig


class Journey(gym.Env):
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return np.zeros((4, 84, 84), np.uint8), {'x_pos': 40}

    def step(self, action):
        self.t += 1
        x = [60, 50, 60, 80][min(self.t-1, 3)]
        return np.zeros((4, 84, 84), np.uint8), 100.0, self.t == 4, False, {
            'x_pos': x, 'max_x': max(60, x), 'is_success': action == 1 and self.t == 4,
            'termination_reason': 'success' if action == 1 and self.t == 4 else 'game_over'}

    def render(self):
        return np.full((64, 64, 3), self.t * 40, np.uint8)


def probe_worker_interrupt(folder, connection):
    import signal
    from unittest.mock import patch
    from mario_rl.envs import ProgressRecorder, _make_worker_env
    recorder = ProgressRecorder(Journey(), folder, rank=0, fps=15)
    with patch('mario_rl.envs.make_env', return_value=recorder):
        env = _make_worker_env(TrainConfig(), rank=0, log_dir=Path(folder))
    env.reset()
    env.step(0)
    signal.raise_signal(signal.SIGINT)
    env.close()
    connection.send(len(list(Path(folder).glob('*partial.mp4'))))
    connection.close()


class OptimizationTests(unittest.TestCase):
    def test_recorder_can_close_before_first_reset(self):
        from mario_rl.envs import ProgressRecorder
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            env = ProgressRecorder(Journey(), Path(folder), rank=0, fps=15)
            env.close()
            self.assertTrue(env.closed)
            self.assertEqual(list(Path(folder).glob('*.mp4')), [])

    def test_progress_does_not_pay_again_for_backtracking_and_logs_raw_return(self):
        from mario_rl.envs import ProgressReward
        env = ProgressReward(Journey(), TrainConfig())
        env.reset()
        rewards = [env.step(0)[1] for _ in range(4)]
        self.assertAlmostEqual(rewards[0], 0.99)
        self.assertAlmostEqual(rewards[1], -0.01)
        self.assertAlmostEqual(rewards[2], -0.01)
        self.assertAlmostEqual(rewards[3], -4.01)
        env.reset()
        for _ in range(4):
            _, reward, _, _, info = env.step(1)
        self.assertAlmostEqual(reward, 20.99)
        self.assertEqual(info['raw_episode_reward'], 400.0)

    def test_record_only_improved_complete_episodes_and_keep_last_frame(self):
        from mario_rl.envs import ProgressRecorder
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            env = ProgressRecorder(Journey(), Path(folder), rank=2, fps=15)
            for episode in range(2):
                env.reset()
                for _ in range(4):
                    _, _, _, _, info = env.step(0)
                if episode == 0:
                    self.assertIn('progress_recording', info)
                else:
                    self.assertNotIn('progress_recording', info)
            videos = list(Path(folder).glob('*.mp4'))
            self.assertEqual(len(videos), 1)
            frames = imageio.mimread(videos[0])
            self.assertEqual(len(frames), 5)
            self.assertGreater(float(np.asarray(frames[-1]).mean()), 150)

    def test_reward_semantics_participate_in_resume_validation(self):
        from mario_rl.evaluation import ensure_resume_compatible
        with self.assertRaises(ValueError):
            ensure_resume_compatible(TrainConfig(), TrainConfig(reward_mode='progress'))

    def test_training_end_preserves_new_partial_record(self):
        from mario_rl.envs import ProgressRecorder
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            env = ProgressRecorder(Journey(), Path(folder), rank=0, fps=15)
            env.reset()
            env.step(0)
            env.close()
            self.assertEqual(len(list(Path(folder).glob('*.mp4'))), 1)
            import json
            metadata = json.loads(next(Path(folder).glob('*partial.json')).read_text(encoding='utf-8'))
            self.assertTrue(metadata['partial'])
            self.assertEqual(metadata['reason'], 'training_end')

    def test_record_normal_start_metadata_without_curriculum_wrapper(self):
        from mario_rl.envs import ProgressRecorder
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            env = ProgressRecorder(Journey(), Path(folder), rank=0, fps=15)
            env.reset()
            env.step(0)
            env.latest_info.update(curriculum_used=False, start_x=40)
            record = env._save_record()
            self.assertEqual(record['start_x'], 40)
            self.assertFalse(record['curriculum_used'])
            env.close()

    def test_late_curriculum_clip_does_not_suppress_normal_start_records(self):
        from mario_rl.envs import ProgressRecorder
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            env = ProgressRecorder(Journey(), Path(folder), rank=0, fps=15)
            env.reset()
            env.step(0)
            env.start_x, env.curriculum_used = 3000, True
            env.latest_info.update(x_pos=3020, max_x=3020, start_x=3000, curriculum_used=True)
            env._save_record()
            env.reset()
            for _ in range(4):
                _, _, _, _, info = env.step(0)
            self.assertIn('progress_recording', info)
            self.assertFalse(info['progress_recording']['curriculum_used'])
            env.close()

    def test_stop_file_requests_clean_callback_stop(self):
        from mario_rl.train import EvaluationCallback
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            callback = EvaluationCallback(TrainConfig(), Path(folder))
            callback.locals = {'infos': []}
            (Path(folder) / 'STOP').touch()
            self.assertFalse(callback._on_step())
            self.assertTrue(callback.stop_requested)

    def test_kl_and_learning_rate_schedule_reach_ppo(self):
        from mario_rl.train import ppo_parameters
        config = TrainConfig(target_kl=0.02, learning_rate=0.0001, lr_final_fraction=0.3)
        params = ppo_parameters(config)
        self.assertEqual(params['target_kl'], 0.02)
        self.assertAlmostEqual(params['learning_rate'](1), 0.0001)
        self.assertAlmostEqual(params['learning_rate'](0), 0.00003)
        self.assertAlmostEqual(params['learning_rate'](-1), 0.00003)
        self.assertAlmostEqual(params['learning_rate'](2), 0.0001)

    def test_spawn_worker_survives_interrupt_and_flushes_partial_video(self):
        import multiprocessing
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            context = multiprocessing.get_context('spawn')
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=probe_worker_interrupt, args=(folder, sender))
            process.start()
            sender.close()
            try:
                self.assertTrue(receiver.poll(20), 'worker未在超时前返回中断后的录像结果')
                self.assertEqual(receiver.recv(), 1)
                process.join(5)
                self.assertEqual(process.exitcode, 0)
            finally:
                if process.is_alive():
                    process.terminate()
                    process.join()
                receiver.close()

    def test_stochastic_cli_seed_is_set_after_model_load(self):
        import torch
        from unittest.mock import patch
        from mario_rl.evaluate import main
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path = Path(folder)
            TrainConfig(seed=42).save(path / 'config.json')
            def load(*args, **kwargs):
                torch.manual_seed(42)  # SB3加载会重设训练种子。
                return object()
            observed = []
            def evaluate(*args, **kwargs):
                observed.append(torch.initial_seed())
                return {}
            with patch('sys.argv', ['evaluate', '--model', str(path / 'model.zip'), '--stochastic']), \
                 patch('mario_rl.evaluate.PPO.load', side_effect=load), \
                 patch('mario_rl.evaluate.evaluate_policy', side_effect=evaluate):
                main()
            self.assertEqual(observed, [10042])

    def test_parent_interrupt_during_vector_receive_finishes_step_before_stop(self):
        import signal
        from stable_baselines3.common.vec_env import SubprocVecEnv
        from mario_rl.train import EvaluationCallback
        callback = EvaluationCallback(TrainConfig(), Path('.'))
        class Remote:
            def __init__(self, interrupt=False):
                self.interrupt, self.receives, self.commands = interrupt, 0, []
            def recv(self):
                self.receives += 1
                if self.interrupt:
                    signal.raise_signal(signal.SIGINT)
                return np.zeros((4, 84, 84), np.uint8), 0.0, False, {}, {}
            def send(self, command):
                self.commands.append(command[0])
        class Process:
            def join(self):
                pass
        env = object.__new__(SubprocVecEnv)
        env.remotes = [Remote(True), Remote()]
        env.processes = [Process(), Process()]
        env.observation_space = Journey.observation_space
        env.waiting, env.closed = True, False
        previous_handler = signal.signal(signal.SIGINT, callback.request_stop)
        try:
            env.step_wait()
            callback.locals = {'infos': []}
            self.assertFalse(callback._on_step())
            env.close()
        finally:
            signal.signal(signal.SIGINT, previous_handler)
        self.assertEqual([r.receives for r in env.remotes], [1, 1])
        self.assertEqual([r.commands for r in env.remotes], [['close'], ['close']])
