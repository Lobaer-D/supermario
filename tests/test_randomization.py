import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from mario_rl.config import TrainConfig


class Frames(gym.Env):
    action_space = gym.spaces.Discrete(5)
    observation_space = gym.spaces.Box(0, 255, (90, 90, 3), np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.actions = []
        return np.zeros((90, 90, 3), np.uint8), {'x_pos': 40}

    def step(self, action):
        self.t += 1
        self.actions.append(action)
        return np.zeros((90, 90, 3), np.uint8), 1., False, False, {'x_pos': 40+self.t, 'flag_get': False}


class ReversibleFrames(gym.Env):
    """按右键不动、按左键后退的假环境；用于核对后退奖励只作用于课程失败回合。"""
    action_space = gym.spaces.Discrete(6)
    observation_space = gym.spaces.Box(0, 255, (90, 90, 3), np.uint8)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.x = 100
        return np.zeros((90, 90, 3), np.uint8), {'x_pos': self.x}

    def step(self, action):
        self.x += -10 if action == 5 else 0
        return (np.zeros((90, 90, 3), np.uint8), 0., False, False,
                {'x_pos': self.x, 'flag_get': False})


class MarkCurriculum(gym.Wrapper):
    """去掉课程准备过程，只把reset的课程来源标记注入info。"""
    def __init__(self, env, source_failure, failure_type='stuck'):
        super().__init__(env)
        self.source_failure = source_failure
        self.failure_type = failure_type if source_failure else None

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return obs, dict(info, curriculum_used=self.source_failure,
                         curriculum_source_failure=self.source_failure,
                         curriculum_failure_type=self.failure_type)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, dict(
            info, curriculum_used=self.source_failure,
            curriculum_source_failure=self.source_failure,
            curriculum_failure_type=self.failure_type)


class StuckFrames(ReversibleFrames):
    """每步都以停滞截断结束的假环境，用于核对停滞处罚开关。"""
    def step(self, action):
        obs, reward, _, _, info = super().step(action)
        return obs, reward, False, True, dict(info, termination_reason='stuck')


class RandomizationTests(unittest.TestCase):
    def test_failed_dataset_requires_explicit_opt_in(self):
        from mario_rl.randomization import load_curriculum
        from dataclasses import replace
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            config=TrainConfig(actions='right',curriculum_path=folder)
            config.save(Path(folder)/'config.json')
            np.savez(Path(folder)/'failure.npz',actions=np.array([1]*150),seed=7,success=False)
            with self.assertRaises(ValueError):
                load_curriculum(config)
            loaded=load_curriculum(replace(config,curriculum_allow_failures=True))
            self.assertFalse(loaded[0]['success'])

    def test_curriculum_accepts_appended_left_action(self):
        from mario_rl.randomization import load_curriculum
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            config = TrainConfig(actions='right_left', curriculum_path=folder)
            config.save(Path(folder) / 'config.json')
            np.savez(Path(folder) / 'episode.npz', actions=np.array([5, 1, 0]),
                     seed=np.array(7), success=np.array(True))
            self.assertEqual(len(load_curriculum(config)), 1)

    def test_failed_prefix_starts_before_failure_not_at_death(self):
        from mario_rl.randomization import CurriculumReset
        env=CurriculumReset(Frames(),[dict(actions=np.array([1]*200),seed=7,success=False)],
                            probability=1.0,frame_skip=4,wait_frames=0,
                            failure_backtrack_min=45,failure_backtrack_max=105)
        for seed in range(10):
            _,info=env.reset(seed=seed)
            self.assertTrue(info['curriculum_used'])
            self.assertTrue(95 <= info['curriculum_prefix_length'] <= 155)

    def test_curriculum_rejects_invalid_action_seed_and_success_metadata(self):
        from mario_rl.randomization import load_curriculum
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            config = TrainConfig(actions='right', curriculum_path=folder)
            config.save(Path(folder) / 'config.json')
            valid = dict(actions=np.array([1, 2]), seed=np.array(7), success=np.array(True))
            invalid = [dict(actions=np.array([-1, 999])), dict(actions=np.array([1.5, 2.5])),
                       dict(actions=np.array([np.nan, 1])), dict(seed=np.array(-1)),
                       dict(seed=np.array([7, 8])), dict(success=np.array([True, True])),
                       dict(success=np.array(1))]
            for override in invalid:
                with self.subTest(override=override):
                    np.savez(Path(folder) / 'episode.npz', **(valid | override))
                    with self.assertRaisesRegex(ValueError, 'episode.npz'):
                        load_curriculum(config)
            np.savez(Path(folder) / 'episode.npz', **valid)
            self.assertEqual(len(load_curriculum(config)), 1)

    def test_jitter_changes_raw_duration_but_reproduces_for_same_seed(self):
        from mario_rl.envs import MarioObservation
        def durations():
            base = Frames()
            env = MarioObservation(base, frame_skip=4, frame_stack=4, image_size=84,
                                   max_episode_steps=100, stuck_steps=30, frame_skip_jitter=1)
            env.reset(seed=42)
            counts = []
            for _ in range(20):
                before = base.t
                env.step(1)
                counts.append(base.t-before)
            return counts
        counts = durations()
        self.assertEqual(counts, durations())
        self.assertEqual(set(counts), {3, 4, 5})

    def test_sticky_action_delays_new_command_and_reset_clears_previous_action(self):
        from mario_rl.randomization import StickyActions
        base = Frames()
        env = StickyActions(base, probability=1.0)
        env.reset(seed=42)
        self.assertTrue(env.step(4)[-1]['action_sticky'])
        self.assertEqual(base.actions, [0])
        env.reset(seed=43)
        env.step(1)
        self.assertEqual(base.actions, [0])

    def test_curriculum_preparation_is_not_counted_as_agent_progress(self):
        from mario_rl.randomization import CurriculumReset
        base = Frames()
        env = CurriculumReset(base, [{'actions': np.array([1]*60), 'seed': 7}],
                              probability=1.0, frame_skip=4, wait_frames=0)
        _, info = env.reset(seed=42)
        prepared = base.t
        self.assertGreater(prepared, 0)
        self.assertEqual(info['curriculum_start_x'], 40+prepared)
        _, reward, _, _, info = env.step(2)
        self.assertEqual(reward, 1.0)
        self.assertEqual(info['curriculum_start_x'], 40+prepared)

    def test_randomization_semantics_are_validated_and_in_resume_signature(self):
        from mario_rl.evaluation import ensure_resume_compatible
        for kwargs in [{'frame_skip_jitter': -1}, {'sticky_action_probability': 1.1},
                       {'curriculum_probability': 0.6}]:
            with self.assertRaises(ValueError):
                TrainConfig(**kwargs).validate()
        with self.assertRaises(ValueError):
            ensure_resume_compatible(TrainConfig(), TrainConfig(frame_skip_jitter=1))

    def test_shaped_reward_excludes_reset_prefix_progress(self):
        from mario_rl.envs import MarioObservation, ProgressReward
        from mario_rl.randomization import CurriculumReset
        env = CurriculumReset(Frames(), [{'actions': np.array([1]*60), 'seed': 7}],
                              probability=1.0, frame_skip=4, wait_frames=0)
        env = MarioObservation(env, frame_skip=4, frame_stack=4, image_size=84,
                               max_episode_steps=100, stuck_steps=30)
        env = ProgressReward(env, TrainConfig(reward_mode='progress'))
        _, reset_info = env.reset(seed=42)
        _, reward, _, _, info = env.step(1)
        self.assertGreater(reset_info['start_x'], 40)
        self.assertAlmostEqual(reward, 4*0.05-0.01)
        self.assertEqual(info['start_x'], reset_info['start_x'])

    def test_retreat_reward_only_fires_in_failure_curriculum_episodes(self):
        from mario_rl.envs import ProgressReward
        config = TrainConfig(reward_mode='progress', retreat_reward_weight=0.05,
                             step_penalty=0.01, retreat_reward_max_pixels=128)
        env = ProgressReward(MarkCurriculum(ReversibleFrames(), True), config)
        env.reset(seed=1)
        _, reward, _, _, info = env.step(5)
        self.assertAlmostEqual(info['reward_retreat'], 0.5)
        self.assertAlmostEqual(reward, 0.5 - 0.01)
        total = info['reward_retreat']
        for _ in range(30):
            _, _, _, _, info = env.step(5)
            total += info['reward_retreat']
        self.assertAlmostEqual(total, 128 * 0.05)  # 每局后退奖励有像素上限
        plain = ProgressReward(MarkCurriculum(ReversibleFrames(), False), config)
        plain.reset(seed=1)
        _, reward, _, _, info = plain.step(5)
        self.assertEqual(info['reward_retreat'], 0.0)
        self.assertAlmostEqual(reward, -0.01)

    def test_retreat_reward_is_disabled_for_enemy_failures(self):
        from mario_rl.envs import ProgressReward
        config = TrainConfig(reward_mode='progress', retreat_reward_weight=0.05,
                             step_penalty=0.01, retreat_reward_max_pixels=128)
        env = ProgressReward(MarkCurriculum(ReversibleFrames(), True, 'surface_death'), config)
        env.reset(seed=1)
        _, reward, _, _, info = env.step(5)
        self.assertEqual(info['reward_retreat'], 0.0)
        self.assertAlmostEqual(reward, -0.01)

    def test_curriculum_records_failure_type(self):
        from mario_rl.randomization import load_curriculum, CurriculumReset
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            config = TrainConfig(actions='right_left', curriculum_path=folder,
                                 curriculum_allow_failures=True)
            config.save(Path(folder) / 'config.json')
            np.savez(Path(folder) / 'episode.npz', actions=np.array([1, 2, 3]),
                     seed=np.array(7), success=np.array(False),
                     failure_type=np.asarray('stuck'))
            loaded = load_curriculum(config)
            self.assertEqual(loaded[0]['failure_type'], 'stuck')
            env = CurriculumReset(Frames(), loaded, probability=1.0, frame_skip=4,
                                  wait_frames=0, failure_backtrack_min=1,
                                  failure_backtrack_max=1)
            _, info = env.reset(seed=3)
            self.assertTrue(info['curriculum_used'])
            self.assertEqual(info['curriculum_failure_type'], 'stuck')
            np.savez(Path(folder) / 'episode.npz', actions=np.array([1, 2, 3]),
                     seed=np.array(7), success=np.array(False),
                     failure_type=np.array(7))
            with self.assertRaisesRegex(ValueError, 'episode.npz'):
                load_curriculum(config)

    def test_curriculum_stuck_penalty_can_be_suppressed(self):
        from mario_rl.envs import ProgressReward
        on = TrainConfig(reward_mode='progress', stuck_penalty=5.0,
                         suppress_curriculum_stuck_penalty=True)
        env = ProgressReward(MarkCurriculum(StuckFrames(), True), on)
        env.reset(seed=1)
        _, reward, _, truncated, _ = env.step(0)
        self.assertTrue(truncated)
        self.assertAlmostEqual(reward, -on.step_penalty)  # 练习回合不再扣-5
        off = TrainConfig(reward_mode='progress', stuck_penalty=5.0)
        for source_failure, config, penalty in ((False, on, 5.0), (True, off, 5.0)):
            env = ProgressReward(MarkCurriculum(StuckFrames(), source_failure), config)
            env.reset(seed=1)
            _, reward, _, _, _ = env.step(0)
            self.assertAlmostEqual(reward, -config.step_penalty - penalty)

    def test_retreat_reward_config_is_validated_and_in_resume_signature(self):
        from mario_rl.evaluation import ensure_resume_compatible
        for kwargs in [{'retreat_reward_weight': -0.1},
                       {'retreat_reward_max_pixels': -1},
                       {'suppress_curriculum_stuck_penalty': 1}]:
            with self.assertRaises(ValueError):
                TrainConfig(**kwargs).validate()
        for changed in ({'retreat_reward_weight': 0.05},
                        {'suppress_curriculum_stuck_penalty': True}):
            with self.assertRaises(ValueError):
                ensure_resume_compatible(TrainConfig(reward_mode='progress'),
                                         TrainConfig(reward_mode='progress', **changed))

    def test_real_evaluation_never_loads_curriculum_or_starts_from_prefix(self):
        from mario_rl.envs import make_env
        config = TrainConfig(curriculum_probability=1.0, curriculum_path='does-not-exist')
        with patch('mario_rl.randomization.load_curriculum', side_effect=AssertionError('评估泄漏课程')):
            env = make_env(config)
            try:
                _, info = env.reset(seed=50000)
                self.assertEqual(info['start_x'], 40)
                self.assertFalse(info['curriculum_used'])
            finally:
                env.close()

    def test_wrapper_random_streams_are_separated(self):
        from mario_rl.envs import MarioObservation
        from mario_rl.randomization import CurriculumReset, StickyActions
        curriculum = CurriculumReset(Frames(), [{'actions': np.array([1]*60), 'seed': 7}],
                                     probability=0.0, frame_skip=4, wait_frames=0)
        frames = MarioObservation(curriculum, frame_skip=4, frame_stack=4, image_size=84,
                                  max_episode_steps=100, stuck_steps=30, frame_skip_jitter=1)
        sticky = StickyActions(frames, probability=0.1)
        sticky.reset(seed=42)
        self.assertNotEqual(sticky.rng.bit_generator.state, frames.randomization_rng.bit_generator.state)
        self.assertNotEqual(sticky.rng.bit_generator.state['state'], curriculum.rng.bit_generator.state['state'])
