import unittest
from pathlib import Path

import torch

from mario_rl.config import TrainConfig


class _Logger:
    def __init__(self):
        self.records = {}

    def record(self, key, value):
        self.records[key] = value


class _Model:
    """只提供回调退火函数实际读取的属性。"""

    def __init__(self, *, total_timesteps, num_timesteps, policy=None):
        self._total_timesteps = total_timesteps
        self.num_timesteps = num_timesteps
        self.ent_coef = 0.0
        self.logger = _Logger()
        self.policy = policy


class _Branch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


class _Extractor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.policy_net = _Branch()
        self.value_net = _Branch()


class _Policy(torch.nn.Module):
    """与Nature CNN策略相同的分支命名，供冻结逻辑定位价值参数。"""

    def __init__(self):
        super().__init__()
        self.features_extractor = torch.nn.Linear(1, 1)
        self.mlp_extractor = _Extractor()
        self.action_net = torch.nn.Linear(1, 1)
        self.value_net = torch.nn.Linear(1, 1)


class StableTrainingTests(unittest.TestCase):
    def test_entropy_final_must_be_non_negative_and_not_above_initial(self):
        for kwargs in ({'ent_coef': 0.01, 'ent_coef_final': -0.1},
                       {'ent_coef': 0.01, 'ent_coef_final': 0.02},
                       {'ent_coef': 0.01, 'ent_coef_final': float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainConfig(**kwargs).validate()
        TrainConfig(ent_coef=0.01, ent_coef_final=None).validate()
        TrainConfig(ent_coef=0.01, ent_coef_final=0.0).validate()
        TrainConfig(ent_coef=0.01, ent_coef_final=0.01).validate()

    def test_entropy_final_is_not_part_of_environment_signature(self):
        # 熵系数属于优化器参数，续训时允许改变；环境语义不变。
        self.assertEqual(TrainConfig(ent_coef_final=None).environment_signature(),
                         TrainConfig(ent_coef_final=0.001).environment_signature())

    def test_entropy_coefficient_endpoints_and_clamping(self):
        from mario_rl.train import entropy_coefficient
        self.assertAlmostEqual(entropy_coefficient(0, initial=0.01, final=0.001), 0.01)
        self.assertAlmostEqual(entropy_coefficient(0.5, initial=0.01, final=0.001), 0.0055)
        self.assertAlmostEqual(entropy_coefficient(1, initial=0.01, final=0.001), 0.001)
        self.assertAlmostEqual(entropy_coefficient(-1, initial=0.01, final=0.001), 0.01)
        self.assertAlmostEqual(entropy_coefficient(2, initial=0.01, final=0.001), 0.001)

    def test_callback_anneals_model_ent_coef_by_cumulative_progress(self):
        from mario_rl.train import EvaluationCallback
        config = TrainConfig(ent_coef=0.02, ent_coef_final=0.002, total_timesteps=100)
        callback = EvaluationCallback(config, Path('.'))
        callback.model = _Model(total_timesteps=100, num_timesteps=50)
        callback.num_timesteps = 50
        callback._on_rollout_start()
        self.assertAlmostEqual(callback.model.ent_coef, 0.011)
        self.assertAlmostEqual(callback.model.logger.records['train/ent_coef'], 0.011)

    def test_callback_leaves_ent_coef_alone_when_final_is_none(self):
        from mario_rl.train import EvaluationCallback
        callback = EvaluationCallback(TrainConfig(ent_coef=0.02), Path('.'))
        callback.model = _Model(total_timesteps=100, num_timesteps=50)
        callback.model.ent_coef = 0.123
        callback.num_timesteps = 50
        callback._on_rollout_start()
        self.assertAlmostEqual(callback.model.ent_coef, 0.123)

    def test_validate_success_snapshots_must_be_bool(self):
        with self.assertRaises(ValueError):
            TrainConfig(validate_success_snapshots=1).validate()
        TrainConfig(validate_success_snapshots=True).validate()

    def test_value_warmup_steps_validation(self):
        for value in (-1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TrainConfig(value_warmup_steps=value).validate()
        TrainConfig(value_warmup_steps=0).validate()

    def test_value_only_training_freezes_everything_but_value_branch(self):
        from mario_rl.train import set_value_only_training
        policy = _Policy()
        set_value_only_training(policy, True)
        self.assertFalse(policy.features_extractor.weight.requires_grad)
        self.assertFalse(policy.mlp_extractor.policy_net.weight.requires_grad)
        self.assertFalse(policy.action_net.weight.requires_grad)
        self.assertTrue(policy.mlp_extractor.value_net.weight.requires_grad)
        self.assertTrue(policy.value_net.weight.requires_grad)
        set_value_only_training(policy, False)
        self.assertTrue(all(p.requires_grad for p in policy.parameters()))

    def test_callback_freezes_until_warmup_steps_then_unfreezes(self):
        from mario_rl.train import EvaluationCallback
        config = TrainConfig(value_warmup_steps=100, eval_every=65536)
        policy = _Policy()
        callback = EvaluationCallback(config, Path('.'))
        callback.model = _Model(total_timesteps=200, num_timesteps=0, policy=policy)
        callback.num_timesteps = 0
        callback._on_training_start()
        self.assertFalse(callback.value_warmup_done)
        self.assertFalse(policy.features_extractor.weight.requires_grad)
        self.assertTrue(policy.value_net.weight.requires_grad)
        callback.num_timesteps = 100
        callback.locals = {'infos': []}
        self.assertTrue(callback._on_step())
        self.assertTrue(callback.value_warmup_done)
        self.assertTrue(all(p.requires_grad for p in policy.parameters()))

    def test_save_with_retry_recovers_from_file_lock_and_gives_up_cleanly(self):
        from unittest.mock import patch
        from mario_rl.train import save_with_retry

        class Saver:
            def __init__(self, failures):
                self.failures, self.calls = failures, 0

            def save(self, path):
                self.calls += 1
                if self.calls <= self.failures:
                    raise PermissionError('file is locked')

        with patch('mario_rl.train.time.sleep'):
            model = Saver(failures=2)
            self.assertTrue(save_with_retry(model, 'model.zip'))
            self.assertEqual(model.calls, 3)
            model = Saver(failures=99)
            self.assertFalse(save_with_retry(model, 'model.zip', attempts=3))
            self.assertEqual(model.calls, 3)

    def test_save_with_retry_does_not_hide_non_filesystem_errors(self):
        from mario_rl.train import save_with_retry

        class Broken:
            def save(self, path):
                raise ValueError('bad model state')

        with self.assertRaises(ValueError):
            save_with_retry(Broken(), 'model.zip')

    def test_stable_config_is_valid(self):
        config = TrainConfig.load(Path('configs/stable-v1.json'))
        self.assertEqual(config.actions, 'right')
        self.assertEqual(config.jump_hold_steps, 6)
        self.assertEqual(config.ent_coef_final, 0.001)
        self.assertEqual(config.curriculum_probability, 0.4)
        self.assertEqual(config.total_timesteps, 2097152)


if __name__ == '__main__':
    unittest.main()
