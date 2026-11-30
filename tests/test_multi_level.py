import unittest

from mario_rl.config import TrainConfig


LEVELS = ['SuperMarioBros-1-1-v0', 'SuperMarioBros-1-2-v0',
          'SuperMarioBros-1-3-v0', 'SuperMarioBros-1-4-v0']


class MultiLevelTests(unittest.TestCase):
    def test_train_levels_validation(self):
        TrainConfig(train_levels=None).validate()
        TrainConfig(train_levels=LEVELS, n_envs=4).validate()
        for bad in ([], 'SuperMarioBros-1-1-v0', ['not-a-level'],
                    [LEVELS[0], LEVELS[0]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TrainConfig(train_levels=bad, n_envs=4).validate()

    def test_n_envs_must_cover_levels_evenly(self):
        for n_envs in (3, 6, 7):
            with self.subTest(n_envs=n_envs), self.assertRaises(ValueError):
                TrainConfig(train_levels=LEVELS, n_envs=n_envs).validate()
        TrainConfig(train_levels=LEVELS, n_envs=8).validate()

    def test_worker_levels_round_robin_and_single_level(self):
        from mario_rl.envs import worker_levels
        config = TrainConfig(train_levels=LEVELS, n_envs=8)
        self.assertEqual(worker_levels(config), LEVELS + LEVELS)
        single = TrainConfig(env_id='SuperMarioBros-2-1-v0', n_envs=3)
        self.assertEqual(worker_levels(single), ['SuperMarioBros-2-1-v0'] * 3)

    def test_train_levels_is_part_of_environment_signature(self):
        # 续训必须保持相同的训练关卡集合与顺序。
        first = TrainConfig(train_levels=LEVELS)
        reordered = TrainConfig(train_levels=list(reversed(LEVELS)))
        self.assertNotEqual(first.environment_signature(),
                            reordered.environment_signature())

    def test_generalization_config_is_valid_and_held_out(self):
        from pathlib import Path
        config = TrainConfig.load(Path('configs/generalize-4levels.json'))
        self.assertEqual(config.actions, 'right_left')
        self.assertNotIn(config.env_id, config.train_levels)
        self.assertEqual(len(config.train_levels), 4)


if __name__ == '__main__':
    unittest.main()
