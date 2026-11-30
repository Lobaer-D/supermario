import tempfile
import unittest
from pathlib import Path


class ConfigTests(unittest.TestCase):
    def test_invalid_rollout_and_batch_are_rejected(self):
        try:
            from mario_rl.config import TrainConfig
        except ModuleNotFoundError:
            self.fail('configuration validation is not implemented')
        for kwargs in ({'n_envs': 0}, {'batch_size': 513}, {'total_timesteps': -1},
                       {'actions': 'typo'}, {'frame_skip': 0}, {'n_steps': 0},
                       {'env_id': 'SuperMarioBros-v0'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainConfig(**kwargs).validate()

    def test_json_roundtrip_and_unknown_keys(self):
        try:
            from mario_rl.config import TrainConfig
        except ModuleNotFoundError:
            self.fail('configuration loading is not implemented')
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path = Path(folder) / 'config.json'
            TrainConfig(seed=23).save(path)
            self.assertEqual(TrainConfig.load(path).seed, 23)
            path.write_text('{"typo": 1}', encoding='utf-8')
            with self.assertRaises(ValueError):
                TrainConfig.load(path)
