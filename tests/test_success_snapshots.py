import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from mario_rl.config import TrainConfig
from mario_rl.train import EvaluationCallback


class SuccessSnapshotTests(unittest.TestCase):
    def test_full_start_success_preserves_first_and_updates_latest(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            callback=EvaluationCallback(TrainConfig(),Path(folder))
            callback.model=Mock()
            callback.num_timesteps=4
            callback.locals={'infos':[dict(is_success=True,curriculum_used=False,max_x=3161,start_x=40)]}
            callback._on_step()
            callback.num_timesteps=8
            callback._on_step()
            names=[call.args[0].name for call in callback.model.save.call_args_list]
            self.assertEqual(names.count('training_success_first'),1)
            self.assertEqual(names.count('training_success_latest'),2)
            rows=[json.loads(line) for line in (Path(folder)/'training_successes.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([r['timesteps'] for r in rows],[4,8])
            self.assertEqual(rows[-1]['success_count'],2)

    def test_curriculum_local_success_does_not_save_full_level_model(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            callback=EvaluationCallback(TrainConfig(),Path(folder))
            callback.model=Mock()
            callback.locals={'infos':[dict(is_success=True,curriculum_used=True,start_x=3000,max_x=3161)]}
            callback._on_step()
            callback.model.save.assert_not_called()
            self.assertFalse((Path(folder)/'training_successes.jsonl').exists())

    def test_success_snapshot_is_validated_deterministically_and_stops_on_pass(self):
        from unittest.mock import patch
        result = dict(success_rate=1.0, mean_max_x=3161.0, mean_length=381.0)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            callback=EvaluationCallback(TrainConfig(validate_success_snapshots=True),Path(folder))
            callback.model=Mock()
            callback.num_timesteps=4
            callback.locals={'infos':[dict(is_success=True,curriculum_used=False,max_x=3161,start_x=40)]}
            with patch('mario_rl.train.evaluate_policy', return_value=result) as evaluate:
                keep_going=callback._on_step()
            self.assertFalse(keep_going)
            self.assertTrue(callback.stop_requested)
            evaluate.assert_called_once()
            self.assertFalse(evaluate.call_args.kwargs.get('deterministic', True) is False)
            names=[call.args[0].name for call in callback.model.save.call_args_list]
            self.assertIn('deterministic_pass', names)
            saved=json.loads((Path(folder)/'deterministic_pass.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['mean_max_x'],3161.0)

    def test_failed_deterministic_validation_keeps_training(self):
        from unittest.mock import patch
        result = dict(success_rate=0.0, mean_max_x=2354.0, mean_length=438.0)
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            callback=EvaluationCallback(TrainConfig(validate_success_snapshots=True),Path(folder))
            callback.model=Mock()
            callback.num_timesteps=4
            callback.locals={'infos':[dict(is_success=True,curriculum_used=False,max_x=3161,start_x=40)]}
            with patch('mario_rl.train.evaluate_policy', return_value=result):
                self.assertTrue(callback._on_step())
            self.assertFalse(callback.stop_requested)
            names=[call.args[0].name for call in callback.model.save.call_args_list]
            self.assertNotIn('deterministic_pass', names)
            rows=[json.loads(line) for line in (Path(folder)/'success_validations.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(rows[0]['mean_max_x'],2354.0)
