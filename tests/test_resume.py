import unittest
from mario_rl.config import TrainConfig


class ResumeTests(unittest.TestCase):
    def test_changed_actions_or_level_cannot_silently_resume(self):
        from mario_rl.evaluation import ensure_resume_compatible
        for changed in (TrainConfig(actions='right'), TrainConfig(env_id='SuperMarioBros-1-2-v0')):
            with self.assertRaises(ValueError):
                ensure_resume_compatible(TrainConfig(), changed)
        ensure_resume_compatible(TrainConfig(), TrainConfig(total_timesteps=100))
