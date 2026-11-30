import unittest

import torch

from mario_rl.config import TrainConfig


class ActionExpansionTests(unittest.TestCase):
    def test_right_left_appends_left_without_renumbering(self):
        from gym_super_mario_bros.actions import RIGHT_ONLY
        from mario_rl.envs import action_set
        actions = action_set('right_left')
        self.assertEqual(len(actions), 6)
        self.assertEqual(actions[:5], list(RIGHT_ONLY))
        self.assertEqual(actions[5], ['left'])

    def test_config_accepts_right_left(self):
        TrainConfig(actions='right_left').validate()

    def test_initialization_allows_appending_actions_but_not_removing(self):
        from mario_rl.evaluation import ensure_initialization_compatible
        right = TrainConfig(actions='right')
        right_left = TrainConfig(actions='right_left')
        ensure_initialization_compatible(right, right_left)
        ensure_initialization_compatible(right, right)
        with self.assertRaises(ValueError):
            ensure_initialization_compatible(right_left, right)
        with self.assertRaises(ValueError):
            ensure_initialization_compatible(right, TrainConfig(actions='right', frame_skip=2))

    def test_initialization_allows_same_version_level_transfer(self):
        from mario_rl.evaluation import ensure_initialization_compatible
        level_1_1 = TrainConfig(env_id='SuperMarioBros-1-1-v0')
        level_1_2 = TrainConfig(env_id='SuperMarioBros-1-2-v0')
        ensure_initialization_compatible(level_1_1, level_1_2)
        with self.assertRaises(ValueError):
            ensure_initialization_compatible(level_1_1,
                                             TrainConfig(env_id='SuperMarioBros-1-2-v1'))

    def test_expand_action_head_keeps_old_rows_and_suppresses_new_action(self):
        from mario_rl.train import expand_action_head
        weights = {'action_net.weight': torch.arange(20, dtype=torch.float32).reshape(5, 4),
                   'action_net.bias': torch.arange(5, dtype=torch.float32)}
        target = {'action_net.weight': torch.zeros(6, 4),
                  'action_net.bias': torch.zeros(6)}
        expand_action_head(weights, target, old_count=5, new_count=6, new_logit=-10.0)
        self.assertEqual(tuple(weights['action_net.weight'].shape), (6, 4))
        self.assertTrue(torch.equal(weights['action_net.weight'][:5], torch.arange(20).reshape(5, 4)))
        self.assertTrue(torch.equal(weights['action_net.weight'][5], torch.zeros(4)))
        self.assertTrue(torch.equal(weights['action_net.bias'][:5], torch.arange(5)))
        self.assertEqual(float(weights['action_net.bias'][5]), -10.0)

    def test_expand_action_head_accepts_explorable_new_logit(self):
        from mario_rl.train import expand_action_head
        weights = {'action_net.weight': torch.zeros(5, 4), 'action_net.bias': torch.zeros(5)}
        target = {'action_net.weight': torch.zeros(6, 4), 'action_net.bias': torch.zeros(6)}
        expand_action_head(weights, target, old_count=5, new_count=6, new_logit=-1.0)
        self.assertEqual(float(weights['action_net.bias'][5]), -1.0)

    def test_config_validates_new_action_logit(self):
        TrainConfig(new_action_logit=-1.0).validate()
        with self.assertRaises(ValueError):
            TrainConfig(new_action_logit=float('nan')).validate()

    def test_action_logit_biases_shift_only_requested_actions(self):
        from mario_rl.train import apply_action_logit_biases
        bias = torch.zeros(6)
        apply_action_logit_biases(bias, [0, 0, 0, 0, 0, 5.0])
        self.assertEqual(float(bias[5]), 5.0)
        self.assertEqual(float(bias[0]), 0.0)
        apply_action_logit_biases(bias, None)  # None表示不偏移
        self.assertEqual(float(bias[5]), 5.0)
        with self.assertRaises(ValueError):
            apply_action_logit_biases(bias, [1.0, 2.0])

    def test_config_validates_action_logit_biases(self):
        TrainConfig(action_logit_biases=[0, 0, 0, 0, 0, 5.0]).validate()
        for bad in ([0, float('nan')], [0, 'left'], 'left'):
            with self.assertRaises(ValueError):
                TrainConfig(action_logit_biases=bad).validate()

    def test_expand_action_head_rejects_non_prefix_shapes(self):
        from mario_rl.train import expand_action_head
        weights = {'action_net.weight': torch.zeros(4, 4), 'action_net.bias': torch.zeros(4)}
        target = {'action_net.weight': torch.zeros(6, 4), 'action_net.bias': torch.zeros(6)}
        with self.assertRaises(ValueError):
            expand_action_head(weights, target, old_count=5, new_count=6)


if __name__ == '__main__':
    unittest.main()
