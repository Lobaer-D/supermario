import unittest
import gymnasium as gym
import numpy as np
import torch

from mario_rl.envs import MarioObservation


class Flicker(gym.Env):
    observation_space=gym.spaces.Box(0,255,(90,90,3),np.uint8)
    action_space=gym.spaces.Discrete(7)
    def reset(self,*,seed=None,options=None):
        self.t=0
        return np.zeros((90,90,3),np.uint8),{'x_pos':40}
    def step(self,action):
        self.t+=1
        return np.full((90,90,3),200 if self.t==1 else 0,np.uint8),0.,False,False,{'x_pos':40}


class PerceptionTests(unittest.TestCase):
    def test_pool_preserves_flicker_without_leaking_old_decision_frame(self):
        env=MarioObservation(Flicker(),frame_skip=2,frame_stack=4,image_size=84,
                             max_episode_steps=100,stuck_steps=30,max_pool_frames=True)
        env.reset()
        self.assertTrue(np.all(env.step(0)[0][-1]==200))
        self.assertTrue(np.all(env.step(0)[0][-1]==0))

    def test_visual_features_separate_from_previous_action_and_policy_roundtrip(self):
        from mario_rl.policies import ContextCNN
        from mario_rl.train import ppo_parameters
        from mario_rl.config import TrainConfig
        from stable_baselines3 import PPO
        import tempfile
        from pathlib import Path
        torch.set_num_threads(2)
        env=MarioObservation(Flicker(),frame_skip=4,frame_stack=4,image_size=84,
                             max_episode_steps=100,stuck_steps=30,include_previous_action=True)
        net=ContextCNN(env.observation_space,image_channels=4)
        obs=torch.rand(2,11,84,84)
        obs[1,:4]=obs[0,:4]
        features=net(obs)
        self.assertEqual(tuple(features.shape),(2,519))
        self.assertTrue(torch.allclose(features[0,:512],features[1,:512]))
        self.assertTrue(torch.equal(features[:,512:],obs[:,4:,0,0]))
        config=TrainConfig(actions='simple',include_previous_action=True,cnn_architecture='context',
                           n_steps=8,batch_size=8,n_epochs=1)
        params=ppo_parameters(config)
        model=PPO('CnnPolicy',env,**params,device='cpu')
        initial,_=env.reset()
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            checkpoint=Path(folder)/'model.zip'
            model.save(checkpoint)
            loaded=PPO.load(checkpoint,device='cpu')
            self.assertEqual(int(model.predict(initial,deterministic=True)[0]),
                             int(loaded.predict(initial,deterministic=True)[0]))
