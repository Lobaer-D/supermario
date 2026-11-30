"""训练状态覆盖与时序扰动；推理动作仍由像素策略决定。"""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np


def random_stream(seed, stream, version=2):
    """为课程/跳帧/sticky派生不同随机流；版本1仅为历史运行复现保留。"""
    # 保留版本1仅为历史实验复现；版本2给各包装器独立的随机流。
    entropy = np.random.SeedSequence([seed, stream]) if seed is not None and version == 2 else seed
    return np.random.default_rng(entropy)


def load_curriculum(config):
    """读取动作/种子NPZ并检查编号、类型和来源语义；不读取ROM或示范图像。"""
    from .envs import action_set
    # 与训练使用同一个动作表，含追加左键后的right_left。
    action_count = len(action_set(config.actions))
    directory = Path(config.curriculum_path)
    source = json.loads((directory / 'config.json').read_text(encoding='utf-8-sig'))
    for key in ('env_id', 'actions', 'frame_skip'):
        if source[key] != getattr(config, key):
            raise ValueError(f'课程轨迹的{key}与训练配置不一致')
    trajectories = []
    for path in sorted(directory.glob('*.npz')):
        with np.load(path, allow_pickle=False) as data:
            actions = data['actions'].copy()
            seed, success = data['seed'], data['success']
            valid_actions = (actions.ndim == 1 and len(actions) >= 2 and actions.dtype.kind in 'iu'
                             and np.all(actions >= 0) and np.all(actions < action_count))
            valid_seed = seed.shape == () and seed.dtype.kind in 'iu' and int(seed) >= 0
            valid_success = (success.shape == () and success.dtype.kind == 'b'
                             and (bool(success) or config.curriculum_allow_failures))
            # 失败类型用于区分上下文（stuck=死角可后退；surface_death=敌人前不能后退）。
            raw_type = data['failure_type'] if 'failure_type' in data else np.asarray('unknown')
            valid_type = raw_type.shape == () and raw_type.dtype.kind in 'US'
            if not (valid_actions and valid_seed and valid_success and valid_type):
                raise ValueError(f'课程轨迹格式不正确: {path}')
            trajectories.append({'actions': actions, 'seed': int(seed),'success':bool(success),
                                 'failure_type': str(raw_type)})
    if not trajectories:
        raise ValueError('课程目录没有可用轨迹')
    return trajectories


class CurriculumReset(gym.Wrapper):
    """仅在训练reset时准备随机合法状态；重置完成后不再执行前缀。"""
    def __init__(self, env, trajectories, *, probability, frame_skip, wait_frames, randomization_version=2,
                 failure_backtrack_min=45,failure_backtrack_max=105):
        super().__init__(env)
        self.trajectories = trajectories
        self.probability, self.frame_skip, self.wait_frames = probability, frame_skip, wait_frames
        self.rng = None
        self.randomization_version = randomization_version
        self.start_info = {}
        self.failure_backtrack_min,self.failure_backtrack_max=failure_backtrack_min,failure_backtrack_max

    def reset(self, *, seed=None, options=None):
        # 课程是训练状态分布的改变，而非给策略提供“正确动作标签”。
        if seed is not None or self.rng is None:
            self.rng = random_stream(seed, 101, self.randomization_version)
        obs, info = self.env.reset(seed=seed, options=options)
        used, prefix_length, wait = False, 0, 0
        failure_type = None
        if self.rng.random() < self.probability:
            for _ in range(3):
                trajectory = self.trajectories[int(self.rng.integers(len(self.trajectories)))]
                failure_type = trajectory.get('failure_type', 'unknown')
                prefix_length = int(self.rng.integers(1, max(2, len(trajectory['actions']) - 16)))
                if not trajectory.get('success',True):
                    # 在失败前若干次决策结束前缀，不让模型一重置就处于死亡终点。
                    low=max(1,len(trajectory['actions'])-self.failure_backtrack_max)
                    high=max(low+1,len(trajectory['actions'])-self.failure_backtrack_min+1)
                    prefix_length=int(self.rng.integers(low,high))
                obs, info = self.env.reset(seed=trajectory['seed'], options=options)
                # 直接调用原始帧层。轨迹必须按相同固定frame_skip采集，不能混用随机时长。
                terminated = truncated = False
                for action in trajectory['actions'][:prefix_length]:
                    for _ in range(self.frame_skip):
                        obs, _, terminated, truncated, info = self.env.step(int(action))
                        if terminated or truncated:
                            break
                    if terminated or truncated:
                        break
                # 至少1帧释放A，额外等待改变已生成敌人的相位。
                wait = 1 + int(self.rng.integers(self.wait_frames + 1))
                if not (terminated or truncated):
                    for _ in range(wait):
                        obs, _, terminated, truncated, info = self.env.step(0)
                        if terminated or truncated:
                            break
                if not (terminated or truncated):
                    used = True
                    break
            if not used:
                # 3次准备都死亡/截断则回正常起点，不能把坏状态当成有效reset。
                obs, info = self.env.reset(seed=seed, options=options)
                prefix_length, wait = 0, 0
        self.start_info = dict(curriculum_used=used, curriculum_start_x=int(info.get('x_pos', 40)),
                               curriculum_prefix_length=prefix_length, curriculum_wait_frames=wait,
                               curriculum_source_failure=used and not trajectory.get('success',True),
                               curriculum_failure_type=failure_type if used else None)
        return obs, dict(info, **self.start_info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, dict(info, **self.start_info)


class StickyActions(gym.Wrapper):
    """以一定概率沿用上一控制命令，模拟输入延迟；不检查地形或敌人位置。"""
    def __init__(self, env, *, probability, randomization_version=2):
        super().__init__(env)
        self.probability = probability
        self.rng = None
        self.randomization_version = randomization_version
        self.previous_action = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None or self.rng is None:
            self.rng = random_stream(seed, 103, self.randomization_version)
        self.previous_action = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        # 请求动作与实际执行动作不同；可选按键历史由内层MarioObservation记录实际值。
        sticky = self.rng.random() < self.probability
        effective = self.previous_action if sticky else int(action)
        self.previous_action = effective
        obs, reward, terminated, truncated, info = self.env.step(effective)
        return obs, reward, terminated, truncated, dict(
            info, requested_action=int(action), effective_action=info.get('effective_action', effective),
            action_sticky=sticky)
