"""诊断只运行少量交互，不启动训练、不弹窗。"""
import argparse
import importlib.metadata
import json
import os
import platform

import torch

from .config import TrainConfig
from .envs import make_env


def main():
    """运行矩阵计算及少量随机环境交互来检查安装，不训练Mario策略。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=100)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps 必须为正整数')
    cuda = torch.cuda.is_available()
    device = 'cuda' if cuda else 'cpu'
    # 不只检查驱动，还实际执行一次GPU计算。
    value = (torch.ones((32, 32), device=device) @ torch.ones((32, 32), device=device))[0, 0].item()
    assert value == 32
    result = {'python': platform.python_version(), 'os': platform.platform(),
              'logical_cpus': os.cpu_count(), 'torch': torch.__version__,
              'cuda_runtime': torch.version.cuda, 'cuda_available': cuda,
              'gpu': torch.cuda.get_device_name(0) if cuda else None,
              'packages': {p: importlib.metadata.version(p) for p in
                           ['stable-baselines3', 'gymnasium', 'gym-super-mario-bros', 'nes-py', 'numpy']}}
    env = make_env(TrainConfig())
    try:
        obs, info = env.reset(seed=42)
        env.action_space.seed(42)
        for _ in range(args.steps):
            assert env.observation_space.contains(obs)
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            if terminated or truncated:
                obs, info = env.reset()
        result.update(observation_shape=list(obs.shape), dtype=str(obs.dtype),
                      num_actions=int(env.action_space.n), environment_check='passed')
    finally:
        env.close()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
