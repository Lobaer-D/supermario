"""采集真实失败轨迹，供训练reset准备合法的失败前状态；不用于推理。"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .config import TrainConfig
from .envs import make_env
from .evaluation import write_json


def main():
    """历史工具：收集实际掉坑动作供课程reset使用；不训练策略、不用于正式推理。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=200000)
    args = parser.parse_args()
    if args.count < 1 or args.episodes < args.count or args.seed < 0:
        parser.error('count/episodes/seed无效')
    config = replace(TrainConfig.load(args.model.parent/'config.json'),
                     frame_skip_jitter=0, sticky_action_probability=0.0,
                     curriculum_probability=0.0, curriculum_path=None)
    # 固定帧时长保证动作序列在原始模拟器层可重放；随机跳帧轨迹不能这样直接使用。
    if config.jump_hold_steps:
        parser.error('失败采集要求关闭自动松键，确保轨迹实际按键可原样重放')
    torch.set_num_threads(config.torch_threads)
    model = PPO.load(args.model, device='cpu')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config.save(args.output_dir/'config.json')
    records=[]
    env=make_env(config)
    try:
        for episode in range(args.episodes):
            seed=args.seed+episode
            torch.manual_seed(seed+1000000)
            obs,_=env.reset(seed=seed)
            actions=[]
            for _ in range(config.max_episode_steps):
                action=int(np.asarray(model.predict(obs,deterministic=False)[0]).item())
                obs,_,terminated,truncated,info=env.step(action)
                actions.append(info.get('effective_action',action))
                if terminated or truncated:
                    break
            # 要求足够的前缀；排除仅开局死亡，保留真实掉坑案例。
            if info.get('failure_type') != 'pit' or len(actions) <= 106:
                continue
            path=args.output_dir/f'failure_{len(records):03d}.npz'
            np.savez_compressed(path,actions=np.asarray(actions,np.int64),seed=seed,success=False)
            records.append(dict(path=str(path),seed=seed,policy_seed=seed+1000000,
                                length=len(actions),max_x=info['max_x'],failure_type='pit'))
            write_json(args.output_dir/'collection.json',dict(model=str(args.model),episodes_tried=episode+1,
                                                             records=records))
            print(records[-1],flush=True)
            if len(records) >= args.count:
                break
        if len(records) < args.count:
            raise RuntimeError('采集不足，请检查collection.json后用新目录增加episodes预算')
    finally:
        env.close()


if __name__ == '__main__':
    main()
