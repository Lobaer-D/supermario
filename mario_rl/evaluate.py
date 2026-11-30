"""评估入口自动读取模型旁边的config.json，避免预处理不一致。"""
import argparse
from pathlib import Path

import torch
from stable_baselines3 import PPO

from .config import TrainConfig
from .evaluation import evaluate_policy, write_json


def main():
    """推理入口：模型旁的config还原预处理，predict只选动作，不调用learn。"""
    parser = argparse.ArgumentParser(description='独立评估模型并可选录像')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--video', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--stochastic', action='store_true', help='按学习到的动作概率采样；默认取确定性动作')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--env-id', help='覆盖模型配置里的关卡，例如 SuperMarioBros-1-2-v0')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes 必须大于0')
    if args.video and args.render:
        parser.error('--video 和 --render 请分别运行')
    config = TrainConfig.load(args.model.parent / 'config.json')
    if args.env_id:
        # 允许用1-1权重试玩其他关卡；输入/动作空间不变，但模型没有在该关训练过。
        config.env_id = args.env_id
        config.validate()
    torch.set_num_threads(config.torch_threads)
    print(f'MODEL={args.model} level={config.env_id} episodes={args.episodes} '
          f'deterministic={not args.stochastic} device={args.device}', flush=True)
    model = PPO.load(args.model, device=args.device)
    # 加载模型会恢复训练种子；评估种子必须随后设置。
    torch.manual_seed(config.seed + 10000)
    # 所以同一stochastic命令反复执行也可能复现同一失败轨迹，并非每次随机换种子。
    result = evaluate_policy(model, config, episodes=args.episodes,
                             video_path=args.video, render=args.render,
                             deterministic=not args.stochastic)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
