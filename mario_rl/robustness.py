"""从关卡起点测试干净环境、训练扰动和更强扰动；不重放动作前缀。"""
import argparse
from dataclasses import replace
from pathlib import Path

import torch
from stable_baselines3 import PPO

from .config import TrainConfig
from .evaluation import evaluate_policy, write_json


def main():
    """固定候选后分别测试三种控制时序；改变时序不等于生成新地图。"""
    parser = argparse.ArgumentParser(description='完整起点的闭环策略扰动评估')
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=50000, help='验收种子起点，默认不用于训练选模型')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cpu')
    parser.add_argument('--stochastic', action='store_true', help='评估策略概率采样；每局单独固定策略种子')
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error('episodes必须为正，seed必须非负')
    config = TrainConfig.load(args.model.parent / 'config.json')
    if config.frame_skip < 3:
        parser.error('当前三组评估要求frame_skip至少为3')
    torch.set_num_threads(config.torch_threads)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    model = PPO.load(args.model, device=args.device)
    protocols = [('clean', 0.0, 0), ('timing', 0.1, 1), ('stress', 0.2, 2)]
    # sticky与jitter是环境变化；确定性模式仍取argmax，不把两种随机性混为一谈。
    report = {'model': str(args.model), 'episodes_per_scenario': args.episodes,
              'seed_start': args.seed, 'curriculum_enabled': False, 'randomization_version': 2,
              'deterministic': not args.stochastic,
              'scenarios': {}}
    for name, sticky, jitter in protocols:
        scenario = replace(config, curriculum_probability=0.0, curriculum_path=None,
                           sticky_action_probability=sticky, frame_skip_jitter=jitter, randomization_version=2)
        # 不改变动作编号和网络输入；因此可以加载同一个候选模型作公平的时序对照。
        scenario.validate()
        result = evaluate_policy(model, scenario, episodes=args.episodes,
                                 seed_offset=args.seed-config.seed,
                                 deterministic=not args.stochastic,
                                 policy_seed_offset=1000000 if args.stochastic else None,
                                 video_path=args.output_dir / f'{name}.mp4')
        result['sticky_action_probability'] = sticky
        result['frame_skip_range'] = [config.frame_skip-jitter, config.frame_skip+jitter]
        write_json(args.output_dir / f'{name}.json', result)
        report['scenarios'][name] = result
        write_json(args.output_dir / 'report.json', report)
        print(f'{name}: success={result["success_rate"]:.0%} x={result["mean_max_x"]:.1f} '
              f'failures={result["failures_by_type"]}', flush=True)


if __name__ == '__main__':
    main()
