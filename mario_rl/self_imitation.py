"""采集策略自己产生的成功回合，行为克隆巩固，再独立评估。

这是PPO之后的成功轨迹训练阶段，不是原版SIL论文的优势加权损失。
不输入人工路线，也不使用水管坐标选择动作。
"""
import argparse
import json
from pathlib import Path
import time
import importlib.metadata

import numpy as np
import torch
from stable_baselines3 import PPO

from .config import TrainConfig
from .envs import make_env
from .evaluation import ensure_resume_compatible, evaluate_policy, write_json


def collect_episode(model, config, *, seed, temperature, prefix_actions=(), reset_seed=None):
    """历史实验：保存执行前obs和实际动作；temperature降低会使分布更尖锐。"""
    env = make_env(config)
    observations, actions, rewards, positions = [], [], [], []
    torch.manual_seed(seed)
    reset_seed = seed if reset_seed is None else reset_seed
    try:
        obs, _ = env.reset(seed=reset_seed)
        for step in range(config.max_episode_steps):
            observations.append(obs.copy())
            if step < len(prefix_actions):
                action = int(prefix_actions[step])
            else:
                with torch.no_grad():
                    tensor = model.policy.obs_to_tensor(obs)[0]
                    distribution = model.policy.get_distribution(tensor).distribution
                    action = int(torch.distributions.Categorical(logits=distribution.logits / temperature).sample().item())
            obs, reward, terminated, truncated, info = env.step(action)
            # 克隆实际执行的按键，包括自动松A；重放时能得到同一控制状态。
            actions.append(int(info.get('effective_action', action)))
            rewards.append(float(reward))
            positions.append(int(info['max_x']))
            if terminated or truncated:
                break
        return {'observations': np.stack(observations), 'actions': np.asarray(actions, np.int64),
                'rewards': np.asarray(rewards, np.float32), 'positions': np.asarray(positions, np.int32),
                'seed': reset_seed, 'policy_seed': seed, 'prefix_length': len(prefix_actions),
                'success': bool(info['is_success']), 'max_x': int(info['max_x'])}
    finally:
        env.close()


def combine_successes(episodes):
    """仅拼接完整成功回合，失败即拒绝；样本少仍可能只记住少数轨迹。"""
    if not episodes or any(not episode['success'] for episode in episodes):
        raise ValueError('只允许用完整通关回合构建成功数据集')
    return (np.concatenate([e['observations'] for e in episodes]),
            np.concatenate([e['actions'] for e in episodes]))


def behavior_clone_epoch(model, observations, actions, *, batch_size):
    """用动作负对数概率作监督损失，不算PPO优势/价值损失，也不是原论文SIL。"""
    model.policy.set_training_mode(True)
    total = 0.0
    for indices in torch.randperm(len(actions)).split(batch_size):
        indices = indices.numpy()
        obs = torch.as_tensor(observations[indices], device=model.device)
        target = torch.as_tensor(actions[indices], device=model.device)
        _, log_prob, _ = model.policy.evaluate_actions(obs, target)
        loss = -log_prob.mean()
        model.policy.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 0.5)
        model.policy.optimizer.step()
        total += float(loss.item()) * len(indices)
    return total / len(actions)


def replay_episode(config, episode, path):
    """重放只用于核对/导出数据视频，正式evaluate_policy不会调用本函数。"""
    import imageio.v2 as imageio
    env = make_env(config, render_mode='rgb_array')
    try:
        env.reset(seed=episode['seed'])
        with imageio.get_writer(str(path), fps=60 / config.frame_skip, codec='libx264', macro_block_size=1) as writer:
            writer.append_data(env.render())
            for action in episode['actions']:
                _, _, terminated, truncated, info = env.step(int(action))
                writer.append_data(env.render())
                if terminated or truncated:
                    break
        if bool(info['is_success']) != bool(episode['success']) or int(info['max_x']) != int(episode['max_x']):
            raise RuntimeError('动作序列无法在相同环境下重放，请检查动作语义')
    finally:
        env.close()


def main():
    """独立历史入口，不在当前train.py主线中；不能把这批小数据当泛化证据。"""
    parser = argparse.ArgumentParser(description='PPO成功轨迹采集与行为克隆巩固')
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--dataset-dir', type=Path, help='复用先前保存的demonstrations目录，跳过采集')
    parser.add_argument('--collect-episodes', type=int, default=300)
    parser.add_argument('--successes', type=int, default=3)
    parser.add_argument('--temperature', type=float, default=0.5)
    parser.add_argument('--prefix-backtrack', type=int, default=0,
                        help='>0时重放已探索的安全前缀，在最远点前若干步继续探索；0为完全自由采样')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=0.0001)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if min(args.collect_episodes, args.successes, args.epochs, args.eval_every, args.batch_size) < 1:
        parser.error('采集、成功数、epoch、评估间隔和batch-size必须为正整数')
    if not 0 < args.temperature <= 5 or not 0 < args.learning_rate < 1:
        parser.error('temperature必须在(0,5]，learning-rate必须在(0,1)')
    if args.prefix_backtrack < 0:
        parser.error('prefix-backtrack必须非负')
    config = TrainConfig.load(args.model.parent / 'config.json')
    torch.set_num_threads(config.torch_threads)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    config.save(args.run_dir / 'config.json')
    write_json(args.run_dir / 'versions.json', {d.metadata['Name']: d.version for d in importlib.metadata.distributions()})
    write_json(args.run_dir / 'method.json', dict(method='successful_episode_behavior_cloning',
               source=str(args.model), **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}))
    demonstrations = args.run_dir / 'demonstrations'
    demonstrations.mkdir()
    progress_dir = args.run_dir / 'progress_videos'
    progress_dir.mkdir()
    def record_video(path, **record):
        with (args.run_dir / 'progress_videos.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(path=str(path), **record), ensure_ascii=False) + '\n')
    model = PPO.load(args.model, device=args.device)
    model.set_random_seed(config.seed)
    model.num_timesteps = 0
    model.policy.optimizer = torch.optim.Adam(model.policy.parameters(), lr=args.learning_rate, eps=1e-5)
    model.save(args.run_dir / 'source_model')
    before = evaluate_policy(model, config)
    write_json(args.run_dir / 'before_training.json', before)
    model.save(args.run_dir / 'best_model')
    write_json(args.run_dir / 'best_model.json', dict(before, epoch=0))
    best_score = (before['success_rate'], before['mean_max_x'], before['mean_reward'])
    successes, collection = [], []
    best_episode = None
    start = time.perf_counter()
    if args.dataset_dir:
        ensure_resume_compatible(TrainConfig.load(args.dataset_dir.parent / 'config.json'), config)
        for path in sorted(args.dataset_dir.glob('*.npz')):
            with np.load(path, allow_pickle=False) as data:
                episode = {k: data[k] for k in data.files}
                episode.update(seed=int(episode['seed']), success=bool(episode['success']), max_x=int(episode['max_x']))
                successes.append(episode)
    else:
        for index in range(args.collect_episodes):
            prefix, reset_seed = (), None
            if args.prefix_backtrack and best_episode is not None and index % 10:
                backtrack = max(1, round(args.prefix_backtrack * (0.5, 1, 2)[index % 3]))
                peak_step = int(np.argmax(best_episode['positions'])) + 1
                prefix = best_episode['actions'][:max(0, peak_step - backtrack)]
                reset_seed = best_episode['seed']
            episode = collect_episode(model, config, seed=config.seed + 20000 + index,
                                      temperature=args.temperature, prefix_actions=prefix, reset_seed=reset_seed)
            collection.append(dict(episode=index, seed=episode['seed'], success=episode['success'],
                                   policy_seed=episode['policy_seed'], prefix_length=len(prefix),
                                   max_x=episode['max_x'], length=len(episode['actions'])))
            if best_episode is None or episode['max_x'] > best_episode['max_x']:
                best_episode = episode
                np.savez_compressed(args.run_dir / 'best_collected_episode.npz', **episode)
                path = progress_dir / f'collect_{index:04d}_x{episode["max_x"]:05d}.mp4'
                replay_episode(config, episode, path)
                record_video(path, phase='collection', episode=index, max_x=episode['max_x'], success=episode['success'])
            if episode['success']:
                np.savez_compressed(demonstrations / f'success_{len(successes):03d}.npz', **episode)
                successes.append(episode)
                replay_episode(config, episode, demonstrations / f'success_{len(successes)-1:03d}.mp4')
            if episode['success'] or (index + 1) % 10 == 0:
                print(f'COLLECT episodes={index+1} successes={len(successes)} x={episode["max_x"]}', flush=True)
            write_json(args.run_dir / 'collection.json', collection)
            if len(successes) >= args.successes:
                break
    observations, actions = combine_successes(successes)
    write_json(args.run_dir / 'dataset.json', dict(successful_episodes=len(successes), transitions=len(actions),
               collection_seconds=time.perf_counter()-start))
    # 采集使用独立种子序列；优化的打乱顺序从本次固定种子重新开始。
    model.set_random_seed(config.seed)
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = behavior_clone_epoch(model, observations, actions, batch_size=args.batch_size)
        if epoch == 1 or epoch % args.eval_every == 0:
            result = evaluate_policy(model, config, episodes=1)
            history.append(dict(result, epoch=epoch, cloning_loss=loss))
            write_json(args.run_dir / 'evaluations.json', history)
            score = (result['success_rate'], result['mean_max_x'], result['mean_reward'])
            if score > best_score:
                best_score = score
                model.save(args.run_dir / 'best_model')
                write_json(args.run_dir / 'best_model.json', dict(result, epoch=epoch))
                path = progress_dir / f'clone_epoch{epoch:04d}_x{int(result["mean_max_x"]):05d}.mp4'
                evaluate_policy(model, config, episodes=1, video_path=path)
                record_video(path, phase='cloning', epoch=epoch, max_x=result['mean_max_x'], success=result['success_rate'] == 1)
            print(f'CLONE epoch={epoch} loss={loss:.4f} x={result["mean_max_x"]:.0f} success={result["success_rate"]:.0%}', flush=True)
            if result['success_rate'] == 1.0:
                break
    model.save(args.run_dir / 'last_model')
    best = PPO.load(args.run_dir / 'best_model.zip', device=args.device)
    accepted = evaluate_policy(best, config, episodes=5, video_path=args.run_dir / 'accepted.mp4')
    write_json(args.run_dir / 'accepted.json', accepted)
    best.set_random_seed(config.seed + 10000)
    stochastic = evaluate_policy(best, config, episodes=10, deterministic=False,
                                 video_path=args.run_dir / 'accepted-stochastic.mp4')
    write_json(args.run_dir / 'accepted-stochastic.json', stochastic)
    write_json(args.run_dir / 'summary.json', dict(method='successful_episode_behavior_cloning',
               before=before, after=accepted, stochastic=stochastic, successful_demonstrations=len(successes),
               transitions=len(actions), epochs=epoch, wall_seconds=time.perf_counter()-start))
    print(f'DONE deterministic={accepted["success_rate"]:.0%} stochastic={stochastic["success_rate"]:.0%}', flush=True)


if __name__ == '__main__':
    main()
