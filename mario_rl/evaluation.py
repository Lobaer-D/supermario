"""独立评估：完整走完每个回合，记录结果；可选导出第一回合录像。"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .envs import action_set, make_env
from .rendering import FrameViewer


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def evaluate_policy(model, config, *, episodes=None, video_path=None, render=False,
                    deterministic=True, seed_offset=10000, policy_seed_offset=None):
    """独立完整回合评估，不更新网络，也不向训练rollout写入数据。

    model=None：均匀随机动作基线；deterministic=False：按学习到的概率采样。
    环境种子=配置seed+seed_offset+局序号；策略种子只有传policy_seed_offset才逐局重设。
    video_path只录第1局，统计覆盖所有完整回合；窗口中断的未完成局单独返回。
    """
    count = episodes or config.eval_episodes
    env = make_env(config, render_mode='rgb_array' if render or video_path else None)
    # 不传log_dir：即使config包含课程目录，评估也不会执行动作前缀。
    records = []
    writer = None
    viewer = None
    stopped = False
    partial_episode = None
    try:
        if render:
            viewer = FrameViewer(fps=60 / config.frame_skip)
        if video_path:
            import imageio.v2 as imageio
            Path(video_path).parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(video_path), fps=60 / config.frame_skip,
                                        codec='libx264', macro_block_size=1)
        for episode in range(count):
            seed = config.seed + seed_offset + episode
            if policy_seed_offset is not None:
                # 可重现采样；不传此参数时随机数流延续，各局长度会影响后续采样序列。
                import torch
                torch.manual_seed(seed + policy_seed_offset)
            obs, reset_info = env.reset(seed=seed)
            env.action_space.seed(seed)
            reward_sum = 0.0
            if viewer and not viewer.show(env.render()):
                stopped = True
                break
            if writer and episode == 0:
                writer.append_data(env.render())
            for step in range(config.max_episode_steps):
                # 模型只收到obs。info里的x/死亡类型仅用于记录，不输入predict。
                action = env.action_space.sample() if model is None else int(
                    np.asarray(model.predict(obs, deterministic=deterministic)[0]).item())
                obs, reward, terminated, truncated, info = env.step(action)
                reward_sum += reward
                if viewer and not viewer.show(env.render()):
                    stopped = True
                if writer and episode == 0:
                    writer.append_data(env.render())
                if terminated or truncated or stopped:
                    break
            record = {'seed': seed, 'reward': round(reward_sum, 3),
                      'length': step + 1, 'max_x': int(info['max_x']),
                      'success': bool(info['is_success']),
                      'reason': info.get('termination_reason', 'time_limit')}
            record.update(start_x=int(reset_info.get('x_pos', 40)), failure_type=info.get('failure_type'))
            if policy_seed_offset is not None:
                record['policy_seed'] = seed + policy_seed_offset
            if 'raw_episode_reward' in info:
                record['raw_reward'] = float(info['raw_episode_reward'])
            if stopped and not (terminated or truncated):
                # 用户关窗不是通关或自然失败；不把半局混进成功率分母。
                partial_episode = dict(record, reason='viewer_closed')
            else:
                records.append(record)
            if stopped:
                break
        result = {'episodes': records,
                  'success_rate': float(np.mean([r['success'] for r in records])) if records else 0.0,
                  'mean_reward': float(np.mean([r['reward'] for r in records])) if records else 0.0,
                  'mean_max_x': float(np.mean([r['max_x'] for r in records])) if records else 0.0,
                  'mean_length': float(np.mean([r['length'] for r in records])) if records else 0.0,
                  'deterministic': bool(model is not None and deterministic),
                  'stopped_by_user': stopped}
        result['failures_by_type'] = dict(Counter(r['failure_type'] for r in records if r['failure_type']))
        if partial_episode is not None:
            result['partial_episode'] = partial_episode
        return result
    finally:
        if writer is not None:
            writer.close()
        if viewer is not None:
            viewer.close()
        env.close()


def ensure_resume_compatible(old_config, new_config):
    """保持输入、动作编号、奖励和控制语义；允许学习率等PPO参数另行覆盖。"""
    if old_config.environment_signature() != new_config.environment_signature():
        raise ValueError('续训的环境、动作集或预处理与原运行不一致；请使用原config.json')


def ensure_initialization_compatible(old_config, new_config):
    """允许换同游戏关卡、控制/奖励变化、追加历史通道或末尾追加动作。

    关卡ID本身不改变输入/动作空间（由frame_stack、image_size、actions等决定），
    因此1-1权重可以初始化1-2训练；但不允许删去已学习输入或改变编号含义。
    """
    if old_config.include_previous_action and not new_config.include_previous_action:
        raise ValueError('不能在权重迁移时删除已学习的动作历史通道')
    for name in ('frame_skip', 'frame_stack', 'image_size', 'cnn_architecture', 'max_pool_frames'):
        if getattr(old_config, name) != getattr(new_config, name):
            raise ValueError(f'权重初始化的{name}不一致；请从头训练')
    # v0/v1等版本后缀可能改变模拟器语义；换关卡时版本必须一致。
    if old_config.env_id.rsplit('-', 1)[-1] != new_config.env_id.rsplit('-', 1)[-1]:
        raise ValueError('权重迁移只能在相同版本的不同关卡间进行')
    # 追加动作必须保持旧编号是前缀，initialize_from_checkpoint才能按行复制动作头。
    old_actions = [tuple(action) for action in action_set(old_config.actions)]
    new_actions = [tuple(action) for action in action_set(new_config.actions)]
    if new_actions[:len(old_actions)] != old_actions:
        raise ValueError('权重迁移只能在动作列表末尾追加动作；旧动作编号必须保持前缀一致')
