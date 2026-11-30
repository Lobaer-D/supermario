"""PPO训练的调度入口，不在这里重新实现PPO损失。

当前主线：python -m mario_rl.train --config configs/jusway-inspired.json。
本文件负责配置/环境/模型的装配、评估与保存；真正的rollout、GAE、
反向传播在stable_baselines3.PPO内。注释阅读入口：docs/CODE_GUIDE.md。
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import importlib.metadata
import multiprocessing
from pathlib import Path
import time
import json
import signal
from functools import partial

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .config import TrainConfig
from .envs import make_vector_env
from .evaluation import ensure_resume_compatible, ensure_initialization_compatible, evaluate_policy, write_json


def save_with_retry(model, path, *, attempts=6):
    """Windows上模型文件可能被杀毒/索引短暂占用；重试而不是终止训练。

    只重试文件系统错误；网络/代码错误仍应暴露。返回是否成功保存。
    """
    for attempt in range(attempts):
        try:
            model.save(path)
            return True
        except OSError as error:
            if attempt + 1 == attempts:
                print(f'SAVE_FAILED path={path} error={error}', flush=True)
                return False
            delay = 0.5 * (2 ** attempt)
            print(f'SAVE_RETRY path={path} attempt={attempt + 1} error={error}', flush=True)
            time.sleep(delay)
    return False


class EvaluationCallback(BaseCallback):
    """在SB3采样循环中接收info，保存录像索引、成功权重及阶段评估。

    _on_step每完成一次向量step调用一次，而num_timesteps增加n_envs。
    它不是每次梯度更新调用；评估中的临时环境也不会向训练缓冲区写数据。
    """
    def __init__(self, config, run_dir):
        super().__init__()
        self.config, self.run_dir = config, run_dir
        self.next_evaluation = config.eval_every
        self.best_score = None
        self.history = []
        self.best_progress_x = 0
        self.stop_requested = False
        self.training_success_count = 0
        self.value_warmup_done = True

    def request_stop(self, _signum, _frame):
        # 不在管道recv中抛KeyboardInterrupt，先让当前vector step收齐结果。
        self.stop_requested = True

    def _on_training_start(self):
        # 续训保留累计计数，下一次评估按“本段再采eval_every步”安排。
        self.next_evaluation = self.num_timesteps + self.config.eval_every
        # 价值预热：冻结策略/特征，仅训练价值分支，避免随机价值头破坏迁移来的策略。
        self.value_warmup_done = (self.config.value_warmup_steps <= 0
                                  or self.num_timesteps >= self.config.value_warmup_steps)
        if not self.value_warmup_done:
            set_value_only_training(self.model.policy, True)
            print(f'VALUE_WARMUP_START until={self.config.value_warmup_steps}', flush=True)

    def _on_step(self):
        if not self.value_warmup_done and self.num_timesteps >= self.config.value_warmup_steps:
            set_value_only_training(self.model.policy, False)
            self.value_warmup_done = True
            print(f'VALUE_WARMUP_DONE steps={self.num_timesteps}', flush=True)
        return self._step_impl()

    def _on_rollout_start(self):
        # 熵系数随“累计步数/本次learn的总目标”线性退火；resume时总目标包含历史步数。
        if self.config.ent_coef_final is None:
            return
        total = int(getattr(self.model, '_total_timesteps', 0) or 0)
        progress = self.num_timesteps / total if total else 0.0
        self.model.ent_coef = entropy_coefficient(
            progress, initial=self.config.ent_coef, final=self.config.ent_coef_final)
        self.logger.record('train/ent_coef', float(self.model.ent_coef))

    def record_progress(self, record):
        record = dict(record, timesteps=self.num_timesteps,
                      global_record=not record.get('curriculum_used', False)
                      and record['max_x'] > self.best_progress_x)
        if not record.get('curriculum_used', False):
            self.best_progress_x = max(self.best_progress_x, record['max_x'])
        with (self.run_dir / 'progress_videos.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')

    def _step_impl(self):
        # 1) infos里每个元素对应一个worker刚完成的step；成功标记来自游戏flag。
        full_successes=[]
        for worker,info in enumerate(self.locals.get('infos', [])):
            record = info.get('progress_recording')
            if record:
                self.record_progress(record)
            if info.get('is_success',False) and not info.get('curriculum_used',False):
                full_successes.append(dict(worker=worker,max_x=int(info.get('max_x',0)),
                                           start_x=int(info.get('start_x',40))))
        if full_successes:
            # 回调位于采样后、优化前，保存执行出成功动作的策略，不依赖贪心评估是否成功。
            # Windows文件锁由重试处理；仍保持每次成功更新latest的语义。
            save_with_retry(self.model, self.run_dir / 'training_success_latest')
            # first只保存本运行目录的首次事件，latest会覆盖；它们不等于评估best。
            if self.training_success_count == 0:
                save_with_retry(self.model, self.run_dir / 'training_success_first')
            self.training_success_count+=len(full_successes)
            event=dict(timesteps=int(self.num_timesteps),success_count=self.training_success_count,
                       episodes=full_successes)
            with (self.run_dir/'training_successes.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(event,ensure_ascii=False)+'\n')
            print(f'TRAIN_SUCCESS steps={self.num_timesteps} count={self.training_success_count}',flush=True)
            if self.config.validate_success_snapshots:
                # 同一权重上采样能通关，贪心不一定能；立即复验，命中即保留并停训。
                check = evaluate_policy(self.model, self.config, episodes=1)
                record = dict(check, timesteps=int(self.num_timesteps))
                with (self.run_dir/'success_validations.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n')
                if check['success_rate'] == 1.0:
                    if save_with_retry(self.model, self.run_dir / 'deterministic_pass'):
                        write_json(self.run_dir / 'deterministic_pass.json', record)
                        print(f"DETERMINISTIC_PASS steps={self.num_timesteps} "
                              f"x={check['mean_max_x']:.0f} length={check['mean_length']:.0f}",
                              flush=True)
                        self.stop_requested = True
                        return False
        if self.stop_requested or (self.run_dir / 'STOP').exists():
            # 2) 返回False通知SB3停止采样；main仍会保存模型、最终评估和关闭环境。
            self.stop_requested = True
            return False
        if self.num_timesteps < self.next_evaluation:
            return True
        self.next_evaluation += self.config.eval_every
        # 3) 默认deterministic=True，即取概率最大的动作；不是“执行固定动作脚本”。
        result = evaluate_policy(self.model, self.config,
                                 video_path=self.run_dir / f'eval_{self.num_timesteps}_deterministic.mp4')
        if self.config.eval_stochastic_episodes:
            # 评估采样不能改变训练时的随机数状态。
            devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(self.config.seed + 10000)
                result['stochastic'] = evaluate_policy(
                    self.model, self.config, episodes=self.config.eval_stochastic_episodes,
                    deterministic=False,
                    video_path=self.run_dir / f'eval_{self.num_timesteps}_stochastic.mp4')
        result['timesteps'] = self.num_timesteps
        self.history.append(result)
        write_json(self.run_dir / 'evaluations.json', self.history)
        save_with_retry(self.model, self.run_dir / f'checkpoint_{self.num_timesteps}')
        # 优先成功率，其次前进距离，最后回报；避免只选刷分策略。
        score = (result['success_rate'], result['mean_max_x'], result['mean_reward'])
        # Python元组按顺序比较：采样评估结果虽另存，却没有参与best_model选择。
        if self.best_score is None or score > self.best_score:
            # 保存失败时不更新best_score，下次评估会重试同一候选。
            if save_with_retry(self.model, self.run_dir / 'best_model'):
                self.best_score = score
                write_json(self.run_dir / 'best_model.json', result)
        for key in ('success_rate', 'mean_max_x', 'mean_reward'):
            self.logger.record(f'eval/{key}', result[key])
        print(f"EVAL steps={self.num_timesteps} success={result['success_rate']:.0%} "
              f"x={result['mean_max_x']:.1f} reward={result['mean_reward']:.1f}", flush=True)
        return not (self.config.stop_on_success and result['success_rate'] == 1.0)


def ppo_parameters(config):
    """把本项目配置转成SB3构造参数；只有在此映射的字段才会影响PPO本身。"""
    params = {key: getattr(config, key) for key in (
        'n_steps', 'batch_size', 'n_epochs', 'learning_rate', 'gamma',
        'gae_lambda', 'ent_coef', 'clip_range', 'seed', 'target_kl','vf_coef','max_grad_norm')}
    if config.lr_final_fraction != 1.0:
        params['learning_rate'] = partial(linear_learning_rate, initial=config.learning_rate,
                                           final_fraction=config.lr_final_fraction)
    if config.cnn_architecture == 'context':
        from .policies import ContextCNN
        params['policy_kwargs']=dict(features_extractor_class=ContextCNN,
                                    features_extractor_kwargs=dict(image_channels=config.frame_stack),
                                    net_arch=dict(pi=[128],vf=[128]))
    return params


def linear_learning_rate(progress_remaining, *, initial, final_fraction):
    # SB3会采满rollout，最后一轮可能超出小预算，传入负剩余比例。
    progress_remaining = min(1.0, max(0.0, progress_remaining))
    return initial * (final_fraction + (1 - final_fraction) * progress_remaining)


def entropy_coefficient(progress, *, initial, final):
    """按训练进度从 initial 线性退火到 final；progress=0开始、=1结束。"""
    progress = min(1.0, max(0.0, progress))
    return initial + (final - initial) * progress


def _value_branch_parameters(policy):
    """返回价值分支参数；CNN策略中它是mlp_extractor.value_net与最终value_net。"""
    modules = [getattr(policy, 'value_net', None)]
    extractor = getattr(policy, 'mlp_extractor', None)
    if extractor is not None:
        modules.append(getattr(extractor, 'value_net', None))
    return [parameter for module in modules if module is not None
            for parameter in module.parameters()]


def set_value_only_training(policy, value_only):
    """冻结除价值分支外的全部参数；解冻时恢复整网训练。"""
    for parameter in policy.parameters():
        parameter.requires_grad = not value_only
    if value_only:
        for parameter in _value_branch_parameters(policy):
            parameter.requires_grad = True


def expand_action_head(weights, target, *, old_count, new_count, new_logit=-10.0):
    """把动作头扩展到新动作数：旧动作逐行保留，新动作权重0、偏置new_logit。

    new_logit默认-10，迁移瞬间贪心动作与原策略一致，但新动作几乎不会被采样；
    需要新动作参与探索时应传入约-1~0，必要时由配置new_action_logit控制。
    """
    for suffix in ('weight', 'bias'):
        name = f'action_net.{suffix}'
        source, destination = weights[name], target[name]
        if source.shape == destination.shape:
            continue
        if (source.shape[0] != old_count or destination.shape[0] != new_count
                or source.shape[1:] != destination.shape[1:]):
            raise ValueError(f'{name} 形状无法按动作数扩展: {tuple(source.shape)} -> {tuple(destination.shape)}')
        expanded = torch.zeros_like(destination)
        expanded[:old_count] = source
        if suffix == 'bias':
            expanded[old_count:] = new_logit
        weights[name] = expanded


def apply_action_logit_biases(action_bias, biases):
    """init-from后给动作头偏置加探索偏移；长度必须等于动作数。"""
    if biases is None:
        return
    if len(biases) != action_bias.numel():
        raise ValueError('action_logit_biases长度必须等于动作数')
    with torch.no_grad():
        action_bias.add_(torch.as_tensor(biases, dtype=action_bias.dtype,
                                         device=action_bias.device))


def initialize_from_checkpoint(model, checkpoint, *, seed, new_action_logit=-10.0,
                               action_logit_biases=None):
    """只复制策略/价值网络参数，不复制旧优化器和num_timesteps。

    追加上一动作通道时扩展首层卷积；追加动作时扩展动作头（旧动作行不动）。
    其余层严格加载。调用前由ensure_initialization_compatible检查兼容性。
    """
    previous = PPO.load(checkpoint, device=model.device)
    weights = previous.policy.state_dict()
    old_shape, new_shape = previous.observation_space.shape, model.observation_space.shape
    expanding = (len(old_shape) == 3 and len(new_shape) == 3
                 and new_shape == (old_shape[0] + model.action_space.n, *old_shape[1:]))
    for name, target in model.policy.state_dict().items():
        if weights[name].shape != target.shape and expanding and name.endswith('cnn.0.weight'):
            expanded = torch.zeros_like(target)
            expanded[:, :old_shape[0]] = weights[name]
            weights[name] = expanded
    old_actions, new_actions = previous.action_space.n, model.action_space.n
    if new_actions < old_actions:
        raise ValueError(f'不能减少动作数: {old_actions} -> {new_actions}')
    if new_actions > old_actions:
        expand_action_head(weights, model.policy.state_dict(),
                           old_count=old_actions, new_count=new_actions,
                           new_logit=new_action_logit)
    model.policy.load_state_dict(weights)
    # 只在训练起点设置探索先验；评估/后续训练都使用网络自己的logit。
    apply_action_logit_biases(model.policy.action_net.bias, action_logit_biases)
    del previous
    # PPO.load会恢复来源种子；只迁移权重时必须重新使用本次实验的种子。
    model.set_random_seed(seed)


def main():
    """执行顺序：解析配置→创建环境→初始化/恢复模型→基线→learn→报告→清理。"""
    parser = argparse.ArgumentParser(description='训练可配置的单关Mario PPO')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--steps', type=int, help='本次新增采样预算；会向上取整至完整rollout')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--resume', type=Path, help='同环境续训，保留优化器和计步')
    source.add_argument('--init-from', type=Path, help='只迁移兼容的网络权重，重新开始优化器和计步')
    args = parser.parse_args()
    config_path = args.config or (args.resume.parent / 'config.json' if args.resume else None)
    # JSON覆盖dataclass默认值；命令行steps/device再覆盖JSON。
    # init-from不会自动读取来源配置，改变奖励等语义时应显式传入新的--config。
    config = TrainConfig.load(config_path) if config_path else TrainConfig()
    if args.steps is not None:
        config.total_timesteps = args.steps
    if args.device:
        config.device = args.device
    config.validate()
    if args.resume:
        ensure_resume_compatible(TrainConfig.load(args.resume.parent / 'config.json'), config)
    if args.init_from:
        ensure_initialization_compatible(TrainConfig.load(args.init_from.parent / 'config.json'), config)
    if config.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('要求CUDA但GPU不可用，请先运行 python -m mario_rl.doctor')
    torch.set_num_threads(config.torch_threads)
    run_dir = args.run_dir or Path('runs') / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    run_dir.mkdir(parents=True, exist_ok=False)
    # 拒绝覆盖旧实验；保存的是解析后的完整配置，不只是JSON里显式出现的字段。
    config.save(run_dir / 'config.json')
    (run_dir / 'monitor').mkdir()
    versions = {dist.metadata['Name']: dist.version for dist in importlib.metadata.distributions()}
    write_json(run_dir / 'versions.json', versions)
    env = make_vector_env(config, run_dir / 'monitor')
    # 模拟器在CPU worker中运行；GPU负责主进程里的网络前向/反向计算。
    start = time.perf_counter()
    interrupted = False
    callback = None
    previous_sigint = None
    learn_error = None
    try:
        kwargs = ppo_parameters(config)
        kwargs.update(device=config.device, verbose=1, tensorboard_log=str(run_dir / 'tensorboard'))
        model = (PPO.load(args.resume, env=env, **kwargs) if args.resume
                 else PPO('CnnPolicy', env, **kwargs))
        if args.init_from:
            initialize_from_checkpoint(model, args.init_from, seed=config.seed,
                                       new_action_logit=config.new_action_logit,
                                       action_logit_biases=config.action_logit_biases)
        print(f'RUN_DIR={run_dir.resolve()} device={model.device}', flush=True)
        random_result = evaluate_policy(None, config)
        # 随机基线、训练前评估均从完整起点开始，不使用课程前缀。
        before = evaluate_policy(model, config, video_path=run_dir / 'initial.mp4')
        write_json(run_dir / 'baseline_random.json', random_result)
        write_json(run_dir / 'before_training.json', before)
        initial_steps = model.num_timesteps
        # resume的initial_steps可能非零；本段实际新增步数要用结束计数减它。
        callback = EvaluationCallback(config, run_dir)
        # 起点也参与最佳模型选择，避免微调退化后把更好的初始模型丢掉。
        callback.best_score = (before['success_rate'], before['mean_max_x'], before['mean_reward'])
        save_with_retry(model, run_dir / 'best_model')
        write_json(run_dir / 'best_model.json', dict(before, timesteps=initial_steps))
        previous_sigint = signal.signal(signal.SIGINT, callback.request_stop)
        training_start = time.perf_counter()
        try:
            model.learn(total_timesteps=config.total_timesteps, callback=callback,
                        reset_num_timesteps=not bool(args.resume), tb_log_name='ppo', log_interval=10)
            # learn内部反复收集n_envs*n_steps条经历，再优化最多n_epochs遍。
            # 预算正常采满rollout可能超出请求数；STOP可在向量step边界提前结束。
        except KeyboardInterrupt:
            interrupted = True
            print('Interrupted: saving current model.', flush=True)
        except Exception as error:
            # 训练中途异常也要保存当前模型和summary，避免几十万步完全丢失。
            interrupted = True
            learn_error = error
            print(f'TRAINING_ERROR {type(error).__name__}: {error}', flush=True)
        if callback.stop_requested:
            interrupted = True
            print('Stop requested: saving current model after completing the vector step.', flush=True)
        save_with_retry(model, run_dir / 'last_model')
        # 最后模型可能比阶段best差，不能把last自动当成最可靠的推理模型。
        training_seconds = time.perf_counter() - training_start
        after = evaluate_policy(model, config, video_path=run_dir / 'final.mp4')
        final_score = (after['success_rate'], after['mean_max_x'], after['mean_reward'])
        if callback.best_score is None or final_score > callback.best_score:
            if save_with_retry(model, run_dir / 'best_model'):
                callback.best_score = final_score
                write_json(run_dir / 'best_model.json', dict(after, timesteps=model.num_timesteps))
        write_json(run_dir / 'after_training.json', after)
        write_json(run_dir / 'summary.json', {
            'config': asdict(config), 'device': str(model.device),
            'gpu': torch.cuda.get_device_name(0) if model.device.type == 'cuda' else None,
            'requested_additional_steps': config.total_timesteps,
            'actual_additional_steps': model.num_timesteps - initial_steps,
            'total_model_steps': model.num_timesteps, 'interrupted': interrupted,
            'initialization_model': str(args.init_from) if args.init_from else None,
            'resume_model': str(args.resume) if args.resume else None,
            'training_seconds': training_seconds,
            'training_fps_including_evaluation': (model.num_timesteps - initial_steps) / training_seconds,
            'wall_seconds': time.perf_counter() - start,
            'error': None if learn_error is None else f'{type(learn_error).__name__}: {learn_error}',
            'random': random_result, 'before': before, 'after': after})
        from .report import plot_run
        plot_run(run_dir)
        print(f"DONE success={after['success_rate']:.0%} mean_x={after['mean_max_x']:.1f} "
              f"report={run_dir / 'summary.json'}", flush=True)
        if learn_error is not None:
            # summary/last_model已落盘后再暴露异常，便于根据失败原因继续。
            raise learn_error
    finally:
        # 即使训练抛异常也尽量释放worker/编码器；正常close会补存未完成纪录录像。
        try:
            env.close()
            if callback is not None:
                for metadata in sorted((run_dir / 'progress_videos').glob('*partial.json')):
                    callback.record_progress(json.loads(metadata.read_text(encoding='utf-8')))
        finally:
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
