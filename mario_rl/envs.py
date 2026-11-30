"""训练/评估共用的环境工厂；每一层只做一件事。

原始RGB -> 动作重复 -> 灰度缩放 -> 最近四张画面(CHW, uint8)。
归一化交给SB3的CnnPolicy，避免重复除255。
"""
from collections import deque
from dataclasses import replace
from functools import partial
import json
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np

from .config import TrainConfig


def action_set(name):
    """返回动作组合列表；right_left在RIGHT_ONLY末尾追加纯左动作，前5个编号不变。

    追加动作时保持旧编号顺序，权重迁移才能按行复制动作头。
    """
    from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, RIGHT_ONLY, COMPLEX_MOVEMENT
    sets = {'simple': SIMPLE_MOVEMENT, 'right': RIGHT_ONLY, 'complex': COMPLEX_MOVEMENT}
    if name == 'right_left':
        return list(RIGHT_ONLY) + [['left']]
    return sets[name]


class MarioObservation(gym.Wrapper):
    """把原始RGB变成策略输入，并统一距离统计、成功/失败与截断语义。

    默认输入仅为frame_stack张画面；info中的位置/死亡类型不拼入图像。
    include_previous_action开启时才增加one-hot平面，主线目前没有开启。
    """
    def __init__(self, env, *, frame_skip, frame_stack, image_size,
                 max_episode_steps, stuck_steps, frame_skip_jitter=0, randomization_version=2,
                 include_previous_action=False,max_pool_frames=False):
        super().__init__(env)
        self.frame_skip, self.frame_stack = frame_skip, frame_stack
        self.image_size = image_size
        self.frame_skip_jitter = frame_skip_jitter
        self.randomization_rng = None
        self.randomization_version = randomization_version
        self.max_episode_steps, self.stuck_steps = max_episode_steps, stuck_steps
        self.frames = deque(maxlen=frame_stack)
        self.include_previous_action = include_previous_action
        self.previous_action = 0
        self.max_pool_frames = max_pool_frames
        channels = frame_stack + (self.action_space.n if include_previous_action else 0)
        self.observation_space = gym.spaces.Box(
            0, 255, (channels, image_size, image_size), dtype=np.uint8)

    def _observation(self):
        # 队列按旧→新排列，形状为(C,H,W)。归一化由SB3做，不能在这里再除255。
        pixels = np.stack(self.frames)
        if not self.include_previous_action:
            return pixels
        memory = np.zeros((self.action_space.n, self.image_size, self.image_size), np.uint8)
        memory[self.previous_action] = 255
        return np.concatenate([pixels, memory])

    def _image(self, rgb):
        # 这里只改图像表示，不做目标检测、坑识别或“何时跳”的人工判定。
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)

    def reset(self, *, seed=None, options=None):
        # 内层课程若启用，已在返回前准备好合法起点；本层统计从该起点重新计数。
        if seed is not None or self.randomization_rng is None:
            from .randomization import random_stream
            self.randomization_rng = random_stream(seed, 102, self.randomization_version)
        rgb, info = self.env.reset(seed=seed, options=options)
        self.steps = self.idle = 0
        self.max_x = int(info.get('x_pos', 40))
        self.start_x = self.max_x
        self.previous_action = 0
        self.frames.clear()
        self.frames.extend([self._image(rgb)] * self.frame_stack)
        # 初始四帧相同，因此reset后的观测暂时不含速度历史。
        return self._observation(), dict(info, start_x=self.start_x,
                                          curriculum_used=bool(info.get('curriculum_used', False)))

    def step(self, action):
        # 本层位于sticky/自动松键之内，因此收到的是实际执行动作。
        self.previous_action = int(action)
        total_reward = 0.0
        recent_frames = deque(maxlen=2)
        repeat = self.frame_skip
        # repeat以原始模拟器帧计，不是“重复调用外部策略repeat次”。
        if self.frame_skip_jitter:
            repeat += int(self.randomization_rng.integers(-self.frame_skip_jitter, self.frame_skip_jitter + 1))
        for _ in range(repeat):
            rgb, reward, terminated, truncated, info = self.env.step(int(action))
            if self.max_pool_frames:
                # screen可能复用底层内存，保存副本才能正确合并本次最后两帧。
                recent_frames.append(rgb.copy())
            total_reward += float(reward)
            # 单关任务以flag_get作为成功；不允许通关后再执行剩余动作。
            if info.get('flag_get', False):
                terminated = True
            if terminated or truncated:
                break
        self.steps += 1
        if self.max_pool_frames and len(recent_frames)==2:
            rgb=np.maximum(recent_frames[0],recent_frames[1])
        x_pos = int(info.get('x_pos', self.max_x))
        if x_pos > self.max_x:
            # idle按“有没有刷新本回合最远x”计；回退/原地跳也会累计idle。
            self.max_x, self.idle = x_pos, 0
        else:
            self.idle += 1
        info = dict(info)
        info['max_x'] = self.max_x
        info['start_x'] = self.start_x
        info['curriculum_used'] = bool(info.get('curriculum_used', False))
        info['failure_type'] = None
        info['is_success'] = bool(info.get('flag_get', False))
        if terminated:
            # surface_death只是排除落坑/计时耗尽后的代理标签，不精确等于撞怪。
            info['termination_reason'] = 'success' if info['is_success'] else 'game_over'
            if not info['is_success']:
                info['failure_type'] = ('timeout' if info.get('time') == 0 else
                                        'pit' if info.get('y_viewport', 1) > 1 else 'surface_death')
        elif truncated:
            info['termination_reason'] = 'environment_limit'
        elif self.idle >= self.stuck_steps:
            # 这是人为截断，不是游戏自然死亡；SB3会按TimeLimit语义bootstrap。
            truncated = True
            info['termination_reason'] = 'stuck'
        elif self.steps >= self.max_episode_steps:
            truncated = True
            info['termination_reason'] = 'time_limit'
        if truncated and not terminated:
            info['failure_type'] = info['termination_reason']
        self.frames.append(self._image(rgb))
        return self._observation(), total_reward, terminated, truncated, info


class JumpRelease(gym.Wrapper):
    """限制连续按A的时长，释放一决策后允许再次起跳；不读取地形或坐标。"""
    def __init__(self, env, actions, *, max_hold_steps):
        super().__init__(env)
        self.max_hold_steps = max_hold_steps
        buttons = [frozenset(a) - {'NOOP'} for a in actions]
        # 对每个含A动作，找出删除A后的同编号语义组合；要求动作集合含该释放动作。
        self.jump_actions = {i for i, a in enumerate(buttons) if 'A' in a}
        self.release_actions = {i: buttons.index(buttons[i] - {'A'}) for i in self.jump_actions}
        self.held_steps = 0

    def reset(self, *, seed=None, options=None):
        self.held_steps = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        requested = int(action)
        # 达到连续按住上限后只释放一次A，不改变方向/B；自然松A同样清零计数。
        released = requested in self.jump_actions and self.held_steps >= self.max_hold_steps
        effective = self.release_actions[requested] if released else requested
        self.held_steps = self.held_steps + 1 if effective in self.jump_actions else 0
        obs, reward, terminated, truncated, info = self.env.step(effective)
        return obs, reward, terminated, truncated, dict(
            info, requested_action=requested, effective_action=effective, jump_released=released)


class ProgressReward(gym.Wrapper):
    """用可解释的小尺度奖励替换原生奖励；回退后再前进不重复付奖励。"""
    def __init__(self, env, config):
        super().__init__(env)
        self.config = config

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.best_x = int(info.get('x_pos', 40))
        # 若从课程中途开始，基线必须是实际起点，不能把准备过程的距离计入奖励。
        self.raw_return = 0.0
        self.stall_steps = 0
        # 后退奖励只适用于“死角卡死(stuck)”的失败课程回合：那是唯一需要向左退出的上下文。
        # 撞敌等失败轨迹不能教后退，否则会学会在敌人前一路往回跑。
        self.retreat_enabled = (bool(info.get('curriculum_source_failure', False))
                                and info.get('curriculum_failure_type') == 'stuck')
        self.retreat_x = self.best_x
        self.retreat_budget = self.config.retreat_reward_max_pixels
        return obs, info

    def step(self, action):
        obs, raw_reward, terminated, truncated, info = self.env.step(action)
        self.raw_return += float(raw_reward)
        new_x = max(self.best_x, int(info.get('max_x', info.get('x_pos', self.best_x))))
        progress = (new_x - self.best_x) * self.config.progress_reward_weight
        # 只给新最远距离付奖励，防止后退后再走同一段路反复刷进度。
        self.stall_steps = 0 if new_x > self.best_x else self.stall_steps + 1
        self.best_x = new_x
        # 死角自救：失败课程回合中刷新本回合最小x（向左退出）也计入奖励，
        # 否则“往左”没有任何即时收益，策略不可能发现需要连续按十几次左键。
        retreat = 0.0
        x = int(info.get('x_pos', self.retreat_x))
        if self.retreat_enabled and self.retreat_budget > 0 and x < self.retreat_x:
            pixels = min(self.retreat_x - x, self.retreat_budget)
            retreat = pixels * self.config.retreat_reward_weight
            self.retreat_budget -= pixels
            self.retreat_x = x
        elif x < self.retreat_x:
            self.retreat_x = x
        success = bool(info.get('is_success', False))
        event = self.config.success_bonus if success else -self.config.death_penalty if terminated else 0.0
        if truncated and info.get('termination_reason') == 'stuck':
            # 失败课程回合的停滞截断是练习结束，不是真实卡关；扣分会盖住后退奖励。
            if not (self.config.suppress_curriculum_stuck_penalty
                    and info.get('curriculum_source_failure')):
                event -= self.config.stuck_penalty
        stall = -self.config.stall_penalty_max * min(
            1.0, max(0, self.stall_steps - self.config.stall_grace_steps) / self.config.stall_ramp_steps)
        # 成功时不附加停滞扣分；新进度自然清零计数。
        if success:
            stall = 0.0
        reward = progress - self.config.step_penalty + event + stall + retreat
        # 注意：只有make_env的reward_mode='progress'分支才使用本公式。
        # 当前主线native不安装本包装器，death_penalty等自定义参数不会生效。
        info = dict(info, raw_reward=float(raw_reward), raw_episode_reward=self.raw_return,
                    reward_progress=progress, reward_event=event,
                    reward_stall=stall, reward_retreat=retreat, stall_steps=self.stall_steps)
        return obs, reward, terminated, truncated, info


class ProgressRecorder(gym.Wrapper):
    """缓存当前局的JPEG，刷新纪录后导出；关闭时补存未完成纪录。"""
    def __init__(self, env, directory, *, rank, fps):
        super().__init__(env)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rank, self.fps = rank, fps
        self.best_x, self.episode = 0, 0
        self.best_curriculum_progress = 0
        self.frames = []
        self.latest_info = {}
        self.closed = False

    def _capture(self):
        # 录像取原始RGB而非84×84灰度图；JPEG缓存减小多worker的内存占用。
        rgb = self.env.render()
        ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                 [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError('无法缓存训练录像帧')
        self.frames.append(jpeg.tobytes())

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.episode += 1
        # 这是每worker自己的局序号和纪录，不等于所有worker合计的全局局数。
        self.start_x = int(info.get('start_x', info.get('x_pos', 40)))
        self.curriculum_used = bool(info.get('curriculum_used', False))
        if not self.curriculum_used:
            self.best_x = max(self.best_x, self.start_x)
        self.frames = []
        self.latest_info = dict(info)
        self._capture()
        return obs, info

    def _save_record(self, *, partial=False):
        # 正常起点按绝对max_x比较；课程起点按起点后的新进度比较，两者分开。
        if not self.frames:
            return None
        import imageio.v2 as imageio
        info = self.latest_info
        x = int(info.get('max_x', info.get('x_pos', 40)))
        progress = x - self.start_x
        improved = progress > self.best_curriculum_progress if self.curriculum_used else x > self.best_x
        if not improved:
            return None
        suffix = '_partial' if partial else ''
        path = self.directory / f'worker{self.rank}_episode{self.episode:06d}_x{x:05d}{suffix}.mp4'
        with imageio.get_writer(str(path), fps=self.fps, codec='libx264', macro_block_size=1) as writer:
            for jpeg in self.frames:
                frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                writer.append_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if self.curriculum_used:
            self.best_curriculum_progress = progress
        else:
            self.best_x = x
        record = {'path': str(path), 'worker': self.rank, 'episode': self.episode,
                  'max_x': x, 'success': bool(info.get('is_success', False)),
                  'reason': 'training_end' if partial else info.get('termination_reason'),
                  'frames': len(self.frames), 'partial': partial,
                  'curriculum_used': self.curriculum_used, 'start_x': self.start_x,
                  'progress_from_start': progress}
        if partial:
            import json
            path.with_suffix('.json').write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                 encoding='utf-8')
        return record

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.latest_info = dict(info)
        self._capture()
        if terminated or truncated:
            record = self._save_record()
            if record:
                info = dict(info, progress_recording=record)
            self.frames = []
        return obs, reward, terminated, truncated, info

    def close(self):
        # close可重复调用；首次reset之前关闭时也不会访问不存在的图像缓存。
        if self.closed:
            return
        self.closed = True
        try:
            self._save_record(partial=True)
            self.frames = []
        finally:
            self.env.close()


def make_env(config: TrainConfig, *, rank=0, log_dir=None, render_mode=None):
    """从内到外组装包装器；评估不给log_dir，因此不加载训练课程或纪录录像。

    读本函数的if分支就能判断某个实验机制是否实际生效。奖励参数存在于
    config并不表示该包装器已安装；环境时序扰动则训练/评估都可能启用。
    """
    # 延迟导入，单元测试包装器不必启动模拟器。
    import gym_super_mario_bros  # noqa: F401: 注册环境
    from nes_py.wrappers import JoypadSpace
    from stable_baselines3.common.monitor import Monitor

    actions = action_set(config.actions)
    recording = config.record_progress and log_dir is not None
    env = gym.make(config.env_id, render_mode='rgb_array' if recording else render_mode)
    env = JoypadSpace(env, actions)
    if log_dir is not None and config.curriculum_probability:
        # 准备前缀的奖励和步数在内层丢弃，外层reward.reset才设置新基线。
        from .randomization import CurriculumReset, load_curriculum
        env = CurriculumReset(env, load_curriculum(config), probability=config.curriculum_probability,
                              frame_skip=config.frame_skip, wait_frames=config.curriculum_wait_frames,
                              randomization_version=config.randomization_version,
                              failure_backtrack_min=config.curriculum_failure_backtrack_min,
                              failure_backtrack_max=config.curriculum_failure_backtrack_max)
    env = MarioObservation(env, frame_skip=config.frame_skip, frame_stack=config.frame_stack,
                           image_size=config.image_size, max_episode_steps=config.max_episode_steps,
                           stuck_steps=config.stuck_steps, frame_skip_jitter=config.frame_skip_jitter,
                           randomization_version=config.randomization_version,
                           include_previous_action=config.include_previous_action,
                           max_pool_frames=config.max_pool_frames)
    if config.jump_hold_steps:
        env = JumpRelease(env, actions, max_hold_steps=config.jump_hold_steps)
    if config.sticky_action_probability:
        from .randomization import StickyActions
        env = StickyActions(env, probability=config.sticky_action_probability,
                            randomization_version=config.randomization_version)
    if config.reward_mode == 'progress':
        env = ProgressReward(env, config)
    # native分支不做自定义奖励替换：使用已安装模拟器给出的原始帧奖励之和。
    if recording:
        env = ProgressRecorder(env, log_dir.parent / 'progress_videos', rank=rank,
                               fps=60 / config.frame_skip)
    filename = str(log_dir / f'env_{rank}') if log_dir else None
    return Monitor(env, filename, info_keywords=('is_success', 'max_x', 'start_x', 'curriculum_used', 'failure_type'))


def _make_worker_env(config, *, rank, log_dir):
    import signal
    # 控制台Ctrl+C只由主进程处理，随后正常发送close以补存录像。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    return make_env(config, rank=rank, log_dir=log_dir)


def worker_levels(config):
    """按worker轮换训练关卡；env_id仍只用于周期评估/验收。"""
    levels = list(config.train_levels) if config.train_levels else [config.env_id]
    return [levels[i % len(levels)] for i in range(config.n_envs)]


def make_vector_env(config, log_dir):
    """每份环境独立reset/step；主进程统一收集动作与观测，再交给SB3缓冲区。

    train_levels非空时，每个worker固定一个训练关卡并轮换覆盖；这样同一批
    rollout同时包含多个关卡，策略学到的是跨关卡的通行规则，而不只是单关路线。
    """
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    factory = make_env if config.n_envs == 1 else _make_worker_env
    levels = worker_levels(config)
    factories = []
    for rank, level in enumerate(levels):
        worker_config = config if level == config.env_id else replace(config, env_id=level)
        factories.append(partial(factory, worker_config, rank=rank, log_dir=log_dir))
    if config.train_levels:
        (log_dir / 'worker_levels.json').write_text(
            json.dumps({str(rank): level for rank, level in enumerate(levels)},
                       ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'WORKER_LEVELS {list(enumerate(levels))}', flush=True)
    env = (DummyVecEnv(factories) if config.n_envs == 1
           else SubprocVecEnv(factories, start_method='spawn'))
    env.seed(config.seed)
    return env
