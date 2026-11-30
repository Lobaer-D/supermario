"""所有实验参数集中在这里；JSON 文件只需要覆盖想改变的默认值。"""
from dataclasses import asdict, dataclass, fields
import json
import re
import math
from pathlib import Path


@dataclass
class TrainConfig:
    """全部实验字段的默认值；不等于当前主线JSON的值。

    修改默认值不会追溯修改已经保存的runs/*/config.json。
    字段分三类：环境语义、PPO超参数、调度/记录；生效位置见CODE_GUIDE参数表。
    """
    # 输入/动作与回合边界。位置只用于奖励/指标，不自动成为网络特征。
    # env_id是周期评估/验收关卡；train_levels非空时训练worker按关卡轮换。
    env_id: str = 'SuperMarioBros-1-1-v0'
    train_levels: list[str] | None = None
    actions: str = 'simple'
    frame_skip: int = 4
    frame_stack: int = 4
    image_size: int = 84
    max_episode_steps: int = 4500  # 跳帧后的决策步
    stuck_steps: int = 300         # 最远x坐标不增加的决策步
    seed: int = 42
    # PPO采样与优化。单轮样本数=n_envs*n_steps；n_epochs不是游戏回合数。
    n_envs: int = 4
    n_steps: int = 256
    batch_size: int = 256
    n_epochs: int = 4
    learning_rate: float = 0.00025
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    # 可选：训练过程中把熵系数从 ent_coef 线性降到该值；None表示保持不变。
    ent_coef_final: float | None = None
    # 可选：前N步冻结策略与卷积特征，只训练价值分支；用于从行为克隆权重微调。
    value_warmup_steps: int = 0
    clip_range: float = 0.2
    total_timesteps: int = 262144
    eval_every: int = 65536
    eval_episodes: int = 3
    device: str = 'auto'
    torch_threads: int = 2
    # 奖励开关：native直接使用模拟器奖励，以下自定义系数只在progress生效。
    reward_mode: str = 'native'
    progress_reward_weight: float = 0.05
    step_penalty: float = 0.01
    death_penalty: float = 5.0
    success_bonus: float = 20.0
    stuck_penalty: float = 2.0
    # 稳定性/记录：KL阈值可提前结束本轮更新，lr_final_fraction控制线性衰减终点。
    target_kl: float | None = None
    lr_final_fraction: float = 1.0
    record_progress: bool = False
    eval_stochastic_episodes: int = 0
    stop_on_success: bool = False
    # 每次采样回合成功时，立刻用贪心策略复验同一权重；复验通关即保存并停止。
    # 采样成功说明策略具备通关能力，但贪心动作可能因动作概率边际太窄而失败。
    validate_success_snapshots: bool = False
    jump_hold_steps: int = 0  # 0保持原始按键；>0限制连续按A的决策数。
    # init-from追加动作时新动作的初始logit。-10等于新动作几乎采不到；
    # 需要新动作参与探索（例如1-2加左键）时应显式调到约-1~0。
    new_action_logit: float = -10.0
    # 仅作用于课程失败回合：向后退（刷新本回合最小x）按像素给奖励，
    # 用于学会从死角向左退出；每局最多奖励retreat_reward_max_pixels像素。0关闭。
    retreat_reward_weight: float = 0.0
    retreat_reward_max_pixels: int = 128
    # 课程失败回合被停滞截断（练习回合的预期结束）时不扣stuck_penalty；
    # 否则每局必来的-5会淹没后退奖励，左键学不起来。普通回合仍照常扣分。
    suppress_curriculum_stuck_penalty: bool = False
    # init-from后给动作头偏置加的探索偏移（按动作编号，None不偏移）。
    # 只影响训练起点：让某个动作初始就有足够采样概率，之后完全由PPO决定。
    action_logit_biases: list[float] | None = None
    # 历史时序/课程实验。默认值不代表当前JSON启用，尤其课程只在训练log_dir下安装。
    frame_skip_jitter: int = 0
    sticky_action_probability: float = 0.0
    curriculum_probability: float = 0.0
    curriculum_path: str | None = None
    curriculum_wait_frames: int = 12
    randomization_version: int = 1  # 旧配置保留原随机序列；adaptive显式使用独立流版本2。
    include_previous_action: bool = False
    # 额外停滞处罚：连续无新最远x，宽限后逐步加至上限；0上限代表关闭。
    stall_grace_steps: int = 30
    stall_ramp_steps: int = 60
    stall_penalty_max: float = 0.0  # 默认关闭，保持旧模型奖励语义。
    curriculum_allow_failures: bool = False
    # 失败轨迹只准备失败之前的状态，回退距离以“动作决策数”而非像素计。
    curriculum_failure_backtrack_min: int = 45
    curriculum_failure_backtrack_max: int = 105
    max_pool_frames: bool = False
    # 网络选择：nature为当前主线；context仅实验。PPO损失权重不属于环境奖励。
    cnn_architecture: str = 'nature'
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5

    def validate(self):
        """提前拒绝非法配置；校验通过只说明形式合法，不保证训练会成功。"""
        for name in ('frame_skip', 'frame_stack', 'max_episode_steps', 'stuck_steps',
                     'n_envs', 'n_steps', 'batch_size', 'n_epochs', 'total_timesteps',
                     'eval_every', 'eval_episodes', 'torch_threads'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} 必须为正整数')
        if self.n_steps * self.n_envs < 2:
            raise ValueError('每轮采样至少需要2条经历')
        if self.batch_size < 2 or (self.n_envs * self.n_steps) % self.batch_size:
            raise ValueError('batch_size 必须 >=2 并整除 n_envs * n_steps')
        if self.actions not in ('simple', 'right', 'complex', 'right_left'):
            raise ValueError('actions 必须是 simple、right、complex 或 right_left')
        level_pattern = r'SuperMarioBros-[1-8]-[1-4]-v[0-3]'
        if not isinstance(self.env_id, str) or not re.fullmatch(level_pattern, self.env_id):
            raise ValueError('env_id 必须是SMB1单关ID，例如 SuperMarioBros-1-1-v0')
        if self.train_levels is not None:
            if not isinstance(self.train_levels, list) or not self.train_levels:
                raise ValueError('train_levels 必须为空或非空列表')
            if any(not isinstance(level, str) or not re.fullmatch(level_pattern, level)
                   for level in self.train_levels):
                raise ValueError('train_levels 中的关卡ID非法')
            if len(set(self.train_levels)) != len(self.train_levels):
                raise ValueError('train_levels 不能重复')
            if self.n_envs < len(self.train_levels) or self.n_envs % len(self.train_levels):
                raise ValueError('n_envs 必须是 train_levels 数量的整数倍且不少于关卡数')
        if type(self.image_size) is not int or self.image_size < 36:
            raise ValueError('CNN 的 image_size 必须至少为36')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed 必须是非负整数')
        if not 0 < self.learning_rate < 1:
            raise ValueError('learning_rate 必须在(0,1)之间')
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError('gamma/gae_lambda 超出有效范围')
        if not 0 < self.clip_range < 1 or self.ent_coef < 0:
            raise ValueError('clip_range/ent_coef 超出有效范围')
        if self.ent_coef_final is not None:
            if (not isinstance(self.ent_coef_final, (int, float))
                    or not math.isfinite(self.ent_coef_final) or self.ent_coef_final < 0):
                raise ValueError('ent_coef_final 必须为空或有限非负数')
            if self.ent_coef_final > self.ent_coef:
                raise ValueError('ent_coef_final 不能大于 ent_coef')
        if type(self.value_warmup_steps) is not int or self.value_warmup_steps < 0:
            raise ValueError('value_warmup_steps 必须为非负整数')
        if self.device not in ('auto', 'cpu', 'cuda'):
            raise ValueError('device 必须是 auto、cpu 或 cuda')
        if self.reward_mode not in ('native', 'progress'):
            raise ValueError('reward_mode 必须是 native 或 progress')
        for name in ('progress_reward_weight', 'step_penalty', 'death_penalty',
                     'success_bonus', 'stuck_penalty', 'stall_penalty_max'):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} 必须是有限非负数')
        if self.target_kl is not None and not 0 < self.target_kl < 1:
            raise ValueError('target_kl 必须为空或在(0,1)之间')
        if not 0 < self.lr_final_fraction <= 1:
            raise ValueError('lr_final_fraction 必须在(0,1]之间')
        if type(self.eval_stochastic_episodes) is not int or self.eval_stochastic_episodes < 0:
            raise ValueError('eval_stochastic_episodes 必须为非负整数')
        for name in ('record_progress', 'stop_on_success', 'include_previous_action', 'curriculum_allow_failures', 'max_pool_frames',
                     'validate_success_snapshots'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} 必须为布尔值')
        if type(self.jump_hold_steps) is not int or self.jump_hold_steps < 0:
            raise ValueError('jump_hold_steps 必须为非负整数')
        if not math.isfinite(self.new_action_logit):
            raise ValueError('new_action_logit 必须为有限数')
        if not math.isfinite(self.retreat_reward_weight) or self.retreat_reward_weight < 0:
            raise ValueError('retreat_reward_weight 必须是有限非负数')
        if type(self.retreat_reward_max_pixels) is not int or self.retreat_reward_max_pixels < 0:
            raise ValueError('retreat_reward_max_pixels 必须是非负整数')
        if type(self.suppress_curriculum_stuck_penalty) is not bool:
            raise ValueError('suppress_curriculum_stuck_penalty 必须为布尔值')
        if self.action_logit_biases is not None:
            if (not isinstance(self.action_logit_biases, list)
                    or any(not isinstance(v, (int, float)) or not math.isfinite(v)
                           for v in self.action_logit_biases)):
                raise ValueError('action_logit_biases 必须是有限数列表或null')
        if type(self.frame_skip_jitter) is not int or not 0 <= self.frame_skip_jitter < self.frame_skip:
            raise ValueError('frame_skip_jitter 必须为非负整数且小于frame_skip')
        for name in ('sticky_action_probability', 'curriculum_probability'):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f'{name} 必须在[0,1]')
        if self.curriculum_probability and not self.curriculum_path:
            raise ValueError('开启curriculum_probability必须提供curriculum_path')
        if type(self.curriculum_wait_frames) is not int or self.curriculum_wait_frames < 0:
            raise ValueError('curriculum_wait_frames 必须为非负整数')
        if type(self.randomization_version) is not int or self.randomization_version not in (1, 2):
            raise ValueError('randomization_version必须为1或2')
        if type(self.stall_grace_steps) is not int or self.stall_grace_steps < 0:
            raise ValueError('stall_grace_steps必须是非负整数')
        if type(self.stall_ramp_steps) is not int or self.stall_ramp_steps < 1:
            raise ValueError('stall_ramp_steps必须是正整数')
        for name in ('curriculum_failure_backtrack_min','curriculum_failure_backtrack_max'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError(f'{name}必须为正整数')
        if self.curriculum_failure_backtrack_max < self.curriculum_failure_backtrack_min:
            raise ValueError('失败课程的最大回退步数不能小于最小回退步数')
        if self.cnn_architecture not in ('nature','context'):
            raise ValueError('cnn_architecture必须是nature或context')
        if not math.isfinite(self.vf_coef) or self.vf_coef < 0:
            raise ValueError('vf_coef必须为有限非负数')
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError('max_grad_norm必须为有限正数')
        return self

    @classmethod
    def load(cls, path):
        """读取UTF-8/带BOM的JSON，未知字段直接报错，防止拼错参数后被静默忽略。"""
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if not isinstance(data, dict):
            raise ValueError('配置必须是JSON对象')
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f'未知配置项: {sorted(unknown)}')
        return cls(**data).validate()

    def save(self, path):
        """保存包括默认值在内的完整快照，模型推理/续训都应配套使用它。"""
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding='utf-8')

    def environment_signature(self):
        """续训时必须一致的环境语义，不能只检查网络张量尺寸。"""
        signature = {name: getattr(self, name) for name in (
            'env_id', 'actions', 'frame_skip', 'frame_stack', 'image_size',
            'max_episode_steps', 'stuck_steps', 'reward_mode', 'jump_hold_steps',
            'frame_skip_jitter', 'sticky_action_probability', 'curriculum_probability',
            'curriculum_path', 'curriculum_wait_frames', 'randomization_version', 'include_previous_action',
            'curriculum_allow_failures','curriculum_failure_backtrack_min','curriculum_failure_backtrack_max',
            'max_pool_frames','cnn_architecture')}
        # 列表不可哈希；续训必须使用完全相同的关卡集合与顺序。
        signature['train_levels'] = None if self.train_levels is None else tuple(self.train_levels)
        if self.reward_mode == 'progress':
            # native时这些系数根本不参与奖励，因而不影响环境签名。
            signature.update({name: getattr(self, name) for name in (
                'progress_reward_weight', 'step_penalty', 'death_penalty',
                'success_bonus', 'stuck_penalty', 'stall_grace_steps',
                'stall_ramp_steps', 'stall_penalty_max', 'retreat_reward_weight',
                'retreat_reward_max_pixels', 'suppress_curriculum_stuck_penalty')})
        return signature
