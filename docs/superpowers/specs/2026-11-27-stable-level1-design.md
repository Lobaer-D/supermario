# 第一关稳定通关优化设计（2026-11-27）

## 目标

让模型只依赖像素观测和自身策略，从 `SuperMarioBros-1-1-v0` 起点（x=40）出发，
自行判断动作并完整到达旗杆（`flag_get=True`）。在能够通关的前提下，尽量走得更远、
用更短的决策步数完成；不把训练中的偶发采样成功或开环动作重放当作稳定通关。

验收口径：

1. 确定性策略连续多次完整回合成功率为 1.0，录像末帧到达旗杆；
2. 采样策略单独报告成功率，不并入确定性数字；
3. 同时报告平均最远 x、通关耗时（决策步数，乘以 4 帧 / 60 fps 换算秒）和失败类型；
4. 课程只改变训练时的起点分布，评估、演示和正式推理始终从关卡起点开始。

## 现状与根因

现有 `jusway-inspired` 主线训练约 78 万步后确定性策略仍 0% 通关。日志证据：

- `entropy_loss` 长期在 -1.74～-1.79（七动作上限约 -1.95），策略接近均匀随机；
- `approx_kl` 仅 0.001～0.004，`clip_range=0.1`、`target_kl=0.03`，策略均值几乎不更新；
- `gamma=0.95` 只覆盖约 20 个决策步，看不到约 380 步外的旗杆；
- 失败集中在 x=314（第一只板栗仔）和 x=434（第一根水管），说明基础控制也未收敛；
- 已有资产：`runs/self-imitation-v2/best_model.zip` 在 RIGHT_ONLY + 松 A + progress 奖励下
  确定性稳定到达 x=2473；`data/curriculum/1-1` 保存了 3 条 RIGHT_ONLY 完整通关轨迹。

## 方案

### 起点与动作

- 环境：`SuperMarioBros-1-1-v0`，`actions=right`（5 动作），`jump_hold_steps=6`；
- 跳帧 4、叠帧 4、84×84 灰度、NatureCNN、关闭上一动作通道；
- 用 `--init-from runs/self-imitation-v2/best_model.zip` 只迁移策略权重，重建优化器和计步。

### 奖励（`reward_mode=progress`）

每步：

```text
0.05 × 本局新最远 x 增量
- 0.005 每步时间成本
- 10 死亡
+ 50 通关
- 5 因长期无新最远 x 被截断
```

不读取水管/敌人坐标，不按关卡写死规则。时间成本与通关奖励共同鼓励更短的通关路径。

### 课程

`curriculum_path=data/curriculum/1-1`、`curriculum_probability=0.5`、
`curriculum_wait_frames=12`。训练 reset 时有 50% 概率重放通关轨迹的随机前缀，
让模型见到关卡中后段状态；随后仍由网络独立决策。评估不加载课程。

### PPO 与调度

| 参数 | 值 | 理由 |
|---|---|---|
| gamma / gae_lambda | 0.99 / 0.95 | 视界约 100 步，覆盖中短程因果 |
| learning_rate | 1.5e-4 → 1.5e-5 | 微调不宜过大，线性衰减 |
| clip_range / target_kl | 0.2 / 0.03 | 比历史 0.1/0.015 有更大更新空间 |
| n_epochs | 6 | 平衡样本复用与稳定性 |
| ent_coef | 0.01 → 0.001 | **新增线性退火**，让确定性策略真正收敛 |
| vf_coef / max_grad_norm | 0.5 / 0.5 | SB3 常规值 |
| n_envs / n_steps / batch_size | 8 / 1024 / 512 | 每轮 8192 样本，16 个小批 |
| stuck_steps / max_episode_steps | 200 / 4500 | 减少卡住样本浪费 |
| total_timesteps | 3,145,728 | 3M 预算，成功可提前停止 |
| eval_every / eval_episodes | 131072 / 3 确定性 + 3 采样 | 阶段评估与最佳模型选择 |
| stop_on_success | true | 确定性 3/3 后提前结束 |
| record_progress | false | 减少每步 JPEG 编码开销；评估仍录像 |

## 代码改动

1. `mario_rl/config.py`：新增 `ent_coef_final: float | None = None`，校验其为有限非负数且不大于
   `ent_coef`；不进入环境签名，续训允许改变。
2. `mario_rl/train.py`：新增纯函数 `entropy_coefficient(progress, initial, final)`；
   在 `EvaluationCallback._on_rollout_start` 中按 `num_timesteps / _total_timesteps`
   线性设置 `model.ent_coef` 并写入 TensorBoard。
3. `configs/stable-v1.json`：上述完整配置。
4. `tests/test_stable_training.py`：配置校验、退火函数端点/钳制、回调写入模型。
5. 训练结束后补实验文档与配置导航；未达标不写“已掌握”。

## 实验步骤

1. `pytest -q` 全绿；
2. 32k 步冒烟，验证 `--init-from`、课程、8 进程、熵退火和中文 Windows spawn；
3. 正式训练 `runs/stable-v1`，后台运行并记录控制台日志；
4. 训练结束或提前成功后，独立确定性/采样评估并录像，报告成功率、最远 x、通关耗时；
5. 若未通关：根据阶段评估的最远 x 与失败类型决定 resume 追加预算或调整课程比例，
   保持同一环境/动作/奖励语义，最多两轮；若热启动 50 万步无任何前进改善，回退从零训练。

## 风险

- BC 权重可能把策略锁在 x≈2473 附近的局部最优；用 50% 完整起点和熵退火缓解，
  并用 50 万步无改善作为回退判据。
- 课程前缀重放占用环境步数，可能降低有效吞吐；概率取 0.5，不用 1.0。
- 第一关本身是确定性关卡，多次确定性回合是同一轨迹的重复，只能证明可复现，
  不能冒充跨地图泛化；时序扰动鲁棒性作为后续独立验收。
