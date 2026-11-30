# 第一关 PPO 算法与代码实现详解

当前主线为 [jusway-inspired方案](TRAINING_REDESIGN.md)：七动作、当前版本原生奖励、标准NatureCNN、固定4帧叠加。下文含历史奖励与控制实验，具体是否启用以每次运行的config.json为准。

历史 `adaptive-memory.json` 在四张画面后追加上一实际动作的五个one-hot平面，输入为 `(9,84,84)`；当前主线为四通道。实现与权重扩展见 [按键历史说明](ACTION_MEMORY.md)。

本文解释本项目**当前运行的算法**，以 [configs/optimized.json](../configs/optimized.json) 为例，目标是通过 `SuperMarioBros-1-1-v0`。安装与运行命令见 [从零复现教程](REPRODUCE.md)，实验参数和录像操作见 [优化说明](OPTIMIZATION.md)。

本项目自行实现环境包装、奖励、配置、训练调度、评估与录像；PPO 的采样缓冲区、优势计算、损失和优化器由 **Stable-Baselines3 2.7.1** 实现。下面把两部分连起来说明，方便对照代码学习。模型只有画面输入，没有敌人坐标输入、人工示范或固定跳跃脚本。

## 1. 整个训练过程在做什么

当前主线已转为 [适应性训练](ADAPTIVE_TRAINING.md)。下文默认数值和流程图解释历史 `optimized.json`；`adaptive.json` 使用6个环境、每轮6遍更新、关闭自动松键、动作持续3–5帧与10%sticky动作、混合训练起点，且不会因阶段偶然成功提前停止。课程前缀仅用于训练reset准备，策略回合及完整评估中不执行动作脚本。

模型不断执行“看画面 → 选择按键 → 游戏前进 → 得到奖励”。先收集一批经历，再根据这些经历调整网络，然后用新网络重新收集数据。训练的目标是提高未来累计折扣奖励的期望；是否完成任务，另外用游戏通关标记验收。

```mermaid
flowchart TD
    A[读取配置与随机种子] --> B[创建4份并行Mario环境]
    B --> C[灰度缩放并叠加4张画面]
    C --> D[CNN输出动作概率与状态价值]
    D --> E[按概率采样动作]
    E --> F[同一动作最多执行4个原始帧]
    F --> G[计算进度奖励与结束标记]
    G --> H[存入当前rollout]
    H --> I{每份环境采满512步?}
    I -- 否 --> C
    I -- 是 --> J[计算GAE优势与价值目标]
    J --> K[小批次PPO更新最多4遍]
    K --> C
    G --> L[刷新距离纪录时保存该回合录像]
    H --> M[每32768总步进行独立评估]
    M --> N[保存检查点并挑选最佳模型]
    N --> O{确定性评估3局全成功?}
    O -- 是 --> P[提前停止并独立验收]
```

阶段评估在采样回调中触发，可能发生在当前rollout更新之前。训练达到总预算后也会停止，并再次评估最终模型。“3局全成功”是当前配置的停止条件，不是算法保证。

## 2. 文件分别负责什么

| 文件 / 函数 | 职责 |
|---|---|
| [config.py / TrainConfig](../mario_rl/config.py) | 参数默认值、JSON加载、校验、续训环境签名 |
| [envs.py / make_env](../mario_rl/envs.py) | 构造单个环境，按顺序添加包装器 |
| `MarioObservation.reset/step` | 动作重复、图像处理、叠帧、距离与回合结束规则 |
| `ProgressReward.reset/step` | 将原生奖励替换为进度奖励 |
| `ProgressRecorder` | 记录训练中刷新距离纪录的轨迹 |
| `make_vector_env` | Windows spawn 多进程环境 |
| [train.py / main](../mario_rl/train.py) | 创建或恢复PPO、训练、保存模型与结果 |
| `ppo_parameters` / `linear_learning_rate` | 配置映射与学习率计划 |
| `EvaluationCallback` | 录像索引、定期评估、最佳模型选择与提前停止 |
| [evaluation.py / evaluate_policy](../mario_rl/evaluation.py) | 独立模拟器中的完整回合评估 |
| [evaluate.py](../mario_rl/evaluate.py) | 加载模型，执行独立评估命令 |
| [rendering.py / FrameViewer](../mario_rl/rendering.py) | OpenCV显示RGB画面及处理窗口退出，避开旧Pyglet兼容错误 |
| [report.py](../mario_rl/report.py) | 生成学习曲线，不参与网络更新 |

## 3. 状态、动作与一次环境交互

### 3.1 网络看到了什么

原始画面是 `240×256×3` RGB图像。`MarioObservation` 执行：

1. 用OpenCV转成灰度图。
2. 使用 `INTER_AREA` 缩放成 `84×84`。
3. 将最近4张**决策结束时**的画面按时间顺序叠在通道维，得到 `(4,84,84)`。
4. 保持 `uint8`、范围 `[0,255]`；SB3 `CnnPolicy` 内部转浮点并除以255。

重置时用同一张初始画面填满4个通道。之后每次决策加入一张新图、移走最旧一张。叠帧让网络有机会判断运动方向、跳跃阶段和敌人接近情况；它不是LSTM，也不保存整局历史。

本实现保留动作重复后的最后一张图，没有额外加入Atari常见的相邻帧最大值合并。`x_pos`、`flag_get` 等游戏信息用于奖励、结束判断和统计，**不会拼进网络输入**。

### 3.2 动作如何映射到按键

`JoypadSpace` 将离散动作编号映射成固定组合。优化配置使用 `RIGHT_ONLY`：

| 编号 | 按键 | 含义 |
|---:|---|---|
| 0 | `NOOP` | 不按键 |
| 1 | `right` | 向右走 |
| 2 | `right + A` | 向右跳 |
| 3 | `right + B` | 向右跑 / 按住B |
| 4 | `right + A + B` | 向右跑跳 |

这是为1-1减少探索难度的选择。它不能主动向左；需要回退的关卡应重新选择动作集并从头训练。改变动作编号含义后不能直接沿用旧策略。

一次 `step(action)` 最多重复同一组合4个原始帧。中途死亡、通关或环境截断时立即停止剩余重复。短按和长按跳跃来自连续决策的组合，不存在写死的跳跃时刻。

### 3.3 包装器顺序

```text
模拟器 → JoypadSpace → CurriculumReset（仅训练、可选）→ MarioObservation
       → JumpRelease（可选；adaptive关闭）→ StickyActions（可选）→ ProgressReward
       → ProgressRecorder（仅训练且开启录像）→ Monitor
```

外层 `step()` 逐层向内传动作；结果逐层向外返回。训练和评估共用环境工厂，保持动作、图像与奖励一致。评估不安装训练进度录像包装器，使用独立的评估录像代码。

课程准备发生在图像叠帧与奖励reset之前；奖励基线等于准备完成后的实际位置，避免给前缀进度发奖励。评估不安装 `CurriculumReset`，即使配置里有课程路径也不会读取它。动作持续时间扰动与sticky动作均不读取敌人坐标。

### 3.4 v3：解决持续按住跳跃键导致水管前卡住

诊断发现v1在第二个水管x594前最后100次决策都选择`right+A`。NES跳跃需要释放按键后再次按下；连续输出跳跃动作并不等于反复起跳。

`jump_hold_steps=6`开启`JumpRelease`：连续含A的动作最多执行6次决策；第7次若仍要求按A，就仅删除A、保留方向与B，执行一次释放，然后重新计数。例如连续选择`right+A+B`，实际序列为6次跑跳、1次向右跑、再允许跑跳。网络自然选择不含A的动作或环境reset也会清零计数。每次决策仍至多4个原始帧，因此按住上限通常为24帧，释放通常为4帧。

这是一种有状态的控制规则，不读取水管、敌人坐标或地形，也不在推理时调用固定路线。它会改变动作的实际语义，因此加入续训签名，不能对旧模型静默使用`--resume`。默认0关闭，旧模型行为保持原样；v3用明确的`--init-from`迁移权重后适应新规则。计数器没有额外拼入网络输入，仍属于像素策略的部分可观测任务。

未经训练、只加此规则的v2最佳权重，在本机诊断中由x708到x1665；这是控制参数对照测试，不是跨种子的泛化结论，也尚未通关。

CPU进程执行模拟器、图像处理和录像；主进程将批量观测交给GPU做CNN推理与优化。GPU不会加速NES模拟器本身，GPU利用率低可能是CPU采样受限。

窗口评估也从环境读取`rgb_array`，再交给OpenCV显示，不进入模拟器的Pyglet `human`窗口路径。显示频率约为`60/frame_skip`；退出窗口时未完成回合单独记录，不计入完整评估指标。

## 4. 奖励如何引导它前进

### 4.1 每步奖励的精确定义

令 `m_old` 为本回合此前最远横坐标，`m_new` 为本次决策后更新的最远横坐标：

```text
progress = 0.05 × max(0, m_new - m_old)
event    = +20，若 is_success=True
         = -5，若 terminated=True 且没有成功
         =  0，其他情况

若 truncated=True 且 termination_reason='stuck'，event再减2。

reward = progress - 0.01 + event
```

`MarioObservation` 用每次决策末尾的 `x_pos` 更新 `max_x`，不是扫描重复动作内部每个原始帧的最高位置。`ProgressReward` 每回合重置历史最远值。原生奖励仍累加为 `raw_episode_reward`，但在 `progress` 模式下不进入PPO损失。

例如，40走到60得到 `20×0.05-0.01=0.99`；退回50得到 `-0.01`；再走到60仍是 `-0.01`；继续到80得到 `0.99`。如果最后一步同时死亡，为 `0.99-5=-4.01`；如果通关，为 `0.99+20=20.99`。

### 4.2 设计目的与局限

| 项目 | 作用 | 需要观察的副作用 |
|---|---|---|
| 只奖新最远距离 | 提供密集反馈，防止来回走重复领取 | 需要回退的地图未必适合 |
| 每决策步扣0.01 | 降低无意义等待的吸引力 | 太大会鼓励冒险冲刺 |
| 死亡扣5 | 让死亡前动作的价值下降 | 太大会让策略不敢尝试 |
| 通关加20 | 为最终目标增加反馈 | 前期仍需探索到终点 |
| 卡住扣2 | 惩罚长期无新进度的轨迹 | 原地活动也会计时 |

不直接奖励金币、分数或按跳跃键，避免偏离终点。模型仍可能学到局部最优，例如躲在安全位置，所以必须检查录像和独立评估。

这是任务定制的奖励塑形，没有宣称保持原生奖励的最优策略不变。历史最远位置也不是显式网络输入，叠帧只提供部分可观测信息。换关卡或加入回退任务时，应重审奖励与结束规则。新旧奖励尺度不同，不能直接比较回报大小来断言效果改善。

## 5. 回合在什么时候结束

| 条件 | 返回标记 | 原因字段 |
|---|---|---|
| `flag_get=True` | `terminated=True` | `success` |
| 环境自然结束且未通关 | `terminated=True` | `game_over` |
| 环境自身截断 | `truncated=True` | `environment_limit` |
| 连续300次决策未刷新本回合最远位置 | `truncated=True` | `stuck` |
| 达到4500次决策 | `truncated=True` | `time_limit` |

300个决策通常约对应1200原始帧；不能当成300帧。检查优先级为自然结束、环境截断、卡住、决策上限。

**终止与截断影响价值估计：**真正死亡或通关不再估算本回合未来价值；人工截断可能仍有后续价值。SB3向量环境保存 `terminal_observation` 和 `TimeLimit.truncated`，PPO对符合条件的截断补上 `gamma × V(最后观察)`，再在边界断开优势递推，避免把下一局初始画面的价值接到上一局。

当前把 `stuck` 也当作截断，因此会发生上述bootstrap；`-2` 不表示后续价值被强制设为0。这是本实现的约定；若改为任务失败，必须同步修改标记、测试和实验口径。

## 6. CNN同时回答两个问题

`PPO('CnnPolicy', env, ...)` 使用SB3默认共享NatureCNN。在 `4×84×84` 输入与5个动作下：

```text
输入                         [B, 4, 84, 84]，内部除255
Conv 4→32，核8，步长4 + ReLU  [B, 32, 20, 20]
Conv 32→64，核4，步长2 + ReLU [B, 64, 9, 9]
Conv 64→64，核3，步长1 + ReLU [B, 64, 7, 7]
Flatten                      [B, 3136]
Linear 3136→512 + ReLU        [B, 512]
  ├─ Actor：Linear 512→5      动作logits，构造分类概率分布
  └─ Critic：Linear 512→1     状态价值 V(s)
```

`B` 为批次大小。默认CNN后不额外加入两层64单元MLP，不要与 `MlpPolicy` 混淆。

Actor回答“这张叠帧画面下，各动作有多大概率被选中”；Critic回答“从这里按当前策略继续，预计还有多少折扣奖励”。价值不是通关概率，也不是剩余距离。

训练按分布**采样**动作；确定性评估选概率最大的动作；随机评估仍按概率采样。确定性轨迹和训练中偶然成功的轨迹可能不同。

## 7. 一轮采样收集多少数据

当前 `n_envs=4`、`n_steps=512`：

```text
一轮rollout = 4份环境 × 每份512次决策 = 2048条经历
一次主进程env.step = 每份环境前进一步 = 总计4个timesteps
每个小批次 = 256条经历
每遍优化 = 2048 / 256 = 8个小批次
最多4遍优化 = 最多32次optimizer.step
```

rollout不要求完整回合：某环境可能已死亡重置多次，另一环境仍在同一局。4个环境共享同一个策略网络，不是分别训练4个模型。

缓冲区保存观测、动作、奖励、回合开始标记、采样时的 `V_old(s)` 和 `log π_old(a|s)`。回合结束后向量环境自动重置，结束观察另存。

PPO是on-policy算法：本批数据来自更新前的策略，在本轮重复优化几遍，下一轮再用新策略产生新数据。这里没有DQN式跨很多轮长期保存的经验回放池，也没有优先经验回放。

## 8. 怎样判断动作比预期好

### 8.1 回报、价值、优势

```text
G_t = r_t + γ r_(t+1) + γ² r_(t+2) + ...
```

当前 `gamma=0.99`，时间单位是决策。Critic预测未来折扣回报；优势 `A_t` 表示经历相对价值预期好多少。正优势倾向于提高所选动作概率，负优势倾向于降低它。

### 8.2 GAE与价值目标

SB3从rollout末尾向前计算广义优势估计：

```text
δ_t = r̃_t + γ × mask_t × V_old(s_(t+1)) - V_old(s_t)
A_t = δ_t + γ × λ × mask_t × A_(t+1)
R_t = A_t + V_old(s_t)
```

`gae_lambda=0.95`。`r̃_t` 为缓冲区奖励，已经包含符合条件的截断价值补偿；普通步骤等于环境奖励。`mask_t` 防止跨回合递推；rollout在未结束的回合中切断时，末尾使用Critic价值估计后续。人工截断先按第5节补终止观察的价值，再断开回合递推。

`R_t` 是Critic的训练目标，不是本步即时奖励或整关最终分数。GAE让死亡、通关的影响向前传播，同时利用价值估计控制方差。[GAE论文](https://arxiv.org/abs/1506.02438)介绍了该方法。

每个小批次中，SB3将优势减均值、除以标准差（加 `1e-8` 防止除零）。该标准化仅用于策略损失，不对价值目标 `R_t` 同样处理。

## 9. PPO怎样更新网络

### 9.1 比较新旧动作概率

```text
ratio_t = exp(log π_new(a_t|s_t) - log π_old(a_t|s_t))
```

旧概率在采样时固定保存，新概率由当前网络对同一观察、同一动作重新计算。更新参数后重新计算新概率，不改写缓冲区旧概率。若原概率0.20、更新后0.24，`ratio=1.2`。

### 9.2 裁剪策略目标

优化配置 `clip_range=0.1`：

```text
L_clip = mean(min(ratio × A,
                  clip(ratio, 0.9, 1.1) × A))
policy_loss = -L_clip
```

对好动作过度增加概率、或对坏动作过度减少概率时，裁剪限制该样本继续推动更新的收益。它不是把网络权重或所有动作概率锁在10%范围，也不能保证新旧策略距离一定很小。[PPO论文](https://arxiv.org/abs/1707.06347)介绍了这一裁剪目标。

### 9.3 价值损失、熵和优化器

```text
value_loss   = mean((V_new(s_t) - R_t)²)
entropy_loss = -mean(H(π_new(.|s_t)))
total_loss   = policy_loss + 0.5 × value_loss + 0.02 × entropy_loss
```

`0.5` 是SB3默认 `vf_coef`；`0.02` 来自优化配置 `ent_coef`。最小化负熵倾向于保留探索，系数过大也会让执行过于随机。

当前未设 `clip_range_vf`，不裁剪价值预测。采用默认Adam优化器，反向传播后按SB3默认 `max_grad_norm=0.5` 裁剪整体梯度范数，再更新共享CNN和两个输出头。

### 9.4 KL限制与学习率

当前 `target_kl=0.02`。SB3 2.7.1每个小批次计算：

```text
log_ratio = log π_new - log π_old
approx_kl = mean((exp(log_ratio) - 1) - log_ratio)
```

若超过 `1.5×target_kl=0.03`，跳过这个小批次更新，并结束当前rollout剩余优化；下一轮继续采样。**这不是通关提前停止，也不是整个训练终止。**实际更新次数可能少于32次。细节见固定版本的 [PPO源码](https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/ppo/ppo.py)。

学习率函数：

```text
p = clip(SB3传入的剩余比例, 0, 1)
lr(p) = 0.0001 × (0.3 + 0.7 × p)
```

函数在 `p=1` 为 `1e-4`，`p=0` 为 `3e-5`；实际每轮更新前计算，首次更新已略低于 `1e-4`。SB3会采满rollout，若总预算不是2048的整数倍，末轮可能超预算并传入负比例，本项目钳位后保持最终学习率，避免负学习率。

续训设置 `reset_num_timesteps=False`。SB3把新增预算累加到已有步数上计算内部目标和剩余比例，因此续训不是无缝恢复原学习率时间表，也不能理解为严格从 `p=1` 重新衰减。

## 10. 完整训练伪代码

以下用于理解流程，不能直接替换SB3实现。截断bootstrap、自动重置和日志细节由库与包装器处理。

```python
config = load_and_validate_config()
envs = make_4_parallel_envs(config)
policy = create_actor_critic_cnn()  # 或加载检查点
obs = envs.reset()
episode_starts = ones(4, dtype=bool)

while total_steps < target_steps:
    buffer.clear()
    for _ in range(512):
        with no_grad():
            action, value, old_log_prob = policy.sample(obs)
        next_obs, rewards, dones, infos = envs.step(action)
        total_steps += 4
        collect_progress_video_metadata(infos)
        if evaluation_due(total_steps):
            metrics = evaluate_in_separate_env(policy)
            save_checkpoint_and_maybe_best(policy, metrics)
            if all_deterministic_evaluation_episodes_succeeded(metrics):
                stop_training()
        handle_truncated_terminal_value_bootstrap(rewards, infos)
        buffer.add(obs, action, rewards, value, old_log_prob, episode_starts)
        obs = next_obs
        episode_starts = dones

    advantages, returns = compute_gae(buffer, policy.value(obs))
    for _ in range(4):
        for batch in shuffled_minibatches(buffer, size=256):
            loss, approx_kl = compute_ppo_loss(batch)
            if approx_kl > 0.03:
                stop_current_rollout_updates()
            optimizer.zero_grad()
            loss.backward()
            clip_grad_norm(policy.parameters(), 0.5)
            optimizer.step()

save_last_model()
evaluate_final_model_and_update_best()
close_envs_and_flush_partial_progress_videos()
```

不是每死亡一次就训练一次，也不是每执行一个动作就立即更新一次。当前以2048条经历为一轮，死亡只是回合边界。

## 11. 怎样判断学会了第一关

### 11.1 三种成功口径

训练采用概率采样，一局成功说明策略**有可能**完成关卡。确定性策略只取最高概率动作，可能得到另一条失败轨迹。探索成功、确定性评估成功和随机评估成功必须分开统计。

当前每32768总步，在独立环境做确定性3回合、随机采样3回合，各保存第1回合视频；所有回合指标保存到 `evaluations.json`。

环境种子为 `seed+10000+episode`。随机动作另设PyTorch种子；回调用 `torch.random.fork_rng` 保存、恢复训练随机数状态，避免评估消耗训练采样序列。独立评估在模型加载**之后**设置相应种子。

### 11.2 最佳模型和停止条件

按确定性评估元组比较：

```text
(success_rate, mean_max_x, mean_reward)
```

先比通关率，再比平均最远位置，最后比回报。最好结果保存 `best_model.zip`，指标写入 `best_model.json`。`last_model.zip` 是最终状态，未必最好；`checkpoint_步数.zip` 是定期快照。

阶段确定性3回合全成功且 `stop_on_success=true` 时停止采样。结束时再评估最终模型并参与最佳模型选择。最后单独加载最佳模型，做5回合确定性验收与10回合随机评估：

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v1/best_model.zip --episodes 5 --video runs/optimized-v1/accepted.mp4 --output runs/optimized-v1/accepted.json
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v1/best_model.zip --episodes 10 --stochastic --output runs/optimized-v1/accepted-stochastic.json
```

通关依赖 `flag_get` / `is_success`，不能用距离阈值代替。关卡通常确定性很强，同一路线多局成功可以验证重放，不能证明换地图、不同训练种子或扰动下同样可靠。

## 12. 训练录像怎么保存

每个worker缓存起点及每次决策后的RGB画面，JPEG质量85。回合结束时若刷新该worker此前回合最远距离，导出整段MP4；否则丢弃缓存。帧率 `60/frame_skip=15 fps`，包含结束帧。

不是每前进一个像素切一个文件，每段视频对应一次刷新纪录的回合，能看到起点、前进过程和最后失败位置。

```text
progress_videos/worker3_episode000036_x03161.mp4
progress_videos.jsonl
```

`global_record=true` 表示还超过主进程此前收到的所有worker纪录。普通记录只需刷新所属worker纪录；各worker首局都可能保存视频，不保证每个文件都刷新全局纪录。

当前代码在正常结束、评估提前停止或Ctrl+C请求停止后，关闭环境时补存刷新worker纪录的未完成回合。训练期间子进程忽略SIGINT，主进程收到Ctrl+C仅设置停止标记；收齐当前向量步骤后由回调退出，避免中途打断管道接收导致关闭卡死。若正在更新网络或评估，会等到下一次采样回调。文件带 `_partial.mp4`，同名JSON标记 `partial=true`、`reason=training_end`；主进程关闭后补入索引。未完成片段不能当作完整通关回合。强杀进程或断电不保证补存。

每个运行目录独立统计纪录，续训到新目录重新统计。阶段评估只录第1回合，其他回合指标仍完整保存。

## 13. 日志怎样看，怎样继续优化

| 指标 | 含义与观察方式 |
|---|---|
| `eval/success_rate` | 独立确定性评估通关率，首要任务指标 |
| `eval/mean_max_x` | 未通关时看是否越过更远障碍 |
| `rollout/success_rate` | 最近训练回合的探索成功情况，口径不同于评估 |
| `rollout/ep_rew_mean` | 塑形回报，改奖励后不能直接跨实验比数值 |
| `train/entropy_loss` | 负熵，接近0通常表示动作分布集中 |
| `train/approx_kl` | 新旧策略变化，突增时查学习率、优化遍数与奖励尺度 |
| `train/clip_fraction` | 比率超出裁剪范围的样本比例，不是数据删除比例 |
| `train/value_loss` | Critic均方误差，受奖励尺度影响 |
| `train/explained_variance` | 价值预测对目标变化的解释程度，不是通关率 |
| `time/fps` | 决策采样吞吐，不是视频帧率或原始游戏帧数 |

先用录像判断失败行为，再提出假设：卡在管道前检查跳跃；过早只剩一种动作时检查熵、KL与学习率；探索通关但确定性失败时继续对比两种策略，不只挑成功片段。

当前同时修改了奖励、动作集和PPO参数，属于联合实验，不能单独归因。要确定因果，应固定种子与预算逐项消融，并增加独立训练种子。

## 14. 继续读哪些SB3源码

本机 `.venv/Lib/site-packages/stable_baselines3/`：

| 路径 | 重点方法 |
|---|---|
| `common/on_policy_algorithm.py` | `collect_rollouts()`采样、回调、bootstrap；`learn()`采样与更新交替 |
| `common/buffers.py` | `RolloutBuffer.compute_returns_and_advantage()` |
| `ppo/ppo.py` | `PPO.train()`损失、KL、梯度更新 |
| `common/torch_layers.py` | `NatureCNN`卷积结构 |
| `common/policies.py` | 策略网络、动作分布和价值输出 |
| `common/vec_env/subproc_vec_env.py` | worker通信、自动重置与终止观察 |

理论参考：[PPO原论文](https://arxiv.org/abs/1707.06347)、[GAE原论文](https://arxiv.org/abs/1506.02438)。参数语义见 [SB3 2.7.1 PPO文档](https://stable-baselines3.readthedocs.io/en/v2.7.1/modules/ppo.html)。实现细节以固定版本源码为准，阅读其他教程时先核对版本。
