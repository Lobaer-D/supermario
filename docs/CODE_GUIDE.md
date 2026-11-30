# 代码结构与实现阅读手册

本文对应2026-11-06的实际源码，供逐段审查与自行优化使用。训练保持暂停；本次只补注释和文档，没有调整算法、参数或模型。

## 1. 先明确目前真正运行过什么

当前主线配置：[jusway-inspired.json](../configs/jusway-inspired.json)。`TrainConfig`类中的值只是默认值，不能把它们当成主线实际值。每次运行最终使用的完整配置在该运行目录的`config.json`。

当前主线是：**第一关v0、七动作、原生奖励、固定跳帧4、四张灰度图、标准NatureCNN、SB3 PPO**。不启用课程、自动松键、按键历史、额外停滞处罚、帧合并或环境时序扰动。

已暂停的两段目录为`runs/jusway-inspired-v1`和`runs/jusway-inspired-v1-continued`，合计780132次环境决策采样。训练探索记录到5次成功，不是5%成功率；最后确定性评估仍为0%，成功快照尚未完成独立验收。训练中曾成功，不能推出随便加载任意checkpoint都能通关。

## 2. 文件和职责

| 文件 | 负责什么 | 优化时何时阅读 |
|---|---|---|
| [config.py](../mario_rl/config.py) | 默认参数、JSON、合法性、续训签名 | 改参数或添加开关的第一站 |
| [envs.py](../mario_rl/envs.py) | 图像、按键、奖励、结束条件、录像、并行工厂 | 查输入、掉坑/卡住、控制与奖励 |
| [train.py](../mario_rl/train.py) | 创建/加载PPO、learn调度、评估回调、保存 | 查预算、更新时机、模型选择 |
| [evaluation.py](../mario_rl/evaluation.py) | 独立完整回合、指标、录像、兼容检查 | 查真实效果和实验是否可比较 |
| [evaluate.py](../mario_rl/evaluate.py) | 加载一个模型执行推理的CLI | 查窗口演示和stochastic模式 |
| [robustness.py](../mario_rl/robustness.py) | 三组时序变化评估 | 查控制变化后的退化，不能替代新地图测试 |
| [rendering.py](../mario_rl/rendering.py) | OpenCV窗口与退出 | 仅显示，与网络更新无关 |
| [report.py](../mario_rl/report.py) | 从JSON画学习曲线 | 最后一个点是last，不保证是best |
| [doctor.py](../mario_rl/doctor.py) | 安装/GPU/少量环境交互检查 | 排查环境，不证明算法效果 |
| [randomization.py](../mario_rl/randomization.py) | 历史课程reset与sticky动作 | 当前主线不启用 |
| [policies.py](../mario_rl/policies.py) | 可选ContextCNN，图像与按键分开编码 | 当前主线不使用该网络 |
| [collect_failures.py](../mario_rl/collect_failures.py) | 历史真实掉坑轨迹采集 | 生成训练准备数据，不是在线纠错算法 |
| [self_imitation.py](../mario_rl/self_imitation.py) | 历史成功回合采集、行为克隆与重放 | 不属于主线PPO，不是原版SIL实现 |
| [scripts/play.sh](../scripts/play.sh) | Git Bash演示入口 | 默认仍指历史optimized-v1，务必显式传--model |
| [scripts/index_runs.py](../scripts/index_runs.py) | 根据文件生成实验索引 | 不训练、不检测进程，不移动模型 |
| scripts/setup.ps1 / download_torch.py | 安装和历史下载工具 | 与奖励、动作学习无关 |
| tests/ | 环境边界、种子、配置、快照等回归验证 | 证明工程行为，不证明会通关 |
| configs/ / docs/ / data/ / runs/ | 正式配置/说明/小型数据/实验产物 | 目录规范见[PROJECT_LAYOUT](PROJECT_LAYOUT.md) |

推荐阅读顺序：**主线JSON → make_env → MarioObservation → train.main → EvaluationCallback → evaluate_policy → SB3内部**。历史模块最后看。

## 3. 整体调用关系

```mermaid
flowchart TD
  A[train.main 解析JSON和命令行] --> B[make_vector_env 创建4个worker]
  B --> C[每个worker调用make_env]
  C --> D[RGB变为4张84x84灰度图]
  D --> E[SB3 CnnPolicy输出动作分布和价值]
  E --> F[采样七动作之一]
  F --> G[环境重复按键最多4个原始帧]
  G --> H[rollout存obs/action/reward/done/value/log_prob]
  H --> I{每worker采满2048步?}
  I -- 否 --> E
  I -- 是 --> J[SB3计算GAE并进行PPO更新]
  J --> E
  H --> K[EvaluationCallback 独立评估与保存]
```

本项目自己写的是工程与环境包装。**GAE、PPO损失、优化器更新不是train.py手写的**，而是调用当前安装的SB3 2.7.1。

CPU负责模拟器、图像处理、进程通信、JPEG/MP4；GPU负责网络。GPU不是让游戏本身“理解”画面的模块。采样/录像慢可能使GPU等待，不能单凭利用率判断代码有错。

## 4. 当前环境链：动作往里传，结果往外返回

`make_env`的默认主线顺序：

```text
原始Mario环境
  → JoypadSpace：编号映射为按键组合
  → MarioObservation：重复帧、灰度缩放、叠帧、结束与距离
  → ProgressRecorder：仅训练且record_progress=true
  → Monitor：回合CSV与统计
```

所有可选机制都开启时，顺序为：

```text
原始环境 → JoypadSpace → CurriculumReset(仅训练)
→ MarioObservation → JumpRelease → StickyActions → ProgressReward
→ ProgressRecorder(仅训练) → Monitor
```

调用外层`step(a)`时向内传a，结果再逐层向外传。Sticky/JumpRelease在MarioObservation外面，所以它收到的是转换后的动作。`log_dir is not None`是工厂判断“训练用环境”的实际条件，不是某个独立training布尔开关。

评估不给log_dir：不装课程、不装训练纪录录像；但若配置启用了跳键辅助或时序扰动，评估依然会安装它们。评估录像由evaluation.py独立保存。

## 5. 一次决策中的数据变化

| 位置 | 主线数据形状/类型 | 含义 |
|---|---|---|
| 模拟器输出 | `(240,256,3)` uint8 | 原始RGB |
| `_image` | `(84,84)` uint8 | RGB转灰度，INTER_AREA缩放 |
| `_observation` | `(4,84,84)` uint8 | 最近四次决策结束图，旧→新 |
| 四环境向量批 | `(4,4,84,84)` uint8 | 第一维是worker，第二维是时间通道 |
| SB3预处理 | 浮点，像素除255 | 不要再手工重复归一化 |
| NatureCNN特征 | 每环境512维 | 空间与短时运动特征 |
| Actor输出 | 每环境7个logit | 经Categorical形成动作概率 |
| Critic输出 | 每环境1个价值 | 预测折扣回报，不是“成功概率” |

reset把同一初始图复制进四帧栈；刚reset时没有运动历史。之后加入最新图并移走最旧图。frame_stack是观察历史；frame_skip是游戏前进时间，两者不是一回事。

`step(a)`重复至多4原始帧，奖励相加；中途死亡或拿旗立即结束，不能再执行剩余重复。主线一决策约4/60秒，但死亡截断、模拟器内部跳过动画等使它不是精确逐帧计时器。

可选`max_pool_frames=true`才合并本决策末两RGB帧，不跨决策沿用缓存。主线false，只取最后一帧。

可选`include_previous_action=true`才追加动作数个0/255常量平面：五动作时9通道，七动作时11通道。它记录自身上一实际控制，不是敌人、速度或地面状态。NatureCNN会把这些平面一起卷积；ContextCNN则把图像与动作拆开编码。这些是历史/备用设计，不能误认为主线已经有按键记忆。

## 6. 七个动作究竟是什么

| 编号 | SIMPLE_MOVEMENT | 能做什么 |
|---:|---|---|
| 0 | NOOP | 不按键；仍可能因惯性/重力移动 |
| 1 | right | 向右 |
| 2 | right+A | 向右跳，持续A影响跳跃过程 |
| 3 | right+B | 向右跑/加速 |
| 4 | right+A+B | 跑跳 |
| 5 | A | 原地跳，惯性仍然存在 |
| 6 | left | 后退 |

动作是每次决策都指定的按键组合，不是“执行一次完整跳跃”的高级命令。连续输出含A的动作可能一直不松A；在落地前按A也不等于落地后能自动再跳。时机、蓄速、持续和释放需要策略自己学。

没有“看到怪物就跳”“到x多少就大跳”的规则。相同动作在不同速度/空中阶段产生不同结果。`JumpRelease`虽能强制松键，但当前为0，未启用。五动作旧模型与七动作主线不能混用，输出维度/编号含义要匹配。

## 7. 奖励分两条路径，先看开关再改系数

### 7.1 native：当前主线

`make_env`不安装ProgressReward。MarioObservation累加当前包在每原始帧给出的奖励。本机9.1.0中包括：

| 原生分量 | 本机实现摘要 |
|---|---|
| progress | 新最远x的正增量；单帧异常跳变>5不付该项 |
| time | 游戏计时器的减少量，通常为负 |
| score | 正的分数增量/100 |
| coins | 金币增量×5（包含计数回绕处理） |
| powerup | 道具等级变化×5 |
| completion | 首次拿旗+50 |
| death | dying/dead时-25 |

分量相加后，NESEnv每原始帧裁剪到[-15,15]；所以death=-25不意味着实际单帧返回-25。之后包装器对重复帧求和，决策奖励也不等于仍被限制在[-15,15]。

来源位置：`.venv/Lib/site-packages/gym_super_mario_bros/smb_env.py`的`_get_reward`及各分量；裁剪在`nes_py/nes_env.py`的step。它们属于固定依赖，不是本项目config.py中的自定义常量，也不同于旧版7.3.0。

**只修改config.death_penalty、step_penalty、success_bonus、stall_penalty_max，不会改变当前native奖励。** 若要新设计奖励，应在新实验中选择/实现包装器并记录语义，而非以为调了这些值就生效。

### 7.2 progress：历史可选奖励

```text
progress = progress_reward_weight × max(0, new_max_x - old_max_x)
event = 成功时+success_bonus，否则自然终止时-death_penalty
卡住截断另减stuck_penalty
stall = -stall_penalty_max × clip((stall_steps-stall_grace_steps)/stall_ramp_steps,0,1)
reward = progress - step_penalty + event + stall
```

新最远位置增长会清零stall计数；回退后重走不重复发进度奖励。成功时额外stall扣分为0。普通time_limit截断不会自动套用死亡处罚。

这不是“同一只怪撞多次就加罚”：它只识别连续无新进度，不能识别错误原因。必要等待/回退也可能被计为停滞。历史实验没有证明累进处罚带来整体提升，不能把加重罚分当成已验证修复。

## 8. 回合结束、截断与成功定义

`MarioObservation.step`按代码顺序检查：

1. flag_get令terminated=true，成功是拿旗，不等待完整城堡动画。
2. 原始环境terminated：成功或game_over。
3. 原始truncated：environment_limit。
4. 连续stuck_steps无新最远位置：stuck截断。
5. 决策数达到max_episode_steps：time_limit截断。

自然终止与人为截断分别传给SB3。向量环境会在done后重置并保留terminal_observation，SB3对TimeLimit截断做价值bootstrap。**把stuck当截断意味着它不是价值为零的真正终局**；这会影响学习目标，值得审查，但本次没有改成terminated。

failure_type用time=0与y_viewport>1区分timeout/pit，剩余归surface_death；截断也按原因记录。surface_death只是代理，不能精确称为撞某个小怪。日志中pit少，可能是更早就地面死亡，不一定更会跨坑。

## 9. 从train.main跟踪训练

### 配置优先级

```text
TrainConfig默认值 → JSON覆盖 → 命令行steps/device覆盖 → validate
```

resume未传config时读取模型旁的config；init-from不会自动选用来源config。`--steps`始终表示本段新增预算。运行目录会拒绝覆盖，并写完整config和包版本。

### 三种初始化

| 方式 | 网络 | 优化器/计数 | 限制 |
|---|---|---|---|
| 不传来源 | 随机初始化 | 新 | 主线从头训练 |
| resume | 加载 | 恢复；CLI参数仍可覆盖部分PPO设置 | 环境签名必须一致，模拟器和随机流重新初始化 |
| init-from | 只迁移网络权重 | 新，从0计步 | 检查动作与表示；仅特定追加动作通道情况扩展NatureCNN首层 |

签名不是所有超参数的冻结锁；学习率等不在签名中。也不是对依赖版本、数据文件内容做哈希验证。ContextCNN结构改变/额外通道的任意迁移没有通用适配器，不能把NatureCNN扩展逻辑当成任意网络转换工具。

### 采样和更新

当前`4×2048=8192`条经历组成一个rollout。SB3存obs、action、reward、episode_start、value、log_prob，计算GAE/returns，再打乱成1024条的小批次，最多10遍，故最多80次小批次更新/rollout。KL提前停止时少于这个数。

简化公式（实际还要区分自然终止与截断）：

```text
delta_t = r_t + gamma × V(s_next) - V(s_t)
A_t = delta_t + gamma × gae_lambda × A_next
ratio = exp(new_log_prob - old_log_prob)
policy_loss = -mean(min(ratio*A, clip(ratio,1-eps,1+eps)*A))
loss = policy_loss + vf_coef*MSE(returns,value) - ent_coef*entropy
```

本机SB3默认对优势做标准化，但并未由本项目安装奖励/回报归一化包装器；默认也没有设置clip_range_vf。KL判断实际为approx_kl>1.5×target_kl，日志Early stopping是结束当前轮优化，不是整个训练退出。

代码位置：`.venv/Lib/site-packages/stable_baselines3/common/on_policy_algorithm.py`、`common/buffers.py`、`ppo/ppo.py`。本项目没有修改依赖实现。

## 10. 评估回调与模型选择容易误读的地方

`_on_step`在一次向量step后执行一次，累计步数加worker数量。它先收集录像/成功事件，再看STOP，再按累计步数触发评估。

- 阶段默认确定性：取最大概率动作。
- 配置的stochastic另按概率采样，用torch.random.fork_rng避免改变训练随机数状态。
- **best_model排序仅使用确定性(success_rate,mean_max_x,mean_reward)**，采样结果不参与排序。
- 阶段checkpoint在采样回调中保存；如果刚好结束rollout，随后仍有参数更新。因此同计数的checkpoint与last可以不同。
- 初始权重也参与best；timesteps=0足以说明从头运行的初始权重未被替代。续训初始计数非零，不能用“非零”反推本段一定有提升。
- 多段训练的best只在各段内部比较；代码没有自动挑选跨段全局最佳。

`training_success_first/latest`来自训练采样完整起点成功，不是确定性best，也不保证通关率高。first指本运行目录首次快照，latest会覆盖；历史第一段273220步的成功录像没有对应的精确权重快照。不得把后续first命名误认为全系列第一次成功。

## 11. evaluate_policy与三种种子

`evaluate.py`先加载模型旁的config，再PPO.load，最后设置torch种子。普通CLI的环境种子是config.seed+10000+局序号；策略随机流在一组局中延续。因此重复同一条stochastic命令可能重现同一条失败轨迹。

`robustness.py`使用参数seed作为环境种子起点，关闭课程，强制随机流版本2：

| 协议 | 重复原始帧数 | sticky概率 |
|---|---|---|
| clean | 固定4（主线配置） | 0 |
| timing | 3–5 | 0.1 |
| stress | 2–6 | 0.2 |

采样模式另逐局固定策略种子=环境seed+1000000，避免前一局长短改变后一局随机序列。环境随机化、策略采样、训练初始化是不同来源的随机性。

所有这些还是同一地图；换种子不自动生成新地形。完整统计与仅首局录像也要区分。用户关窗的半局不进入成功率分母。

## 12. 当前主线参数速查：在哪生效

| 参数 | 主线值 | 生效位置/作用 |
|---|---:|---|
| env_id / actions | 1-1-v0 / simple | make_env创建关卡与七动作映射 |
| frame_skip / frame_stack / image_size | 4 / 4 / 84 | MarioObservation的时间与输入 |
| max_episode_steps / stuck_steps | 4500 / 300 | 决策上限/新最远距离停滞上限 |
| n_envs / n_steps | 4 / 2048 | 并行worker/单worker每轮采样 |
| batch_size / n_epochs | 1024 / 10 | PPO小批次大小/最多优化遍数 |
| learning_rate / lr_final_fraction | 0.0003 / 1 | 恒定学习率；不是每段降到零 |
| gamma / gae_lambda | 0.95 / 0.95 | 折扣与优势传播 |
| ent_coef | 0.1 | 鼓励动作分布保持探索，不是跳跃奖励 |
| clip_range / target_kl | 0.1 / 0.03 | 限制策略更新；KL可提前结束优化 |
| vf_coef / max_grad_norm | 0.5 / 0.8 | Critic损失权重/梯度范数上限 |
| total_timesteps | 1048576 | 第一段计划总采样预算；分段CLI会覆盖 |
| eval_every / eval_episodes / eval_stochastic_episodes | 65536 / 8 / 8 | 本段评估间隔/两种策略样本数 |
| seed / device / torch_threads | 2027 / auto / 默认2 | 初始化/GPU选择/CPU线程 |
| reward_mode | native | 不安装ProgressReward |
| record_progress / stop_on_success | true / false | 纪录录像/是否评估全成功后早停 |

其余开关及生效条件：

| 参数组 | 何时生效 | 当前状态 |
|---|---|---|
| progress_reward_weight、step_penalty、death_penalty、success_bonus、stuck_penalty | reward_mode=progress | 未使用 |
| stall_grace_steps、stall_ramp_steps、stall_penalty_max | progress且上限>0 | 未使用 |
| jump_hold_steps | >0才装JumpRelease | 0 |
| frame_skip_jitter | >0才随机重复帧数 | 0 |
| sticky_action_probability | >0才延续前一命令 | 0 |
| curriculum_probability/path/wait_frames | 训练log_dir且概率>0 | 0/null，不读数据 |
| curriculum_allow_failures、failure_backtrack_min/max | 失败课程加载/准备 | 未使用 |
| randomization_version | 扰动的随机流派生版本 | 主线不启用扰动，版本无实际影响 |
| include_previous_action | 追加动作平面 | false |
| max_pool_frames | 合并末两原始帧 | false |
| cnn_architecture | nature/context与policy_kwargs | nature |

加新参数不只是修改dataclass：需要校验、使用位置、签名、记录、测试及文档。JSON不允许注释，不要往配置里加入`//`或说明字段，否则load会报错。

## 13. 怎样读结果目录

| 文件 | 能证明什么/不能证明什么 |
|---|---|
| config / versions | 实际配置与依赖，不保证GPU逐比特确定性 |
| summary | 本段实际新增/累计步数、before/after、是否中断；after是last |
| monitor/env_*.monitor.csv | 完成回合、起点、最远距离、success与失败类型 |
| evaluations.json / best_model.json | 阶段评估与本段确定性best依据 |
| checkpoint_N.zip | 当时保存的网络/优化器，不保证恰好采样更新之后 |
| last_model.zip | 退出时状态，适合同语义续训，不保证最好 |
| training_success_first/latest.zip | 对应训练成功采样时策略，不等于独立验证成功率 |
| training_successes.jsonl | 本段完整起点成功事件、worker与累计计数 |
| progress_videos.jsonl / progress_videos/ | 刷新纪录视频，非所有回合、非每次向右移动 |
| initial/final/eval_*.mp4 | 评估首局，不能替代全部局统计 |
| learning_curve.png | 已保存评估曲线，尾点可能退化 |
| runs/_index/ | 文件状态索引，不是进程探测器 |

STOP结束时可能只收集了部分rollout，它会计入采样步数，但未必参与一次完整梯度更新。总步数不是更新次数。强杀/断电不保证保存，正常close才会补存partial录像。

只读检查示例，不启动训练：

```powershell
Set-Location E:\supermario
Get-Content configs/jusway-inspired.json
Get-Content runs/jusway-inspired-v1-continued/best_model.json
Get-Content runs/jusway-inspired-v1-continued/training_successes.jsonl
Get-Content runs/jusway-inspired-v1-continued/summary.json
```

## 14. 为优化预留的检查清单（假设，不是已证明的原因）

| 实际现象 | 先查什么 | 修改位置 |
|---|---|---|
| 调处罚参数没变化 | 是否native、包装器是否安装 | config、make_env、ProgressReward |
| 采样走远而贪心撞怪 | 动作概率、两种模式成绩、best排序是否匹配用途 | evaluate、EvaluationCallback |
| 顶住水管连续按A | 是否松A、输入是否包含按键状态；不要直接归因“害怕” | MarioObservation、策略输入 |
| 坑边没起跳 | 蓄速/起跳/释放的动作时序与画面栈 | 诊断轨迹、输入与动作接口 |
| rollout成功但验证失败 | 是否课程局部成功、种子、探索分布差异 | Monitor、评估与快照 |
| 惩罚变大后更早死亡 | 是否用冒进死亡换取结束停滞，距离分布/失败类型 | 新实验奖励设计 |
| loss大但reward升 | value_loss、回报尺度、KL、entropy分别读；总loss不是通关率 | SB3损失和ppo_parameters |
| 不同地图/时序表现差 | 训练分布是否覆盖、是否独立测试 | 新配置与robustness |

目前未实现：显式怪物/地面检测器、碰撞原因精确归因、循环记忆网络、世界模型、多关卡调度、自动纠错/调参、奖励归一化、跨运行自动选全局best。除特定首层扩展外也没有通用模型迁移器。不要依据模块名字误认为已有这些能力。

每轮只提出可检验假设，保存基线，明确改变哪些因素与预算；先按验证选候选，再读取独立验收。旧模型、失败实验和视频继续保留。是否训练或改算法，由你审阅后决定，本次不执行。
