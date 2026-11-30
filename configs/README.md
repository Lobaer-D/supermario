# 配置导航

JSON名称是稳定实验ID，保留在本层便于命令引用；不复制相同配置到多个目录。运行实际配置会另存到每次实验目录。

| 配置 | 用途 | 状态 |
|---|---|---|
| jusway-inspired.json | 七动作、原生奖励、标准PPO，1048576步 | 历史主线 |
| stable-v1.json | RIGHT_ONLY、进度奖励、课程、熵退火，6环境 | 已验证通关的配方 |
| stable-v1-lowmem.json | 同 stable-v1，4环境低内存续训 | 历史实验 |
| stable-v2.json | 同 v1，batch 256 / 10 epochs 提高更新比 | 产出通关权重 |
| stable-v3.json | 同 v2，开启成功后贪心复验并自动停训 | 快照筛选续训配置 |
| probe-1-2.json | 1-1 权重迁移 1-2 的 65k 步探针 | 已完成，x 停在 258 |
| stable-1-2.json | 1-2 单关微调（150 万步） | 备用，未启动 |
| stable-1-2-explore.json | 1-2 高熵续训（0.05→0.005），计划 700k | 内存终止于 458,752 步，确定性 x=1125 撞敌 |
| stable-1-2-resume.json | 同 explore，n_envs=2 低内存续训 | 已停止（524k 回归 x=978） |
| stable-1-2-left.json | 追加左键（right_left），熵 0.03，1.5M 步 | 已停止：65k/131k 退化为升降台路线 |
| stable-1-2-left-tune.json | 同左键，低熵 0.005、lr 1e-5，从 x=1125 微调 | 已停止：65k/131k 均回到 x=978 |
| stable-1-2-frontier.json | 失败起点课程（1125 前 10–30 步），熵 0.02，lr 3e-5 | 已停止（196k）：贪心 978，采样最远 1954 |
| stable-1-2-jump.json | 起跳前课程（x≈860–908），概率 0.4，从 196k 权重续学 | 内存看门狗停止于 65,536 步 |
| stable-1-2-jump-lowmem.json | 同 jump，n_envs=1，熵末端 0.001 | 按用户要求切回 2 环境，已停止（未到首个检查点） |
| stable-1-2-jump-2env.json | 同 lowmem，n_envs=2 | 已停止（262k）：贪心 978→979，采样 10.8% 越过 1125 |
| stable-1-2-recover.json | 死角失败课程 + 课程回合后退奖励，从 262k 权重迁移，950k 步 | 已停止（131k）：练习回合全为负奖励，左键概率未上升 |
| stable-1-2-recover2.json | 同 recover，练习回合不扣停滞罚 + 左键 logit 先验 +5 | 内存看门狗停止（约 40k，未到检查点）：自救已学到（21/119 越过 979），但 +5 先验把开局贪心翻到 x=432 |
| stable-1-2-recover3.json | 同 recover2，左键先验降到 +3（小于路线最小间隔 3.87） | 已停止（262k）：贪心在 978/896–904 间来回翻，左键概率降至 0.04% |
| stable-1-2-mixed.json | stuck 死角 + 904 撞敌混合失败课程，后退 0.3/px 仅限 stuck 回合，左键先验 +3 | 已停止（131k）：死角课程 252 局无一越过 979，转状态局部播种（见运行目录 NOTE） |
| stable-1-3.json | 1-3 单关，从 1-1 冻结权重热启动，2 环境，200 万步，熵 0.04→0.004 | 已停止（约 459k）：贪心 x=783，卡在坑区 |
| stable-1-3-jump.json | 同 1-3，pit 失败课程（死亡前 10–30 步重置），熵 0.015→0.001，lr 3e-5 | 训练中 |
| generalize-4levels.json | 1-1/1-2/1-3/1-4 混合训练、左键、留出 2-1 | 已暂停（196k步） |
| smoke.json | 最小流程验证 | 工具配置 |
| quick.json / train.json | 初期短/长预算示例 | 历史基线 |
| optimized.json / optimized-v2.json / optimized-v3.json | 奖励微调与自动松键 | 历史实验 |
| adaptive.json | 时序扰动、课程起点 | 历史实验 |
| adaptive-memory.json | 添加上一实际动作 | 历史实验 |
| adaptive-stall.json | 仅累进停滞处罚 | 短程验证，未正式训练 |
| adaptive-pit-stall.json | 停滞处罚与掉坑前状态 | 已完成试验，未可靠胜过旧模型 |

新配置使用有意义的系列名，不能覆盖已有实验含义。调试临时配置放`runs/diagnostics/<名称>/`，不把一次性输入混入正式配置。改变动作编号、输入或奖励语义后必须使用新实验和显式初始化；同语义继续使用resume。
