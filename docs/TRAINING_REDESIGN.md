# 开源项目调研与当前版本训练方案

日期：2026-11-05。目标是在本机当前环境通过第一关，并逐步提高对敌人、陷阱和时序变化的适应能力。用户明确要求借鉴有效方法，无需完整复现旧依赖。

## 已核实的项目与规则

下表区分源码事实、作者自述和本机实验，不能把演示视频当成统一评估协议。

| 来源 | 实际训练规则/方法 | 对本项目的意义 |
|---|---|---|
| [jusway训练源码](https://github.com/jusway/RL_SuperMario/blob/main/train.py)及[工具类](https://github.com/jusway/RL_SuperMario/blob/main/util_class.py) | SB3 PPO，SIMPLE_MOVEMENT七动作，固定4帧、84×84灰度、4帧叠加；lr3e-4，gamma0.95，ent0.1，clip0.1，epochs10，targetKL0.03，梯度上限0.8；预算40e6 | 用户确认演示至少通过第一关，作为当前主线参考。RewardWrapper虽定义金币/死亡加减分，但make_env没有安装它，实际用环境原生奖励；不能误抄未启用的规则 |
| [vietnh1009训练](https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch/blob/master/train.py)、[环境](https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch/blob/master/src/env.py)、[网络](https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch/blob/master/src/model.py) | 默认simple七动作；四层3×3步幅2卷积；重复4帧并合并末尾两帧；原生奖励加分数差/40、终局±50，再除10；gamma0.9、lr1e-4 | 作者报告多关成功，但按world/stage分别训练，某些迷宫还有坐标规则，不代表单一模型跨关泛化。训练while True；num_global_steps参数用于评估进程，不能当成可靠训练总预算上限 |
| [PyTorch官方Mario教程](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html) | Double DQN、经验回放和目标网络；84灰度/4帧叠加；只有向右走和向右跳两动作；示例40局，建议长期训练40000局 | 说明简单动作也能学习，但不包含B加速，不能照搬为我们的宽坑控制方案。局数与PPO并行总步数也不能直接比较 |
| [mario-ai-trainer奖励](https://github.com/mgelsinger/mario-ai-trainer/blob/main/env_wrappers.py)及[训练器](https://github.com/mgelsinger/mario-ai-trainer/blob/main/trainer.py) | 距离差奖励，死亡-15、旗杆+15，裁剪±15；默认时间处罚0；末两帧max合并；PPO默认gamma0.9，预算5M，并有独立评估 | 不需要无限增加同类死亡处罚；重视奖励尺度、稳定训练和足够交互 |
| [terizx PPO](https://github.com/terizx/mario_ppo/blob/main/train.py)及[作者报告](https://github.com/terizx/mario_ppo) | 源码预算5M、gamma0.99、GAE0.95；作者报告后期较高通关率 | 自述成绩没有在本机复验，不把它当承诺；与其他实现共同说明约10万步通常只是试验预算 |
| [ICM原论文](https://arxiv.org/abs/1705.05363)、[大规模好奇心学习研究](https://arxiv.org/abs/1808.04355) | 用视觉特征的动作后果预测误差增加探索，研究包含Mario；也报告随机环境下的限制 | 属于未来可选路线，不把预测误差等同安全知识，也不在目前同时加入复杂内在奖励 |

以上是方法参考，不复制上游源码或权重，不安装它们的旧依赖。新视觉模块是独立实现的可选实验，不作为已经通关的模型。

## 本机版本差异

jusway requirements为gym0.21、gym-super-mario-bros7.3.0、nes_py8.2.1、SB3 1.6.0，训练ID是全游戏SuperMarioBros-v2。本机固定gymnasium1.2.3、gym-super-mario-bros9.1.0、nes_py9.0.1、SB3 2.7.1。当前包只注册v0，不能把v2名字直接改进配置运行。

当前原生奖励包括新最远进度、时钟变化、分数变化、金币、道具、通关和死亡；模拟器每原始帧最终裁剪至[-15,15]。这是本机9.1.0源码核实的行为，不能称为7.3.0完全相同的奖励。这里接受当前版本，并明确记录差异。

## 当前主线：先建立有效基础策略

配置为 [jusway-inspired.json](../configs/jusway-inspired.json)，从随机权重开始。恢复7动作：NOOP、右、右+A、右+B、右+A+B、A、左。原地跳与后退使模型具备更多恢复选择，不能断言它们是此前失败的唯一原因。动作编号变化，因此不得加载旧五动作模型。

采用标准SB3 NatureCNN，输入4张灰度图、固定跳帧4。关闭强制松键、随机跳帧、sticky、课程起点、额外停滞处罚及按键历史输入。使用当前环境原生奖励。先学会基础控制，再单独加入扰动验证适应性。

核心PPO参数参照jusway：lr3e-4、gamma0.95、GAE0.95、ent0.1、clip0.1、epochs10、targetKL0.03、vf0.5、梯度上限0.8。硬件适配为4个并行环境、每环境2048步、batch1024；原项目1环境单轮2048而batch8192大于rollout，不能按原数字盲目照搬。

阶段预算1048576总决策步（128个rollout），约419万原始帧，不是每个worker再乘一次。每65536步进行8局确定性/8局采样验证，保留所有检查点和独立录像。最佳模型按成功率、平均最远位置、回报依次选择，不仅看训练分数。相同干净起点的确定性轨迹可能重复，不能称为多地图泛化。

这条主线只是有依据的基线，不承诺100万步必过。若仍有持续学习趋势可追加同配置预算，先避免每10万步就换奖励、动作语义和优化器。若无趋势，再按独立对照评估小卷积、帧合并或记忆，而不是不断叠加规则。

## 已可执行的复现命令

先按 [环境安装教程](REPRODUCE.md) 完成本机版本安装，不用重新安装CUDA Toolkit。以下PowerShell命令在根目录执行，同名运行目录已存在时换名字。

```powershell
Set-Location E:\supermario
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/jusway-inspired.json --steps 8192 --run-dir runs/jusway-inspired-smoke
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/jusway-inspired.json --run-dir runs/jusway-inspired-v1
```

Git Bash：

```bash
cd /e/supermario
./.venv/Scripts/python.exe -u -m mario_rl.train --config configs/jusway-inspired.json --run-dir runs/jusway-inspired-v1
bash scripts/play.sh --model runs/jusway-inspired-v1/best_model.zip --episodes 5
# 概率采样与确定性分别观察
bash scripts/play.sh --model runs/jusway-inspired-v1/best_model.zip --episodes 5 --stochastic
# 请求正常停训并保存
touch runs/jusway-inspired-v1/STOP
```

```powershell
# 保持同一输入/动作/奖励语义继续训练，保留优化器；使用新目录
.\.venv\Scripts\python.exe -u -m mario_rl.train --resume runs/jusway-inspired-v1/last_model.zip --steps 1048576 --run-dir runs/jusway-inspired-v1-continued
# 冻结候选后，使用未参与训练选模的种子做三个时序协议验收
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/jusway-inspired-v1/best_model.zip --output-dir runs/robustness-jusway-90000 --episodes 20 --seed 90000 --device cpu
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/jusway-inspired-v1/best_model.zip --output-dir runs/robustness-jusway-stochastic-90000 --episodes 20 --seed 90000 --stochastic --device cpu
```

报告通关率、平均/中位最远位置、较差回合距离、到达较远位置的比例及失败类型。掉坑次数少也可能只是更早被怪撞死，不能单独作为安全改进。若已能通关，再以当前策略为起点、改变时序扰动做第二阶段训练；需显式init-from并另建配置/目录，不在运行中的模型上暗改环境。

## 备用视觉路线（尚未证明提高成绩）

代码包含可选max_pool_frames与cnn_architecture=context：末两原始RGB帧max合并，小卷积核逐层下采样，图像特征与上一动作one-hot分支分开后交给策略/价值MLP。这是针对视觉细节和控制状态的工程假设，不是已验证的“理解敌人”能力。

53项测试通过，其中验证闪烁帧保留、不跨决策泄漏旧帧、视觉与按键分支分离和模型保存加载。真实GPU32步代码冒烟完成于runs/perception-code-smoke，不能作为训练效果结论。当前主线不启用这些可选项，以免再次同时改变多个机制。

## 成功策略保存与本轮连续训练

训练探索在273220步出现一次完整起点到旗杆的成功，录像worker1_episode000383_x03161.mp4共490帧，末帧已核对。阶段确定性/采样评估当时仍无成功，不代表稳定通关。第一段没有成功事件权重快照，不能凭录像恢复当时精确策略权重。

为保留后续成功策略，回调新增`training_success_first.zip`（本段第一次完整起点成功）与`training_success_latest.zip`（本段最新成功，后续覆盖），事件记录在`training_successes.jsonl`。保存发生在采样后、参数更新前，课程局部成功不触发。第一关的完整起点成功与轨迹重放准备严格分开。策略仍按概率采样，保存权重不意味着同一CLI随机种子必然重现训练视频。

第一段通过STOP正常保存后从last_model续训至原总预算，保留优化器/参数计数，训练参数与动作/奖励不改。续训环境与随机数重新初始化，因此不是逐帧无缝继续；本次学习率恒定，不因分段重新衰减。目录为runs/jusway-inspired-v1与runs/jusway-inspired-v1-continued，实际总步数以两份summary核对，最后采满rollout可能略超预算。此主动分段原因记录在第一段diagnostics/stop_reason.json，不是用户要求暂停。

```powershell
# 仅举例，RemainingSteps应为1048576减去第一段total_model_steps。
$Previous=Get-Content runs/jusway-inspired-v1/summary.json | ConvertFrom-Json
$RemainingSteps=1048576-[int]$Previous.total_model_steps
.\.venv\Scripts\python.exe -u -m mario_rl.train --resume runs/jusway-inspired-v1/last_model.zip --steps $RemainingSteps --run-dir runs/jusway-inspired-v1-continued
```

已通过55项测试，包括完整起点成功保存首个/最新模型及课程成功排除；旧模型与录像保留。
