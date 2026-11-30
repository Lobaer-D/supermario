# 按键历史输入与训练预算（2026-11-05）

上一轮adaptive-v2在81684步正常暂停并保存，最佳65538步评估平均x437.625、0/8成功；最终平均x312.125。没有完成计划196608步。动作诊断在x434卡住，187次决策中174次跑跳，提示静止画面难以区分A仍按住与刚松开。这个输入缺口是假设，需用实验验证。

## 实现

[adaptive-memory.json](../configs/adaptive-memory.json) 开启 `include_previous_action=true`。四个画面通道后追加五个上一动作one-hot平面，形状 `(9,84,84)`，值为0/255。reset记录NOOP；step记录经过sticky/可选松键包装器后实际执行的动作。没有加入敌人或地图坐标，自动松键保持关闭。这只提供上一动作，不是循环网络或完整游戏状态。

代码在 `MarioObservation._observation/reset/step`。旧配置默认关闭，旧模型仍可使用。新输入不能直接resume旧模型；显式init-from复制首层卷积的原图像通道，新增五个通道权重置零，其余权重复制，重建优化器与计步。迁移时预测与旧网络一致，随后通过PPO学习新通道。禁止在迁移时删除已经学习的动作历史通道。输入语义参与续训签名校验。

本轮保持奖励、课程比例和扰动不变，训练98304步，每16384步完整起点评估8局，另评估随机策略4局。这是探索性对照，不是严格等预算消融实验。

## 完整命令

先按 [从零安装教程](REPRODUCE.md) 创建环境；下列命令在PowerShell执行，同名目录已存在时换新名字。

```powershell
Set-Location E:\supermario
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive-memory.json --init-from runs/adaptive-v2/best_model.zip --steps 3072 --run-dir runs/adaptive-memory-smoke
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive-memory.json --init-from runs/adaptive-v2/best_model.zip --run-dir runs/adaptive-memory-v1
# 从随机权重开始时不需要旧实验模型：
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive-memory.json --run-dir runs/action-memory-from-zero
# 冻结模型后独立验收；三个协议均从完整起点出发，不执行课程前缀。
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/adaptive-memory-v1/best_model.zip --output-dir runs/robustness-adaptive-memory-60000 --episodes 20 --seed 60000 --device cpu
# 原模型的同协议对照
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/adaptive-v2/best_model.zip --output-dir runs/robustness-adaptive-v2-60000 --episodes 20 --seed 60000 --device cpu
```

Git Bash训练和演示：

```bash
cd /e/supermario
./.venv/Scripts/python.exe -u -m mario_rl.train --config configs/adaptive-memory.json --init-from runs/adaptive-v2/best_model.zip --run-dir runs/adaptive-memory-v1
bash scripts/play.sh --model runs/adaptive-memory-v1/best_model.zip --episodes 5
# 请求正常停训，随后等待last_model和summary保存。
touch runs/adaptive-memory-v1/STOP
```

PowerShell停训：`New-Item -ItemType File runs/adaptive-memory-v1/STOP`。训练与录像含正常起点和课程回合，`rollout/success_rate`混合二者，不能代表整关成功率；应看独立eval结果。

## 是否应增加训练步数

98304步用于检查趋势，不是充分收敛预算。[SB3官方训练建议](https://stable-baselines3.readthedocs.io/en/v2.7.1/guide/rl_tips.html)指出无模型强化学习可能需要数百万交互，并强调独立评估与不稳定性。这里预算为所有并行环境决策总数，一次约4个原始游戏帧，不能再乘6。

多个阶段的完整起点评估持续改善时，可分轮增加50万/100万新增步数；长期卡在同一处时先检查输入、探索和失败轨迹。预算与是否续训依据阶段验证，验收种子不参与挑选模型。保留最佳模型，最后模型可能退化。

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --resume runs/adaptive-memory-v1/best_model.zip --steps 500000 --run-dir runs/adaptive-memory-continued
```

会采满整个rollout，可能略超请求步数。续训学习率计划按新增预算重新计算，不等于从头执行同一条100万步学习率曲线。

本轮结果见 [实验记录](ADAPTIVE_RESULTS.md)。44项测试及真实GPU短训练已通过，包含相同画面下动作输入变化、sticky实际动作、首层扩展后预测一致和新优化器检查。

## 根据实际错误调整奖罚

目标是根据画面选择动作，减少小怪、陷阱造成的伤害，稳定前进，同时兼顾通关率。除了平均距离，应观察距离中位数、较差回合距离和失败类型，避免仅展示偶然最远的一次。

可对连续无新进度的无效操作设置逐渐增强、带上限的停滞处罚，保留短暂等待敌人的空间。不可跨回合无限累计同类死亡罚分，否则可能诱导停着不走，且奖励分布持续变化。同类失败也可以通过增加相关合法状态的训练覆盖来处理。当前surface_death仅是地面死亡代理，不能当成精确撞怪检测，更不能按未确认的敌人类型加罚。

本轮仅改变输入，不实施新的累进奖罚，避免混合变量。现有死亡/卡住处罚仍按adaptive配置。后续应在相同预算和多个种子下单独对照停滞处罚，并检查是否出现害怕前进、无意义跳跃等副作用。

策略采样与确定性策略分别验收。新版robustness支持以下附加模式，每局单独固定策略种子（环境种子+1000000），避免上一局长度影响下一局随机动作：

```powershell
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/adaptive-memory-v1/best_model.zip --output-dir runs/robustness-adaptive-memory-stochastic-60000 --episodes 20 --seed 60000 --stochastic --device cpu
```

命令中的模型可换成依据阶段验证选出的checkpoint；必须在查看独立验收前确定候选，不能用验收结果反复挑选。采样来自已学习的动作分布，不应与随机均匀按键基线混淆。当前45项测试通过。
