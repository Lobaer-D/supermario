# 根据画面应对敌人变化：训练与验收

2026-11-05当前方案新增自身上一实际动作输入；实现、完整命令和增加训练步数的判断见 [按键历史与训练预算](ACTION_MEMORY.md)。以下保留此前无按键历史的实验流程。

本轮目标是让策略在敌人接近、动作执行稍有延迟时，仍能根据连续画面选择起跳、继续按住或释放 A。通关率是结果指标，同时检查死亡原因与扰动后的退化。仅靠辅助规则到达更远位置，不足以证明这项能力。

## 已确认的问题

- v1 在水管前连续选择 `right+A`，没有释放 A，不能再次起跳。
- v2 越过第二个水管后在约 x708 处死亡。
- v3 加了每六次跳跃决策强制释放一次 A 的辅助。262144 步训练后最佳确定性位置 x1789，仍未通关。
- 关闭该辅助并加入时序扰动后，v3 权重在本轮训练种子下的初始评估平均仅 x313.875，8 局全部地面死亡。旧模型仍依赖辅助控制。
- 成功轨迹行为克隆实验曾提高固定路线距离，但独立确定性/随机评估仍为 0% 通关；不能据此声称学会应对敌人。本轮行为克隆不参与更新。

## 训练机制与边界

配置见 [adaptive.json](../configs/adaptive.json)，代码见 [randomization.py](../mario_rl/randomization.py)。网络只输入四张 84×84 灰度画面，没有敌人坐标、关卡进度或人工跳跃时刻输入。

`randomization_version=2` 为课程、跳帧抖动、sticky 动作分配不同的 `SeedSequence` 随机流，同种子仍可复现。历史版本1仅用于旧实验复现，避免两类扰动误用同一随机序列；版本也参与续训环境校验。

| 设置 | 当前值 | 目的 |
|---|---|---|
| 自动松 A 辅助 | `jump_hold_steps=0` | 由策略选择按下和释放 |
| 动作持续时间 | 每次随机 3–5 个原始帧 | 打破固定动作次数对应固定位置的关系 |
| Sticky action | 10% 概率沿用上一实际动作 | 模拟一次决策延迟，让策略观察后续画面修正 |
| 训练起点 | 40% 正常起点，60% 随机合法中途状态 | 增加后半段障碍与敌人的学习机会 |
| 起点等待 | 释放按键 1 帧，再随机等 0–12 帧 | 改变已生成敌人的相位 |
| 死亡惩罚 | 10 | 增加冒进失败的代价 |
| 卡住惩罚 | 5，150 决策无新进度截断 | 避免长期顶着障碍 |
| 折扣因子 | 0.995 | 更重视后续生存和进度 |
| 熵系数 | 0.015 | 保留不同跳跃/释放动作的探索 |

随机起点通过本项目模型自主探索得到的成功轨迹，在 `reset()` 内执行随机长度的前缀，准备合法模拟器状态。数据只有动作和种子，位于 [data/curriculum/1-1](../data/curriculum/1-1/README.md)。准备结束后完全交给当前 CNN 策略；不会在回合中继续播放前缀。准备期间的距离、奖励与步数不计入智能体回合。准备时若死亡，最多重试三次，然后回到正常起点。

单纯在 x40 随机等待不够：本机检查前 88 个原始帧尚未生成敌人，主要只改变计时器。这里在游戏中途和整局控制时改变时序，覆盖实际遇敌状态。

这仍是同一张 1-1 地图上的状态与控制扰动训练，不等于生成新地图，也不保证泛化到其他关卡。课程轨迹分布仍然有限；reset 后四张相同画面也暂时缺少运动历史，需要几次交互恢复。

奖励没有“按跳跃就加分”这一项，避免鼓励无脑连跳：

```text
r = 0.05 × 本次新增长的最远横坐标 - 0.01
    + 20（成功） / -10（死亡） / -5（卡住截断）
```

不同起点的回报不能直接比较。课程回合的 `max_x=3161` 可能只是从 x3000 走到终点，不能当成整关成功。验收一律从 x40 开始。

## 从零训练（PowerShell）

先按 [完整安装教程](REPRODUCE.md) 创建 `.venv`、安装固定依赖并确认 GPU。无需重新下载 CUDA Toolkit；使用 CUDA 版 PyTorch 即可。

```powershell
Set-Location E:\supermario
.\.venv\Scripts\python.exe -m mario_rl.doctor
.\.venv\Scripts\python.exe -m pytest -q
# 先验证完整流程；目录已存在时请更换名字
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive.json --steps 3072 --run-dir runs/adaptive-from-zero-smoke
# 随机权重开始；课程数据随项目提供，不需要先运行旧实验
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive.json --run-dir runs/adaptive-from-zero
```

默认预算 393216 是一轮试验预算，不是保证收敛的步数。从随机权重开始可能需要多轮训练。

## 本机本轮：从已有视觉权重开始

```powershell
Set-Location E:\supermario
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive.json --init-from runs/optimized-v3/best_model.zip --steps 3072 --run-dir runs/adaptive-smoke
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive.json --init-from runs/optimized-v3/best_model.zip --run-dir runs/adaptive-v1
```

`--init-from` 只复制网络权重，重建优化器和随机种子，步数从零开始。本轮关闭辅助跳跃并改变环境语义，不能用旧模型 `--resume`。相同新配置才能续训：

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --resume runs/adaptive-v1/best_model.zip --steps 393216 --run-dir runs/adaptive-v1-continued
```

Git Bash 对应正式训练命令：

```bash
cd /e/supermario
./.venv/Scripts/python.exe -u -m mario_rl.train --config configs/adaptive.json --init-from runs/optimized-v3/best_model.zip --run-dir runs/adaptive-v1
```

已有目录请换名字，程序拒绝覆盖。Ctrl+C 请求正常结束当前向量步并保存；直接强杀进程不能保证补存。

本机 v1 保存到32772步后，修正随机流与记录逻辑。本轮 v2 从该检查点的权重出发，重新建立优化器，用196608步进行有限预算对照：

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive.json --init-from runs/adaptive-v1/best_model.zip --steps 196608 --run-dir runs/adaptive-v2
```

以下查看和验收命令中的模型目录可换成 `adaptive-v2`。v1 中断没有生成最终 summary；可用的文件是 `best_model.zip`、`checkpoint_32772.zip` 及其评估，不要把它写成完成393216步。

后台终端中断不一定能把 Ctrl+C 交给 Python。当前版本支持在另一个终端创建 STOP 文件，训练收齐当前向量步后正常保存：

```powershell
New-Item -ItemType File runs/adaptive-v2/STOP
```

```bash
touch runs/adaptive-v2/STOP
```

随后等待 `last_model.zip` 与 `summary.json` 写完；新实验使用新目录。

## 观察训练

```powershell
Get-Content runs/adaptive-v1/evaluations.json -Tail 35
Get-Content runs/adaptive-v1/monitor/env_0.monitor.csv -Tail 10
.\.venv\Scripts\python.exe -m tensorboard.main --logdir runs/adaptive-v1 --host 127.0.0.1
```

`Monitor` 的 `start_x`、`curriculum_used` 区分完整起点与课程回合。`progress_videos.jsonl` 与 `progress_videos/` 保存刷新纪录的训练片段；课程片段会标注起点，不能充当完整通关证据。`eval_*_deterministic.mp4` 始终从关卡开头开始，是更直接的阶段检查。扰动时录像仍按平均 15fps 导出，时长是近似值，不能把录像帧数当成精确原始游戏帧数。

SB3 的 `rollout/success_rate`、`ep_rew_mean` 混合统计两类训练回合，**不代表整关通关率**。应使用 `eval/success_rate`、`evaluations.json` 和独立验收结果判断整关表现。

修正后的录像逻辑分开维护正常起点最远位置和课程起点之后的新进度；`global_record=true` 只用于正常起点回合。旧 v1 的混合索引需显式过滤 `curriculum_used=false`，不能直接比较。

死亡标签：`pit` 根据 `y_viewport>1` 估计掉坑，`timeout` 根据计时器为零识别；其余 `surface_death` 是地面死亡代理，可能包含撞怪等情况，不是精确的怪物碰撞检测。`stuck`、`time_limit`、`environment_limit` 也计入失败分类，避免遗漏未成功的截断回合。

## 独立验收：整关起点、三个固定协议

```powershell
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/optimized-v3/best_model.zip --output-dir runs/robustness-v3 --episodes 20 --seed 50000 --device cpu
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/adaptive-v1/best_model.zip --output-dir runs/robustness-adaptive-v1 --episodes 20 --seed 50000 --device cpu
```

从模型旁的配置读取图像/动作语义，强制禁用课程，从 x40 开始。使用确定性策略，随机性来自控制时序。三个协议：`clean`（固定4帧，无sticky）、`timing`（3–5帧，10%sticky）、`stress`（2–6帧，20%sticky）。每组种子 50000–50019，未用于本轮训练阶段选模型。旧 v3 保留其原有辅助松键规则，新模型关闭；这一差异也属于此次比较内容。

读取 `report.json` 的通关率、平均最远距离、失败类型，并观看各组首局录像。`clean` 重复相同轨迹不代表多个独立地图。20 局只是小样本筛查，后续应对冻结模型使用更多未参与调参的种子，并重复不同训练种子。不要根据本验收集反复选参数后还称其为独立测试。

## 用模型自动玩

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/adaptive-v1/best_model.zip --episodes 5 --render --device cpu
```

```bash
cd /e/supermario
bash scripts/play.sh --model runs/adaptive-v1/best_model.zip --episodes 5
```

模型旁的 adaptive 配置让正常演示也带训练时序扰动。策略自己决定按键；不会加载课程轨迹，也不会自动按固定路线跳跃。按 Q、Esc 或关闭窗口退出。

## 实测结果

`runs/adaptive-smoke` 已在 RTX 3070 Laptop GPU 完成 3072 决策步，验证多进程、课程起点、奖励、录像和保存流程。它不是训练效果结论。正式结果与扰动对照见 [本轮实验记录](ADAPTIVE_RESULTS.md)。

## 设计依据

控制随机化参考 [Revisiting the Arcade Learning Environment](https://arxiv.org/abs/1709.06009) 中的 sticky actions 思路；本项目在决策级施加10%/20%概率，并结合重复帧抖动，不声称复现论文的完整 ALE 评估协议。[Quantifying Generalization in Reinforcement Learning](https://arxiv.org/abs/1812.02341) 指出训练测试使用相同环境不足以说明泛化能力；本项目的时序验收范围也限于同一地图，不能替代新地图测试。
