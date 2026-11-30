# 1-1 确定性通关结果（2026-11-27）

## 结论

已得到一份**冻结权重**，在无脚本、无动作回放、只输入当前游戏画面的条件下，用贪心动作
（`deterministic=True`，即每步取策略概率最大的动作）稳定通过 Super Mario Bros 1-1。

| 项目 | 结果 |
|---|---|
| 模型 | `models/single-level/1-1/model.zip` |
| MD5 | `1e95e44114dd6ed18b4539a1854ec49a` |
| 配置 | `models/single-level/1-1/config.json`（RIGHT_ONLY 5 动作、跳帧4、叠4帧、84×84） |
| 确定性验收（CPU） | 5/5 通关 |
| 确定性验收（GPU） | 3/3 通关（代码改动后另复验 4/4） |
| 每局最远 x | 3161（关卡终点旗杆） |
| 每局决策步 / 游戏帧 | 350 步 / 1400 帧 |
| 游戏内用时 | 23.3 秒（录像 23.4 秒，15 fps） |
| 平均回报 | 204.3 |
| 录像 | `models/single-level/1-1/replay.mp4` |

12 次确定性评估的轨迹逐帧一致（不同评估种子也一致），因此这里的“稳定”是同一权重、
同一环境的可重复通关，而不是“多次采样中偶尔成功”。

对照：同一模型按策略分布采样（`--stochastic`）10 局通关 2 局，平均最远 x=2058，
失败类型为 5 次撞怪、3 次掉坑。**部署/验收使用确定性动作**，采样评估只用于说明
策略仍保留随机性。

## 方法

最终配置见 `configs/stable-v1.json` / `configs/stable-v2.json`，核心是：

- **输入**：只给模型 4 帧灰度 84×84 画面；x 坐标、敌人位置等 `info` 只用于奖励和记录，
  不进入网络。
- **动作**：`RIGHT_ONLY` 5 个动作（noop、右、右+A、右+B、右+A+B），不预设动作序列。
- **自动松 A**：`jump_hold_steps=6`，限制连续按 A 的决策步，避免动作采样后一直按住跳跃。
- **奖励**：只按**新最远 x**给 0.05/像素的进度奖励，另有步数、死亡、通关和停滞惩罚。
- **课程**：40% 的训练回合从成功轨迹的中后段状态开始，其余从关卡起点开始；评估始终从起点。
- **PPO**：从上一轮 PPO 权重热启动（不是行为克隆），`batch_size=256`、`n_epochs=10`
  提高每批数据的更新次数；熵系数按累计进度从 0.01 退火到 0.001；学习率线性衰减到初值的 20%。
- **快照筛选**：训练中每次从起点采样通关时，保存当时权重（`training_success_latest`）。
  策略在采样时能通关、但贪心动作可能因动作概率边际太窄而失败，因此把成功快照归档后
  **逐个用贪心策略复验**，命中者冻结。本次通过的权重就是在约 58–59 万步的一次成功快照中筛出的。

训练中新增了可选的 `validate_success_snapshots`（见 `configs/stable-v3.json`）：
每次采样通关后立即用贪心策略复验同一权重，复验通关则保存 `deterministic_pass` 并停止训练。
本次结果由事后的 `runs/diagnostics/batch_eval.py` 批量复验得到，机制相同。

## 复现

```powershell
# 确定性验收（读取模型旁的config.json）
.\.venv\Scripts\python.exe -m mario_rl.evaluate `
  --model models/single-level/1-1/model.zip `
  --episodes 5 --device cuda `
  --video models/single-level/1-1/replay.mp4 `
  --output models/single-level/1-1/replay.json

# 打开窗口观看
.\.venv\Scripts\python.exe -m mario_rl.evaluate `
  --model models/single-level/1-1/model.zip --episodes 1 --render
```

## 训练过程与证据

| 运行 | 说明 | 结果 |
|---|---|---|
| `runs/stable-v1` | 6 环境首轮 | 13 万步被系统内存回收 |
| `runs/stable-v1b` | 4 环境低内存续训 | 确定性最好 x=2469（掉坑），采样持续通关 |
| `runs/stable-v1c` | 提高更新/数据比（256×10） | 约 58–59 万步筛出确定性通关权重 |

`runs/stable-v1c/training_successes.jsonl` 记录了每次采样通关；`evaluations.json` 记录了
周期性贪心评估。关键区别是：采样通关率高不代表贪心通关，最终验收只看贪心。

## 局限与下一步

- 采样策略仍有 80% 的回合失败，说明动作分布还不够尖；不影响确定性验收，但说明策略尚未收敛到唯一路线。
- 尚未加入左键。当前 5 动作已能通关；若后续要提升空中避让和鲁棒性，按计划在冻结模型上
  追加第 6 个左动作、新动作初值压低后微调，并重新验收，避免污染当前通关权重。
