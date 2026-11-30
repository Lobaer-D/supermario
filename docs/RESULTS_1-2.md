# 1-2 确定性通关结果（2026-11-30）

## 结论

已得到一份**冻结权重**，只输入当前游戏画面（84×84×4 灰度、4 帧叠放），用贪心动作
（`deterministic=True`，每步取策略概率最大的动作）稳定通过 Super Mario Bros 1-2。

| 项目 | 结果 |
|---|---|
| 模型 | `models/single-level/1-2/model.zip` |
| MD5 | `d9054a527a4d41cd2a361fd352584e2a` |
| 配置 | `models/single-level/1-2/config.json`（`right_left` 6 动作、跳帧4、叠4帧、84×84） |
| 确定性验收（CPU） | 5/5 通关 |
| 确定性验收（GPU） | 3/3 通关（迁移后再复验 3/3） |
| 迁移后 CPU 复验 | 1/1 通关 |
| 每局最远 x | 3161（关卡终点旗杆） |
| 每局决策步 / 游戏帧 | 389 步 / 1556 帧 |
| 游戏内用时 | 约 25.9 秒（15 fps 录像） |
| 平均回报 | 204.105 |
| 录像 | `models/single-level/1-2/replay.mp4` |

共 **12/12** 次确定性评估通关；不同评估种子轨迹一致（环境无粘滞动作、无时序抖动）。
按策略分布采样另做了 10 局，10/10 通关，说明动作分布已经很尖。

## 方法（重要：与 1-1 不同）

1-1 的冻结权重来自 PPO 训练中的采样通关快照，再逐个贪心复验。**1-2 不是这样得到的**：
纯 PPO 长时间训练后，贪心策略仍在两处失败之间摇摆（x=978 升降台死角 / x=904 撞敌），
采样最好也只到 x≈2480。最终采用“状态局部播种 → 路线搜索 → 蒸馏”：

### 1. 死角自救（状态局部行为克隆）

- `runs/diagnostics/seed_deadend_left.py` v3：用部署策略自己跑到 x=978 升降台死角，
  在死角内改按左键撤退，记录真实部署画面（DAgger 式），冻结 CNN、只训练动作头。
- 关键修正：早先版本的锚点数据把部署策略在死角里的贪心动作 `right+B` 也写成了标签，
  与“按左”演示直接冲突；现在锚点只保留 `y<100` 的主路线状态。
- 结果：贪心策略连续左移 15 步，`(958,143) → (893,79)` 回到上层平台。

### 2. 确定性路线搜索

`runs/diagnostics/build_route.py` 在每次死亡点前 2–24 个决策内局部搜索动作脚本
（直接按住、等待后起跳、先后退助跑再右跳等），择优拼接到路线，重复直至通关：

| 死亡点 | 拼接脚本 | 推进到 |
|---|---|---|
| x=896（升降台顶部蓝甲虫） | `start=101, wait4+rightAB` | x=1648 |
| x=1648 | `start=183, wait0+adv1+rightA` | x=2310 |
| x=2310（宽坑） | `start=264, left6+rightB4+rightA` | **x=3161 通关** |

最终路线 389 决策步：`runs/diagnostics/1-2-route/route.npz`、`overrides.json`。

### 3. 蒸馏回像素策略

`runs/diagnostics/distill_route.py` 冻结 CNN 与策略 MLP，只用路线状态预计算特征、
训练最后的动作头：389 个路线状态的贪心动作一致率 0.8817 → **1.0000**，
从关卡起点确定性重放通关。产物 `runs/diagnostics/1-2-route/model/route_policy.zip`
即冻结的 `model.zip`。

## 局限

- 这是**路线记忆型**确定性策略：在本次关卡布局和敌人时序下稳定通关，不代表对未见
  关卡的泛化能力。多关卡泛化训练仍在 `runs/generalize-4levels/` 单独进行（已暂停）。
- 训练奖励机制（混合失败课程、上下文后退奖励、左键先验）都已写入代码和配置，
  但最终突破来自搜索+模仿，而不是 PPO 自己从奖励中学到完整路线。
- 动作分布很尖（采样 10/10 通关），若初始状态或敌人相位变化，没有证据表明仍能通关。

## 复现

```powershell
# 确定性验收（读取模型旁的config.json）
.\.venv\Scripts\python.exe -m mario_rl.evaluate `
  --model models/single-level/1-2/model.zip `
  --episodes 5 --device cuda `
  --video models/single-level/1-2/replay.mp4 `
  --output models/single-level/1-2/accept.json

# 打开窗口观看
.\.venv\Scripts\python.exe -m mario_rl.evaluate `
  --model models/single-level/1-2/model.zip --episodes 1 --render
```

## 证据与过程文件

| 路径 | 内容 |
|---|---|
| `runs/diagnostics/1-2-seed3/` | 死角自救播种（修正锚点冲突后的 v3） |
| `runs/diagnostics/1-2-route/` | 路线搜索结果、每步截图、`route.npz`、蒸馏模型 |
| `runs/stable-1-2-mixed/NOTE.md` | 混合课程 131k 停止时的统计与播种结论 |
| `docs/UPSTREAM_1-2_REVIEW.md` | 1-2 各轮实验的完整追加记录 |
| `models/single-level/1-2/checksums.json` | 冻结目录各文件 MD5/SHA-256 |
