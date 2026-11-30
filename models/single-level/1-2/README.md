# 1-2 单关通关模型（冻结）

## 文件

| 文件 | 说明 |
|---|---|
| `model.zip` | 冻结的 PPO 权重，**不要覆盖** |
| `config.json` | 必须与 `model.zip` 放在同一目录；推理时自动读取 |
| `accept_cpu_5.json` | CPU 确定性验收 5/5 |
| `accept_gpu_3.json` | GPU 确定性验收 3/3 |
| `recheck_gpu_3.json` | 迁移到本目录后 GPU 复验 3/3 |
| `verify_cpu_1.json` | 迁移到本目录后 CPU 复验 1/1 |
| `reference_stochastic_10.json` | 采样参考 10/10（不是验收标准） |
| `replay.mp4` | 一局确定性通关录像（389 决策步，约 25.9 秒） |
| `checksums.json` | 各文件的大小、MD5、SHA-256 |

- 关卡：`SuperMarioBros-1-2-v0`
- 动作：`right_left` 6 动作（RIGHT_ONLY 5 个 + 左键）
- 确定性验收：**12/12 通关**，每局 `max_x=3161`、389 决策步、游戏内约 25.9 秒、回报 204.105
- 采样验收（仅参考）：10 局通关 10 局；动作分布很尖，采样与贪心基本一致
- 输入：84×84×4 灰度像素，帧跳 4，帧叠 4；每步只看画面选动作，不回放固定动作

## 来源与方法（如实记录）

不是某次 PPO 训练中自发采样出的通关快照，而是“训练 → 状态局部播种 → 路线搜索 → 蒸馏”：

1. 起点：`runs/stable-1-2-mixed/checkpoint_131072.zip`（1-1 权重迁移 + 1-2 混合课程）。
2. 死角自救：`runs/diagnostics/seed_deadend_left.py` v3 用 DAgger 式演示
   （让部署策略自己走进升降台死角，再按左键撤退，记录真实画面）冻结 CNN 只训动作头。
   修正了此前锚点把死角画面标成 `right+B` 的标签冲突后，贪心策略连续左移 15 步
   `(958,143)→(893,79)` 从死角爬回上层平台。
3. 其余死亡点（896 蓝甲虫、1648、2310 宽坑）：`runs/diagnostics/build_route.py`
   在死亡点前 2–24 个决策内局部搜索动作脚本（含“先后退助跑再右跳”），逐个拼接到通关，
   得到 389 决策步的确定性路线（`runs/diagnostics/1-2-route/route.npz`）。
4. 蒸馏：`runs/diagnostics/distill_route.py` 冻结 CNN 与策略 MLP，只训练动作头，
   在全部 389 个路线状态上贪心动作一致率 **1.0000**，确定性重放通关。

**局限**：这是路线记忆型确定性策略，证明的是本关卡贪心通关，不代表对未见关卡的泛化能力；
多关卡泛化训练仍在 `runs/generalize-4levels/`（已暂停）单独进行。

## 使用

```powershell
# 看它玩一局
.\.venv\Scripts\python.exe -m mario_rl.evaluate `
  --model models/single-level/1-2/model.zip `
  --episodes 1 --render --device cuda

# 独立验收 5 局并录像
.\.venv\Scripts\python.exe -m mario_rl.evaluate `
  --model models/single-level/1-2/model.zip `
  --episodes 5 --device cuda `
  --video models/single-level/1-2/replay.mp4 `
  --output models/single-level/1-2/accept.json
```

注意：`models/single-level/1-1/model.zip` 是另一个已冻结模型，本目录未改动它。
