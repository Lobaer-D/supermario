# 1-1 单关通关模型（冻结）

## 文件

| 文件 | 说明 |
|---|---|
| `model.zip` | 冻结的 PPO 权重，**不要覆盖** |
| `config.json` | 必须与 `model.zip` 放在同一目录；推理时自动读取 |
| `accept_cpu_5.json` | CPU 确定性验收 5/5 |
| `accept_gpu_3.json` | GPU 确定性验收 3/3 |
| `recheck_gpu_3.json` | 代码改动后再次 GPU 验收 3/3 |
| `verify_cpu_1.json` | 迁移到本目录后 CPU 复验 1/1 |
| `replay.mp4` | 一局确定性通关录像（350 决策步，23.4 秒） |
| `checksums.json` | 各文件的大小、MD5、SHA-256 |

- 关卡：`SuperMarioBros-1-1-v0`
- 动作：RIGHT_ONLY 5 动作（5 个，无左键）
- 确定性验收：**13/13 通关**，每局 `max_x=3161`、350 决策步、游戏内约 23.3 秒、回报 204.3
- 采样验收（仅参考，不是验收标准）：10 局通关 2 局
- 来源：`runs/stable-v1c` 训练中约 58–59 万步的一次成功采样快照；归档后逐个贪心复验筛出，
  冻结副本最初保存在 `runs/candidates/pass_163510/`。

## 使用

```powershell
# 看它玩一局
.\.venv\Scripts\python.exe -m mario_rl.evaluate `
  --model models/single-level/1-1/model.zip `
  --episodes 1 --render --device cuda

# 独立验收 5 局并录像
.\.venv\Scripts\python.exe -m mario_rl.evaluate `
  --model models/single-level/1-1/model.zip `
  --episodes 5 --device cuda `
  --video models/single-level/1-1/replay.mp4 `
  --output models/single-level/1-1/accept.json
```

Git Bash：`bash scripts/play.sh --episodes 1`（默认已指向本模型）。

## 约定

- 后续单关模型按 `models/single-level/<world>-<level>/` 存放，例如 `2-1`、`2-2`。
- 每个目录至少包含 `model.zip` 和 `config.json`；验收 JSON、录像、校验和一并保留。
- 训练目录（`runs/...`）里的 `last_model`/`best_model` 不等于验收模型；只有独立评估通过的
  冻结副本才放到本目录。
