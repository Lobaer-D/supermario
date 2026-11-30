# 第一关训练优化与录像复现

当前训练方向见 [根据画面应对敌人变化](ADAPTIVE_TRAINING.md)。以下保留 v1–v3 历史实验；自动松 A 辅助不是当前主线，adaptive 关闭它，由网络学习按下与释放。

## 旧实验暴露的问题

`runs/quick/summary.json`：262144决策步，最终确定性策略最远x314；中途最佳x434；训练1925回合无通关，探索曾到x2470。旧最终视频31帧/15fps=2.067秒，完整记录了快速死亡。训练日志approx_kl最高0.237，最后熵约0.161，提示更新波动和动作过度集中；单个实验不能证明唯一根因。

## 本轮假设与调整

使用成熟SB3 PPO继续训练工程，**新配置从头训练**。本轮是联合改进实验，不能将改进单独归因于某一个参数。

| 项目 | 旧配置 | 优化配置 |
|---|---|---|
| 动作 | SIMPLE 7种 | RIGHT_ONLY 5种，适合1-1向右前进 |
| 奖励 | 当前模拟器原生奖励 | 新纪录位移奖励、死亡/成功事件与时间成本 |
| 学习率 | 固定2.5e-4 | 1e-4线性降至3e-5 |
| 策略裁剪 | 0.2 | 0.1 |
| KL限制 | 无 | target_kl=0.02，SB3按其机制提前结束本轮更新 |
| 探索熵系数 | 0.01 | 0.02 |
| 每环境rollout | 256 | 512 |
| 阶段评估 | 每65536步，确定性 | 每32768步，确定性3局+采样3局，均录像 |

每次决策奖励为：

```text
0.05 × max(0, 本局新最远x - 上一次最远x)
- 0.01 每步成本
- 5    死亡时
+ 20   通关时
- 2    因长时间无新进度而截断时
```

回退后再走回原位置不重复付奖励；不为按跳跃键本身付奖励，不硬编码第一个敌人的坐标或跳跃时机。金币/分数不再直接影响此奖励，原生回报另存为`raw_reward`供分析。**奖励改了，所以跨实验比较成功率、最远位置和录像，不能直接比较reward大小。**

旧配置默认仍使用native奖励。reward_mode与相关参数加入续训签名，防止改变奖励含义后无意继续同一实验。

## 运行命令（项目根目录，PowerShell）

环境安装见 [REPRODUCE.md](REPRODUCE.md)。无需重装CUDA或Python。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
# 真实多进程、奖励与录像冒烟测试；目录必须是新名字
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/optimized.json --steps 2048 --run-dir runs/optimized-smoke
# 第一阶段，从头训练262144步
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/optimized.json --run-dir runs/optimized-v1
```

`stop_on_success=true`时，阶段独立确定性评估的3个回合全通关会提前结束训练。它验证固定关卡的可重复重放，不等同于跨地图泛化。仍要在训练结束后单独加载模型验收。

v1实际结果：训练中已有通关，但最佳确定性策略仍为x594；后期熵约1.35，动作仍较分散，approx_kl约0.0006。下一轮使用`optimized-v2.json`，保持环境、动作与奖励不变，从v1最佳模型继续：学习率1.5e-4、最终比例0.5、n_epochs=8、ent_coef=0.005。假设是降低随机性、增加每批数据的有效优化，同时保留KL限制；不能预先保证通关。

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --resume runs/optimized-v1/best_model.zip --config configs/optimized-v2.json --run-dir runs/optimized-v2
```

本次新增预算单独计量。SB3续训将新增预算累加到已有步数上计算学习率剩余比例，不等同于无缝继续旧日程，也不是严格从初始学习率重新衰减。模拟器重新初始化，不保证与不中断训练轨迹完全相同。算法细节见 [ALGORITHM.md](ALGORITHM.md)。

## 训练中每次前进纪录录像

训练中的每个并行环境缓存当前整局JPEG画面。**当该环境刷新自己的最远距离纪录，回合结束时保存完整MP4**，包含起点、前进过程及最后一帧；未破纪录的回合不写视频。这样不会给每一个前进像素都创建碎片文件。

```powershell
Get-ChildItem runs/optimized-v1/progress_videos
Get-Content runs/optimized-v1/progress_videos.jsonl
```

文件示例：`worker1_episode000004_x00898.mp4`表示第1号环境、第4回合、最远x898。JSONL记录累计训练步数、环境编号、位置、成功与结束原因；`global_record=true`表示还刷新了所有环境中的全局纪录。

当前代码在关闭训练环境时还会补存刷新worker纪录的未完成回合，文件带`_partial.mp4`及同名JSON，标记`partial=true`和`reason=training_end`，随后补入索引。这是未完成片段；强杀进程或断电不保证补存。早于此修复启动的训练不具备关闭补存功能。

列出全局前进纪录：

```powershell
Get-Content runs/optimized-v1/progress_videos.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object global_record | Select-Object timesteps,max_x,path
```

打开最新一段全局纪录录像：

```powershell
$LatestRecord = Get-Content runs/optimized-v1/progress_videos.jsonl | ForEach-Object { $_ | ConvertFrom-Json } | Where-Object global_record | Select-Object -Last 1
Start-Process -FilePath $LatestRecord.path
```

训练录像展示实际探索，不一定能被确定性策略稳定复现。阶段评估录像为`eval_步数_deterministic.mp4`和`eval_步数_stochastic.mp4`，每种模式保存第一个回合；指标包含所有评估回合。`best_model.json`指出最佳模型所在步数和评估结果。

## 第一关验收

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v1/best_model.zip --episodes 5 --video runs/optimized-v1/accepted.mp4 --output runs/optimized-v1/accepted.json
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v1/best_model.zip --episodes 10 --stochastic --output runs/optimized-v1/accepted-stochastic.json
.\.venv\Scripts\python.exe -m tensorboard.main --logdir runs --host 127.0.0.1
```

应同时检查`success=true`、`reason=success`、`success_rate`与完整录像中的旗杆终点。采样策略成功率单独报告，不与确定性混为一个数字。若继续到v2，把路径换成v2。

## v3：针对第二个水管卡住的优化

用户反馈已复现：v1在x594持续选择`right+A`，最后100次决策都未松键。v2最佳策略已经越过第二个管道，但在x708附近遇敌死亡。诊断文件在`runs/pipe-diagnosis/`，包含每步动作概率、位置与截图。

测试最大跳跃按住时长后，采用`jump_hold_steps=6`：连续按A六次决策后释放一次，保留方向与B；不使用地图坐标或敌人位置。原v2最佳权重加此控制规则，确定性最远x从708增加到1665。2048步真实GPU冒烟后为1668，说明第二个水管已经越过；仍需训练后续障碍，不能据此宣布通关。

动作语义改变，因此本轮使用`--init-from`只迁移网络权重，新建优化器、从0计步。`--resume`会校验并拒绝静默改变`jump_hold_steps`。相同环境继续训练才使用`--resume`。

```powershell
# 本机已存在的目录请不要重复使用，复现时改一个新名字
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/optimized-v3.json --init-from runs/optimized-v2/best_model.zip --steps 2048 --run-dir runs/optimized-v3-smoke
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/optimized-v3.json --init-from runs/optimized-v2/best_model.zip --run-dir runs/optimized-v3
```

v3采用lr1e-4降至3e-5、n_epochs=4、ent_coef=0.005、clip0.1、target_kl=0.015，每16384步评估确定性3局及随机3局，预算262144步。奖励仍为同一progress公式；变化主要是控制规则和微调配置，不是通过增加水管坐标奖励刷分。初始模型参与最佳选择并保存`initial.mp4`，因此训练退化时仍保留更好的起点。

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v3/best_model.zip --episodes 5 --video runs/optimized-v3/accepted.mp4 --output runs/optimized-v3/accepted.json --device cpu
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v3/best_model.zip --episodes 10 --stochastic --output runs/optimized-v3/accepted-stochastic.json --device cpu
```

Git Bash查看新模型：

```bash
cd /e/supermario
bash scripts/play.sh --model runs/optimized-v3/best_model.zip --episodes 1
```

仅复现历史v3、增加其预算时，保留v3控制规则；当前主线请使用adaptive：

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --resume runs/optimized-v3/best_model.zip --steps 262144 --run-dir runs/optimized-v3-continued
```

## 依据

[SB3 PPO参数](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)提供target_kl、clip_range、ent_coef与学习率计划；[实验建议](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html)强调独立评估、多个训练种子、足够预算与训练不稳定性。实际API以本项目固定安装的SB3 2.7.1源码和测试为准。
