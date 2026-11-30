# Mario RL Lab

在 Windows 上从零训练 Super Mario 单关策略的强化学习实验工程。借鉴 [jusway/RL_SuperMario](https://github.com/jusway/RL_SuperMario) 的思路，使用 Stable-Baselines3 的 PPO，重新编写配置、环境处理、实验管理、独立评估和录像代码。

目标是让数据流和实验结果容易理解、容易复现。不将短训练或某次成功录像解释为已经学会整局通关。

**已验证通关（2026-11-27）：** 冻结权重只读游戏画面、用贪心动作独立验收 **13/13 通关 1-1**，
每局 350 决策步（游戏内约 23.3 秒）。模型、录像与复现命令见 [1-1 结果报告](docs/RESULTS_1-1.md)。

**已验证通关（2026-11-30）：** 1-2 冻结权重贪心动作 **12/12 通关**，每局 389 决策步
（游戏内约 25.9 秒）。方法为“训练 → 死角行为克隆 → 路线搜索 → 蒸馏”，
局限说明见 [1-2 结果报告](docs/RESULTS_1-2.md)；模型在 `models/single-level/1-2/`。

**当前主线：** [参考jusway的百万步PPO方案](docs/TRAINING_REDESIGN.md)；产出通关权重的配方为
[stable-v1.json](configs/stable-v1.json)。[文档导航](docs/README.md)、[配置导航](configs/README.md)、
[目录规范](docs/PROJECT_LAYOUT.md) 区分当前方案与历史实验。

## 功能

- 原生 Gymnasium 接口，不依赖 Gym 0.21 / SB3 1.x。
- JSON 配置关卡、动作集、随机种子、预算和 PPO 参数。
- Windows spawn 多进程采样；GPU 或 CPU 自动选择。
- 共用环境工厂：灰度84×84、跳帧、CHW叠帧，统一训练与评估。
- 独立评估、随机基线、通关率、最远位置、TensorBoard和静态曲线。
- 定期检查点、最佳/最终模型、配置检查后的续训、MP4录像。
- 独立运行目录与完整环境版本记录。

## 快速开始（PowerShell）

需要 **Python 3.13 x64**。先进入本项目根目录。完整安装及排错见 **[从零复现教程](docs/REPRODUCE.md)**。

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation
.\.venv\Scripts\python.exe -m mario_rl.doctor
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m mario_rl.train --config configs/smoke.json --run-dir runs/smoke
.\.venv\Scripts\python.exe -m mario_rl.train --config configs/jusway-inspired.json --run-dir runs/training/jusway-inspired-example
```

已有同名运行目录时请换一个名字；程序会拒绝覆盖实验。

已有模型后，打开游戏窗口让AI自动玩、切换动作采样方式、保存录像和更换模型，见 [使用训练好的模型玩 Mario](docs/REPRODUCE.md#9-使用训练好的模型玩-mario)。

Git Bash可直接运行启动脚本（默认已验收通关模型、CPU、5局）：

```bash
cd /e/supermario
bash scripts/play.sh
# 只玩一局
bash scripts/play.sh --episodes 1
# 历史实验的best_model不保证通关；换模型时用 --model 显式指定
bash scripts/play.sh --model models/single-level/1-1/model.zip --episodes 1
```

```powershell
# 评估与录像（自动读取模型旁边的config.json）
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/quick/last_model.zip --episodes 5 --video runs/quick/replay.mp4 --output runs/quick/replay.json
# 打开游戏窗口查看模型
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/quick/last_model.zip --episodes 1 --render
# 查看训练日志；在浏览器打开命令输出的本地地址
.\.venv\Scripts\python.exe -m tensorboard.main --logdir runs --host 127.0.0.1
```

## 项目结构

```text
mario_rl/
  config.py       参数默认值、JSON读写和校验
  envs.py         画面处理、回合边界、单环境/多进程工厂
  train.py        PPO训练、检查点、评估回调
  evaluation.py   完整回合评估与录像
  evaluate.py     加载模型的命令行入口
  rendering.py    OpenCV游戏窗口，避开旧Pyglet兼容问题
  doctor.py       GPU计算与模拟器诊断
  report.py       静态学习曲线
  randomization.py 历史可选时序扰动与训练课程
  policies.py     可选实验视觉网络；当前主线用标准NatureCNN
  robustness.py   完整起点的三个时序验收协议
  collect_failures.py 历史失败轨迹采集工具
configs/          冒烟、短训练、正式训练示例
scripts/          安装、Git Bash游戏启动脚本及可选下载工具
tests/            配置、回合边界和续训兼容性测试
docs/             逐步复现教程、实验报告、实现记录
.github/workflows/ Windows CPU测试（不声称验证GPU性能）
runs/             本机实验产物，默认不入库
  _index/          本机实验状态与结果索引
```

## 学习顺序

当前主线参考jusway已通过第一关的PPO方法，在现有依赖版本下训练。源码对照、参数、版本差异和百万步命令见 [开源调研与训练方案](docs/TRAINING_REDESIGN.md)。

历史的停滞处罚、失败起点与按键历史实验保留在 [文档导航](docs/README.md)，当前主线不启用这些机制。

先读 `config.py`，再读 `envs.py` 的 `reset/step`，最后读 `train.py`。PPO内部由SB3实现；这里的“自己写”指训练工程，而不是另造一份PPO算法。

完整算法实现逻辑见 **[第一关 PPO 算法与代码实现详解](docs/ALGORITHM.md)**：从图像输入、奖励公式，到GAE、PPO损失、模型选择与录像。参数速查与扩展边界见 [代码阅读指南](docs/CODE_GUIDE.md)。

审查当前代码建议优先阅读 [详细代码结构与实现阅读手册](docs/CODE_GUIDE.md)：逐文件职责、调用图、输入形状、原生/自定义奖励、SB3更新位置及已知边界均按实际源码说明。2026-11-06这次仅补注释与文档，训练继续保持暂停。

环境返回 `(obs, reward, terminated, truncated, info)`。游戏结束是 `terminated`，预算/卡住截断是 `truncated`。SB3据此处理价值估计；不要把两者全部当成死亡。

每步网络输入为 `(4,84,84)` 的 `uint8`。CnnPolicy内部除255；本项目不提前归一化，避免重复处理。一次决策最多重复4个游戏帧，所以“环境决策步数”不是原始游戏帧数。

## 实验与限制

第一关优化版的奖励、PPO参数和**训练中刷新距离纪录自动录像**见 [优化复现说明](docs/OPTIMIZATION.md)。旧quick配置和旧模型仍可使用。

目标是根据画面应对敌人与环境变化；先建立基础通关策略，再逐步增加扰动。历史尝试及负面结果见 [完整实验记录](docs/ADAPTIVE_RESULTS.md)。

本机实验索引：运行`.\.venv\Scripts\python.exe scripts/index_runs.py`后查看`runs/_index/README.md`。索引不移动或删除实验；缺少summary的目录标记待核实。

实测配置与结果见 [实验报告](docs/EXPERIMENT.md)。评估默认是确定性策略；同一确定性关卡重复运行不等同于独立泛化试验。跨训练种子、其他关卡的泛化需要另外验证。

当前支持SMB1单关训练，不提供整局多关卡调度、自动调参、循环记忆网络或分布式训练。`stuck_steps`假设关卡主要向右推进；迷宫或需要长时间回退的关卡应增大或重设计这一规则。现代模拟器原生奖励与旧教程有差异，不直接横向比较回报数值。

## 许可与致谢

自行编写的源码采用 [MIT](LICENSE)。PPO来自 [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)，游戏接口来自 [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros) / [nes-py](https://github.com/Kautenja/nes-py)。另参考 [vietnh1009 的 PPO 项目](https://github.com/vietnh1009/Super-mario-bros-PPO-pytorch) 理解任务结构。上游软件与游戏资源遵循各自许可；本仓库不复制上游项目源码或游戏ROM。

欢迎按 [贡献说明](CONTRIBUTING.md) 提交问题和PR。
