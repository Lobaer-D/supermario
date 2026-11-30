# Windows 11 从零复现教程

算法原理、奖励公式、GAE与PPO更新逻辑见 [第一关 PPO 算法与代码实现详解](ALGORITHM.md)。

首次失败实验之后新增的第一关优化配置、前进纪录录像和验收命令见 [OPTIMIZATION.md](OPTIMIZATION.md)。本教程保留最初quick配置的复现步骤。

本文所有命令均在 **PowerShell** 中执行。代码块中的命令可以逐条执行，不需要激活虚拟环境，不需要修改系统执行策略。执行时保持终端位于项目根目录。

## 0. 准备条件

- Windows 11 x64，Python **3.13 x64**。
- 首次安装需要联网。CUDA版PyTorch wheel约2.8GB，请预留至少15GB磁盘空间用于下载、解压、环境和输出。
- NVIDIA显卡适合运行CNN训练；CPU也能完成测试。不要将`nvidia-smi`显示的CUDA版本当作已安装的PyTorch CUDA运行库。
- 本项目实测机器、精确软件版本和训练结果见 [EXPERIMENT.md](EXPERIMENT.md)。无需单独安装完整CUDA Toolkit，不改动原有Conda环境。

## 1. 获取项目

如果已收到本项目文件，直接进入对应文件夹。本机实例为：

```powershell
Set-Location E:\supermario
Get-ChildItem
```

应看到 `README.md`、`requirements.txt`、`requirements-lock.txt`、`configs` 和 `mario_rl`。

发布到你自己的GitHub之后，其他机器可运行下面的命令；需将地址替换为实际仓库地址，当前教程不声称已发布远程仓库：

```powershell
git clone https://github.com/你的用户名/你的仓库名.git supermario
Set-Location supermario
```

也可以在GitHub页面选择 Code → Download ZIP，解压后用PowerShell进入解压目录。

## 2. 检查或安装 Python 3.13

```powershell
python --version
python -c "import sys,struct; print(sys.executable); print(struct.calcsize('P')*8)"
```

要求版本为3.13.x，位数为64。若未安装，可通过Windows包管理器安装：

```powershell
winget install --exact --id Python.Python.3.13 --scope user
```

安装后新开PowerShell，再进入项目目录。若`python`指向其他版本，可以使用Python启动器指定版本：

```powershell
py -3.13 --version
py -3.13 -m venv .venv
```

本次实测使用已有的Python3.13.5；3.13.x补丁版本可不同，模拟器wheel要求CPython3.13，不能替换为3.10或3.12继续照抄。

## 3. 创建项目独立环境

已通过上一节的`py`命令创建则不必重复；否则执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install pip==25.2
```

后文始终使用`.venv\Scripts\python.exe`，从而避免把包安装到系统或原有Conda环境中。不要直接改原有环境里的Gym、NumPy或PyTorch版本。

## 4. 检查显卡并安装 PyTorch

```powershell
nvidia-smi
```

本次机器为RTX3070 Laptop 8GB，驱动546.30。为适配现有驱动，固定PyTorch2.7.1的CUDA11.8构建：

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
```

若索引下载地址较慢，可以尝试同一官方wheel的原始地址（仅适用Windows x64 / Python3.13）：

```powershell
.\.venv\Scripts\python.exe -m pip install "https://download.pytorch.org/whl/cu118/torch-2.7.1%2Bcu118-cp313-cp313-win_amd64.whl"
```

若大文件单连接速度过慢，本项目还提供可恢复的分段下载工具。它只访问同一官方地址，下载完成后验证固定SHA256。失败则不能安装：

```powershell
.\.venv\Scripts\python.exe -u scripts/download_torch.py
.\.venv\Scripts\python.exe -m pip install ".wheels/torch-2.7.1+cu118-cp313-cp313-win_amd64.whl"
```

CPU机器在此步改为：

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

以上三种GPU安装方式选择一种即可，不要同时运行多份下载。以后重复运行分段工具会复用完整分段。CUDA与CPU不能混装；版本锁文件有意不包含torch，由本节明确选择构建。

## 5. 安装其他依赖与本项目

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps --no-build-isolation
.\.venv\Scripts\python.exe -m pip check
```

预期`pip check`输出`No broken requirements found.`。`requirements.txt`记录直接依赖；`requirements-lock.txt`记录本次实测的完整依赖版本，不包括torch与本项目自身。

如果PyPI下载过慢，可为本条命令单独指定镜像，不修改全局配置：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt --index-url https://mirrors.aliyun.com/pypi/simple/
```

也可以用一键脚本代替第3至5节（已有Python3.13）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Python python
```

这里的Bypass仅作用于这次子进程。脚本内每步都会检查退出码；CPU机器追加`-CpuOnly`。

## 6. 检查 GPU 与真实模拟器

```powershell
.\.venv\Scripts\python.exe -m mario_rl.doctor
.\.venv\Scripts\python.exe -m pytest -q
```

GPU机器应看到`cuda_available: true`、正确显卡名、`environment_check: passed`、观察形状`[4,84,84]`、`uint8`和7个simple动作。诊断实际执行矩阵乘法和模拟器交互，不只检查能否import。

动作集为`simple`、`right`、`complex`之一。动作编号是组合按键索引，不是直接键盘键码。

## 7. 先跑冒烟训练

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/smoke.json --run-dir runs/smoke
```

此配置只训练1024个环境决策步，用来验证PPO更新、日志、保存、评估和录像，不用于判断学习能力。结束时应出现`DONE`，目录中应包含`last_model.zip`、`summary.json`和`final.mp4`。

```powershell
Get-ChildItem runs/smoke
Get-Content runs/smoke/summary.json
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/smoke/last_model.zip --episodes 1 --output runs/smoke/reloaded.json
```

同名目录不会覆盖。再次测试时使用`runs/smoke-02`，或省略`--run-dir`让程序使用时间戳。

## 8. 跑一次短训练并观察效果

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/quick.json --run-dir runs/quick
```

配置为4个并行环境、每环境每轮256步、总预算262144步、每65536步独立评估3回合。Windows会启动多个Python子进程，这是正常的。训练过程不弹出游戏窗口。

每轮采样量`n_envs*n_steps=1024`，`batch_size=256`，每轮更新4个epoch。实际采样预算向上取整至完整rollout；日志的总步数已经包含所有环境，不应再次乘4个并行环境。最多4个原始帧对应一个决策步，但遇到结束会提前停止，因此原始帧量也不是严格四倍。

```powershell
Get-Content runs/quick/summary.json
Start-Process runs/quick/final.mp4
Start-Process runs/quick/learning_curve.png
```

`summary.json`包含随机动作基线、训练前模型和训练后模型，在相同环境与固定评估种子下比较。先看`success_rate`，再看`mean_max_x`与录像，不要只看回报或loss。训练步数少时可能仍未通关。

本项目自定义的截断规则为4500个决策步或连续300步最远位置不增加；回报使用当前模拟器原生奖励，不额外添加金币或迷宫坐标规则。

## 9. 使用训练好的模型玩 Mario

本节让**模型自动操作游戏**，打开窗口观看其表现；当前入口不提供人类键盘接管。已有项目环境和模型后，无需再次安装依赖或重新训练。

以下用本机已有的`models/single-level/1-1/model.zip`示范。这是 2026-11-27 独立验收 **13/13 确定性通关 1-1** 的冻结权重，结果见
[1-1 结果报告](RESULTS_1-1.md)。**历史实验目录里的`best_model`不保证通关**，换模型时请查看同目录的评估JSON并自行验收。若只完成第8节quick训练，将下列命令中的模型路径换成该次实验的模型。

### 9.1 检查模型文件

打开PowerShell，进入项目目录：

```powershell
Set-Location E:\supermario
Test-Path .\.venv\Scripts\python.exe
Test-Path models/single-level/1-1/model.zip
Test-Path models/single-level/1-1/config.json
```

三项应均返回`True`。模型zip**不需要解压**，必须保留同目录的`config.json`，程序会自动读取它以恢复关卡、动作集、图像处理和奖励规则。复制模型到其他位置时，至少一起复制这两个文件：

```text
模型目录/
  best_model.zip
  config.json
```

### 9.2 打开游戏窗口，让模型自动玩

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model models/single-level/1-1/model.zip --episodes 5 --render --device cpu
```

程序打开窗口并自动玩5个回合，死亡、通关或达到截断条件后重置进入下一回合，全部结束后关闭窗口并在终端打印结果。在游戏窗口按`Esc`或`Q`、点击关闭按钮可正常退出；终端`Ctrl+C`也可中断。提前关闭的未完成回合单独标记为`partial_episode`，不计入完整评估回合。想只玩1局，将`--episodes 5`改成`--episodes 1`；想多看几局，可改成10。

这里显式使用CPU做模型推理，适合GPU正在训练时观看。已验证CUDA可用时，也可改成`--device cuda`；`--device auto`由SB3自动选择。推理不是继续训练，不会更新模型参数。

**使用Git Bash启动脚本：** 已提供`scripts/play.sh`，会自动定位项目根目录并调用本项目`.venv`，无需激活Conda或虚拟环境。

```bash
cd /e/supermario
bash scripts/play.sh
```

默认已验收通关模型、CPU、5局。脚本后的参数可覆盖默认值：

```bash
# 只玩一局
bash scripts/play.sh --episodes 1
# 按模型动作概率采样（验收请用默认的确定性动作）
bash scripts/play.sh --stochastic
# 换其他模型，玩10局
bash scripts/play.sh --model models/single-level/1-1/model.zip --episodes 10
# 查看所有参数
bash scripts/play.sh --help
```

从其他目录也可使用`bash /e/supermario/scripts/play.sh`启动。不需要执行`chmod`，也不需要Linux或WSL；此脚本针对Windows Git Bash及Windows版`.venv/Scripts/python.exe`。

窗口现在使用已有的OpenCV显示模拟器RGB画面，约15fps、初始放大3倍，可调整窗口大小。这样避开了旧Pyglet在Windows/Python3.13创建窗口时的COM兼容问题，无需重装PyTorch或CUDA。`play.sh`固定带`--render`，录制视频请使用第9.4节的Python命令。

### 9.3 选择确定性动作或随机采样动作

默认模式每一步选择概率最大的动作，因此在相同关卡初始状态下，重复运行通常得到相同轨迹。要按模型学到的动作概率采样，增加`--stochastic`：

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v1/best_model.zip --episodes 5 --render --stochastic --device cpu
```

随机采样与训练时的动作选择方式一致；同一次运行中各回合可能不同。独立入口固定评估种子，因此重复执行同一命令仍可能复现同一组轨迹。它不是完全随机按键，也不保证比确定性模式表现好。两种模式的成功率应分开报告，训练中偶尔通关不代表确定性模式也会通关。

### 9.4 保存录像和评估结果

不打开窗口，评估5局并保存第1局视频：

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v1/best_model.zip --episodes 5 --video runs/optimized-v1/replay.mp4 --output runs/optimized-v1/replay.json --device cpu
Start-Process runs/optimized-v1/replay.mp4
Get-Content runs/optimized-v1/replay.json
```

录像只保存第1回合，全部5回合计入JSON指标。`success_rate`是通关率，`mean_max_x`是平均最远位置，`episodes`列出每局成功与结束原因。窗口回放和保存录像应分别运行，`--render`与`--video`不能同时使用。同名录像和JSON会被覆盖，需要保留旧结果时换输出文件名。

只统计10局、不录像：

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v1/best_model.zip --episodes 10 --output runs/optimized-v1/eval-10.json --device cpu
```

随机评估时增加`--stochastic`，并另存为`eval-stochastic.json`，避免覆盖确定性结果。视频使用imageio-ffmpeg自带的二进制，无需另配ffmpeg到PATH；每决策取一帧，默认15fps，不追求逐原始帧计时。

### 9.5 换成另一份模型

只需修改`--model`后的路径，例如查看v2已保存的最佳模型：

```powershell
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/optimized-v2/best_model.zip --episodes 5 --render --device cpu
```

先确认目标zip和旁边的`config.json`存在。`best_model.zip`按本次实验独立评估的“成功率→最远位置→回报”排序选择；`last_model.zip`是最终保存的模型，未必最好；`checkpoint_步数.zip`用于观察某个训练阶段。它们都可以传给`--model`，不需要重新训练或更改代码。

若窗口很快关闭，先检查回合数和终端中的`reason`、`length`，可能是模型快速死亡、卡住截断或已跑完指定回合。不要仅凭窗口时间短判断模型没有加载成功。

## 10. 继续训练与增大预算

针对第二个水管的v3控制规则、权重迁移和训练命令见 [优化说明](OPTIMIZATION.md#v3针对第二个水管卡住的优化)。加载v3模型时自动从其`config.json`启用松键规则，无需另加推理参数。

从短训练继续增加262144步：

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --resume runs/quick/last_model.zip --steps 262144 --run-dir runs/continued
```

自动读取原运行的`config.json`，保留模型计步与优化器状态，并重新初始化模拟器。它是继续优化，不承诺恢复到中断瞬间的模拟器状态或逐比特一致。新运行保存在新目录。

从头跑200万步的配置：

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/train.json --run-dir runs/train-2m
```

想使用CPU可追加`--device cpu`；GPU验证成功后也可追加`--device cuda`强制要求GPU。参数`--steps`始终表示本次新增预算。

正常Ctrl+C会保存当前模型，然后运行最终评估和录像；强制结束进程/断电无法保证最终保存，应使用定期checkpoint。评估本身被强行中断也可能没有完整报告。

## 11. 更换关卡或随机种子

复制配置，修改后开始一份新训练：

```powershell
$ExperimentConfig = Get-Content configs/quick.json -Raw | ConvertFrom-Json
$ExperimentConfig.env_id = 'SuperMarioBros-1-2-v0'
$ExperimentConfig.seed = 123
$ExperimentConfig | ConvertTo-Json | Set-Content configs/level-1-2.json -Encoding UTF8
.\.venv\Scripts\python.exe -m mario_rl.train --config configs/level-1-2.json --run-dir runs/level-1-2
```

SMB1单关ID形式为`SuperMarioBros-世界-关卡-v0`，世界1–8，关卡1–4。本项目聚焦单关；不能仅改成整局环境ID就宣称实现完整游戏训练。迷宫关的“最远x不增加”截断规则可能不适用。

已有模型续训时不允许静默更换关卡、动作集、跳帧或叠帧等环境语义。迁移学习是另一种实验，应明确设计并单独记录。

## 12. 查看 TensorBoard

在另一个PowerShell中进入项目目录：

```powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir runs --host 127.0.0.1 --port 6006
```

浏览器打开 `http://127.0.0.1:6006`。查看`rollout/ep_rew_mean`、`rollout/ep_len_mean`、`train/entropy_loss`、`train/approx_kl`及`eval/*`。进程仅监听本机；关闭时Ctrl+C。

## 13. 结果文件说明

| 文件 | 内容 |
|---|---|
| config.json / versions.json | 实际配置、包版本 |
| baseline_random.json | 随机动作策略 |
| before_training.json | 本次训练前的模型 |
| after_training.json | 最后模型的独立评估 |
| summary.json | 上述对比、设备、步数和耗时 |
| evaluations.json | 定期评估的完整回合记录 |
| checkpoint_步数.zip | 定期检查点 |
| best_model.zip / last_model.zip | 最佳评估模型 / 最终模型 |
| final.mp4 / learning_curve.png | 第一评估回合录像 / 学习曲线 |
| monitor/ / tensorboard/ | 每环境回合数据 / 训练日志 |

模型需要与旁边的`config.json`一起保存；只有zip无法恢复本工程完整的环境语义。

## 14. 常见问题

**`torch.cuda.is_available()`为false**：先检查`nvidia-smi`，再检查`.venv`中`torch.__version__`应含`+cu118`。已有CPU版时，在项目环境执行`pip uninstall torch`后按第4节重新安装，勿在其他环境卸载。

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

**找不到对应wheel / 要求C++编译器**：检查Python为3.13 x64，使用本文固定版本。不要拿旧版nes-py8.x替换新版来继续执行。

**TensorBoard提示没有TensorFlow**：`TensorFlow installation not found - running with reduced feature set.`不影响本项目标量曲线，无需安装TensorFlow。若提示缺少`pkg_resources`，先重新安装锁文件中的`setuptools==78.1.0`，不要升级到移除此模块的版本。

**显存不足**：关闭其他GPU程序，在新配置中减小`batch_size`，再减小`n_steps`或`n_envs`；确保批大小仍整除采样量。也可先用smoke配置定位问题。

**Windows多进程错误**：用`python -m mario_rl.train`，不要在交互式Notebook中直接创建多进程环境。项目入口已包含`__main__`保护和`freeze_support`。临时将`n_envs`改为1可检查单环境路径。

**目录已存在**：换一个`--run-dir`，不要把多个实验日志混入同一目录。

**reward上涨却不通关**：查看死亡点、卡住原因和最远位置；短预算不代表已收敛。先排查输入和回合逻辑，再考虑增加预算/改变探索参数。

**重复评估结果一样**：确定性策略在固定关卡初始状态下可能完全一样；换评估种子不一定改变模拟器布局。至少更换训练种子重复训练，不能把重复同一轨迹当成多地图泛化证据。

**窗口报`NameError: name 'COMPointer' is not defined`**：旧版窗口路径使用Pyglet1.5.21，与本项目Windows/Python3.13存在兼容问题（[上游问题](https://github.com/pyglet/pyglet/issues/1238)）。当前`--render`已改为OpenCV显示RGB画面，使用更新后的项目代码重新执行原命令或`bash scripts/play.sh`即可，不需要重训模型或改Conda。不要直接升级Pyglet2.x，当前nes-py依赖要求Pyglet不高于1.5.21。

## 15. 复现实验的边界

当前主线的百万步训练配置与命令见 [参考jusway的当前版本方案](TRAINING_REDESIGN.md)；文档归类和历史实验入口见 [文档导航](README.md)。

当前的环境变化训练、从随机权重开始的命令、已有权重迁移、Git Bash 命令和三组扰动验收见 [适应性训练教程](ADAPTIVE_TRAINING.md)。

应固定源码、完整依赖、配置、种子和评估协议。GPU非确定性、多进程时序、驱动或硬件差异仍可能使训练轨迹不同；“可复现”指能重新完成训练与验证流程，不保证逐帧或通关步数完全一致。
