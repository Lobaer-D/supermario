# 对实际停滞错误增加有上限的处罚

## 当前实际运行：停滞处罚与掉坑前状态覆盖

用户补充在采样模式遇坑失败。按原CLI的seed顺序复现5局，第一局在x1128掉坑；动作记录显示从管道提前起跳，落地前按A，到坑边主要向右走。不能仅凭这个回合确认用户所称第二个坑对应哪一处，也不能把所有失败都称为“不敢跳”。逐步动作与录像保存在`runs/pit-diagnosis-memory/`。

因此正式运行改用 [adaptive-pit-stall.json](../configs/adaptive-pit-stall.json)，同时增加实际失败前状态覆盖；下文adaptive-stall是仅处罚配置及已完成短程验证，尚未完成该配置的正式训练。此次不是单变量或等预算消融实验，不能把提升全部归因于处罚。

新增数据见 [1-1-pits说明](../data/curriculum/1-1-pits/README.md)，采集脚本为`python -m mario_rl.collect_failures`。三条真实掉坑轨迹在无随机控制、固定4帧环境采集，已原样重放验证最远位置1151/1149/1413与pit结局一致。训练只重放失败前45–105次决策之前的前缀，随后模型独立控制，不重放失败结尾，不在推理中调用路线。60%课程起点均匀选三条成功及三条失败轨迹，其余40%正常起点；准备阶段不计算模型奖励。

实际本轮命令（均在根目录执行，同名目录已存在时更换名字）：

```powershell
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive-pit-stall.json --init-from runs/adaptive-memory-v1/best_model.zip --steps 3072 --run-dir runs/adaptive-pit-stall-smoke
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive-pit-stall.json --init-from runs/adaptive-memory-v1/best_model.zip --run-dir runs/adaptive-pit-stall-v1
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/adaptive-pit-stall-v1/best_model.zip --output-dir runs/robustness-pit-stall-70000 --episodes 20 --seed 70000 --device cpu
```

```bash
cd /e/supermario
bash scripts/play.sh --model runs/adaptive-pit-stall-v1/best_model.zip --episodes 5
# 采样策略另用--stochastic，指标和模型选择须单独报告。
touch runs/adaptive-pit-stall-v1/STOP
```

目前50项测试通过，真实GPU短程3072步已完成。原始与失败前缀的图像/按键空间均相同；课程加载仅训练启用，旧配置默认不接收失败数据。奖励与课程语义均参与resume校验。

演示使用stochastic时，相同CLI命令仍固定环境/策略种子，反复启动可能重现同一条掉坑路径。这是可复现设置，不代表模型在所有种子都在同一处失败；也不能据此忽略失败。实际验收仍使用多个独立种子检查。

`best_model.json` 的timesteps若为0，表示本轮没有超过初始化模型，best_model.zip仍是复制后的原策略；不能把它当成新训练获得的提升。应另外查看last_model和阶段checkpoint，报告失败实验，并保留旧模型。

## 问题与目标

上一轮按键历史模型在原始时序20局全部停在x594，训练扰动下也全部卡住。针对这一实际失败，本轮仅新增连续无新进度的累进处罚，目标是学会调整按键、继续前进。敌人和陷阱仍由图像策略处理，不添加固定地图坐标、强制跳跃或动作路线。

## 实现与数值

`ProgressReward`在reset时清零stall_steps，每次有新最远x立即清零，否则加一。额外奖励为：

```text
reward_stall = -0.03 × clip((stall_steps - 30) / 60, 0, 1)
reward = 原progress奖励 + reward_stall
```

前30个决策不额外扣分，再60个决策线性增加，到每步0.03为止；成功时不额外扣分。正常一次决策约4原始帧，因此宽限约2秒、上限约6秒后达到，实际随跳帧扰动变化。连续150步无新进度的额外扣分总和2.715，加上原时间扣分1.5和卡住事件处罚5，未折扣总成本9.215。保持死亡处罚10，避免将站着等待设置成远比死亡更糟的选择；这不保证策略永远不会冒进，需独立测试死亡类型。

计数只针对本回合新进度，不跨回合无限加重，不按怪物编号处罚。它可能误罚必要的长时间等待或回退，因此只是1-1向右推进任务的可检验假设，不是通用正确动作判断器。没有新的跳跃奖励。宽限30、爬升60、上限0.03均集中于配置，旧配置上限默认0，保持旧行为。

奖励语义参与resume校验；本轮改变奖励必须显式init-from复制已有权重、新建优化器和计步。不能将本轮回报与旧模型直接比较，主要比较完整起点的距离分布、通关和失败类型。

## 从安装到本轮训练

首次安装按 [从零教程](REPRODUCE.md) 完成虚拟环境、固定依赖与GPU检查。命令在PowerShell、项目根目录执行。已有目录请换名字。

```powershell
Set-Location E:\supermario
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive-stall.json --init-from runs/adaptive-memory-v1/best_model.zip --steps 3072 --run-dir runs/adaptive-stall-smoke
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive-stall.json --init-from runs/adaptive-memory-v1/best_model.zip --run-dir runs/adaptive-stall-v1
# 无旧模型也能从随机权重启动（可能需更多预算）：
.\.venv\Scripts\python.exe -u -m mario_rl.train --config configs/adaptive-stall.json --run-dir runs/stall-from-zero
```

本轮预算98304步，6环境、每轮3072步，每16384步进行独立完整起点评估。维持上一轮奖励之外的训练参数；相较旧模型额外训练了98304步，因此不是等预算消融试验。记录eval检查点和训练纪录录像，不能把课程回合的局部成功当成整关成功。

## 验收与演示

使用新的环境种子70000–70019，训练阶段选模仍使用原验证种子。对照双方关闭课程和自动松键，均为9通道（图像与上一实际动作）输入。先按阶段验证选定模型，再读取独立验收；不使用验收挑选多个检查点。

```powershell
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/adaptive-memory-v1/best_model.zip --output-dir runs/robustness-memory-70000 --episodes 20 --seed 70000 --device cpu
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/adaptive-stall-v1/best_model.zip --output-dir runs/robustness-stall-70000 --episodes 20 --seed 70000 --device cpu
.\.venv\Scripts\python.exe -m mario_rl.evaluate --model runs/adaptive-stall-v1/best_model.zip --episodes 5 --render --device cpu
```

采样策略另加`--stochastic`，输出到新目录，每局有独立固定策略种子；不要把两种策略的指标混在一起。

```bash
cd /e/supermario
./.venv/Scripts/python.exe -u -m mario_rl.train --config configs/adaptive-stall.json --init-from runs/adaptive-memory-v1/best_model.zip --run-dir runs/adaptive-stall-v1
bash scripts/play.sh --model runs/adaptive-stall-v1/best_model.zip --episodes 5
# 正常结束训练并保存：
touch runs/adaptive-stall-v1/STOP
```

继续同语义训练可使用`--resume .../best_model.zip --steps 500000 --run-dir 新目录`；是否增加预算依据阶段趋势，不保证增加步数就能解决遇敌或卡住。源码奖励分量保存在每步info的reward_stall/stall_steps，供诊断使用。

本轮实际结果将在训练和验收完成后写入 [实验记录](ADAPTIVE_RESULTS.md)。
