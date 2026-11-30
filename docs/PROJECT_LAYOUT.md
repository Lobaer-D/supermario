# 项目目录与产物管理

## 各目录职责

```text
supermario/
  mario_rl/          可复用源码；无权重、录像或下载文件
  tests/             自动验证
  configs/           以稳定实验ID命名的正式配置，README标注主线/历史
  scripts/           安装、启动与维护入口
  data/              可共享的小型数据及来源说明
  docs/              用户教程、方法说明、实际报告；README为导航
  .github/           已有自动检查配置
  runs/              本机实验产物，忽略入库
    _index/          自动索引及当前运行标记
    training/        今后新训练的建议位置
    evaluations/     今后独立验收的建议位置
    diagnostics/     今后诊断与临时输入的建议位置
    <旧实验名称>/     保留已有路径，避免模型/录像/文档引用失效
  .venv/             本机虚拟环境，忽略入库
  .wheels/           历史依赖缓存，忽略入库
```

现有configs和文档规模仍适合扁平存放，以README索引分类；避免复制同一配置到多个“正式/备份”目录导致内容分叉。当前正在运行及既有runs目录不移动。不要把所有缺少summary的旧目录都标成“运行中”。

## 新实验约定

新训练建议`runs/training/<系列>-<版本>`，独立验收建议`runs/evaluations/<模型>-<协议>-<种子>`，一次性诊断建议`runs/diagnostics/<问题>-<版本>`。显式run-dir可以使用这些路径；目录已存在则换新名字，不覆盖模型。

```powershell
.\.venv\Scripts\python.exe -m mario_rl.train --config configs/jusway-inspired.json --run-dir runs/training/jusway-inspired-v2
.\.venv\Scripts\python.exe -m mario_rl.robustness --model runs/training/jusway-inspired-v2/best_model.zip --output-dir runs/evaluations/jusway-inspired-v2-90000 --seed 90000 --episodes 20
.\.venv\Scripts\python.exe scripts/index_runs.py
```

已有当前主线仍为`runs/jusway-inspired-v1`，不因新约定搬迁。每个训练目录保留config、versions、summary、验证检查点、monitor、tensorboard、训练纪录录像与评估录像。模型和旁边的config必须成套使用。

## 实验索引与状态

`python scripts/index_runs.py`生成`runs/_index/README.md`与`experiments.json`，只读扫描实验，不移动或删除模型。summary存在且interrupted=true表示正常暂停；无summary只能标记待核实；INVALID_RUN.md表示无效实验，不参加比较。best_model的timesteps=0表示仍是初始化权重，索引特别标注。

`runs/_index/active.json`是人工运行标记，不是进程检测；运行完成后以summary为准。root下console日志属于早期约定，之后新作业优先把日志写在各自实验目录内。训练程序自建目录，外部重定向不能提前创建同名目录，可用脚本或已存在父目录中的日志，再在训练停止后整理。

## 保留、归档与清理

不删除已有模型、录像、负面结果、未纳管文件或用户改动。归档前先确认进程停止、模型与配置对应、日志/文档引用已处理；只移动明确选定的产物。中断/作废实验保留原因，不能把它当成功实验。

`.gitignore`统一忽略runs、.venv、.wheels、__pycache__与构建缓存。安装依赖锁定在requirements-lock.txt；不把本机缓存当成项目源码。此次整理不创建或提交Git/SVN仓库。
