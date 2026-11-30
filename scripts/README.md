# 脚本入口

| 脚本 | 用途 |
|---|---|
| setup.ps1 | 安装流程；首次使用先读docs/REPRODUCE.md |
| play.sh | Windows Git Bash演示模型；用--model显式选择实验 |
| index_runs.py | 扫描本机实验，生成runs/_index/README.md及experiments.json |
| download_torch.py | 历史可选下载工具，日常训练无需反复下载CUDA/PyTorch |

训练与评估统一使用`python -m mario_rl.train/evaluate/robustness`，避免复制多个不同实现的训练脚本。脚本以项目根目录为工作目录运行。诊断输出、临时配置和下载文件放各自实验目录，不在源码目录产生模型或录像。
