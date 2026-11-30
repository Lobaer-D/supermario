# 参与开发

先按 [复现教程](docs/REPRODUCE.md) 配置 Python3.13 独立环境。

修改前运行 `.\.venv\Scripts\python.exe -m pytest -q`。环境行为修改须覆盖 terminal/truncated、帧重置、动作空间和训练/评估一致性。新增配置应同步更新 config.py、配置示例及教程。

提交 Pull Request 时说明：问题和修改目的、行为变化、验证命令及输出、是否改变奖励或评估协议。算法性能实验应记录种子、版本、预算、硬件及失败结果。不要将 `.venv`、游戏ROM、模型、录像或个人路径纳入源码。

本项目借鉴 jusway/RL_SuperMario 的实验思路，训练管理和环境包装自行实现，PPO使用SB3。请遵守上游软件及游戏资产各自的许可；本项目MIT仅覆盖本项目代码。
