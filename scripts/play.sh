#!/usr/bin/env bash
# Windows Git Bash: bash scripts/play.sh [evaluate options]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 切回项目根目录，模型和配置相对路径才不会随Git Bash启动目录变化。
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd -- "$PROJECT_DIR"

PYTHON="$PROJECT_DIR/.venv/Scripts/python.exe"
if [[ ! -f "$PYTHON" ]]; then
  echo "Project Python not found: $PYTHON" >&2
  echo "Create .venv and install dependencies as described in docs/REPRODUCE.md." >&2
  exit 1
fi

# 后面的参数可覆盖默认模型、回合数和设备；--help显示完整选项。
# 默认模型是2026-11-27独立验收8/8确定性通关1-1的冻结权重。
# exec把本shell替换为Python；本脚本只演示，不会启动训练或修改模型权重。
exec "$PYTHON" -m mario_rl.evaluate \
  --model models/single-level/1-1/model.zip \
  --episodes 5 --render --device cpu "$@"
