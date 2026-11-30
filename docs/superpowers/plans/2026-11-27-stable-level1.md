# 第一关稳定通关实施计划（2026-11-27）

对应设计：[2026-11-27-stable-level1-design.md](../specs/2026-11-27-stable-level1-design.md)。

## 已完成的准备

- [x] 诊断：熵不下降、KL 过小、gamma 短视，确定性策略停在 x=314/434。
- [x] 新增 `ent_coef_final` 线性退火与 `value_warmup_steps` 价值预热。
- [x] 新增 `configs/stable-v1.json` 与 `tests/test_stable_training.py`。
- [x] 61 项测试通过；32k 步真实冒烟验证课程、8 进程、熵退火可运行。
- [x] 发现 BC 热启动直接 PPO 微调会把 x=2473 退化到约 1800–2000；
      加入价值预热以避免随机价值头污染迁移特征。

## 步骤

1. **价值预热探针**（`runs/stable-ft-probe2`，98k 步）
   - 判据：预热期（32k）确定性评估保持 x=2473；解冻后（65k/98k）不再下降。
   - 若预热期就下降，说明冻结未生效或环境/课程改变了评估，先排查再训练。
   - 若解冻后持续下降，放弃 BC 热启动，转步骤 3。

2. **正式微调训练**（`runs/stable-v1`）
   - 命令：
     ```bash
     ./.venv/Scripts/python.exe -u -m mario_rl.train \
       --config configs/stable-v1.json \
       --init-from runs/self-imitation-v2/best_model.zip \
       --run-dir runs/stable-v1
     ```
   - 后台运行，控制台日志落到 `runs/stable-v1-console.log`。
   - 预算 3M 步；确定性 3/3 成功时 `stop_on_success` 提前结束。
   - 每 131072 步检查确定性/采样评估与 TensorBoard 的 `train/ent_coef`。

3. **回退方案：从零训练**（`runs/stable-scratch`）
   - 触发条件：热启动 50 万步内确定性最远 x 无任何改善。
   - 同配置去掉 `--init-from`，其余环境/动作/奖励/课程语义不变。

4. **独立验收**
   - 确定性 5 局 + 采样 10 局，录像与 JSON 输出到 `runs/stable-v1/accepted*`。
   - 检查 `success_rate=1.0`、`reason=success`、录像末帧旗杆。
   - 报告平均最远 x、通关决策步数与耗时（步数 × 4 / 60 秒）、失败类型。
   - 之后可选：`mario_rl.robustness` 时序扰动协议，单独报告，不混入确定性数字。

5. **第二阶段（通关后）**
   - 新增 6 动作集 `RIGHT_ONLY + left`（左键索引 5），扩展策略输出层并以零权重初始化新动作；
   - 用 1-1 通关模型 `--init-from` 继续微调，目标：更高鲁棒性、更短通关时间；
   - 课程轨迹 0–4 动作索引语义不变，可继续使用。

## 判定与记录

- 不以训练采样的偶发成功、课程起点成功或单次确定性录像代替达标。
- 第一关是确定性关卡，多次确定性回合是同一轨迹重复，只用于确认可复现。
- 失败就记录最远 x、失败类型、动作/位置诊断，按同一环境语义追加预算或调课程，
  不静默改变动作集、奖励含义或输入。
