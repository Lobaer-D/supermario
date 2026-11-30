# 成功状态覆盖与真实掉坑前状态

三个success NPZ来自同级`../1-1`原有自主探索成功轨迹。三个failure NPZ由当前adaptive-memory-v1最佳模型在固定4帧、无sticky的合法原始环境自主采样获得，不包含人工动作脚本、画面、ROM或权重。失败种子200002/200005/200007，最远位置1151/1149/1413；collection.json记录来源与长度。

固定4帧采集保证CurriculumReset在原始模拟器层重放动作得到同样状态，不能把带随机跳帧的动作列表直接当成固定4帧轨迹使用。训练前缀不执行到失败终点，而在失败前45–105次决策之间随机截断，约3–7秒之前；完成reset后当前策略自行选择动作。准备失败则重试，最终回退正常起点。坐标仅用于记录，不参与选择推理动作。

新配置开启curriculum_allow_failures；旧配置仍拒绝失败数据。混合目录均匀选择六条轨迹：整体60%课程回合中约一半针对失败前状态，其余40%正常起点。评估和正常游戏不读取本目录、不执行前缀。

复现失败数据（命令生成到新目录；实际内容需与本机包版本/种子一致）：

```powershell
.\.venv\Scripts\python.exe -m mario_rl.collect_failures --model runs/adaptive-memory-v1/best_model.zip --output-dir runs/pit-failure-data --count 3 --episodes 60 --seed 200000
```

训练命令和局限见 [停滞与掉坑训练说明](../../../docs/STALL_TRAINING.md)。
