"""将独立评估结果绘成可分享的静态图。"""
import json


def plot_run(run_dir):
    """只画summary与阶段评估；曲线不含每个探索回合，末尾点是last而非best。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = json.loads((run_dir / 'summary.json').read_text(encoding='utf-8'))
    path = run_dir / 'evaluations.json'
    history = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
    initial = summary['total_model_steps'] - summary['actual_additional_steps']
    points = [dict(summary['before'], timesteps=initial), *history,
              dict(summary['after'], timesteps=summary['total_model_steps'])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key, label in zip(axes, ['mean_max_x', 'mean_reward', 'success_rate'],
                             ['Mean furthest x', 'Mean return', 'Success rate']):
        ax.plot([p['timesteps'] for p in points], [p[key] for p in points], marker='o')
        ax.set(xlabel='Environment decisions', ylabel=label)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run_dir / 'learning_curve.png', dpi=150)
    plt.close(fig)
