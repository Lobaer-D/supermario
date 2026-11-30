"""只读扫描实验结果，更新runs/_index索引；不移动或删除模型与录像。"""
import json
from datetime import datetime, timezone
from pathlib import Path


PROJECT=Path(__file__).resolve().parents[1]
RUNS=PROJECT/'runs'


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):
        return None


def main():
    """根据文件证据分类目录；没有summary不代表进程仍在运行。"""
    output=RUNS/'_index'
    output.mkdir(parents=True,exist_ok=True)
    active=read_json(output/'active.json') or {}
    directories=[]
    for directory in RUNS.iterdir():
        if not directory.is_dir() or directory.name.startswith(('_','.')):
            continue
        if directory.name in ('training','evaluations','diagnostics'):
            directories.extend(p for p in directory.iterdir() if p.is_dir())
        else:
            directories.append(directory)
    rows=[]
    for directory in sorted(directories):
        identifier=directory.relative_to(RUNS).as_posix()
        summary=read_json(directory/'summary.json')
        config=read_json(directory/'config.json')
        best=read_json(directory/'best_model.json')
        report=read_json(directory/'report.json')
        row=dict(id=identifier,path=directory.relative_to(PROJECT).as_posix(),category='diagnostic',
                 status='结果目录，需查看内容',steps=None,best_x=None,note='')
        log=directory/'console.log'
        if not log.exists():
            log=RUNS/f'{directory.name}-console.log'
        row['console_log']=log.relative_to(RUNS).as_posix() if log.exists() else None
        if (directory/'INVALID_RUN.md').exists():
            row.update(status='已作废，不用于比较',category='invalid')
        elif isinstance(summary,dict) and 'actual_additional_steps' in summary:
            row.update(category='training',status='正常暂停' if summary.get('interrupted') else '已完成',
                       steps=summary['actual_additional_steps'])
        elif config:
            row.update(category='training',status='缺少summary，状态待核实')
            if active.get('run_dir')==identifier and active.get('status')=='running':
                row['status']='标记运行中，以日志为准'
        elif isinstance(report,dict) and 'scenarios' in report:
            row.update(category='evaluation',status='已完成' if len(report['scenarios'])==3 else '部分完成')
        elif (directory/'collection.json').exists():
            row.update(category='dataset',status='已采集，查看collection.json')
        if isinstance(best,dict):
            row['best_x']=best.get('mean_max_x')
            if best.get('timesteps')==0:
                row['note']='最佳权重仍为初始化模型'
        rows.append(row)
    payload=dict(generated_at=datetime.now(timezone.utc).isoformat(),experiments=rows)
    (output/'experiments.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 本机实验索引','','由`python scripts/index_runs.py`生成。扫描不代表进程检测；缺少summary不能直接判断仍在训练。',
           '','| 目录 | 类别 | 状态 | 本次步数 | 最佳评估平均x | 日志 | 备注 |','|---|---|---|---:|---:|---|---|']
    for row in rows:
        log_link=f"[日志](../{row['console_log']})" if row['console_log'] else '—'
        lines.append(f"| [{row['id']}](../{row['id']}) | {row['category']} | {row['status']} | "
                     f"{row['steps'] if row['steps'] is not None else '—'} | "
                     f"{row['best_x'] if row['best_x'] is not None else '—'} | {log_link} | {row['note']} |")
    (output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Indexed {len(rows)} directories: {output / "README.md"}')


if __name__=='__main__':
    main()
