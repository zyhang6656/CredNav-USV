"""Validate complete paired pilot results and write factual comparisons.

Run ``python -m simple_boat.nonuniform.report --root results/nonuniform_otter_v1``.
No partial-cell or missing-outcome aggregation is permitted.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METHODS = ('ppo', 'hetero_ppo', 'cwvl', 'cbf_vo')
METRICS = ('strict_success', 'collision', 'timeout', 'unsafe_near_miss', 'controller_failure')
CONDITIONS = ('legacy', 'pilot')
LABELS = {'ppo': 'PPO', 'hetero_ppo': 'Hetero-PPO', 'cwvl': 'CWVL',
          'cbf_vo': 'CWVL＋CBF-VO'}


def _basename(value):
    return str(value).replace('\\', '/').rsplit('/', 1)[-1]


def _integer(value, field):
    try:
        number = int(str(value))
    except (ValueError, TypeError) as error:
        raise ValueError(f'{field} must be an integer, got {value!r}') from error
    return number


def load_results(root, *, expected_counts=tuple(range(3, 11)), maps_per_count=20):
    """Require every density/method/condition and identical paired identities."""
    root = Path(root)
    counts = tuple(expected_counts)
    if not counts or len(set(counts)) != len(counts) or maps_per_count < 1:
        raise ValueError('expected counts must be unique and maps_per_count positive')
    cells, identities, map_manifests = {}, {}, {}
    all_rows = []
    for count in counts:
        for condition in CONDITIONS:
            folders = sorted((root / 'groups').glob(f'*/{condition}/obs{count}'))
            if len(folders) != 1:
                raise ValueError(f'expected exactly one {condition}/obs{count} directory; found {len(folders)}')
            folder = folders[0]
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            if (manifest.get('complete') is not True
                    or manifest.get('episodes') != maps_per_count
                    or manifest.get('obstacles') != count
                    or sorted(m for m in manifest.get('methods', []) if m != 'corecbf') != sorted(METHODS)):
                raise ValueError(f'incomplete or inconsistent manifest: {folder}')
            expected_mode = 'legacy' if condition == 'legacy' else 'nonuniform_ekf'
            if (manifest.get('mode') != expected_mode or manifest.get('training_seed') != 0
                    or manifest.get('deterministic') is not True
                    or manifest.get('normalization') != 'frozen'):
                raise ValueError(f'unexpected experimental protocol: {folder}')
            maps = manifest.get('maps', [])
            if len(maps) != maps_per_count:
                raise ValueError(f'manifest map count mismatch: {folder}')
            map_identity = {}
            for item in maps:
                name = _basename(item['path'])
                if name in map_identity:
                    raise ValueError(f'duplicate manifest map: {folder}/{name}')
                map_identity[name] = (_basename(item['source_path']), item['sha256'])
            if count in map_manifests and map_manifests[count] != map_identity:
                raise ValueError(f'conditions use different map manifests: obs{count}')
            map_manifests[count] = map_identity
            for method in METHODS:
                path = folder / method / 'episodes.csv'
                with path.open(encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                if len(rows) != maps_per_count:
                    raise ValueError(f'expected {maps_per_count} episodes: {path}')
                paired = {}
                for source in rows:
                    row = dict(source)
                    if row.get('method') != method or _integer(row.get('obstacles'), 'obstacles') != count:
                        raise ValueError(f'cell label mismatch: {path}')
                    name, template = row.get('experiment_map'), row.get('template_map')
                    if name not in map_identity or template != map_identity[name][0]:
                        raise ValueError(f'episode map differs from manifest: {path}')
                    if name in paired:
                        raise ValueError(f'duplicate episode map: {path}/{name}')
                    seed = _integer(row.get('seed'), 'seed')
                    if seed < 0:
                        raise ValueError(f'negative episode seed: {path}')
                    row.update(condition=condition, obstacles=count, seed=seed)
                    for metric in METRICS:
                        row[metric] = _integer(row.get(metric), metric)
                        if row[metric] not in (0, 1):
                            raise ValueError(f'{metric} must be binary: {path}')
                    paired[name] = row
                    all_rows.append(row)
                cell_identity = {name: (row['template_map'], row['seed']) for name, row in paired.items()}
                if count in identities and identities[count] != cell_identity:
                    raise ValueError(f'unpaired maps or seeds across methods/conditions: {path}')
                identities[count] = cell_identity
                cells[condition, count, method] = paired
    return cells, all_rows


def _compare(method, pairs, obstacles=None):
    count = len(pairs)
    row = dict(method=method)
    if obstacles is not None:
        row['obstacles'] = obstacles
    row.update(original_episodes=count, new_episodes=count, paired_episodes=count)
    for metric in METRICS:
        original = sum(old[metric] for old, new in pairs)
        new_total = sum(new[metric] for old, new in pairs)
        row[f'original_{metric}_rate'] = original / count
        row[f'new_{metric}_rate'] = new_total / count
        row[f'{metric}_delta_pp'] = 100 * (new_total - original) / count
        direction = 1 if metric == 'strict_success' else -1
        changes = [direction * (new[metric] - old[metric]) for old, new in pairs]
        row[f'{metric}_paired_improved'] = sum(change > 0 for change in changes)
        row[f'{metric}_paired_regressed'] = sum(change < 0 for change in changes)
    return row


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_report(root, *, expected_counts=tuple(range(3, 11)), maps_per_count=20):
    """Validate all inputs before creating any output; rates are fractions."""
    root = Path(root)
    counts = tuple(expected_counts)
    cells, rows = load_results(root, expected_counts=counts, maps_per_count=maps_per_count)
    by_density, overall = [], []
    for method in METHODS:
        all_pairs = []
        for count in counts:
            old, new = cells['legacy', count, method], cells['pilot', count, method]
            pairs = [(old[name], new[name]) for name in sorted(old)]
            by_density.append(_compare(method, pairs, count))
            all_pairs.extend(pairs)
        overall.append(_compare(method, all_pairs))
    _write_csv(root / 'all_episodes.csv', rows)
    _write_csv(root / 'comparison_by_density.csv', by_density)
    _write_csv(root / 'comparison_overall.csv', overall)
    samples = len(counts) * maps_per_count
    text = [
        '# 非匀速 Otter 配对试验报告', '',
        f'已校验全部 {len(counts)} 个密度（{", ".join(map(str, counts))} 艘目标船）、5 种方法和原始/新场景两个条件。'
        f'每个密度 {maps_per_count} 张地图，每种方法每个条件 {samples} 回合，每个条件共 {samples * len(METHODS)} 回合。'
        '各方法与两个条件的地图、模板和评估回合种子逐一配对；所有运行清单均已完成。', '',
        '原始条件采用原始目标轨迹和 KF；新条件采用完整原始 Otter 动力学、分段保持随机指令和六状态 CTRA EKF。'
        '策略与安全接口仍接收四状态估计；oracle 误差外积 e eᵀ 保留为经验 TMSE 代理。'
        '采用既有 seed0 权重、冻结归一化和确定性推理。', '',
        '| 方法 | 原始严格成功率 | 新严格成功率 | 变化（百分点） | 配对改善 / 退化 |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in overall:
        text.append(f'| {LABELS[row["method"]]} | {row["original_strict_success_rate"]:.1%} | '
                    f'{row["new_strict_success_rate"]:.1%} | {row["strict_success_delta_pp"]:+.2f} | '
                    f'{row["strict_success_paired_improved"]} / {row["strict_success_paired_regressed"]} |')
    text += ['', '## 新场景按目标船数量的严格成功率', '',
             '| 目标船数量 | ' + ' | '.join(LABELS[m] for m in METHODS) + ' |',
             '|---|' + '---:|' * len(METHODS)]
    lookup = {(row['method'], row['obstacles']): row for row in by_density}
    for count in counts:
        text.append(f'| {count} | ' + ' | '.join(
            f'{lookup[m, count]["new_strict_success_rate"]:.0%}' for m in METHODS) + ' |')
    text += ['', '## 碰撞与失败', '',
             '| 方法 | 原始碰撞率 | 新碰撞率 | 新场景超时数 | 新场景控制器失败数 |',
             '|---|---:|---:|---:|---:|']
    for row in overall:
        text.append(f'| {LABELS[row["method"]]} | {row["original_collision_rate"]:.1%} | '
                    f'{row["new_collision_rate"]:.1%} | '
                    f'{round(row["new_timeout_rate"] * samples)} | '
                    f'{round(row["new_controller_failure_rate"] * samples)} |')
    text += ['', '碰撞率沿用原环境统计口径，包括动态障碍、静态障碍和越界终止。'
             '严格成功要求到达目标且整段轨迹最小实际距离至少 2 m。', '']
    text += ['',
        'CSV 中 rate 为 0–1 比例，delta_pp 为新条件减原始条件的百分点变化。'
        '严格成功由 0→1 记为改善；碰撞、超时、近失碰和控制器失败由 1→0 记为改善，反向变化记为退化。'
        '这些结局可能重叠，不能相加作为总失败数。', '',
        '解释限制：动力学与估计器同时改变，因此差异不能单独归因于非匀速运动或 EKF。'
        f'每个密度取固定排序的前 {maps_per_count} 张模板，是便利样本；仅 seed0，不能支持多训练种子的显著性结论。'
        'elapsed_s 包含预热、预计算与 I/O，不用于公平的控制器耗时比较。', '',
        '建议先按密度检查配对退化回合，再结合碰撞、超时和控制器失败诊断原因；如需归因，可设计分别固定动力学或估计器的对照。'
        '本报告未启动重训，也未根据新地图表现调参或筛选权重。', '',
        '数据：[逐密度比较](comparison_by_density.csv)、[总体比较](comparison_overall.csv)、[全部回合](all_episodes.csv)。',
    ]
    (root / 'report.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    return dict(all_episodes=rows, by_density=by_density, overall=overall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/nonuniform_otter_v1'))
    args = parser.parse_args()
    result = build_report(args.root)
    print(f'Validated {len(result["all_episodes"])} episodes; report: {args.root / "report.md"}')


if __name__ == '__main__':
    main()
