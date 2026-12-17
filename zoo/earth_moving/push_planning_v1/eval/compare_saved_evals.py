#!/usr/bin/env python3
"""
Compare saved evals from their <save>_episodes.csv files (no simulation is run).
Older evals that only have the per-grid <save>.csv work too, except for the
successful-episodes-only table.

The first run is the reference; every other run is compared to it on the grids both solve.

Usage (label=file[:planner], planner is az (default) or mcts):
    python zoo/earth_moving/push_planning_v1/eval/compare_saved_evals.py \
        flat=eval_flat_episodes.csv \
        mcts400=eval_flat_episodes.csv:mcts \
        angled=eval_angled_episodes.csv
"""

import argparse
import csv
from collections import defaultdict

import numpy as np

_METRICS = ['return', 'coverage', 'pushes', 'length']  # coverage is shown in %


def load_run(spec: str, section: str):
    """'label=file[:planner]' -> (label, {grid: [episode, ...]})"""
    label, sep, source = spec.partition('=')
    if not sep:
        raise SystemExit(f"expected label=file[:planner], got: {spec}")
    planner = 'az'
    for name in ('az', 'mcts'):
        if source.endswith(f':{name}'):
            planner, source = name, source[:-len(name) - 1]
    grids = defaultdict(list)
    with open(source, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        # <save>.csv has one row of means per grid (az_return, mcts_return, ...) and is kept
        # as a single entry per grid; <save>_episodes.csv has one row per episode.
        per_episode = 'planner' in reader.fieldnames
        prefix = '' if per_episode else f'{planner}_'
        for row in reader:
            if not row['section'].startswith(section):
                continue
            if per_episode and row['planner'] != planner:
                continue
            if not row.get(f'{prefix}success'):
                continue
            grids[f"{row['section']}/{row['grid']}"].append(
                {k: float(row[prefix + k]) * (100 if k == 'coverage' else 1)
                 for k in ['success'] + _METRICS})
    if not grids:
        raise SystemExit(f"no '{planner}' results with section '{section}*' in {source}")
    return label, dict(grids)


def flatten(grids: dict, keys=None) -> list:
    return [ep for g in (grids if keys is None else keys) for ep in grids[g]]


def print_row(label: str, episodes: list, count: str) -> None:
    cells = ''.join(f"{np.mean([e[m] for e in episodes]):>10.2f}" if episodes else f"{'n/a':>10}"
                    for m in _METRICS)
    print(f"  {label:<20}{count:>12}{cells}")


def print_header(title: str, count_name: str) -> None:
    print(f"\n{title}")
    print(f"  {'run':<20}{count_name:>12}" + ''.join(f"{m:>10}" for m in _METRICS))
    print(f"  {'-' * (32 + 10 * len(_METRICS))}")


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000):
    """95% percentile interval of the mean difference, resampling grids (fixed seed)."""
    idx = np.random.default_rng(0).integers(0, len(diffs), size=(n_boot, len(diffs)))
    return np.percentile(diffs[idx].mean(axis=1), [2.5, 97.5])


def print_paired(ref_label: str, ref: dict, label: str, grids: dict, both: list) -> None:
    """Per-grid differences (run - reference); the runs of each grid are averaged first."""
    shared = [g for g in ref if g in grids]
    print(f"\nPAIRED DIFFERENCE PER GRID: {label} minus {ref_label}")
    print(f"  {'metric':<10}{'grids':>12}{'mean diff':>11}{'95% CI':>20}"
          f"{'better/tied/worse':>20}")
    print(f"  {'-' * 73}")
    # (metric, grids used, which grids, +1 if higher is better else -1)
    for metric, keys, which, sign in [('success', shared, 'all', 1), ('return', shared, 'all', 1),
                                      ('coverage', shared, 'all', 1),
                                      ('pushes', both, 'both', -1), ('length', both, 'both', -1)]:
        count = f"{len(keys)} {which}"
        if len(keys) < 2:
            print(f"  {metric:<10}{count:>12}{'n/a':>11}")
            continue
        diffs = np.array([np.mean([e[metric] for e in grids[g]]) -
                          np.mean([e[metric] for e in ref[g]]) for g in keys])
        low, high = bootstrap_ci(diffs)
        better = int(np.sum(sign * diffs > 1e-6))
        worse = int(np.sum(sign * diffs < -1e-6))
        print(f"  {metric:<10}{count:>12}{diffs.mean():>+11.3f}"
              f"{f'[{low:+.3f}, {high:+.3f}]':>20}"
              f"{f'{better}/{len(keys) - better - worse}/{worse}':>20}")
    print("  all = every shared grid, both = grids both solve in every run")


def main():
    parser = argparse.ArgumentParser(description='Compare saved per-episode eval results.')
    parser.add_argument('runs', nargs='+', help='label=file[:planner]; the first is the reference')
    parser.add_argument('--section', default='test_set',
                        help="Use sections starting with this (default test_set; e.g. 'fixed', "
                             "'train_set', or the --grids_dir name)")
    args = parser.parse_args()

    runs = [load_run(spec, args.section) for spec in args.runs]
    ref_label, ref = runs[0]

    for label, grids in runs[1:]:
        if set(grids) != set(ref):
            print(f"WARNING: '{label}' and '{ref_label}' were not evaluated on the same grids "
                  f"({len(set(grids) & set(ref))} in common)")

    print_header('ALL EPISODES', 'success')
    for label, grids in runs:
        eps = flatten(grids)
        print_row(label, eps, f"{100 * np.mean([e['success'] for e in eps]):.2f}%")

    print_header('SUCCESSFUL EPISODES ONLY', 'episodes')
    for label, grids in runs:
        eps = flatten(grids)
        if any(0 < e['success'] < 1 for e in eps):
            print(f"  {label:<20}  not available: per-grid means can't be split, "
                  f"use the _episodes.csv file")
            continue
        ok = [e for e in eps if e['success']]
        print_row(label, ok, f"{len(ok)}/{len(eps)}")

    for label, grids in runs[1:]:
        both = [g for g in ref if g in grids
                and all(e['success'] == 1 for e in ref[g] + grids[g])]
        print_header(f'GRIDS BOTH SOLVE IN EVERY RUN: {ref_label} vs {label}', 'grids')
        print_row(ref_label, flatten(ref, both), str(len(both)))
        print_row(label, flatten(grids, both), str(len(both)))
        print_paired(ref_label, ref, label, grids, both)


if __name__ == '__main__':
    main()
