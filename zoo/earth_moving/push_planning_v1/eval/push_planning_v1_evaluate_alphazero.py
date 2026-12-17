#!/usr/bin/env python3
"""
Post-training batch evaluation for AlphaZero push-planning.

Loads a checkpoint and evaluates on:
  1. Fixed held-out grids  (n_fixed_runs episodes each, regret computed)
  2. Training distribution (all 100 grids, 1 episode each)

Reports mean ± std (and min/max) for: success_rate, episode_return,
final_coverage, num_pushes, path_length, coverage_per_push, regret,
fraction_of_optimal.

Policy initialization uses compile_config + create_policy (same pattern as
push_planning_v1_single_grid_eval_mcts.py), so all DI-Engine defaults are
injected correctly.

Usage — run from the LightZero root:
    python zoo/earth_moving/push_planning_v1/eval/evaluate_alphazero.py \
        --ckpt data_az/<run_name>/ckpt/ckpt_best.pth.tar

Optional flags:
    --num_simulations  800   MCTS sims at inference (default 800)
    --n_fixed_runs     10    episodes per fixed grid (default 10)
    --n_train_grids    100   training grids to evaluate (default all)
    --seed             42
"""

import argparse
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict

# ── make LightZero root importable ────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent            # eval/
_LZ_ROOT = _HERE.parents[3]                        # → LightZero/
if str(_LZ_ROOT) not in sys.path:
    sys.path.insert(0, str(_LZ_ROOT))

from zoo.earth_moving.push_planning_v1.envs.push_planning_v1_lightzero_env import PushLightZeroEnv


# ─────────────────────────────────────────────────────────────────────────────
# Policy loader  (mirrors push_planning_v1_single_grid_eval_mcts.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_policy(ckpt_path: str, num_simulations: int = 800, root_noise_weight: float = 0.0):
    """
    Build policy via compile_config + create_policy (the DI-Engine standard),
    load checkpoint weights, and return (eval_mode_handle, compiled_cfg).

    This is the same initialization path used in
    push_planning_v1_single_grid_eval_mcts.py — all DI-Engine defaults are
    injected by compile_config, so the policy is properly configured.
    """
    from ding.config import compile_config
    from ding.policy import create_policy
    from lzero.model.alphazero_model import AlphaZeroModel
    from zoo.earth_moving.push_planning_v1.config.push_planning_v1_alphazero_config import (
        main_config, create_config,
    )

    # Deep-copy so we don't mutate the imported module-level config
    cfg_raw = deepcopy(main_config)

    # Override MCTS settings for pure inference (no exploration noise)
    cfg_raw.policy.mcts.num_simulations = num_simulations
    cfg_raw.policy.mcts.root_noise_weight = root_noise_weight

    # Required by DI-Engine compile_config
    cfg_raw.policy.type = 'alphazero'
    cfg_raw.policy.on_policy = False

    # Don't pin to any specific grid during compilation
    cfg_raw.env.initial_grid_path = None
    cfg_raw.env.multi_initial_grids_path = None

    cfg = compile_config(cfg_raw, seed=42, env=None, auto=True, create_cfg=create_config, save_cfg=False)

    # Build and load the model
    model = AlphaZeroModel(**cfg.policy.model)
    state_dict = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state_dict['model'])

    # Required extras before create_policy (same as single_grid_eval)
    cfg.policy.create_cfg = create_config
    cfg.policy.full_cfg = cfg

    policy_eval = create_policy(cfg.policy, model=model, enable_field=['eval']).eval_mode
    return policy_eval, cfg


# ─────────────────────────────────────────────────────────────────────────────
# Single-episode runner
# ─────────────────────────────────────────────────────────────────────────────

def run_episode(env: PushLightZeroEnv, policy_eval) -> dict:
    """
    Run one episode with no exploration noise.
    Call signature mirrors push_planning_v1_single_grid_eval_mcts.py:
        policy_output = policy.forward({0: obs})
        action = policy_output[0]['action']
    """
    obs = env.reset()
    done = False
    policy_eval.reset([0])

    while not done:
        policy_output = policy_eval.forward({0: obs})
        action = policy_output[0]['action']
        ts = env.step(action)
        obs, done = ts.obs, ts.done

    info = ts.info
    ret     = float(info.get('eval_episode_return', 0.0))
    cov     = float(info.get('final_coverage',      0.0))
    pushes  = int(  info.get('num_pushes_used',      0))
    success = float(info.get('success',              0.0))
    path    = float(info.get('total_path_length',    0.0))

    return {
        'episode_return':    ret,
        'coverage':          cov,
        'num_pushes':        pushes,
        'success':           success,
        'path_length':       path,
        'coverage_per_push': cov / max(pushes, 1),
        'coverage_per_length': cov / max(path, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Grid-set evaluator
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_grid_set(
    policy_eval,
    base_env_cfg: EasyDict,
    grid_paths: list,
    n_per_grid: int = 1,
    optimal_returns: dict = None,   # stem → known optimal episode return
) -> dict:
    """
    Evaluate policy on every grid in grid_paths (n_per_grid episodes each).
    Returns {metric: [values_across_all_episodes]}.
    """
    records = []
    for gp in grid_paths:
        gp = Path(gp)
        cfg = EasyDict(deepcopy(base_env_cfg))
        cfg.initial_grid_path = str(gp)
        cfg.multi_initial_grids_path = None
        env = PushLightZeroEnv(cfg)

        for _ in range(n_per_grid):
            m = run_episode(env, policy_eval)
            m['grid'] = gp.stem
            if optimal_returns and gp.stem in optimal_returns:
                opt = optimal_returns[gp.stem]
                m['regret']              = max(0.0, opt - m['episode_return'])
                m['fraction_of_optimal'] = m['episode_return'] / opt if opt > 0 else 0.0
            records.append(m)

        env.close()

    if not records:
        return {}
    return {k: [r[k] for r in records if k in r] for k in records[0]}


# ─────────────────────────────────────────────────────────────────────────────
# Pretty printer
# ─────────────────────────────────────────────────────────────────────────────

_METRICS = [
    ('success',              'Success Rate',         100, '%'),
    ('episode_return',       'Episode Return',         1, ''),
    ('coverage',             'Final Coverage',       100, '%'),
    ('num_pushes',           'Num Pushes',             1, ''),
    ('path_length',          'Total Path Length',      1, ''),
    ('coverage_per_push',    'Coverage / Push',       100, '%'),
    ('coverage_per_length',  'Coverage / Length',      1, ''),
    ('regret',               'Regret vs Optimal',      1, ''),
    ('fraction_of_optimal',  'Fraction of Optimal',  100, '%'),
]

def print_summary(label: str, metrics: dict) -> None:
    vals = next((v for k, v in metrics.items() if k != 'grid'), [])
    n = len(vals)
    print(f"\n{'─'*70}")
    print(f"  {label}   (n={n} episodes)")
    print(f"{'─'*70}")
    print(f"  {'Metric':<26}  {'Mean':>9}  {'±Std':>8}  {'Min':>8}  {'Max':>8}")
    print(f"  {'─'*64}")
    for key, name, scale, unit in _METRICS:
        if key not in metrics:
            continue
        arr = np.array(metrics[key], dtype=float)
        print(
            f"  {name:<26}  "
            f"{scale*np.mean(arr):8.3f}{unit}  "
            f"{scale*np.std(arr):7.3f}{unit}  "
            f"{scale*np.min(arr):7.3f}{unit}  "
            f"{scale*np.max(arr):7.3f}{unit}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Batch evaluation of an AlphaZero push-planning checkpoint.')
    parser.add_argument('--ckpt',            required=True,       help='Path to ckpt_best.pth.tar')
    parser.add_argument('--num_simulations', type=int, default=800)
    parser.add_argument('--n_fixed_runs',    type=int, default=10, help='Episodes per fixed grid')
    parser.add_argument('--n_train_grids',   type=int, default=100)
    parser.add_argument('--seed',            type=int, default=42)
    args = parser.parse_args()

    # OPTIMAL = {'simple_1_rect': 1.586, 'simple_1_rect_45': 1.772}
    # OPTIMAL = {'simple_1_rect': 2.305, 'simple_1_rect_45': 2.431}

    # ── load policy (uses compile_config + create_policy) ────────────────────
    print(f"\nCheckpoint:       {args.ckpt}")
    print(f"MCTS simulations: {args.num_simulations}  |  root_noise: 0.0 (inference)")
    policy_eval, cfg = load_policy(args.ckpt, args.num_simulations)

    # ── resolve grid directories ─────────────────────────────────────────────
    _script = (_HERE.parent).resolve()
    _root = _script

    for _ in range(5):
        _root = _root.parent
    _det = _root / 'clutter' / 'alphazero' / 'data' / 'deterministic'

    # fixed_grids_dir = _det / 'eval_grids'
    fixed_grids_dir = _det / 'eval_grids_10gs'
    # train_grids_dir = _det / '1_rect_occupancy_grids'
    train_grids_dir = _det / '2_rect_occupancy_grids_gs10'
    test_grids_dir = _det / '2_rect_occupancy_grids_test_gs10'
    # train_grids_dir = _det / '2_rect_occupancy_grids'
    # test_grids_dir = _det / '1_rect_occupancy_grids_test'
    # test_grids_dir = _det / '2_rect_occupancy_grids'

    base_env_cfg = EasyDict(deepcopy(cfg.env))
    base_env_cfg.multi_initial_grids_path = None
    base_env_cfg.initial_grid_path        = None

    # ── 1. Fixed held-out grids ──────────────────────────────────────────────
    fixed_paths = sorted(fixed_grids_dir.glob('*.npy'))
    if fixed_paths:
        m = evaluate_grid_set(policy_eval, base_env_cfg, fixed_paths,
                               n_per_grid=args.n_fixed_runs, optimal_returns=OPTIMAL)
        print_summary(
            f'FIXED HELD-OUT GRIDS  ({len(fixed_paths)} grids × {args.n_fixed_runs} runs)', m)

        print(f"\n{'─'*70}")
        print('  PER FIXED GRID BREAKDOWN')
        for gp in fixed_paths:
            m = evaluate_grid_set(policy_eval, base_env_cfg, [gp],
                                   n_per_grid=args.n_fixed_runs, optimal_returns=OPTIMAL)
            print_summary(Path(gp).stem, m)

    # ── 2. Training distribution ─────────────────────────────────────────────
    train_paths = sorted(train_grids_dir.glob('*.npy'))
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(train_paths,
                         size=min(args.n_train_grids, len(train_paths)),
                         replace=False).tolist()
    m = evaluate_grid_set(policy_eval, base_env_cfg, sample, n_per_grid=1)
    print("train path", train_grids_dir)
    print_summary(f'TRAINING DISTRIBUTION  ({len(sample)} grids × 1 episode)', m)

    # ── 3. Test distribution ─────────────────────────────────────────────
    test_paths = sorted(test_grids_dir.glob('*.npy'))
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(test_paths,
                         size=min(args.n_train_grids, len(test_paths)),
                         replace=False).tolist()
    m = evaluate_grid_set(policy_eval, base_env_cfg, sample, n_per_grid=1)
    print("test path", test_grids_dir)
    print_summary(f'TEST DISTRIBUTION  ({len(sample)} grids × 1 episode)', m)


if __name__ == '__main__':
    main()
