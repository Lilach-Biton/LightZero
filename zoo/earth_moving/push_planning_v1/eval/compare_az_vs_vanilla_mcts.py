#!/usr/bin/env python3
"""
Compare AlphaZero vs vanilla MCTS on push-planning eval grids.

Both planners use the same grids. Simulation budgets default to matched but can differ:
  AlphaZero   → --num_simulations per step
  Vanilla MCTS → --mcts_simulations per step (episodes/rollouts; defaults to --num_simulations)

episode_return is computed with the env's own get_terminal_reward for
both planners, so the number is directly comparable.

With --save, per-grid push plans are written to <save>_plans.json (AlphaZero + Vanilla
MCTS, plus the optimal plan when --oracle is on) so they can be replayed / visualized
later, keyed "<section>/<grid_stem>" to join the per-grid CSV.

Two evaluation modes:
  1. Fixed held-out grids  (--n_runs episodes each, on by default; skip with --no_fixed)
  2. Grid distribution     (--train_set/--test_set/--grids_dir, --n_grids, --n_runs_dist episodes each)

Usage (from LightZero root):
    # Fixed eval grids only (default)
    python zoo/earth_moving/push_planning_v1/eval/compare_az_vs_vanilla_mcts.py \\
        --ckpt data_az/<run>/ckpt/ckpt_best.pth.tar \\
        --num_simulations 400 --n_runs 10

    # Also evaluate on 100 training grids (1 run each)
    python zoo/earth_moving/push_planning_v1/eval/compare_az_vs_vanilla_mcts.py \\
        --ckpt data_az/<run>/ckpt/ckpt_best.pth.tar \\
        --num_simulations 400 --n_runs 10 \\
        --grids_dir 1_rect_occupancy_grids --n_grids 100

    # 2-rect test set
    python zoo/earth_moving/push_planning_v1/eval/compare_az_vs_vanilla_mcts.py \\
        --ckpt data_az/<run>/ckpt/ckpt_best.pth.tar \\
        --num_simulations 400 --n_runs 5 \\
        --grids_dir 2_rect_occupancy_grids_test --n_grids 50

    # Also evaluate on the checkpoint's OWN train AND held-out test distributions
    # (both paths taken from its saved config — no absolute path to type). --test_set
    # is the sibling "<train_dir>_test". Use several runs/grid under stochasticity.
    python zoo/earth_moving/push_planning_v1/eval/compare_az_vs_vanilla_mcts.py \\
        --ckpt data_az/<run>/ckpt/ckpt_best.pth.tar \\
        --num_simulations 400 --n_runs 10 \\
        --train_set --test_set --n_grids 100 --n_runs_dist 3 --save eval_diverse

Note: vanilla MCTS with episodes=400 is ~5-10x slower than AlphaZero per run
because it lacks a learned policy to prune the 720-action space.

Config source:
    The AlphaZero policy AND all env params (stochasticity, reward_k, grids, optima)
    are loaded from the run config saved next to the checkpoint (total_config.py), so
    the SAME command evaluates deterministic and stochastic checkpoints correctly with
    no code edit — and stays correct even after the repo config files are changed.
    Pass --config to force a specific config; if none is found beside the ckpt it
    falls back to the repo alphazero config module below.
"""

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict

# ── path setup ────────────────────────────────────────────────────────────────
_HERE     = Path(__file__).resolve().parent   # eval/
_LZ_ROOT  = _HERE.parents[3]                  # LightZero/
_PKG_ROOT = _HERE.parents[5]                  # earth_moving/ (package root)

for _p in [
    str(_LZ_ROOT),
    str(_PKG_ROOT / 'clutter' / 'mcts_vanilla_v1'),
    str(_PKG_ROOT / 'algorithms' / 'rl-agents'),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from zoo.earth_moving.push_planning_v1.envs.push_planning_v1_lightzero_env import PushLightZeroEnv
from push_environment_gym_wrapper import PushEnvironmentGym
from rl_agents.agents.tree_search.mcts import MCTSAgent

# ── FALLBACK config module ────────────────────────────────────────────────────
# The eval normally loads the run config saved NEXT TO the checkpoint (see
# find_saved_config / load_saved_config below), so the model arch AND every env param
# match the ckpt exactly — det and stoch ckpts both work with no edit, and results stay
# correct even after the repo config files change. This module import is used ONLY as the
# fallback when NO total_config.py is found beside the ckpt (and to resolve a relative
# --grids_dir base). det/stoch is auto-detected from the ckpt's OWN saved config, not from
# this line — point it at either config.
from zoo.earth_moving.push_planning_v1.config import (
    push_planning_v1_alphazero_s_config as az_cfg_module,
)
# from zoo.earth_moving.push_planning_v1.config import (
#     push_planning_v1_alphazero_config as az_cfg_module,  # deterministic fallback
# )


# ── saved-run-config loader (mirror push_planning_v1_evaluate_muzero) ─────────
def find_saved_config(ckpt_path):
    """Locate the run config saved next to a checkpoint (total_config.py or
    formatted_total_config.py), or None. AZ/MZ training writes it via
    compile_config(save_cfg=True), so it captures the EXACT model arch + env params."""
    ckpt_path = Path(ckpt_path)
    run_dir = ckpt_path.parent.parent if ckpt_path.parent.name == 'ckpt' else ckpt_path.parent
    for fn in ('total_config.py', 'formatted_total_config.py'):
        cand = run_dir / fn
        if cand.is_file():
            return cand
    return None


def load_saved_config(path) -> EasyDict:
    """Exec a compile_config(save_cfg=True) dump and return its fully-compiled
    `exp_config` as an EasyDict — used as-is, no recompilation. Predefines
    inf/nan/np because DI-engine's str() dump emits those bare."""
    path = Path(path)
    ns = {'inf': float('inf'), 'nan': float('nan'),
          'Infinity': float('inf'), 'NaN': float('nan'), 'np': np, 'array': np.array}
    exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), ns)
    for name in ('exp_config', 'main_config', 'cfg', 'config'):
        if isinstance(ns.get(name), dict):
            return EasyDict(deepcopy(ns[name]))
    raise ValueError(f"no exp_config/main_config dict found in {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_boundary_points(grid_size: int):
    return (
        [(0.0, y) for y in np.linspace(0.0, 1.0, grid_size, endpoint=False)]
        + [(x, 1.0) for x in np.linspace(0.0, 1.0, grid_size, endpoint=False)]
        + [(1.0, y) for y in np.linspace(1.0, 0.0, grid_size, endpoint=False)]
        + [(x, 0.0) for x in np.linspace(1.0, 0.0, grid_size, endpoint=False)]
    )


def _action_to_push(push_env, action):
    """(start_point, direction, shovel_type) in normed [0,1] world for an action taken from
    push_env's CURRENT state.

    Uses the env's own geometry (transform_push_to_normed_world), so it is exact
    for BOTH the relative- and absolute-action encodings and independent of any
    stochastic push outcome — the push rectangle depends only on (s_idx, delta_s,
    theta) and the fixed boundary. Must be called BEFORE stepping (needs the
    pre-step s_idx).
    """
    s_idx = int(push_env.current_state['s_idx'])
    # _decode_action handles int / np.integer / scalar np.ndarray index and raw
    # (delta_s, theta[, shovel]) tuples, for both the 2-tuple (flat) and 3-tuple
    # (enable_angled_shovel) action spaces.
    delta_s, theta, shovel = push_env._decode_action(action)
    start_point, _, alpha = push_env.transform_push_to_normed_world(s_idx, delta_s, theta)
    return np.asarray(start_point, dtype=float), np.array([np.cos(alpha), np.sin(alpha)]), shovel


def serialize_pushes(pushes):
    """Convert numpy push representations (start_point, direction[, shovel]) to
    JSON-serializable dicts for <save>_plans.json."""
    res = []
    for p in pushes:
        sp, d = p[0], p[1]
        sh = p[2] if len(p) > 2 else None
        res.append({
            "start_point": [float(x) for x in sp],
            "direction":   [float(x) for x in d],
            "shovel":      sh,
        })
    return res


# ─────────────────────────────────────────────────────────────────────────────
# AlphaZero
# ─────────────────────────────────────────────────────────────────────────────

def load_alphazero_policy(ckpt_path: str, num_simulations: int, config_path: str = None):
    """Build the eval-mode AlphaZero policy from a checkpoint.

    If `config_path` is given (a total_config.py saved next to the run), that run's OWN
    fully-compiled config is used as-is — model architecture AND every env param
    (stochasticity, reward_k, absolute_actions, grids, optima) match the checkpoint
    exactly, so this one tool evaluates det and stoch checkpoints with no code change and
    stays correct after the repo config files are edited. Otherwise the repo `az_cfg_module`
    is imported + compiled (legacy fallback). Returns (policy_eval, cfg).
    """
    from ding.policy import create_policy
    from lzero.model.alphazero_model import AlphaZeroModel
    import lzero.policy.alphazero  # noqa: F401  — register 'alphazero' in POLICY_REGISTRY

    if config_path is not None:
        # Fully-compiled run config — use as-is (no recompile, no training-config import),
        # exactly like the MuZero eval loader.
        cfg = load_saved_config(config_path)
    else:
        from ding.config import compile_config
        cfg_raw = deepcopy(az_cfg_module.main_config)
        cfg_raw.env.initial_grid_path = None
        # keep multi_initial_grids_path here so the shared block below can preserve it for
        # --train_set / --test_set before nulling it.
        cfg = compile_config(cfg_raw, seed=42, env=None, auto=True,
                             create_cfg=az_cfg_module.create_config, save_cfg=False)

    # ── eval overrides (both paths) ──
    cfg.policy.type = 'alphazero'
    cfg.policy.on_policy = False
    cfg.policy.mcts.num_simulations = num_simulations
    cfg.policy.mcts.root_noise_weight = 0.0     # deterministic eval — no root exploration noise
    # Preserve the training grids dir under a stable key BEFORE nulling the live path: the live
    # multi_initial_grids_path is nulled so the AZ MCTS simulator env (built from full_cfg.env)
    # doesn't sample a random grid during search, but --train_set / --test_set still need it.
    cfg.env.eval_train_grids_path = cfg.env.get('multi_initial_grids_path', None)
    cfg.env.initial_grid_path = None
    cfg.env.multi_initial_grids_path = None

    # AZ's MCTS builds its OWN simulator env from create_cfg.env.import_names + full_cfg.env
    # (lzero/policy/alphazero.py:_get_simulation_env), so both must be present whether the
    # config came from a saved dump (which has no create_cfg key) or the repo module. The env
    # type / import_names never differ between det and stoch, so rebuild them here from cfg.
    cfg.policy.create_cfg = EasyDict(dict(
        env=dict(
            type=cfg.env.get('type', 'push_lightzero'),
            import_names=cfg.env.get(
                'import_names',
                ['zoo.earth_moving.push_planning_v1.envs.push_planning_v1_lightzero_env']),
        ),
        policy=dict(
            type='alphazero',
            import_names=cfg.policy.get('import_names', ['lzero.policy.alphazero']),
        ),
    ))
    cfg.policy.full_cfg = cfg

    # Run the search simulator + model on GPU only if this machine actually has one — a saved
    # config baked with the training machine's cuda=True would otherwise crash on a CPU box.
    if cfg.policy.get('cuda', False) and torch.cuda.is_available():
        cfg.policy.device = 'cuda'
    else:
        cfg.policy.device = 'cpu'
        cfg.policy.cuda = False

    model = AlphaZeroModel(**cfg.policy.model)
    state_dict = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state_dict['model'])

    policy_eval = create_policy(cfg.policy, model=model, enable_field=['eval']).eval_mode
    return policy_eval, cfg


def run_alphazero_episode(grid_path: str, policy_eval, base_env_cfg: EasyDict,
                          capture_plan: bool = False) -> dict:
    cfg = EasyDict(deepcopy(base_env_cfg))
    cfg.initial_grid_path = str(grid_path)
    cfg.multi_initial_grids_path = None
    env = PushLightZeroEnv(cfg)

    obs = env.reset()
    done = False
    policy_eval.reset([0])

    pushes = []
    t0 = time.perf_counter()
    while not done:
        out = policy_eval.forward({0: obs})
        action = out[0]['action']
        if capture_plan:
            # Decode BEFORE stepping. env.push_env is the AZ env's OWN push env,
            # so this is correct even when it runs with absolute_actions=True.
            pushes.append(_action_to_push(env.push_env, action))
        ts  = env.step(action)
        obs, done = ts.obs, ts.done
    plan_time = time.perf_counter() - t0

    info = ts.info
    env.close()
    return {
        'coverage':       float(info.get('final_coverage',      0.0)),
        'num_pushes':     int(  info.get('num_pushes_used',      0)),
        'path_length':    float(info.get('total_path_length',    0.0)),
        'success':        float(info.get('success',              0.0)),
        'episode_return': float(info.get('eval_episode_return',  0.0)),
        'time':           plan_time,
        'pushes':         pushes,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Vanilla MCTS
# ─────────────────────────────────────────────────────────────────────────────

def build_gym_env(grid_path: str, grid_size: int, push_width: float,
                  max_pushes: int, coverage_thresh: float, reward_k: float,
                  stochasticity: bool = False, square_size: int = 500,
                  enable_angled_shovel: bool = False) -> PushEnvironmentGym:
    # Match the neural env's grid handling (_build_initial_grid) so every planner starts from
    # the IDENTICAL board. Deterministic grids are binary -> uint8 + count occupied cells.
    # Stochastic grids store FRACTIONAL occupancy in (0,1); casting them to uint8 truncates
    # every fractional cell to 0 -> total_occupied=0 -> compute_coverage 0/0 (nan) and no legal
    # actions (agent.act -> IndexError). Keep the stochastic grid float and SUM it, like AZ/MZ.
    grid = np.load(grid_path)
    if stochasticity:
        grid = grid.astype(np.float32)
        total_occupied = float(np.sum(grid))
    else:
        grid = grid.astype(np.uint8)
        total_occupied = float(np.count_nonzero(grid))
    if total_occupied <= 0:
        raise ValueError(f'empty grid loaded from {grid_path} (total_occupied={total_occupied}); '
                         'expected a non-empty occupancy grid')
    boundary_points = _build_boundary_points(grid_size)
    n = len(boundary_points)                              # 4 * grid_size = 80
    delta_s_options = list(range(-n // 2, n // 2))       # [-40 … 39]
    theta_options   = list(np.linspace(0, np.pi, 9))

    # Stochastic push draws n_moved ~ binomial(density * total_pixels_in_cell, p). With the
    # constructor default total_pixels_in_cell=0 every binomial(0,p)=0 and the n/total fractions
    # become 0/0=nan, so nothing is redistributed and every swept cell is simply cleared — a
    # PERFECT DETERMINISTIC clear (Vanilla gets zero variance + frac-of-optimal >100%). Derive it
    # exactly like the neural env (_build_initial_grid): (square_size // grid_size)**2 (=2500 for
    # 500/10), so Vanilla faces the SAME noise the AZ planner does.
    ratio = max(int(square_size) // int(grid_size), 1)
    total_pixels_in_cell = float(ratio * ratio)

    env = PushEnvironmentGym(
        boundary_points=boundary_points,
        delta_s_options=delta_s_options,
        theta_options=theta_options,
        push_width=push_width,
        initial_pos=0,
        max_pushes=max_pushes,
        coverage_thresh=coverage_thresh,
        occupancy_grid=grid,
        total_occupied=total_occupied,
        total_pixels_in_cell=total_pixels_in_cell,
        grid_size=grid_size,
        stochasticity=stochasticity,
        # angled shovel is stochastic-only; the env self-gates, so this is a no-op when off.
        enable_angled_shovel=enable_angled_shovel,
    )
    env.push_env.k = reward_k   # match AlphaZero's k in terminal reward
    return env


def run_vanilla_mcts_episode(grid_path: str, num_simulations: int,
                             capture_plan: bool = False, **env_kwargs) -> dict:
    # env_kwargs = the shared mcts_env_kwargs (grid_size / push_width / max_pushes /
    # coverage_thresh / reward_k / stochasticity / square_size / enable_angled_shovel),
    # forwarded straight to build_gym_env so the Vanilla env matches the AZ env exactly.
    # capture_plan records the executed pushes (for <save>_plans.json); off by default so
    # the hot eval path pays nothing.
    env = build_gym_env(grid_path, **env_kwargs)
    max_pushes      = int(env_kwargs['max_pushes'])
    coverage_thresh = float(env_kwargs['coverage_thresh'])
    agent = MCTSAgent(env, config=dict(
        horizon=max_pushes,
        episodes=num_simulations,
        # gamma=1.0 (undiscounted) so vanilla MCTS optimizes the SAME objective as
        # AlphaZero: total terminal length reward. With gamma<1 a 2-push terminal
        # reward is discounted more than a 1-push one (0.8^2=0.64 vs 0.8), which
        # biased MCTS toward fewer-push / longer-path plans and made it look
        # suboptimal on length at gs10 (where 2 imprecise pushes can beat 1 strict push).
        gamma=1.0,
        max_depth=max_pushes,
        temperature=50,
    ))

    state, _ = env.reset()
    done = False
    pushes = []
    t0 = time.perf_counter()
    while not done:
        action = agent.act(state)
        if capture_plan:
            # Decode BEFORE stepping (needs the pre-step s_idx). MCTS plans on env copies,
            # so the live push env still holds the current state — same contract as the AZ path.
            pushes.append(_action_to_push(env.get_push_env(), action))
        state, _, done, _, _ = env.step(action)
    plan_time = time.perf_counter() - t0

    push_env = env.get_push_env()
    coverage  = push_env.compute_coverage(state['grid_mask'])
    num_pushes = state['num_pushes']
    length    = state['length']
    success   = float(coverage >= coverage_thresh)

    # Score with the env's OWN terminal reward so AZ and vanilla MCTS use the identical
    # formula (single source of truth). The removed compute_terminal_return helper divided
    # length by (max_length * num_pushes) — the retired push-count-invariant denominator —
    # whereas the env uses the constant (max_length * max_pushes); on a 1-push episode that
    # inflated the length penalty ~max_pushes-fold and scored the same solution far lower
    # for MCTS than for AZ.
    ret = push_env.get_terminal_reward(state, state, coverage)
    return {
        'coverage':       coverage,
        'num_pushes':     num_pushes,
        'path_length':    length,
        'success':        success,
        'episode_return': ret,
        'time':           plan_time,
        'pushes':         pushes,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

_METRICS = [
    ('success',        'Success Rate',   100, '%'),
    ('episode_return', 'Return',           1, ''),
    ('coverage',       'Coverage',       100, '%'),
    ('num_pushes',     'Num Pushes',       1, ''),
    ('path_length',    'Path Length',      1, ''),
    ('time',           'Time / episode',   1, 's'),
]


def _summarize(records: list) -> dict:
    return {k: [r[k] for r in records] for k in records[0]}


class _Tee:
    """Mirror everything written to stdout into a file too (flushed per write so
    the log survives even if the run is interrupted)."""
    def __init__(self, path):
        self.file = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

    def close(self):
        self.file.close()


_CSV_FIELDS = [
    'section', 'grid', 'grid_path',
    'az_success', 'az_return', 'az_coverage', 'az_pushes', 'az_length', 'az_time',
    'mcts_success', 'mcts_return', 'mcts_coverage', 'mcts_pushes', 'mcts_length', 'mcts_time',
    'oracle_best_reward', 'oracle_best_len', 'oracle_best_pushes',
    'oracle_min_success_len', 'oracle_nodes', 'oracle_capped',
]


def _grid_row(section: str, stem: str, az_records: list, vm_records: list,
              orc: dict = None, grid_path: str = '') -> dict:
    """One per-grid CSV row: AZ + MCTS means for the grid, plus oracle if given.
    grid_path is the exact .npy so a row is enough to locate the grid for visualization;
    section+grid also distinguish fixed / train_set / test_set / grids_dir rows."""
    def m(recs, k):
        return round(float(np.mean([r[k] for r in recs])), 4) if recs else ''
    row = {
        'section': section, 'grid': stem, 'grid_path': grid_path,
        'az_success':    m(az_records, 'success'),
        'az_return':     m(az_records, 'episode_return'),
        'az_coverage':   m(az_records, 'coverage'),
        'az_pushes':     m(az_records, 'num_pushes'),
        'az_length':     m(az_records, 'path_length'),
        'az_time':       m(az_records, 'time'),
        'mcts_success':  m(vm_records, 'success'),
        'mcts_return':   m(vm_records, 'episode_return'),
        'mcts_coverage': m(vm_records, 'coverage'),
        'mcts_pushes':   m(vm_records, 'num_pushes'),
        'mcts_length':   m(vm_records, 'path_length'),
        'mcts_time':     m(vm_records, 'time'),
    }
    if orc is not None:
        row.update({
            'oracle_best_reward':     round(float(orc['best_reward']), 4),
            'oracle_best_len':        round(float(orc['best_len']), 4),
            'oracle_best_pushes':     orc['best_pushes'],
            'oracle_min_success_len': round(float(orc['min_success_len']), 4),
            'oracle_nodes':           orc['nodes'],
            'oracle_capped':          int(orc['capped']),
        })
    return row


def _write_csv(path: str, rows: list) -> None:
    import csv
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS, restval='')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _print_comparison(label: str, az: dict, vm: dict, n: int,
                       optimal: float = None, n_desc: str = None) -> None:
    opt_str   = f'  optimal={optimal:.3f}' if optimal is not None else ''
    # n_desc lets the distribution path say "100 grids × 1 run = 100 episodes"
    # instead of the misleading "n=100 runs each".
    count_str = n_desc if n_desc is not None else f'n={n} episodes'
    print(f"\n{'═'*80}")
    print(f"  {label}{opt_str}   ({count_str})")
    print(f"{'═'*80}")
    print(f"  {'Metric':<22}  {'AlphaZero':>14}  {'Vanilla MCTS':>14}  {'Δ AZ−MCTS':>12}")
    print(f"  {'─'*72}")
    for key, name, scale, unit in _METRICS:
        if key not in az or key not in vm:
            continue
        az_val  = scale * np.mean(az[key])
        vm_val  = scale * np.mean(vm[key])
        delta   = az_val - vm_val
        sign    = '+' if delta >= 0 else ''
        az_std  = scale * np.std(az[key])
        vm_std  = scale * np.std(vm[key])
        print(f"  {name:<22}  {az_val:>8.2f}±{az_std:<4.2f}{unit}  "
              f"{vm_val:>8.2f}±{vm_std:<4.2f}{unit}  {sign}{delta:>9.2f}{unit}")
    if optimal is not None:
        az_frac = np.mean(az['episode_return']) / optimal * 100
        vm_frac = np.mean(vm['episode_return']) / optimal * 100
        print(f"  {'Frac of Optimal':<22}  {az_frac:>12.1f}%  {vm_frac:>12.1f}%")
    if 'time' in az and 'time' in vm:
        az_t, vm_t = np.mean(az['time']), np.mean(vm['time'])
        if az_t > 0:
            print(f"  {'Speedup (MCTS/AZ)':<22}  {vm_t / az_t:>13.2f}x  "
                  f"(AZ is {vm_t / az_t:.1f}x faster)")


# Metrics repeated over a subset of episodes (successful only / grids both planners solve).
# Coverage is left out: it is >= coverage_thresh by definition on those episodes.
_SUBSET_METRICS = [
    ('episode_return', 'Return'),
    ('num_pushes',     'Num Pushes'),
    ('path_length',    'Path Length'),
]


def _print_subset_rows(title: str, az_records: list, vm_records: list) -> None:
    def stat(recs, key):
        if not recs:
            return f"{'n/a':>8}{'':5}"
        vals = [r[key] for r in recs]
        return f"{np.mean(vals):>8.2f}±{np.std(vals):<4.2f}"

    print(f"  {'─'*72}")
    print(f"  {title}")
    for key, name in _SUBSET_METRICS:
        line = f"  {name:<22}  {stat(az_records, key)}  {stat(vm_records, key)}"
        if az_records and vm_records:
            delta = np.mean([r[key] for r in az_records]) - np.mean([r[key] for r in vm_records])
            line += f"  {'+' if delta >= 0 else ''}{delta:>9.2f}"
        print(line)


def _print_success_rows(az_grids: list, vm_grids: list) -> None:
    """Extra rows under the all-episodes table. az_grids / vm_grids hold one list of episode
    records per grid, in the same grid order.

    Successful-only averages cover DIFFERENT episodes for each planner (a weaker planner only
    succeeds on the easier grids), so the second block repeats them on the grids where every
    run of both planners succeeded."""
    az_all = [r for recs in az_grids for r in recs]
    vm_all = [r for recs in vm_grids for r in recs]
    az_ok  = [r for r in az_all if r['success']]
    vm_ok  = [r for r in vm_all if r['success']]
    _print_subset_rows(
        f"SUCCESSFUL EPISODES ONLY   (AZ {len(az_ok)}/{len(az_all)}, "
        f"MCTS {len(vm_ok)}/{len(vm_all)})", az_ok, vm_ok)

    if len(az_grids) > 1:
        both = [(a, v) for a, v in zip(az_grids, vm_grids)
                if all(r['success'] for r in a) and all(r['success'] for r in v)]
        _print_subset_rows(
            f"GRIDS BOTH PLANNERS SOLVE IN EVERY RUN   ({len(both)}/{len(az_grids)} grids)",
            [r for a, _ in both for r in a], [r for _, v in both for r in v])


_EPISODE_FIELDS = ['section', 'grid', 'grid_path', 'planner', 'run',
                   'success', 'return', 'coverage', 'pushes', 'length', 'time']


def _init_episodes_csv(path: str) -> None:
    import csv
    with open(path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(_EPISODE_FIELDS)


def _append_episodes(path: str, section: str, stem: str, grid_path: str,
                     planner: str, records: list) -> None:
    """One row per episode, appended after every grid so an interrupted run keeps its results."""
    import csv
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        for i, r in enumerate(records):
            w.writerow([section, stem, grid_path, planner, i, int(r['success']),
                        float(r['episode_return']), float(r['coverage']),
                        int(r['num_pushes']), float(r['path_length']), float(r['time'])])


def _load_finished(path: str) -> dict:
    """{(section, grid, planner): [record, ...]} from the _episodes.csv of an interrupted run.
    The push plans are not stored in that file, so 'pushes' is empty for these episodes."""
    import csv
    finished = {}
    with open(path, newline='', encoding='utf-8', errors='replace') as f:
        # A hard stop can leave a cut last line or NUL bytes at the end of the file.
        for row in csv.DictReader(line.replace('\0', '') for line in f):
            try:
                rec = {
                    'coverage':       float(row['coverage']),
                    'num_pushes':     int(row['pushes']),
                    'path_length':    float(row['length']),
                    'success':        float(row['success']),
                    'episode_return': float(row['return']),
                    'time':           float(row['time']),
                    'pushes':         [],
                }
            except (TypeError, ValueError):
                continue
            finished.setdefault((row['section'], row['grid'], row['planner']), []).append(rec)
    return finished


# ─────────────────────────────────────────────────────────────────────────────
# Brute-force optimality oracle
# ─────────────────────────────────────────────────────────────────────────────

def oracle_best_plan(grid_path: str, node_cap: int = 2_000_000, **env_kwargs) -> dict:
    """Exhaustively search the PRUNED action tree (depth <= max_pushes) for the
    true per-grid optimum — an optimality certificate AZ can be measured against.

    Reports two things:
      * best_reward     — max of the env's terminal reward (exactly what AZ/MCTS
                          optimize), plus the plan / length / pushes achieving it.
      * min_success_len — the shortest path among plans reaching the coverage
                          threshold (the pure length optimum).
    On these grids coverage saturates ~1.0, so the two usually coincide; when they
    differ it means a longer plan buys extra coverage.

    Tractable because legal_actions_prune() keeps only pushes that hit material
    (branching collapses after the first push) and because reward strictly
    decreases in final length: a state re-reached with >= accumulated length is
    dominated and pruned, making this a shortest-path search rather than a blind
    720^depth enumeration.
    """
    root = build_gym_env(grid_path, **env_kwargs)
    root.reset()
    coverage_thresh = float(env_kwargs['coverage_thresh'])
    max_pushes      = int(env_kwargs['max_pushes'])

    best = {'reward': -np.inf, 'length': np.inf, 'pushes': 0,
            'coverage': 0.0, 'plan': None}
    min_success_len = [np.inf]     # shortest path among terminals with cov >= thresh
    min_success_plan = [None]      # the action plan achieving that shortest path
    seen = {}                      # (num_pushes, s_idx, grid_bytes) -> min length seen there
    nodes = [0]
    capped = [False]

    def record_terminal(pe, state, coverage, plan):
        r = pe.get_terminal_reward(state, state, coverage)
        if r > best['reward']:
            best.update(reward=float(r), length=float(state['length']),
                        pushes=int(state['num_pushes']),
                        coverage=float(coverage), plan=list(plan))
        if coverage >= coverage_thresh and float(state['length']) < min_success_len[0]:
            min_success_len[0] = float(state['length'])
            min_success_plan[0] = list(plan)

    def dfs(env_node, plan):
        if capped[0]:
            return
        nodes[0] += 1
        if nodes[0] > node_cap:
            capped[0] = True
            return
        pe = env_node.get_push_env()
        state = pe.current_state
        cov = pe.compute_coverage(state['grid_mask'])

        if cov >= coverage_thresh or state['num_pushes'] >= max_pushes:
            record_terminal(pe, state, cov, plan)
            return

        # Length-dominance prune: identical (grid, boundary pos, push count) reached
        # with a shorter path dominates every continuation (reward decreases in final
        # length), so skip if we've already been here at <= this accumulated length.
        key = (int(state['num_pushes']), int(state['s_idx']),
               state['grid_mask'].tobytes())
        L = float(state['length'])
        prev = seen.get(key)
        if prev is not None and prev <= L + 1e-9:
            return
        seen[key] = L

        for a in pe.get_available_actions():
            child = env_node.get_copy()
            child.step(a)
            dfs(child, plan + [a])

    dfs(root, [])
    return {
        'best_reward':     best['reward'],
        'best_len':        best['length'],
        'best_pushes':     best['pushes'],
        'best_coverage':   best['coverage'],
        'plan':            best['plan'],
        'min_success_len': min_success_len[0],
        'min_success_plan': min_success_plan[0],
        'nodes':           nodes[0],
        'capped':          capped[0],
    }


def _print_oracle(label: str, orc: dict, az_reward: float, az_len: float) -> None:
    cap  = '  [CAPPED — not exhaustive]' if orc['capped'] else ''
    frac = 100.0 * az_reward / orc['best_reward'] if orc['best_reward'] > 0 else 0.0
    print(f"  ORACLE  best_reward={orc['best_reward']:.3f} "
          f"(len={orc['best_len']:.2f}, pushes={orc['best_pushes']}, "
          f"cov={orc['best_coverage']:.2f})   "
          f"min_success_len={orc['min_success_len']:.2f}   "
          f"[nodes={orc['nodes']}]{cap}")
    print(f"          AZ reward={az_reward:.3f} → {frac:.1f}% of optimal   "
          f"AZ len={az_len:.2f}  "
          f"(Δ {az_len - orc['best_len']:+.2f} vs reward-opt, "
          f"{az_len - orc['min_success_len']:+.2f} vs length-opt)")


def _print_oracle_summary(label: str, rows: list) -> None:
    """rows: list of (orc_dict, az_reward_mean, az_len_mean) per grid."""
    n      = len(rows)
    opt_r  = np.array([o['best_reward']     for o, _, _ in rows])
    opt_l  = np.array([o['best_len']        for o, _, _ in rows])
    opt_sl = np.array([o['min_success_len'] for o, _, _ in rows])
    az_r   = np.array([r for _, r, _ in rows])
    az_l   = np.array([l for _, _, l in rows])
    n_cap  = int(sum(o['capped'] for o, _, _ in rows))
    hit    = int(np.sum(az_r >= opt_r - 1e-3))
    frac   = 100.0 * float(np.mean(np.where(opt_r > 0, az_r / opt_r, 1.0)))
    len_gap = az_l - opt_sl                      # per-grid length gap vs length-optimum
    hit_len = int(np.sum(len_gap <= 1e-3))
    print(f"\n  {'─'*72}")
    print(f"  ORACLE (brute-force optimum) over {n} grids — {label}")
    print(f"  {'─'*72}")
    print(f"  {'Mean optimal reward':<22}  {opt_r.mean():>8.3f}     "
          f"{'Mean AZ reward':<16}  {az_r.mean():>8.3f}  ({frac:.2f}% of optimal)")
    print(f"  {'Mean reward-opt len':<22}  {opt_l.mean():>8.2f}     "
          f"{'Mean AZ len':<16}  {az_l.mean():>8.2f}  (Δ {az_l.mean()-opt_l.mean():+.2f})")
    print(f"  {'Mean length-opt len':<22}  {opt_sl.mean():>8.2f}     "
          f"{'':<16}  {'':>8}   (AZ Δ {az_l.mean()-opt_sl.mean():+.2f} vs length-opt)")
    print(f"  AZ hit the optimal reward on {hit}/{n} grids")
    print(f"  AZ hit min-length on       {hit_len}/{n} grids   "
          f"(length gap vs optimum: median {np.median(len_gap):+.2f}, max {len_gap.max():+.2f})")
    if n_cap:
        print(f"  WARNING: {n_cap}/{n} grids hit the node cap — oracle NOT exhaustive there")


# ─────────────────────────────────────────────────────────────────────────────
# Miss visualization (AZ plan vs optimal plan on the occupancy grid)
# ─────────────────────────────────────────────────────────────────────────────

_PUSH_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']  # by push order


def _replay_plan_pushes(grid_path: str, mcts_env_kwargs: dict, plan) -> list:
    """Replay an action plan on a fresh (relative-action) push env and return the
    list of (start_point, direction) pushes. Used for the oracle's optimal plan,
    whose actions are in the relative encoding build_gym_env produces."""
    if not plan:
        return []
    genv = build_gym_env(grid_path, **mcts_env_kwargs)
    genv.reset()
    pe = genv.get_push_env()
    pushes = []
    for a in plan:
        pushes.append(_action_to_push(pe, a))   # decode from the pre-step state
        genv.step(a)
    return pushes


def _render_plan_panel(ax, push_env, bg_grid, pushes, title) -> None:
    """Draw one planner's plan (list of (start_point, direction)) over the initial
    occupancy grid onto a matplotlib Axes. Pushes are colored + numbered by order.
    push_env is only used for config-identical geometry (grid_size / grid_res /
    boundary_points / _draw_push_on_ax), so any env of the same config works."""
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.imshow(bg_grid.T, origin='lower', cmap='Greys', vmin=0, vmax=1,
              extent=[0, 1, 0, 1], alpha=0.85)
    for k in range(push_env.grid_size + 1):
        v = k * push_env.grid_res
        ax.axvline(x=v, color='lightgray', linewidth=0.4, alpha=0.6)
        ax.axhline(y=v, color='lightgray', linewidth=0.4, alpha=0.6)
    bx, by = zip(*push_env.boundary_points)
    ax.plot(list(bx) + [bx[0]], list(by) + [by[0]], 'k-', linewidth=1)
    for idx, push in enumerate(pushes):
        sp, d = push[0], push[1]
        shovel = push[2] if len(push) > 2 else None   # angled-shovel plans carry a 3rd elem
        color = _PUSH_COLORS[idx % len(_PUSH_COLORS)]
        push_env._draw_push_on_ax(ax, sp, d, color=color, alpha=0.45, shovel_type=shovel)
        ax.annotate(str(idx + 1), xy=(float(sp[0]), float(sp[1])),
                    fontsize=9, fontweight='bold', color=color, ha='center', va='center',
                    bbox=dict(boxstyle='circle,pad=0.15', fc='white', ec=color, lw=1))
    ax.set_title(title, fontsize=9)
    ax.axis('off')


def _save_miss_comparison(out_path, grid_stem, bg_grid, push_env,
                          az_pushes, az_len, az_pushcount, az_cov,
                          opt_pushes, opt_len, opt_pushcount) -> None:
    """Compose a 2-panel PNG: AZ plan (left) vs shortest optimal plan (right) on
    one occupancy grid. Uses FigureCanvasAgg directly — headless-safe (no plt,
    no display server), same as the env's render_frame_to_array."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(10, 5.2), dpi=120)
    FigureCanvasAgg(fig)
    axL = fig.add_subplot(1, 2, 1)
    axR = fig.add_subplot(1, 2, 2)
    _render_plan_panel(axL, push_env, bg_grid, az_pushes,
                       f'AlphaZero   len={az_len:.2f}  pushes={az_pushcount}  cov={az_cov:.0%}')
    _render_plan_panel(axR, push_env, bg_grid, opt_pushes,
                       f'Optimal (shortest)   len={opt_len:.2f}  pushes={opt_pushcount}')
    fig.suptitle(f'{grid_stem}    AZ length gap +{az_len - opt_len:.2f}', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(str(out_path))


def _maybe_save_miss_viz(grid_path: str, stem: str, orc: dict, az_record: dict,
                         mcts_env_kwargs: dict, out_dir: str, gap_tol: float):
    """If AZ's length exceeds the oracle's shortest-successful length by > gap_tol,
    save an AZ-vs-optimal PNG. Returns the Path if written, else None."""
    if orc is None or orc.get('min_success_plan') is None:
        return None
    az_len  = float(az_record['path_length'])
    opt_len = float(orc['min_success_len'])
    if not np.isfinite(opt_len) or az_len - opt_len <= gap_tol:
        return None
    az_pushes  = az_record.get('pushes') or []
    opt_pushes = _replay_plan_pushes(grid_path, mcts_env_kwargs, orc['min_success_plan'])
    bg_grid    = np.load(grid_path).astype(np.uint8)
    render_pe  = build_gym_env(grid_path, **mcts_env_kwargs).get_push_env()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'miss_{stem}.png'
    _save_miss_comparison(
        out_path, stem, bg_grid, render_pe,
        az_pushes, az_len, int(az_record['num_pushes']), float(az_record['coverage']),
        opt_pushes, opt_len, len(orc['min_success_plan']))
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _eval_grid_set(label: str, grid_paths: list, n_runs: int,
                   policy_eval, base_env_cfg: EasyDict,
                   num_simulations: int, mcts_env_kwargs: dict,
                   optimal_map: dict = None, oracle_cfg: dict = None,
                   csv_rows: list = None, viz_cfg: dict = None,
                   saved_plans: dict = None, section: str = 'dist',
                   episodes_csv: str = None, finished: dict = None) -> None:
    """Evaluate both planners on a list of grids and print comparison.

    When oracle_cfg is given (dict of oracle_best_plan kwargs incl. node_cap), the
    brute-force per-grid optimum is also computed and an AZ-vs-optimal summary
    printed — the only way to certify AZ optimality on the random eval set.
    When csv_rows is given, one per-grid row is appended for later CSV export.
    Episodes found in finished (see _load_finished) are reused instead of run again.
    """
    finished = finished or {}
    az_all, vm_all = [], []
    az_grids, vm_grids = [], []      # the same records, grouped per grid
    oracle_rows = []

    for i, gp in enumerate(grid_paths):
        gp = Path(gp)
        print(f"  [{i+1}/{len(grid_paths)}] {gp.stem}", end='  ', flush=True)

        grid_az, grid_vm = [], []
        done_az = finished.get((section, gp.stem, 'az'), [])
        done_vm = finished.get((section, gp.stem, 'mcts'), [])
        for r in range(n_runs):
            reuse = r < len(done_az)
            # Capture every run's plan when saving (so the JSON holds one plan per run);
            # otherwise only run 0 for the miss-viz PNG.
            rec = done_az[r] if reuse else run_alphazero_episode(
                str(gp), policy_eval, base_env_cfg,
                capture_plan=(saved_plans is not None or (viz_cfg is not None and r == 0)))
            grid_az.append(rec)
            az_all.append(rec)
            print('.' if reuse else 'A', end='', flush=True)

        for r in range(n_runs):
            reuse = r < len(done_vm)
            rec = done_vm[r] if reuse else run_vanilla_mcts_episode(
                str(gp), num_simulations, capture_plan=(saved_plans is not None),
                **mcts_env_kwargs)
            grid_vm.append(rec)
            vm_all.append(rec)
            print('.' if reuse else 'M', end='', flush=True)

        az_grids.append(grid_az)
        vm_grids.append(grid_vm)
        if episodes_csv is not None:
            _append_episodes(episodes_csv, section, gp.stem, str(gp), 'az', grid_az)
            _append_episodes(episodes_csv, section, gp.stem, str(gp), 'mcts', grid_vm)

        orc = None
        opt_pushes = None
        if oracle_cfg is not None:
            orc = oracle_best_plan(str(gp), **oracle_cfg)
            if saved_plans is not None:
                opt_pushes = _replay_plan_pushes(str(gp), mcts_env_kwargs, orc['min_success_plan'])
            az_r = float(np.mean([r['episode_return'] for r in grid_az]))
            az_l = float(np.mean([r['path_length']    for r in grid_az]))
            oracle_rows.append((orc, az_r, az_l))
            print('O!' if orc['capped'] else 'O', end='', flush=True)

        if viz_cfg is not None and orc is not None and \
                (viz_cfg['max'] == 0 or viz_cfg['count'][0] < viz_cfg['max']):
            p = _maybe_save_miss_viz(str(gp), gp.stem, orc, grid_az[0],
                                     mcts_env_kwargs, viz_cfg['out_dir'], viz_cfg['gap_tol'])
            if p is not None:
                viz_cfg['count'][0] += 1
                print(f' viz→{p.name}', end='', flush=True)

        if saved_plans is not None:
            # Key by section+stem, NOT stem alone: the fixed / train_set / test_set / grids_dir
            # sets reuse the SAME filenames (the diverse train & _test dirs both name grids
            # grid_0000.npy ...), so a stem-only key would silently overwrite. Store grid_path so
            # a later visualizer can load the exact .npy without guessing its directory.
            entry = {
                "grid_path":   str(gp),
                "az_pushes":   [serialize_pushes(rec['pushes']) for rec in grid_az],
                "mcts_pushes": [serialize_pushes(rec['pushes']) for rec in grid_vm],
            }
            if opt_pushes:
                entry["optimal_pushes"] = serialize_pushes(opt_pushes)
            saved_plans[f"{section}/{gp.stem}"] = entry

        if csv_rows is not None:
            csv_rows.append(_grid_row(section, gp.stem, grid_az, grid_vm, orc, grid_path=str(gp)))

        print()

    if az_all:
        _print_comparison(
            label, _summarize(az_all), _summarize(vm_all), n=len(az_all),
            n_desc=f"{len(grid_paths)} grids × {n_runs} run"
                   f"{'s' if n_runs != 1 else ''} = {len(az_all)} episodes")
        _print_success_rows(az_grids, vm_grids)
    if oracle_rows:
        _print_oracle_summary(label, oracle_rows)


def main():
    parser = argparse.ArgumentParser(
        description='Compare AlphaZero vs vanilla MCTS on push-planning grids.')
    parser.add_argument('--ckpt',            required=True,
                        help='Path to ckpt_best.pth.tar')
    parser.add_argument('--config',          default=None,
                        help='Path to a saved run config (total_config.py) defining the eval. '
                             'Default: auto-detect the one saved beside the ckpt. Its env params '
                             '+ model arch drive everything, so det and stoch ckpts both work '
                             'unchanged; falls back to the repo alphazero config module if none.')
    parser.add_argument('--num_simulations', type=int, default=400,
                        help='AlphaZero MCTS sim budget per step (also the default Vanilla '
                             'budget unless --mcts_simulations overrides it)')
    parser.add_argument('--mcts_simulations', type=int, default=None,
                        help='Vanilla MCTS budget (episodes/rollouts) per step. Default: match '
                             '--num_simulations. Set it higher/lower to compare the planners at '
                             'UNMATCHED search budgets (AZ keeps --num_simulations).')
    parser.add_argument('--n_runs',          type=int, default=10,
                        help='Episodes per fixed-eval grid per planner')
    parser.add_argument('--no_fixed',        action='store_true',
                        help='Skip the fixed held-out grid set (evaluate only '
                             '--train_set / --test_set / --grids_dir).')
    parser.add_argument('--train_set',       action='store_true',
                        help="Also evaluate on the checkpoint's OWN training distribution "
                             '(multi_initial_grids_path read from its saved config — e.g. the '
                             'diverse 600-grid set), sampled like --grids_dir. Under '
                             'stochasticity use --n_runs_dist > 1 for meaningful mean/std.')
    parser.add_argument('--test_set',        action='store_true',
                        help="Also evaluate on the checkpoint's held-out TEST distribution — "
                             'the sibling "<train_dir>_test" of multi_initial_grids_path '
                             '(e.g. diverse_occupancy_grids_gs10_stochastic_test), read from '
                             'its saved config so no absolute path is typed. Same sampling as '
                             '--train_set; use --n_runs_dist > 1 under stochasticity.')
    parser.add_argument('--grids_dir',       default=None,
                        help='Extra grid directory to also evaluate (e.g. a held-out test set). '
                             'A relative name resolves under the ckpt grids base (data/stochastic '
                             'or data/deterministic); pass an absolute path to use it directly.')
    parser.add_argument('--n_grids',         type=int, default=100,
                        help='How many grids to sample from --grids_dir (default 100)')
    parser.add_argument('--n_runs_dist',     type=int, default=1,
                        help='Episodes per grid in the distribution eval (default 1)')
    parser.add_argument('--seed',            type=int, default=42)
    parser.add_argument('--oracle',          action='store_true',
                        help='Also brute-force the true per-grid optimum (min-length / '
                             'max-reward plan over the pruned action tree) and report '
                             'AZ as a fraction of it. Gives an optimality certificate '
                             'instead of just an AZ-vs-MCTS comparison.')
    parser.add_argument('--oracle_node_cap', type=int, default=2_000_000,
                        help='Safety cap on tree nodes per grid; a grid exceeding it is '
                             'flagged CAPPED (its oracle is not exhaustive).')
    parser.add_argument('--save', default=None,
                        help='If set, mirror the full console output to <save>.txt and '
                             'write per-grid results to <save>.csv, so results are not lost.')
    parser.add_argument('--viz_misses', action='store_true',
                        help='Save an AZ-vs-optimal comparison PNG for every grid where AZ '
                             'exceeds the oracle shortest-successful length by > --viz_gap_tol. '
                             'Requires --oracle (the optimal plan comes from the oracle).')
    parser.add_argument('--viz_dir', default=None,
                        help='Directory for miss PNGs (default: <save>_miss_viz, else ./az_miss_viz).')
    parser.add_argument('--viz_gap_tol', type=float, default=0.1,
                        help='Min AZ-minus-optimal length gap (grid units) to draw a grid '
                             '(default 0.1 = our near-tie threshold; smaller draws more).')
    parser.add_argument('--viz_max', type=int, default=0,
                        help='Cap the number of miss PNGs written (0 = unlimited).')
    parser.add_argument('--resume_from', default=None,
                        help='_episodes.csv of an interrupted run of the SAME command: its episodes '
                             'are reused and only the missing ones are run. Use a new --save name.')
    args = parser.parse_args()

    finished = {}
    if args.resume_from:
        if args.save and Path(args.resume_from).resolve() == Path(f"{args.save}_episodes.csv").resolve():
            parser.error('--resume_from is the file --save would overwrite; use a new --save name')
        finished = _load_finished(args.resume_from)

    # ── stdout mirror first, so config resolution + every print is captured ──
    _tee = _Tee(f"{args.save}.txt") if args.save else None
    if _tee is not None:
        sys.stdout = _tee
    csv_rows = []
    saved_plans = {}
    episodes_csv = f"{args.save}_episodes.csv" if args.save else None
    if episodes_csv is not None:
        _init_episodes_csv(episodes_csv)

    # Vanilla MCTS uses its own budget when given, else matches AlphaZero's --num_simulations.
    mcts_sims = args.mcts_simulations if args.mcts_simulations is not None else args.num_simulations

    print(f"\nCheckpoint:       {args.ckpt}")
    if mcts_sims == args.num_simulations:
        print(f"Simulations/step: {args.num_simulations}  (matched for both planners)")
    else:
        print(f"Simulations/step: AlphaZero={args.num_simulations}  VanillaMCTS={mcts_sims}  (UNMATCHED)")
    print(f"Fixed eval runs:  {args.n_runs} per grid")
    if args.train_set:
        print(f"Train set:        ON  ({args.n_grids} grids × {args.n_runs_dist} run each, from ckpt config)")
    if args.test_set:
        print(f"Test set:         ON  ({args.n_grids} grids × {args.n_runs_dist} run each, sibling _test from ckpt config)")
    if args.grids_dir:
        print(f"Distribution:     {args.grids_dir}  ({args.n_grids} grids × {args.n_runs_dist} run each)")
    if args.resume_from:
        print(f"Resumed from:     {args.resume_from}  "
              f"({sum(len(v) for v in finished.values())} episodes reused, shown as '.')")
    print(f"Note: episode_return uses the env's own get_terminal_reward for both planners.")

    # ── AlphaZero policy — config comes from the ckpt's OWN saved run config ──
    # find_saved_config locates total_config.py beside the ckpt; loading it means the model
    # arch AND every env param (stochasticity, reward_k, absolute_actions, grids, optima) match
    # the checkpoint EXACTLY — so this one tool evaluates det and stoch ckpts with no code edit,
    # and stays correct even after the repo config files change. --config overrides the path;
    # if nothing is found beside the ckpt we fall back to the repo module (az_cfg_module).
    config_path = args.config or find_saved_config(args.ckpt)
    if config_path is not None:
        print(f"Run config:       {config_path}  (from ckpt dir — arch + env params match ckpt)")
    else:
        print(f"Run config:       none beside ckpt — FALLBACK to repo module {az_cfg_module.__name__}")
    policy_eval, cfg = load_alphazero_policy(
        args.ckpt, args.num_simulations,
        config_path=str(config_path) if config_path is not None else None)

    # Every downstream value is now read from the ckpt's config (cfg.env), not a module global.
    stochasticity = bool(cfg.env.get('stochasticity', False))

    # The brute-force oracle assumes DETERMINISTIC transitions: its DFS calls env.step, which
    # under stochastic pushes samples ONE random outcome, so the "optimum" is a single random
    # realization — not a valid bound. Disable it for stochastic checkpoints and fall back to
    # the config's fixed_grid_optimal_returns for the Frac-of-Optimal line.
    if args.oracle and stochasticity:
        print("WARNING: --oracle is invalid under stochastic dynamics (brute-force DFS assumes "
              "deterministic transitions); disabling it. Frac-of-Optimal uses the config's "
              "fixed_grid_optimal_returns instead.")
        args.oracle = False
    if args.viz_misses and not args.oracle:
        print("WARNING: --viz_misses requires --oracle (optimal plan comes from the oracle); "
              "disabling visualization.")
        args.viz_misses = False
    if args.oracle:
        print(f"Oracle:           ON  (brute-force optimum per grid, node_cap={args.oracle_node_cap:,})")

    # ── miss-visualization setup ──────────────────────────────────────────────
    viz_dir = None
    viz_count = [0]
    viz_cfg = None
    if args.viz_misses:
        viz_dir = args.viz_dir or (f"{args.save}_miss_viz" if args.save else "az_miss_viz")
        viz_cfg = dict(out_dir=viz_dir, gap_tol=args.viz_gap_tol,
                       max=args.viz_max, count=viz_count)
        print(f"Miss viz:         ON  → {viz_dir}  "
              f"(gap_tol={args.viz_gap_tol}, max={args.viz_max or '∞'})")

    # Per-grid optima come straight from the ckpt's config env dict (fixed_grid_optimal_returns),
    # so Frac-of-Optimal is correct for whatever grid_size / reward_k / stochasticity it used
    # (stochastic diverse: edge_1_rect / mid_1_rect; deterministic: simple_1_rect[_45]).
    OPTIMAL = dict(cfg.env.get('fixed_grid_optimal_returns', None) or {})

    base_env_cfg = EasyDict(deepcopy(cfg.env))
    base_env_cfg.multi_initial_grids_path = None
    base_env_cfg.initial_grid_path        = None

    mcts_env_kwargs = dict(
        grid_size            = cfg.env.grid_size,
        push_width           = cfg.env.push_width,
        max_pushes           = cfg.env.max_pushes,
        coverage_thresh      = cfg.env.coverage_thresh,
        reward_k             = cfg.env.reward_k,
        # Give the Vanilla/oracle envs the SAME dynamics as AZ, else Vanilla silently runs a
        # perfect deterministic clear on stochastic grids (see build_gym_env).
        stochasticity        = stochasticity,
        square_size          = int(cfg.env.get('square_size', 500)),
        enable_angled_shovel = bool(cfg.env.get('enable_angled_shovel', False)),
    )

    # ── grid directories — derived from the ckpt config's fixed_eval_grids_path ──
    # Its parent is the grids base (data/stochastic or data/deterministic), used to resolve a
    # relative --grids_dir. Fall back to the repo module's paths only if the ckpt config lacks it.
    fixed_eval_grids_path = cfg.env.get('fixed_eval_grids_path', None) \
        or getattr(az_cfg_module, 'fixed_eval_grids_path', None)
    if fixed_eval_grids_path:
        fixed_grids_dir = Path(fixed_eval_grids_path)
        grids_base      = fixed_grids_dir.parent
    else:
        grids_base = Path(getattr(az_cfg_module, 'stoch_grids_dir', None)
                          or getattr(az_cfg_module, 'det_grids_dir', '.'))
        fixed_grids_dir = grids_base / 'eval_grids'
    fixed_paths = sorted(fixed_grids_dir.glob('*.npy'))

    rng = np.random.default_rng(args.seed)

    # ── 1. Fixed held-out grids ───────────────────────────────────────────────
    if args.no_fixed:
        print("\nSkipping fixed held-out grids (--no_fixed).")
    elif not fixed_paths:
        print(f"WARNING: no .npy grids found in {fixed_grids_dir}")
    else:
        print(f"\n{'─'*80}")
        print(f"  FIXED HELD-OUT GRIDS  ({len(fixed_paths)} grids × {args.n_runs} runs each)")
        print(f"{'─'*80}")
        for gp in fixed_paths:
            az_records, vm_records = [], []
            print(f"\n  {gp.stem}", flush=True)

            done_az = finished.get(('fixed', gp.stem, 'az'), [])
            done_vm = finished.get(('fixed', gp.stem, 'mcts'), [])
            for i in range(args.n_runs):
                print(f"    AlphaZero   {i+1}/{args.n_runs}", end='\r', flush=True)
                # Capture every run's plan when saving; else only run 0 for the miss-viz PNG.
                az_records.append(done_az[i] if i < len(done_az) else run_alphazero_episode(
                    str(gp), policy_eval, base_env_cfg,
                    capture_plan=(bool(args.save) or (args.viz_misses and i == 0))))
            print()

            for i in range(args.n_runs):
                print(f"    VanillaMCTS {i+1}/{args.n_runs}", end='\r', flush=True)
                vm_records.append(done_vm[i] if i < len(done_vm) else run_vanilla_mcts_episode(
                    str(gp), mcts_sims, capture_plan=bool(args.save), **mcts_env_kwargs))
            print()

            _print_comparison(
                gp.stem, _summarize(az_records), _summarize(vm_records), args.n_runs,
                optimal=OPTIMAL.get(gp.stem),
                n_desc=f"{args.n_runs} run{'s' if args.n_runs != 1 else ''} on this grid")
            _print_success_rows([az_records], [vm_records])
            if episodes_csv is not None:
                _append_episodes(episodes_csv, 'fixed', gp.stem, str(gp), 'az', az_records)
                _append_episodes(episodes_csv, 'fixed', gp.stem, str(gp), 'mcts', vm_records)

            orc = None
            opt_pushes = None
            if args.oracle:
                orc = oracle_best_plan(str(gp), node_cap=args.oracle_node_cap,
                                       **mcts_env_kwargs)
                if args.save:
                    opt_pushes = _replay_plan_pushes(str(gp), mcts_env_kwargs,
                                                     orc['min_success_plan'])
                az_r = float(np.mean([r['episode_return'] for r in az_records]))
                az_l = float(np.mean([r['path_length']    for r in az_records]))
                _print_oracle(gp.stem, orc, az_r, az_l)

                if viz_cfg is not None and \
                        (viz_cfg['max'] == 0 or viz_cfg['count'][0] < viz_cfg['max']):
                    p = _maybe_save_miss_viz(str(gp), gp.stem, orc, az_records[0],
                                             mcts_env_kwargs, viz_cfg['out_dir'],
                                             viz_cfg['gap_tol'])
                    if p is not None:
                        viz_cfg['count'][0] += 1
                        print(f"    viz → {p.name}")

            if args.save:
                fixed_entry = {
                    "grid_path":   str(gp),
                    "az_pushes":   [serialize_pushes(r['pushes']) for r in az_records],
                    "mcts_pushes": [serialize_pushes(r['pushes']) for r in vm_records],
                }
                if opt_pushes:
                    fixed_entry["optimal_pushes"] = serialize_pushes(opt_pushes)
                saved_plans[f"fixed/{gp.stem}"] = fixed_entry

            csv_rows.append(_grid_row('fixed', gp.stem, az_records, vm_records, orc, grid_path=str(gp)))

    # ── 2. Grid distributions (optional) — the ckpt's own train/test sets and/or --grids_dir ──
    # --train_set / --test_set pull their paths straight from the ckpt's saved config (the diverse
    # grids it trained on, and the sibling "<train_dir>_test"), so no machine-specific absolute
    # path is needed. --grids_dir adds any other directory on top; all are sampled the same way.
    # Read the key the loader STASHED it under (eval_train_grids_path): the live
    # multi_initial_grids_path was nulled there so AZ's MCTS simulator env can't sample a random
    # grid mid-search, so reading it here would always be None and silently skip both evals.
    train_path = cfg.env.get('eval_train_grids_path', None) \
        or cfg.env.get('multi_initial_grids_path', None)
    dist_sources = []          # (label, directory)
    if args.train_set:
        if not train_path:
            print("\nWARNING: --train_set given but the ckpt config has no "
                  "multi_initial_grids_path; skipping the train-set eval.")
        else:
            dist_sources.append((f"train_set:{Path(train_path).name}", Path(train_path)))
    if args.test_set:
        if not train_path:
            print("\nWARNING: --test_set given but the ckpt config has no "
                  "multi_initial_grids_path to derive the sibling _test dir; skipping.")
        else:
            tp = Path(train_path)
            test_dir = tp.parent / f"{tp.name}_test"
            if not test_dir.is_dir():
                print(f"\nWARNING: --test_set: derived test dir does not exist: {test_dir}; "
                      "skipping (pass it explicitly via --grids_dir <abs path> if it lives elsewhere).")
            else:
                dist_sources.append((f"test_set:{test_dir.name}", test_dir))
    if args.grids_dir:
        gd = Path(args.grids_dir) if Path(args.grids_dir).is_absolute() \
             else grids_base / args.grids_dir
        dist_sources.append((args.grids_dir, gd))

    for src_label, dist_dir in dist_sources:
        all_paths = sorted(dist_dir.glob('*.npy'))
        if not all_paths:
            print(f"\nWARNING: no .npy grids found in {dist_dir}")
            continue
        sample = rng.choice(all_paths,
                            size=min(args.n_grids, len(all_paths)),
                            replace=False).tolist()
        print(f"\n{'─'*80}")
        print(f"  DISTRIBUTION: {src_label}  ({len(sample)} grids × {args.n_runs_dist} run each)")
        print(f"  dir: {dist_dir}")
        print(f"{'─'*80}")
        _eval_grid_set(
            label=f'{src_label}  ({len(sample)} grids)',
            grid_paths=sample,
            n_runs=args.n_runs_dist,
            policy_eval=policy_eval,
            base_env_cfg=base_env_cfg,
            num_simulations=mcts_sims,     # Vanilla budget (AZ policy already built @ num_simulations)
            mcts_env_kwargs=mcts_env_kwargs,
            oracle_cfg=(dict(node_cap=args.oracle_node_cap, **mcts_env_kwargs)
                        if args.oracle else None),
            csv_rows=csv_rows,
            viz_cfg=viz_cfg,
            saved_plans=(saved_plans if args.save else None),
            section=src_label,
            episodes_csv=episodes_csv,
            finished=finished,
        )

    print(f"\n{'═'*80}")
    print("  Vanilla MCTS: random rollouts, undiscounted returns (terminal-only env reward).")
    print("  AlphaZero: undiscounted terminal reward + learned value function.")
    print("  Both episode_return values use the env's get_terminal_reward (identical formula).")
    print(f"{'═'*80}\n")

    # ── persist results ───────────────────────────────────────────────────────
    if args.save:
        _write_csv(f"{args.save}.csv", csv_rows)
        with open(f"{args.save}_plans.json", 'w', encoding='utf-8') as f:
            json.dump(saved_plans, f, indent=2)
    if _tee is not None:
        sys.stdout = _tee.stdout          # restore real stdout before the final note
        _tee.close()
    if args.save:
        print(f"Saved log → {args.save}.txt   ({len(csv_rows)} grid rows → {args.save}.csv)")
        print(f"Saved per-episode results → {episodes_csv}")
        print(f"Saved plans (AZ, Vanilla MCTS{', Optimal' if args.oracle else ''}) "
              f"→ {args.save}_plans.json   ({len(saved_plans)} grids)")
    if args.viz_misses:
        print(f"Saved {viz_count[0]} miss visualization(s) → {viz_dir}")


if __name__ == '__main__':
    main()
