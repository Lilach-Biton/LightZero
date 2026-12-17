#!/usr/bin/env python3
"""
Evaluate AlphaZero on push-planning grids.

Usage (from LightZero root):
    # Fixed eval grids only (default)
    python zoo/earth_moving/push_planning_v1/eval/eval_az.py \
        --ckpt data_az/<run>/ckpt/ckpt_best.pth.tar \
        --num_simulations 400 --n_runs 10

    # Evaluate and save the optimal paths (requires --oracle to compute optimal)
    python zoo/earth_moving/push_planning_v1/eval/eval_az.py \
        --ckpt data_az/<run>/ckpt/ckpt_best.pth.tar \
        --num_simulations 400 --n_runs 10 \
        --oracle --save eval_results
"""

import argparse
import sys
import time
import json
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

# ── FALLBACK config module ────────────────────────────────────────────────────
from zoo.earth_moving.push_planning_v1.config import (
    push_planning_v1_alphazero_s_config as az_cfg_module,
)

# ── saved-run-config loader ───────────────────────────────────────────────────
def find_saved_config(ckpt_path):
    ckpt_path = Path(ckpt_path)
    run_dir = ckpt_path.parent.parent if ckpt_path.parent.name == 'ckpt' else ckpt_path.parent
    for fn in ('total_config.py', 'formatted_total_config.py'):
        cand = run_dir / fn
        if cand.is_file():
            return cand
    return None

def load_saved_config(path) -> EasyDict:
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
    s_idx = int(push_env.current_state['s_idx'])
    delta_s, theta, shovel = push_env._decode_action(action)
    start_point, _, alpha = push_env.transform_push_to_normed_world(s_idx, delta_s, theta)
    return np.asarray(start_point, dtype=float), np.array([np.cos(alpha), np.sin(alpha)]), shovel

def serialize_pushes(pushes):
    """Convert numpy push representations to JSON-serializable lists."""
    res = []
    for p in pushes:
        sp, d = p[0], p[1]
        sh = p[2] if len(p) > 2 else None
        res.append({
            "start_point": [float(x) for x in sp],
            "direction": [float(x) for x in d],
            "shovel": sh
        })
    return res

# ─────────────────────────────────────────────────────────────────────────────
# AlphaZero
# ─────────────────────────────────────────────────────────────────────────────

def load_alphazero_policy(ckpt_path: str, num_simulations: int, config_path: str = None):
    from ding.policy import create_policy
    from lzero.model.alphazero_model import AlphaZeroModel
    import lzero.policy.alphazero  

    if config_path is not None:
        cfg = load_saved_config(config_path)
    else:
        from ding.config import compile_config
        cfg_raw = deepcopy(az_cfg_module.main_config)
        cfg_raw.env.initial_grid_path = None
        cfg = compile_config(cfg_raw, seed=42, env=None, auto=True,
                             create_cfg=az_cfg_module.create_config, save_cfg=False)

    cfg.policy.type = 'alphazero'
    cfg.policy.on_policy = False
    cfg.policy.mcts.num_simulations = num_simulations
    cfg.policy.mcts.root_noise_weight = 0.0     
    cfg.env.eval_train_grids_path = cfg.env.get('multi_initial_grids_path', None)
    cfg.env.initial_grid_path = None
    cfg.env.multi_initial_grids_path = None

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

def run_alphazero_episode(grid_path: str, policy_eval, base_env_cfg: EasyDict, capture_plan: bool = True) -> dict:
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
    'oracle_best_reward', 'oracle_best_len', 'oracle_best_pushes',
    'oracle_min_success_len', 'oracle_nodes', 'oracle_capped',
]

def _grid_row(section: str, stem: str, az_records: list, orc: dict = None,
              grid_path: str = '') -> dict:
    # section + grid together reconstruct the *_plans.json key (f"{section}/{grid}"), and
    # grid_path is the exact .npy — so a CSV row is enough to locate BOTH the grid and its
    # saved plan for visualization.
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

def _print_comparison(label: str, az: dict, n: int, optimal: float = None, n_desc: str = None) -> None:
    opt_str   = f'  optimal={optimal:.3f}' if optimal is not None else ''
    count_str = n_desc if n_desc is not None else f'n={n} episodes'
    print(f"\n{'═'*80}")
    print(f"  {label}{opt_str}   ({count_str})")
    print(f"{'═'*80}")
    print(f"  {'Metric':<22}  {'AlphaZero':>14}")
    print(f"  {'─'*40}")
    for key, name, scale, unit in _METRICS:
        if key not in az:
            continue
        az_val  = scale * np.mean(az[key])
        az_std  = scale * np.std(az[key])
        print(f"  {name:<22}  {az_val:>8.2f}±{az_std:<4.2f}{unit}")
    if optimal is not None:
        az_frac = np.mean(az['episode_return']) / optimal * 100
        print(f"  {'Frac of Optimal':<22}  {az_frac:>12.1f}%")

# Metrics repeated over the successful episodes only (coverage is left out: it is
# >= coverage_thresh by definition there).
_SUBSET_METRICS = [
    ('episode_return', 'Return'),
    ('num_pushes',     'Num Pushes'),
    ('path_length',    'Path Length'),
]

def _print_success_rows(az_records: list) -> None:
    """Extra rows under the all-episodes table: the same metrics on successful episodes."""
    ok = [r for r in az_records if r['success']]
    print(f"  {'─'*40}")
    print(f"  SUCCESSFUL EPISODES ONLY   ({len(ok)}/{len(az_records)})")
    for key, name in _SUBSET_METRICS:
        if ok:
            vals = [r[key] for r in ok]
            print(f"  {name:<22}  {np.mean(vals):>8.2f}±{np.std(vals):<4.2f}")
        else:
            print(f"  {name:<22}  {'n/a':>8}")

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

def build_gym_env(grid_path: str, grid_size: int, push_width: float,
                  max_pushes: int, coverage_thresh: float, reward_k: float,
                  stochasticity: bool = False, square_size: int = 500,
                  enable_angled_shovel: bool = False) -> PushEnvironmentGym:
    grid = np.load(grid_path)
    if stochasticity:
        grid = grid.astype(np.float32)
        total_occupied = float(np.sum(grid))
    else:
        grid = grid.astype(np.uint8)
        total_occupied = float(np.count_nonzero(grid))
    if total_occupied <= 0:
        raise ValueError(f'empty grid loaded from {grid_path}')
    boundary_points = _build_boundary_points(grid_size)
    n = len(boundary_points)                              
    delta_s_options = list(range(-n // 2, n // 2))       
    theta_options   = list(np.linspace(0, np.pi, 9))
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
        enable_angled_shovel=enable_angled_shovel,
    )
    env.push_env.k = reward_k  
    return env

def oracle_best_plan(grid_path: str, node_cap: int = 2_000_000, **env_kwargs) -> dict:
    root = build_gym_env(grid_path, **env_kwargs)
    root.reset()
    coverage_thresh = float(env_kwargs['coverage_thresh'])
    max_pushes      = int(env_kwargs['max_pushes'])

    best = {'reward': -np.inf, 'length': np.inf, 'pushes': 0, 'coverage': 0.0, 'plan': None}
    min_success_len = [np.inf]     
    min_success_plan = [None]      
    seen = {}                      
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
        if capped[0]: return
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

        key = (int(state['num_pushes']), int(state['s_idx']), state['grid_mask'].tobytes())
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
    n      = len(rows)
    opt_r  = np.array([o['best_reward']     for o, _, _ in rows])
    opt_l  = np.array([o['best_len']        for o, _, _ in rows])
    opt_sl = np.array([o['min_success_len'] for o, _, _ in rows])
    az_r   = np.array([r for _, r, _ in rows])
    az_l   = np.array([l for _, _, l in rows])
    n_cap  = int(sum(o['capped'] for o, _, _ in rows))
    hit    = int(np.sum(az_r >= opt_r - 1e-3))
    frac   = 100.0 * float(np.mean(np.where(opt_r > 0, az_r / opt_r, 1.0)))
    len_gap = az_l - opt_sl                      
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
# Miss visualization
# ─────────────────────────────────────────────────────────────────────────────

_PUSH_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

def _replay_plan_pushes(grid_path: str, mcts_env_kwargs: dict, plan) -> list:
    if not plan: return []
    genv = build_gym_env(grid_path, **mcts_env_kwargs)
    genv.reset()
    pe = genv.get_push_env()
    pushes = []
    for a in plan:
        pushes.append(_action_to_push(pe, a))
        genv.step(a)
    return pushes

def _render_plan_panel(ax, push_env, bg_grid, pushes, title) -> None:
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.imshow(bg_grid.T, origin='lower', cmap='Greys', vmin=0, vmax=1, extent=[0, 1, 0, 1], alpha=0.85)
    for k in range(push_env.grid_size + 1):
        v = k * push_env.grid_res
        ax.axvline(x=v, color='lightgray', linewidth=0.4, alpha=0.6)
        ax.axhline(y=v, color='lightgray', linewidth=0.4, alpha=0.6)
    bx, by = zip(*push_env.boundary_points)
    ax.plot(list(bx) + [bx[0]], list(by) + [by[0]], 'k-', linewidth=1)
    for idx, push in enumerate(pushes):
        sp, d = push[0], push[1]
        shovel = push[2] if len(push) > 2 else None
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
    if orc is None or orc.get('min_success_plan') is None: return None
    az_len  = float(az_record['path_length'])
    opt_len = float(orc['min_success_len'])
    if not np.isfinite(opt_len) or az_len - opt_len <= gap_tol: return None
    az_pushes  = az_record.get('pushes') or []
    opt_pushes = _replay_plan_pushes(grid_path, mcts_env_kwargs, orc['min_success_plan'])
    bg_grid    = np.load(grid_path).astype(np.uint8)
    render_pe  = build_gym_env(grid_path, **mcts_env_kwargs).get_push_env()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'miss_{stem}.png'
    _save_miss_comparison(out_path, stem, bg_grid, render_pe,
                          az_pushes, az_len, int(az_record['num_pushes']), float(az_record['coverage']),
                          opt_pushes, opt_len, len(orc['min_success_plan']))
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _eval_grid_set(label: str, grid_paths: list, n_runs: int,
                   policy_eval, base_env_cfg: EasyDict,
                   mcts_env_kwargs: dict,
                   oracle_cfg: dict = None, csv_rows: list = None, 
                   viz_cfg: dict = None, saved_plans: dict = None,
                   section: str = 'dist', episodes_csv: str = None,
                   finished: dict = None) -> None:
    finished = finished or {}
    az_all = []
    oracle_rows = []

    for i, gp in enumerate(grid_paths):
        gp = Path(gp)
        print(f"  [{i+1}/{len(grid_paths)}] {gp.stem}", end='  ', flush=True)

        grid_az = []
        done_az = finished.get((section, gp.stem, 'az'), [])
        for r in range(n_runs):
            reuse = r < len(done_az)
            rec = done_az[r] if reuse else \
                run_alphazero_episode(str(gp), policy_eval, base_env_cfg, capture_plan=True)
            grid_az.append(rec)
            az_all.append(rec)
            print('.' if reuse else 'A', end='', flush=True)

        if episodes_csv is not None:
            _append_episodes(episodes_csv, section, gp.stem, str(gp), 'az', grid_az)

        orc = None
        opt_pushes = None
        if oracle_cfg is not None:
            orc = oracle_best_plan(str(gp), **oracle_cfg)
            opt_pushes = _replay_plan_pushes(str(gp), mcts_env_kwargs, orc['min_success_plan'])
            az_r = float(np.mean([r['episode_return'] for r in grid_az]))
            az_l = float(np.mean([r['path_length']    for r in grid_az]))
            oracle_rows.append((orc, az_r, az_l))
            print('O!' if orc['capped'] else 'O', end='', flush=True)
            
        if saved_plans is not None:
            # Key by section+stem, NOT stem alone: the fixed / train_set / test_set / grids_dir
            # sets reuse the SAME filenames (the diverse train & _test dirs both name grids
            # grid_0000.npy ...), so a stem-only key silently overwrites and the JSON kept one
            # entry per unique NAME instead of per grid evaluated. Store grid_path too so a later
            # visualizer can load the exact .npy without guessing which directory it came from.
            entry = {
                "grid_path": str(gp),
                "az_pushes": [serialize_pushes(rec['pushes']) for rec in grid_az],
            }
            if opt_pushes:
                entry["optimal_pushes"] = serialize_pushes(opt_pushes)
            saved_plans[f"{section}/{gp.stem}"] = entry

        if viz_cfg is not None and orc is not None and (viz_cfg['max'] == 0 or viz_cfg['count'][0] < viz_cfg['max']):
            p = _maybe_save_miss_viz(str(gp), gp.stem, orc, grid_az[0], mcts_env_kwargs, viz_cfg['out_dir'], viz_cfg['gap_tol'])
            if p is not None:
                viz_cfg['count'][0] += 1
                print(f' viz→{p.name}', end='', flush=True)

        if csv_rows is not None:
            csv_rows.append(_grid_row(section, gp.stem, grid_az, orc, grid_path=str(gp)))

        print()

    if az_all:
        _print_comparison(label, _summarize(az_all), n=len(az_all),
                          n_desc=f"{len(grid_paths)} grids × {n_runs} run{'s' if n_runs != 1 else ''} = {len(az_all)} episodes")
        _print_success_rows(az_all)
    if oracle_rows:
        _print_oracle_summary(label, oracle_rows)


def main():
    parser = argparse.ArgumentParser(description='Evaluate AlphaZero on push-planning grids.')
    parser.add_argument('--ckpt',            required=True, help='Path to ckpt_best.pth.tar')
    parser.add_argument('--config',          default=None, help='Path to a saved run config (total_config.py)')
    parser.add_argument('--num_simulations', type=int, default=400, help='Sim budget per step')
    parser.add_argument('--n_runs',          type=int, default=10, help='Episodes per fixed-eval grid')
    parser.add_argument('--no_fixed',        action='store_true', help='Skip the fixed held-out grid set (evaluate only --train_set / --test_set / --grids_dir)')
    parser.add_argument('--train_set',       action='store_true', help="Also evaluate on the checkpoint's OWN training distribution")
    parser.add_argument('--test_set',        action='store_true', help="Also evaluate on the checkpoint's held-out TEST distribution")
    parser.add_argument('--grids_dir',       default=None, help='Extra grid directory to also evaluate')
    parser.add_argument('--n_grids',         type=int, default=100, help='How many grids to sample from --grids_dir (default 100)')
    parser.add_argument('--n_runs_dist',     type=int, default=1, help='Episodes per grid in the distribution eval (default 1)')
    parser.add_argument('--seed',            type=int, default=42)
    parser.add_argument('--oracle',          action='store_true', help='Also brute-force the true per-grid optimum')
    parser.add_argument('--oracle_node_cap', type=int, default=2_000_000, help='Safety cap on tree nodes per grid')
    parser.add_argument('--save',            default=None, help='Mirror output to <save>.txt, write <save>.csv and <save>_plans.json')
    parser.add_argument('--viz_misses',      action='store_true', help='Save an AZ-vs-optimal comparison PNG')
    parser.add_argument('--viz_dir',         default=None, help='Directory for miss PNGs')
    parser.add_argument('--viz_gap_tol',     type=float, default=0.1, help='Min AZ-minus-optimal length gap')
    parser.add_argument('--viz_max',         type=int, default=0, help='Cap the number of miss PNGs written')
    parser.add_argument('--resume_from',     default=None,
                        help='_episodes.csv of an interrupted run of the SAME command: its episodes '
                             'are reused and only the missing ones are run. Use a new --save name.')
    args = parser.parse_args()

    finished = {}
    if args.resume_from:
        if args.save and Path(args.resume_from).resolve() == Path(f"{args.save}_episodes.csv").resolve():
            parser.error('--resume_from is the file --save would overwrite; use a new --save name')
        finished = _load_finished(args.resume_from)

    _tee = _Tee(f"{args.save}.txt") if args.save else None
    if _tee is not None:
        sys.stdout = _tee
    csv_rows = []
    saved_plans = {}
    episodes_csv = f"{args.save}_episodes.csv" if args.save else None
    if episodes_csv is not None:
        _init_episodes_csv(episodes_csv)

    print(f"\nCheckpoint:      {args.ckpt}")
    print(f"Simulations/step: {args.num_simulations}")
    print(f"Fixed eval runs:  {args.n_runs} per grid")
    if args.resume_from:
        print(f"Resumed from:     {args.resume_from}  "
              f"({sum(len(v) for v in finished.values())} episodes reused, shown as '.')")

    config_path = args.config or find_saved_config(args.ckpt)
    policy_eval, cfg = load_alphazero_policy(args.ckpt, args.num_simulations, 
                                             config_path=str(config_path) if config_path is not None else None)

    stochasticity = bool(cfg.env.get('stochasticity', False))

    if args.oracle and stochasticity:
        print("WARNING: --oracle is invalid under stochastic dynamics; disabling it.")
        args.oracle = False
    if args.viz_misses and not args.oracle:
        args.viz_misses = False

    viz_dir = None
    viz_count = [0]
    viz_cfg = None
    if args.viz_misses:
        viz_dir = args.viz_dir or (f"{args.save}_miss_viz" if args.save else "az_miss_viz")
        viz_cfg = dict(out_dir=viz_dir, gap_tol=args.viz_gap_tol, max=args.viz_max, count=viz_count)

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
        stochasticity        = stochasticity,
        square_size          = int(cfg.env.get('square_size', 500)),
        enable_angled_shovel = bool(cfg.env.get('enable_angled_shovel', False)),
    )
    print(f"Run config:       {config_path}")
    print(f"Env:              max_pushes={cfg.env.max_pushes}  reward_k={cfg.env.reward_k}  "
          f"coverage_thresh={cfg.env.coverage_thresh}  stochastic={stochasticity}  "
          f"angled_shovel={mcts_env_kwargs['enable_angled_shovel']}")

    fixed_eval_grids_path = cfg.env.get('fixed_eval_grids_path', None) or getattr(az_cfg_module, 'fixed_eval_grids_path', None)
    if fixed_eval_grids_path:
        fixed_grids_dir = Path(fixed_eval_grids_path)
        grids_base      = fixed_grids_dir.parent
    else:
        grids_base = Path(getattr(az_cfg_module, 'stoch_grids_dir', None) or getattr(az_cfg_module, 'det_grids_dir', '.'))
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
            az_records = []
            print(f"\n  {gp.stem}", flush=True)

            done_az = finished.get(('fixed', gp.stem, 'az'), [])
            for i in range(args.n_runs):
                print(f"    AlphaZero   {i+1}/{args.n_runs}", end='\r', flush=True)
                az_records.append(done_az[i] if i < len(done_az) else run_alphazero_episode(
                    str(gp), policy_eval, base_env_cfg, capture_plan=True))
            print()

            _print_comparison(gp.stem, _summarize(az_records), args.n_runs, optimal=OPTIMAL.get(gp.stem))
            _print_success_rows(az_records)
            if episodes_csv is not None:
                _append_episodes(episodes_csv, 'fixed', gp.stem, str(gp), 'az', az_records)

            orc = None
            opt_pushes = None
            if args.oracle:
                orc = oracle_best_plan(str(gp), node_cap=args.oracle_node_cap, **mcts_env_kwargs)
                opt_pushes = _replay_plan_pushes(str(gp), mcts_env_kwargs, orc['min_success_plan'])
                az_r = float(np.mean([r['episode_return'] for r in az_records]))
                az_l = float(np.mean([r['path_length']    for r in az_records]))
                _print_oracle(gp.stem, orc, az_r, az_l)

                if viz_cfg is not None and (viz_cfg['max'] == 0 or viz_cfg['count'][0] < viz_cfg['max']):
                    p = _maybe_save_miss_viz(str(gp), gp.stem, orc, az_records[0], mcts_env_kwargs, viz_cfg['out_dir'], viz_cfg['gap_tol'])
                    if p is not None:
                        viz_cfg['count'][0] += 1
                        print(f"    viz → {p.name}")
            
            fixed_entry = {
                "grid_path": str(gp),
                "az_pushes": [serialize_pushes(r['pushes']) for r in az_records],
            }
            if opt_pushes:
                fixed_entry["optimal_pushes"] = serialize_pushes(opt_pushes)
            saved_plans[f"fixed/{gp.stem}"] = fixed_entry

            csv_rows.append(_grid_row('fixed', gp.stem, az_records, orc, grid_path=str(gp)))

    # ── 2. Grid distributions ─────────────────────────────────────────────────
    # ── 2. Grid distributions ─────────────────────────────────────────────────
    train_path = cfg.env.get('eval_train_grids_path', None)
    dist_sources = []         
    if args.train_set:
        if train_path:
            dist_sources.append((f"train_set:{Path(train_path).name}", Path(train_path)))
        else:
            print("\nWARNING: --train_set given but no train grids path found in config.")
            
    if args.test_set:
        if train_path:
            test_dir = Path(train_path).parent / f"{Path(train_path).name}_test"
            if test_dir.is_dir():
                dist_sources.append((f"test_set:{test_dir.name}", test_dir))
            else:
                print(f"\nWARNING: --test_set given but test dir does not exist: {test_dir}")
        else:
            print("\nWARNING: --test_set given but no train grids path found to derive test dir.")
            
    if args.grids_dir:
        gd = Path(args.grids_dir) if Path(args.grids_dir).is_absolute() else grids_base / args.grids_dir
        dist_sources.append((args.grids_dir, gd))

    for src_label, dist_dir in dist_sources:
        all_paths = sorted(dist_dir.glob('*.npy'))
        if not all_paths: continue
        sample = rng.choice(all_paths, size=min(args.n_grids, len(all_paths)), replace=False).tolist()
        print(f"\n{'─'*80}")
        print(f"  DISTRIBUTION: {src_label}  ({len(sample)} grids × {args.n_runs_dist} run each)")
        print(f"{'─'*80}")
        _eval_grid_set(
            label=f'{src_label}  ({len(sample)} grids)',
            grid_paths=sample,
            n_runs=args.n_runs_dist,
            policy_eval=policy_eval,
            base_env_cfg=base_env_cfg,
            mcts_env_kwargs=mcts_env_kwargs,
            oracle_cfg=(dict(node_cap=args.oracle_node_cap, **mcts_env_kwargs) if args.oracle else None),
            csv_rows=csv_rows,
            viz_cfg=viz_cfg,
            saved_plans=saved_plans,
            section=src_label,
            episodes_csv=episodes_csv,
            finished=finished,
        )

    # ── persist results ───────────────────────────────────────────────────────
    if args.save:
        _write_csv(f"{args.save}.csv", csv_rows)
        with open(f"{args.save}_plans.json", 'w', encoding='utf-8') as f:
            json.dump(saved_plans, f, indent=2)
            
    if _tee is not None:
        sys.stdout = _tee.stdout          
        _tee.close()
        
    if args.save:
        print(f"Saved log → {args.save}.txt   ({len(csv_rows)} grid rows → {args.save}.csv)")
        print(f"Saved per-episode results → {episodes_csv}")
        print(f"Saved plans (AZ & Optimal) → {args.save}_plans.json")

if __name__ == '__main__':
    main()