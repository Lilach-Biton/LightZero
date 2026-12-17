#!/usr/bin/env python3
"""
Head-to-head comparison of the best models from ALL push-planning algorithms on
one shared evaluation distribution (stochastic eval grids by default, or any grid
dir you point it at).

Planners (all optional — only the ones you pass a ckpt for are run):
    --az_det     AlphaZero   trained on the deterministic env
    --az_stoch   AlphaZero   trained on the stochastic env
    --mz_det     MuZero      trained on the deterministic env
    --mz_stoch   MuZero      trained on the stochastic env
    --stmz       Stochastic MuZero
    --vanilla    vanilla MCTS (no ckpt; uses the true env as its simulator)
    --planner LABEL:ALGO:CKPT   any extra checkpoint (ALGO in alphazero|muzero|stochastic_muzero)

Every planner is measured on the SAME grids under the SAME dynamics — the shared
"eval spec" fixes stochasticity, reward_k, and grid geometry, and each planner's
execution env is overridden to those values so episode_return uses one identical
terminal-reward formula across all of them (single source of truth).

Cross-distribution by design: a deterministic-trained model is loaded from its own
checkpoint (exact architecture + weights) but *run* on the stochastic eval grids —
that is the whole point (does det-trained transfer? does STMZ's learned stochastic
model beat MZ's deterministic one? is AZ-with-a-true-simulator the ceiling?).

Search-simulator note: AlphaZero has no learned model — its MCTS steps a copy of
the true env. We set that simulator's stochasticity to the eval value, so AZ acts
as an "oracle-model" ceiling. MuZero searches with its learned deterministic model;
Stochastic MuZero with its learned chance model. Vanilla MCTS gets the true env too.

Usage (from the LightZero root):
    # Short form — every arm's ckpt comes from DEFAULT_CKPTS (edit that table once).
    python zoo/earth_moving/push_planning_v1/eval/compare_all_algorithms.py \
        --eval stochastic --vanilla --save results/compare_all_stochastic

    # Explicit form — override any/all arms:
    python zoo/earth_moving/push_planning_v1/eval/compare_all_algorithms.py \
        --eval stochastic --num_simulations 200 --n_runs 10 \
        --az_det   data_az/<det_run>/ckpt/ckpt_best.pth.tar \
        --az_stoch data_az/<stoch_run>/ckpt/ckpt_best.pth.tar \
        --mz_det   data_mz/<det_run>/ckpt/ckpt_best.pth.tar \
        --mz_stoch data_mz/<stoch_run>/ckpt/ckpt_best.pth.tar \
        --stmz     data_stochastic_mz/<run>/ckpt/ckpt_best.pth.tar \
        --vanilla --vanilla_sims 800 \
        --save results/compare_all_stochastic

    # Evaluate the same set on ANY grids (e.g. a 2-rect test set) — regret is only
    # reported for grids whose optimum is known in the reference config.
    python .../compare_all_algorithms.py --eval stochastic \
        --grids_dir /abs/path/to/some_eval_grids --stmz ... --mz_stoch ...

Notes
  * MuZero / Stochastic MuZero models are loaded from the total_config.py saved
    next to their checkpoint (self-contained, exact geometry). AlphaZero now does the
    same when that saved config is present; otherwise it falls back to the REGIME-CORRECT
    repo config (push_planning_v1_alphazero_s_config for --eval stochastic, else
    push_planning_v1_alphazero_config), so a stochastic AZ ckpt uses the stochastic config's
    architecture. Either way load_state_dict fails loudly if the ckpt's arch disagrees.
  * Stochastic eval: the brute-force --oracle is disabled (a random-outcome env has
    no single deterministic optimum); it runs only under --eval deterministic.
  * Because outcomes are random under stochasticity, use several --n_runs per grid
    so the mean/std are meaningful; the per-episode CSV keeps every realization.
"""

import argparse
import csv
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict

# ── path setup (mirror the two sibling eval scripts) ──────────────────────────
_HERE     = Path(__file__).resolve().parent   # eval/
_LZ_ROOT  = _HERE.parents[3]                   # LightZero/
_PKG_ROOT = _HERE.parents[5]                   # earth_moving/ (package root)
for _p in [
    str(_LZ_ROOT),
    str(_PKG_ROOT / 'clutter' / 'mcts_vanilla_v1'),
    str(_PKG_ROOT / 'algorithms' / 'rl-agents'),
]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Reuse the already-working loaders/runners rather than re-implementing them.
from zoo.earth_moving.push_planning_v1.eval.push_planning_v1_evaluate_muzero import (
    load_policy as load_mz_policy,
    run_episode as run_mz_episode,
    find_saved_config,
    load_saved_config,
)
from zoo.earth_moving.push_planning_v1.eval.compare_az_vs_vanilla_mcts import (
    run_alphazero_episode,
    _build_boundary_points,
    oracle_best_plan,
)
from zoo.earth_moving.push_planning_v1.envs.push_planning_v1_muzero_lightzero_env import PushMuZeroEnv
from push_environment_gym_wrapper import PushEnvironmentGym
from rl_agents.agents.tree_search.mcts import MCTSAgent


# ─────────────────────────────────────────────────────────────────────────────
# Hard-coded "best" checkpoints — so the everyday command stays short.
# EDIT THESE to your current best runs. Each value is resolved relative to the
# dir you launch from (the LightZero root) and may be EITHER an exact path OR a
# glob; a glob resolves to the NEWEST matching ckpt (handy because run dirs carry
# an auto-appended timestamp, so exact names drift). A CLI flag (--az_det ...)
# overrides its slot; set a value to None to give that slot no default; run with
# --no_defaults to ignore this table entirely.
#
# NOTE: "newest match" is a convenience heuristic, not "best" — if two runs of an
# arm exist, the latest wins. For a specific best run, replace the glob with its
# exact ckpt path.
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CKPTS = {
    'az_det':   'data_az/push_planning_v1_alphazero_sFalse_ns400_upc10_rk4.0_ew0.01_lr0001_vw15_rn01_100grid_1rect_gs10_mp3_prune_absact_obsfix_rewfix_ptree_spmod_qnorm_seed0/ckpt/ckpt_best.pth.tar',
    # 'az_det':   'data_az/*alphazero_sFalse*rk4.0*/ckpt/ckpt_best.pth.tar',
    'az_stoch': 'data_az/push_planning_v1_alphazero_sTrue_ns400_upc10_rk4.0_ew0.01_lr0001_vw15_rn01_100grid_1rect_gs10_mp3_prune_absact_obsfix_rewfix_ptree_spmod_qnorm_seed0/ckpt/ckpt_best.pth.tar',
    # 'az_stoch': 'data_az/*alphazero_sTrue*rk4.0*/ckpt/ckpt_best.pth.tar',
    # 'mz_det':   None,
    'mz_det':   'data_mz/*muzero_sFalse*rk4.0*/ckpt/ckpt_best.pth.tar',
    'mz_stoch': None,  
    # 'stmz':     None,
    'stmz':     'data_stochastic_mz/*stochastic_muzero*rk4.0*/ckpt/ckpt_best.pth.tar',
}


def resolve_ckpt(slot: str, cli_value, use_defaults: bool):
    """Resolve a slot to a concrete ckpt path, or None to skip it.
    CLI value wins; else the DEFAULT_CKPTS entry — an exact path or the newest
    file matching a glob. Prints what it picked so defaults are auditable."""
    val = cli_value if cli_value is not None else (DEFAULT_CKPTS.get(slot) if use_defaults else None)
    if not val:
        return None
    if any(ch in val for ch in '*?['):                       # glob
        matches = []
        for root in (Path.cwd(), _LZ_ROOT):
            matches = sorted(root.glob(val), key=lambda q: q.stat().st_mtime)
            if matches:
                break
        if not matches:
            print(f"  [default {slot}: no match for '{val}' — skipped]")
            return None
        chosen = matches[-1]
        tag = f"  ({len(matches)} matches → newest)" if len(matches) > 1 else ""
        print(f"  [default {slot}: {chosen}{tag}]")
        return str(chosen)
    for cand in (Path(val), _LZ_ROOT / val):                 # exact path
        if cand.exists():
            return str(cand)
    print(f"  [default {slot}: '{val}' not found — skipped]")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Eval spec — the shared distribution every planner is measured on
# ─────────────────────────────────────────────────────────────────────────────

def _apply_env_spec(env_cfg: EasyDict, spec: dict) -> EasyDict:
    """Force an env cfg (AZ or MuZero flavour) onto the shared eval dynamics so
    all planners execute under identical stochasticity / geometry / reward."""
    env_cfg.stochasticity   = bool(spec['stochasticity'])
    env_cfg.binary_grid     = not bool(spec['stochasticity'])
    env_cfg.reward_k        = float(spec['reward_k'])
    env_cfg.grid_size       = int(spec['grid_size'])
    env_cfg.push_width      = float(spec['push_width'])
    env_cfg.max_pushes      = int(spec['max_pushes'])
    env_cfg.coverage_thresh = float(spec['coverage_thresh'])
    # Per-action angled shovel (stochastic only; the env self-gates on stochasticity).
    # Only takes effect once the LightZero env reads cfg.enable_angled_shovel (C1 wiring);
    # harmless (default False) until then.
    env_cfg.enable_angled_shovel = bool(spec['enable_angled_shovel'])
    return env_cfg


def build_eval_spec(args) -> dict:
    """Read the eval distribution from a reference config module, apply CLI
    overrides.  Reference = the MuZero-family config for the chosen regime, because
    it carries fixed_eval_grids_path / fixed_grid_optimal_returns / train grids."""
    if args.eval == 'stochastic':
        from zoo.earth_moving.push_planning_v1.config.push_planning_v1_stochastic_muzero_config import (
            main_config as ref)
    else:
        from zoo.earth_moving.push_planning_v1.config.push_planning_v1_muzero_config import (
            main_config as ref)
    env = ref.env

    spec = {
        'stochasticity':   bool(env.get('stochasticity', args.eval == 'stochastic')),
        'reward_k':        float(env.get('reward_k', 4.0)),
        'grid_size':       int(env.get('grid_size', 10)),
        'square_size':     int(env.get('square_size', 500)),
        'push_width':      float(env.get('push_width', 0.2)),
        'max_pushes':      int(env.get('max_pushes', 3)),
        'coverage_thresh': float(env.get('coverage_thresh', 0.95)),
        'fixed_grids_dir': env.get('fixed_eval_grids_path', None),
        'train_grids_dir': env.get('multi_initial_grids_path', None),
        'optimal':         dict(env.get('fixed_grid_optimal_returns') or {}),
        'reference':       args.eval,
        'enable_angled_shovel': bool(env.get('enable_angled_shovel', False)),
    }

    # CLI overrides
    if args.stochastic is not None:
        spec['stochasticity'] = args.stochastic
    if args.reward_k is not None:
        spec['reward_k'] = args.reward_k
    if args.grids_dir is not None:
        spec['fixed_grids_dir'] = args.grids_dir
    if args.train_grids_dir is not None:
        spec['train_grids_dir'] = args.train_grids_dir
    if args.angled is not None:
        spec['enable_angled_shovel'] = args.angled
    return spec


# ─────────────────────────────────────────────────────────────────────────────
# Planner loaders — one uniform interface: planner.episodes(grid_path, n_runs)
# returns a list of raw records with keys
#   success, episode_return, coverage, num_pushes, path_length, time
# ─────────────────────────────────────────────────────────────────────────────

def load_az_policy(ckpt_path: str, spec: dict, num_simulations: int):
    """AlphaZero eval policy, with its MCTS simulator + execution env forced onto
    the eval spec (so AZ searches the same dynamics it is scored on).

    The MODEL ARCHITECTURE + policy come from the ckpt's OWN saved config when one is
    found next to it (total_config.py in the run dir — the same self-contained load the
    MuZero arm uses via find_saved_config), so any AZ ckpt loads without hand-matching the
    repo config: flat OR angled action space, any channels/res-blocks. When no saved config
    is present we fall back to the REGIME-CORRECT repo config — push_planning_v1_alphazero_s_config
    for the stochastic regime, push_planning_v1_alphazero_config for deterministic — instead of
    always importing the deterministic one (they share the flat architecture, but the _s config
    is the right single-source-of-truth for a stochastic ckpt and scales action_space_size for
    angled). Either way _apply_env_spec forces env geometry/dynamics onto the eval spec."""
    from ding.policy import create_policy
    from lzero.model.alphazero_model import AlphaZeroModel

    # create_cfg (env/policy type→import_names map) is identical across the AZ config variants;
    # import it from the regime-correct config, which also serves as the no-saved-config fallback.
    if bool(spec['stochasticity']):
        from zoo.earth_moving.push_planning_v1.config.push_planning_v1_alphazero_s_config import (
            main_config as repo_main, create_config,
        )
    else:
        from zoo.earth_moving.push_planning_v1.config.push_planning_v1_alphazero_config import (
            main_config as repo_main, create_config,
        )

    # 1) Prefer the ckpt's own saved config (exact architecture, self-contained) — MuZero pattern.
    cfg = None
    saved = find_saved_config(Path(ckpt_path))
    if saved is not None:
        try:
            cfg = load_saved_config(str(saved))
            print(f"  [az] config from ckpt: {saved.name}")
        except Exception as e:
            print(f"  [az] saved config {saved.name} failed to load "
                  f"({type(e).__name__}: {e}); using repo "
                  f"{'alphazero_s' if spec['stochasticity'] else 'alphazero'}_config")
    # 2) Fall back to the regime-correct repo config, compiled fresh.
    if cfg is None:
        from ding.config import compile_config
        cfg_raw = deepcopy(repo_main)
        cfg_raw.policy.type = 'alphazero'
        cfg_raw.env.initial_grid_path = None
        cfg_raw.env.multi_initial_grids_path = None
        cfg = compile_config(cfg_raw, seed=42, env=None, auto=True,
                             create_cfg=create_config, save_cfg=False)

    cfg.policy.mcts.num_simulations = num_simulations
    cfg.policy.mcts.root_noise_weight = 0.0
    cfg.policy.type = 'alphazero'
    cfg.policy.on_policy = False
    if cfg.policy.get('cuda', True) and torch.cuda.is_available():
        cfg.policy.device = 'cuda'
    else:
        cfg.policy.device = 'cpu'
    # Angled-shovel consistency: action_space_size was fixed at TRAIN time from the env's
    # enable_angled_shovel (flat=4*gs*9=360, angled x7=2520 at gs10). _apply_env_spec is about to
    # force the EVAL env's angled flag from the shared spec; if that disagrees with what this ckpt
    # was built for, the model head and the env's total_num_actions won't match and MCTS mis-indexes
    # (or load_state_dict fails). Fail loud here with the fix. ValueError (not SystemExit) so the
    # callers' except-Exception handling still applies (skip a default ckpt, re-raise an explicit one).
    ckpt_angled = bool(cfg.env.get('enable_angled_shovel', False))
    _apply_env_spec(cfg.env, spec)                # AZ's search simulator == eval env
    if bool(spec['enable_angled_shovel']) != ckpt_angled:
        raise ValueError(
            f"angled-shovel mismatch: this AZ ckpt was built with enable_angled_shovel={ckpt_angled} "
            f"(action_space_size={cfg.policy.model.get('action_space_size')}), but the eval spec has "
            f"enable_angled_shovel={bool(spec['enable_angled_shovel'])} — the model head and the env "
            f"action space would disagree. Match them: pass --angled for an angled ckpt, or drop it "
            f"for a flat one.")
    cfg.env.initial_grid_path = None
    cfg.env.multi_initial_grids_path = None

    model = AlphaZeroModel(**cfg.policy.model)
    state_dict = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state_dict['model'])

    cfg.policy.create_cfg = create_config
    cfg.policy.full_cfg = cfg
    policy_eval = create_policy(cfg.policy, model=model, enable_field=['eval']).eval_mode

    base_env_cfg = EasyDict(deepcopy(cfg.env))
    base_env_cfg.multi_initial_grids_path = None
    base_env_cfg.initial_grid_path = None
    return policy_eval, base_env_cfg


class AZPlanner:
    algo = 'alphazero'

    def __init__(self, label, ckpt, spec, num_simulations):
        self.label = label
        self.policy, self.base_env_cfg = load_az_policy(str(ckpt), spec, num_simulations)

    def episodes(self, grid_path, n_runs):
        return [run_alphazero_episode(str(grid_path), self.policy, self.base_env_cfg)
                for _ in range(n_runs)]


class MZPlanner:
    """MuZero and Stochastic MuZero — same GameSegment inference path; the model
    (and its policy.type) come from the ckpt's own saved config."""

    def __init__(self, label, ckpt, spec, num_simulations):
        self.label = label
        cfg_path = find_saved_config(Path(ckpt))
        if cfg_path is None:
            raise SystemExit(
                f"[{label}] no total_config.py found next to {ckpt}; "
                f"MuZero/Stochastic-MuZero eval needs the run's saved config.")
        self.policy, cfg, self.algo = load_mz_policy(
            str(ckpt), num_simulations, config_path=str(cfg_path))
        self.policy_cfg = cfg.policy
        # Model geometry from the ckpt; distribution (stochasticity/reward_k/grids)
        # from the shared eval spec — the cross-distribution probe.
        self.base_env_cfg = EasyDict(deepcopy(cfg.env))
        _apply_env_spec(self.base_env_cfg, spec)
        self.base_env_cfg.multi_initial_grids_path = None
        self.base_env_cfg.initial_grid_path = None

    def episodes(self, grid_path, n_runs):
        cfg = EasyDict(deepcopy(self.base_env_cfg))
        cfg.initial_grid_path = str(grid_path)
        cfg.multi_initial_grids_path = None
        env = PushMuZeroEnv(cfg)
        out = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            rec = run_mz_episode(env, self.policy, self.policy_cfg)
            rec['time'] = time.perf_counter() - t0
            out.append(rec)
        env.close()
        return out


def build_gym_env(grid_path: str, spec: dict) -> PushEnvironmentGym:
    """Vanilla-MCTS env, matched to the eval spec (incl. stochasticity)."""
    grid = np.load(grid_path)
    # Match the neural envs' grid handling (_build_initial_grid) so every planner starts
    # from the IDENTICAL board. Deterministic grids are binary -> uint8 + count occupied
    # cells. Stochastic grids store FRACTIONAL occupancy in (0,1); casting them to uint8
    # truncated every fractional cell to 0 -> total_occupied=0, which made compute_coverage
    # divide 0/0 (nan) and left MCTS with no legal actions (agent.act -> IndexError). Keep
    # the stochastic grid float and SUM it, exactly like the AZ/MZ envs (np.sum for floats).
    if spec['stochasticity']:
        grid = grid.astype(np.float32)
        total_occupied = float(np.sum(grid))
    else:
        grid = grid.astype(np.uint8)
        total_occupied = float(np.count_nonzero(grid))
    if total_occupied <= 0:
        raise ValueError(f'empty grid loaded from {grid_path} (total_occupied={total_occupied}); '
                         'expected a non-empty occupancy grid')
    # Stochasticity dial: the stochastic push draws n_moved ~ binomial(density * total_pixels_in_cell, p).
    # With total_pixels_in_cell=0 (the constructor default) every binomial(0,p)=0 AND the n/total_pixels
    # fractions become 0/0=nan, so nothing is redistributed and every swept cell is simply cleared —
    # a PERFECT DETERMINISTIC clear that gave Vanilla zero variance and returns ABOVE the stochastic
    # optimum. Derive it exactly like the neural envs (_build_initial_grid): (square_size // grid_size)**2
    # (= 2500 for 500/10), so Vanilla is scored under the SAME noise the AZ/MZ planners face.
    ratio = max(int(spec['square_size']) // int(spec['grid_size']), 1)
    total_pixels_in_cell = float(ratio * ratio)
    boundary_points = _build_boundary_points(spec['grid_size'])
    n = len(boundary_points)
    delta_s_options = list(range(-n // 2, n // 2))
    theta_options = list(np.linspace(0, np.pi, 9))

    env = PushEnvironmentGym(
        boundary_points=boundary_points,
        delta_s_options=delta_s_options,
        theta_options=theta_options,
        push_width=spec['push_width'],
        initial_pos=0,
        max_pushes=spec['max_pushes'],
        coverage_thresh=spec['coverage_thresh'],
        occupancy_grid=grid,
        total_occupied=total_occupied,
        total_pixels_in_cell=total_pixels_in_cell,
        grid_size=spec['grid_size'],
        stochasticity=spec['stochasticity'],
        # angled shovel is stochastic-only; the env ignores it under deterministic dynamics.
        enable_angled_shovel=spec.get('enable_angled_shovel', False),
    )
    env.push_env.k = spec['reward_k']
    return env


def run_vanilla_episode(grid_path: str, sims: int, spec: dict) -> dict:
    env = build_gym_env(grid_path, spec)
    agent = MCTSAgent(env, config=dict(
        horizon=spec['max_pushes'],
        episodes=sims,
        gamma=1.0,                 # undiscounted: same objective as AZ/MZ
        max_depth=spec['max_pushes'],
        temperature=50,
    ))
    state, _ = env.reset()
    done = False
    t0 = time.perf_counter()
    while not done:
        action = agent.act(state)
        state, _, done, _, _ = env.step(action)
    plan_time = time.perf_counter() - t0

    push_env = env.get_push_env()
    coverage = push_env.compute_coverage(state['grid_mask'])
    return {
        'coverage':       float(coverage),
        'num_pushes':     int(state['num_pushes']),
        'path_length':    float(state['length']),
        'success':        float(coverage >= spec['coverage_thresh']),
        'episode_return': float(push_env.get_terminal_reward(state, state, coverage)),
        'time':           plan_time,
    }


class VanillaPlanner:
    algo = 'vanilla'

    def __init__(self, label, spec, sims):
        self.label = label
        self.spec = spec
        self.sims = sims

    def episodes(self, grid_path, n_runs):
        return [run_vanilla_episode(str(grid_path), self.sims, self.spec)
                for _ in range(n_runs)]


# ─────────────────────────────────────────────────────────────────────────────
# Records / metrics
# ─────────────────────────────────────────────────────────────────────────────

_METRICS = [
    ('success',             'Success Rate (%)',      100, 1),
    ('episode_return',      'Episode Return',          1, 3),
    ('coverage',            'Final Coverage (%)',    100, 1),
    ('num_pushes',          'Num Pushes',              1, 2),
    ('path_length',         'Path Length',             1, 2),
    ('coverage_per_push',   'Coverage / Push (%)',   100, 1),
    ('regret',              'Regret vs Optimal',       1, 3),
    ('fraction_of_optimal', 'Fraction of Optimal (%)', 100, 1),
    ('time',                'Time / ep (s)',           1, 2),
]

_CSV_FIELDS = [
    'section', 'grid', 'planner', 'algo',
    'success', 'episode_return', 'coverage', 'num_pushes', 'path_length',
    'coverage_per_push', 'regret', 'fraction_of_optimal', 'time',
]


def enrich(rec: dict, optimal: float = None) -> dict:
    """Normalize a raw planner record to the common metric set + derived metrics."""
    out = {
        'success':        float(rec['success']),
        'episode_return': float(rec['episode_return']),
        'coverage':       float(rec['coverage']),
        'num_pushes':     float(rec['num_pushes']),
        'path_length':    float(rec['path_length']),
        'time':           float(rec.get('time', 0.0)),
    }
    out['coverage_per_push'] = out['coverage'] / max(out['num_pushes'], 1.0)
    if optimal is not None and optimal > 0:
        out['regret'] = max(0.0, optimal - out['episode_return'])
        out['fraction_of_optimal'] = out['episode_return'] / optimal
    return out


def columns(records: list) -> dict:
    """{metric_key: [values]} over a list of enriched records."""
    keys = {k for r in records for k in r}
    return {k: [r[k] for r in records if k in r] for k in keys}


# ─────────────────────────────────────────────────────────────────────────────
# Reporting — planners as columns
# ─────────────────────────────────────────────────────────────────────────────

class _Tee:
    def __init__(self, path):
        self.file = open(path, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s); self.file.write(s); self.file.flush()

    def flush(self):
        self.stdout.flush(); self.file.flush()

    def close(self):
        self.file.close()


def print_table(title: str, planner_cols: list, colw: int = 16) -> None:
    """planner_cols: list of (label, columns_dict). One column per planner,
    one row per metric, cells = mean±std."""
    labels = [lbl for lbl, _ in planner_cols]
    name_w = 24
    print(f"\n{'═' * (name_w + len(labels) * colw)}")
    print(f"  {title}")
    print(f"{'═' * (name_w + len(labels) * colw)}")
    header = f"  {'Metric':<{name_w-2}}" + ''.join(f"{lbl:>{colw}}" for lbl in labels)
    print(header)
    print(f"  {'─' * (name_w + len(labels) * colw - 2)}")
    for key, name, scale, dec in _METRICS:
        # show the row only if at least one planner reports this metric
        if not any(key in cols for _, cols in planner_cols):
            continue
        cells = ''
        for _, cols in planner_cols:
            if key in cols and len(cols[key]) > 0:
                arr = np.asarray(cols[key], dtype=float) * scale
                cells += f"{f'{arr.mean():.{dec}f}±{arr.std():.{dec}f}':>{colw}}"
            else:
                cells += f"{'—':>{colw}}"
        print(f"  {name:<{name_w-2}}{cells}")


def print_oracle(spec: dict, fixed_paths: list, node_cap: int) -> None:
    """Deterministic optimality certificate per fixed grid (skipped if stochastic)."""
    print(f"\n{'─' * 78}")
    print("  BRUTE-FORCE ORACLE (deterministic)   — optimal reward / length per grid")
    print(f"{'─' * 78}")
    geom = dict(grid_size=spec['grid_size'], push_width=spec['push_width'],
                max_pushes=spec['max_pushes'], coverage_thresh=spec['coverage_thresh'],
                reward_k=spec['reward_k'])
    for gp in fixed_paths:
        orc = oracle_best_plan(str(gp), node_cap=node_cap, **geom)
        cap = '  [CAPPED]' if orc['capped'] else ''
        cfg_opt = spec['optimal'].get(gp.stem)
        cfg_str = f"   config optimal={cfg_opt:.3f}" if cfg_opt is not None else ''
        print(f"  {gp.stem:<18} best_reward={orc['best_reward']:.3f}  "
              f"len={orc['best_len']:.2f}  pushes={orc['best_pushes']}  "
              f"min_success_len={orc['min_success_len']:.2f}{cfg_str}{cap}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

_SLOTS = [
    ('az_det',   'AZ-det',   AZPlanner),
    ('az_stoch', 'AZ-stoch', AZPlanner),
    ('mz_det',   'MZ-det',   MZPlanner),
    ('mz_stoch', 'MZ-stoch', MZPlanner),
    ('stmz',     'STMZ',     MZPlanner),
]


def build_planners(args, spec) -> list:
    """Build the planner list. A slot's ckpt comes from its CLI flag or, absent
    that, DEFAULT_CKPTS. A ckpt passed EXPLICITLY that fails to load raises (fail
    loud); one that only came from a default is skipped with a note, so the short
    'run everything available' command never dies on a missing/broken arm."""
    planners = []
    use_def = not args.no_defaults
    for slot, label, cls in _SLOTS:
        explicit = getattr(args, slot) is not None
        ckpt = resolve_ckpt(slot, getattr(args, slot), use_def)
        if not ckpt:
            continue
        try:
            planners.append(cls(label, ckpt, spec, args.num_simulations))
        except Exception as e:
            if explicit:
                raise
            print(f"  [skip {label}: {type(e).__name__}: {e}]")
    for p in (args.planner or []):
        label, algo, ckpt = p.split(':', 2)
        cls = AZPlanner if algo == 'alphazero' else MZPlanner
        planners.append(cls(label, ckpt, spec, args.num_simulations))
    if args.vanilla:
        planners.append(VanillaPlanner('Vanilla', spec, args.vanilla_sims or args.num_simulations))
    return planners


def main():
    ap = argparse.ArgumentParser(
        description='Compare best models from all algorithms on one eval distribution.')
    ap.add_argument('--eval', choices=['stochastic', 'deterministic'], default='stochastic',
                    help='Which reference config defines the eval grids/optimal returns/dynamics.')
    ap.add_argument('--az_det',   default=None, help='AlphaZero (det-trained) ckpt (default: DEFAULT_CKPTS)')
    ap.add_argument('--az_stoch', default=None, help='AlphaZero (stoch-trained) ckpt (default: DEFAULT_CKPTS)')
    ap.add_argument('--mz_det',   default=None, help='MuZero (det-trained) ckpt (default: DEFAULT_CKPTS)')
    ap.add_argument('--mz_stoch', default=None, help='MuZero (stoch-trained) ckpt (default: DEFAULT_CKPTS)')
    ap.add_argument('--stmz',     default=None, help='Stochastic MuZero ckpt (default: DEFAULT_CKPTS)')
    ap.add_argument('--no_defaults', action='store_true',
                    help='Ignore DEFAULT_CKPTS; run only planners given explicitly')
    ap.add_argument('--vanilla',  action='store_true', help='Include vanilla MCTS (true-env simulator)')
    ap.add_argument('--planner',  action='append', default=None,
                    help='Extra planner as LABEL:ALGO:CKPT (repeatable)')
    ap.add_argument('--num_simulations', type=int, default=200,
                    help='Matched MCTS sims for all model planners (default 200)')
    ap.add_argument('--vanilla_sims', type=int, default=None,
                    help='Rollouts/step for vanilla MCTS (default = --num_simulations)')
    ap.add_argument('--n_runs',   type=int, default=10, help='Episodes per fixed grid per planner')
    ap.add_argument('--n_train_grids', type=int, default=0,
                    help='Also evaluate this many training-distribution grids (0 = skip)')
    ap.add_argument('--n_runs_dist',   type=int, default=1, help='Episodes per training grid')
    ap.add_argument('--grids_dir',       default=None, help='Override fixed eval grids dir (abs path)')
    ap.add_argument('--train_grids_dir', default=None, help='Override training-distribution grids dir')
    ap.add_argument('--stochastic',    dest='stochastic', action='store_true',  default=None,
                    help='Force stochastic dynamics (default: inherit from --eval)')
    ap.add_argument('--deterministic', dest='stochastic', action='store_false',
                    help='Force deterministic dynamics')
    ap.add_argument('--angled', dest='angled', action='store_true', default=None,
                    help='Enable per-action angled shovel (stochastic only; env self-gates). '
                         'Grows the action space x7; needs matching action_space_size in the model cfg.')
    ap.add_argument('--reward_k',  type=float, default=None, help='Override reward_k (default: from config)')
    ap.add_argument('--oracle',    action='store_true',
                    help='Brute-force per-grid optimum (deterministic eval only)')
    ap.add_argument('--oracle_node_cap', type=int, default=2_000_000)
    ap.add_argument('--seed',      type=int, default=42)
    ap.add_argument('--save',      default=None,
                    help='Mirror console to <save>.txt and per-episode rows to <save>.csv')
    args = ap.parse_args()

    _tee = _Tee(f"{args.save}.txt") if args.save else None
    if _tee is not None:
        sys.stdout = _tee

    spec = build_eval_spec(args)

    fixed_dir = Path(spec['fixed_grids_dir']) if spec['fixed_grids_dir'] else None
    fixed_paths = sorted(fixed_dir.glob('*.npy')) if fixed_dir and fixed_dir.is_dir() else []

    print(f"\n{'═' * 78}")
    print("  ALL-ALGORITHMS COMPARISON")
    print(f"{'═' * 78}")
    print(f"  Eval regime:      {spec['reference']}  "
          f"(dynamics: {'stochastic' if spec['stochasticity'] else 'deterministic'})")
    print(f"  reward_k:         {spec['reward_k']}   grid_size: {spec['grid_size']}  "
          f"push_width: {spec['push_width']}  max_pushes: {spec['max_pushes']}  "
          f"cov_thresh: {spec['coverage_thresh']}")
    print(f"  Fixed grids:      {fixed_dir}  ({len(fixed_paths)} grids × {args.n_runs} runs)")
    print(f"  Matched sims:     {args.num_simulations} (models)"
          + (f", {args.vanilla_sims or args.num_simulations} (vanilla)" if args.vanilla else ""))
    print(f"  Optimal returns:  {spec['optimal']}")
    print(f"  episode_return uses the env's get_terminal_reward for every planner (identical formula).")

    print(f"\n  Resolving checkpoints ({'defaults ON' if not args.no_defaults else 'defaults OFF'}):")
    planners = build_planners(args, spec)
    if not planners:
        sys.exit("No planners resolved. Pass --az_* / --mz_* / --stmz / --vanilla / --planner, "
                 "or fix DEFAULT_CKPTS.")
    print(f"  Planners:         {', '.join(p.label for p in planners)}")

    csv_rows = []

    # ── 1. Fixed held-out grids ───────────────────────────────────────────────
    if not fixed_paths:
        print(f"\nWARNING: no .npy grids in {fixed_dir}")
    else:
        # per-planner accumulators for the aggregate table
        agg = {p.label: [] for p in planners}
        for gp in fixed_paths:
            opt = spec['optimal'].get(gp.stem)
            per_grid_cols = []
            print(f"\n  grid: {gp.stem}", flush=True)
            for p in planners:
                print(f"    {p.label} …", end='', flush=True)
                raw = p.episodes(gp, args.n_runs)
                enriched = [enrich(r, opt) for r in raw]
                agg[p.label].extend(enriched)
                per_grid_cols.append((p.label, columns(enriched)))
                for e in enriched:
                    csv_rows.append(_csv_row('fixed', gp.stem, p.label, p.algo, e))
                print(' done', flush=True)
            print_table(f"FIXED GRID: {gp.stem}"
                        + (f"   (optimal={opt:.3f})" if opt is not None else ""),
                        per_grid_cols)

        print_table(f"AGGREGATE over {len(fixed_paths)} fixed grids "
                    f"({len(fixed_paths) * args.n_runs} episodes/planner)",
                    [(p.label, columns(agg[p.label])) for p in planners])

        if args.oracle:
            if spec['stochasticity']:
                print("\n  [oracle skipped — no single deterministic optimum under stochastic dynamics]")
            else:
                print_oracle(spec, fixed_paths, args.oracle_node_cap)

    # ── 2. Training distribution (optional) ───────────────────────────────────
    if args.n_train_grids > 0 and spec['train_grids_dir']:
        train_dir = Path(spec['train_grids_dir'])
        train_paths = sorted(train_dir.glob('*.npy'))
        if train_paths:
            rng = np.random.default_rng(args.seed)
            sample = rng.choice(train_paths,
                                size=min(args.n_train_grids, len(train_paths)),
                                replace=False).tolist()
            agg = {p.label: [] for p in planners}
            print(f"\n  TRAINING DISTRIBUTION: {train_dir.name} "
                  f"({len(sample)} grids × {args.n_runs_dist} run)", flush=True)
            for gp in sample:
                gp = Path(gp)
                for p in planners:
                    raw = p.episodes(gp, args.n_runs_dist)
                    enriched = [enrich(r, None) for r in raw]
                    agg[p.label].extend(enriched)
                    for e in enriched:
                        csv_rows.append(_csv_row('train', gp.stem, p.label, p.algo, e))
                print('.', end='', flush=True)
            print()
            print_table(f"TRAINING DISTRIBUTION ({len(sample)} grids × {args.n_runs_dist} run)",
                        [(p.label, columns(agg[p.label])) for p in planners])
        else:
            print(f"\nWARNING: no .npy grids in {train_dir}")

    # ── persist ───────────────────────────────────────────────────────────────
    if args.save:
        with open(f"{args.save}.csv", 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=_CSV_FIELDS, restval='', extrasaction='ignore')
            w.writeheader()
            w.writerows(csv_rows)

    print(f"\n{'═' * 78}\n")
    if _tee is not None:
        sys.stdout = _tee.stdout
        _tee.close()
    if args.save:
        print(f"Saved log → {args.save}.txt   ({len(csv_rows)} episode rows → {args.save}.csv)")


def _csv_row(section, grid, planner, algo, e: dict) -> dict:
    row = {'section': section, 'grid': grid, 'planner': planner, 'algo': algo}
    for k in ('success', 'episode_return', 'coverage', 'num_pushes', 'path_length',
              'coverage_per_push', 'regret', 'fraction_of_optimal', 'time'):
        if k in e:
            row[k] = round(float(e[k]), 4)
    return row


if __name__ == '__main__':
    main()
