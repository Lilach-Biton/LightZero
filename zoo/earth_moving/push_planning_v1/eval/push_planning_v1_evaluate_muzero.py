#!/usr/bin/env python3
"""
Post-training batch evaluation for MuZero push-planning.

Loads a checkpoint and evaluates on:
  1. Fixed held-out grids  (n_fixed_runs episodes each, regret computed)
  2. Training distribution (all 100 grids, 1 episode each)

Reports mean ± std (and min/max) for: success_rate, episode_return,
final_coverage, num_pushes, path_length, coverage_per_push, regret,
fraction_of_optimal.

Usage — run from the LightZero root:
    python zoo/earth_moving/push_planning_v1/eval/push_planning_v1_evaluate_muzero.py \
        --ckpt data_mz/<run_name>/ckpt/ckpt_best.pth.tar

By default the run's own config is loaded from the checkpoint directory
(total_config.py / formatted_total_config.py, written by compile_config at
train time). This is exact and self-contained — it needs neither the training
config module on disk nor the --algo family. If no saved config is found next
to the ckpt, it falls back to importing the --algo config from the repo.

Optional flags:
    --config           PATH  explicit saved config (total_config.py). Default:
                             auto-detect next to the ckpt; see --no_saved_config.
    --no_saved_config        ignore the saved config; import the repo --algo
                             config instead (use if the repo config was fixed
                             up after training, e.g. corrected optimal returns).
    --algo             muzero | muzero_s | stochastic_muzero
                             repo config family, used only in the fallback /
                             --no_saved_config path (default muzero; muzero_s =
                             MuZero trained on the stochastic env).
    --eval_config      PATH  evaluate on the EVAL distribution defined by this
                             saved config (its fixed grids, training grids,
                             optimal returns and stochasticity), while the model
                             comes from --ckpt. This is the cross-distribution
                             probe — e.g. a deterministic-trained MuZero model
                             run over the stochastic eval grids. The two configs
                             must share observation geometry (grid size, action
                             encoding, channels).
    --stochastic / --deterministic
                             force env stochasticity on/off (default: inherit
                             from the eval config).
    --num_simulations  400   MCTS sims at inference (default: same as training)
    --n_fixed_runs     10    episodes per fixed grid (default 10)
    --n_train_grids    100   training grids to evaluate (default all)
    --train_grids_dir  deterministic/1_rect_occupancy_grids_gs10
                             training-grids dir; short forms resolve under the
                             config's data root (default: from the eval config)
    --seed             42

Output: the full report is written to
clutter/results/<deterministic|stochastic>/<muzero|stochastic_muzero>/<run_name>/
eval_<ckpt>_ns<N>[_on-<evalmode>].txt, plus a per-episode .csv alongside it.
The _on-<evalmode> suffix is added for cross-distribution runs so they don't
clobber a same-distribution eval of the same checkpoint.
"""

import argparse
import csv
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict

_HERE = Path(__file__).resolve().parent        # eval/
_LZ_ROOT = _HERE.parents[3]                    # → LightZero/
if str(_LZ_ROOT) not in sys.path:
    sys.path.insert(0, str(_LZ_ROOT))

from lzero.mcts.buffer.game_segment import GameSegment
from lzero.mcts.utils import prepare_observation
from zoo.earth_moving.push_planning_v1.envs.push_planning_v1_muzero_lightzero_env import PushMuZeroEnv


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class _Tee:
    """Duplicate writes to several streams (console + report file)."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            st.write(s)

    def flush(self):
        for st in self._streams:
            st.flush()


def resolve_grids_dir(user_path: str, fixed_grids_dir: Path) -> Path:
    """
    Resolve --train_grids_dir. Accepts, in order of precedence:
      - an absolute or cwd-relative path that exists
      - a path relative to the data root, e.g. 'deterministic/1_rect_occupancy_grids_gs10'
      - a bare dir name next to the fixed grids, e.g. '1_rect_occupancy_grids_gs10'
    """
    p = Path(user_path)
    if p.is_dir():
        return p
    data_root = fixed_grids_dir.parent.parent
    for cand in (data_root / p, fixed_grids_dir.parent / p):
        if cand.is_dir():
            return cand
    return p  # doesn't exist anywhere; main()'s existence check reports it


# ─────────────────────────────────────────────────────────────────────────────
# Algo resolution — the three training-config families that produce ckpts we
# evaluate on the stochastic fixed grids.  Everything downstream (episode runner,
# regret, reporting) is identical across them; only the config module, the
# policy `type`, and the model class differ.
# ─────────────────────────────────────────────────────────────────────────────

def resolve_algo(algo: str):
    """Return (main_config, create_config, ModelClass, policy_type) for `algo`.

    Imports are lazy so that only the config of the selected algorithm is loaded.
    """
    if algo == 'stochastic_muzero':
        from lzero.model.stochastic_muzero_model import StochasticMuZeroModel
        from zoo.earth_moving.push_planning_v1.config.push_planning_v1_stochastic_muzero_config import (
            main_config, create_config,
        )
        return main_config, create_config, StochasticMuZeroModel, 'stochastic_muzero'
    if algo == 'muzero_s':
        from lzero.model.muzero_model import MuZeroModel
        from zoo.earth_moving.push_planning_v1.config.push_planning_v1_muzero_s_config import (
            main_config, create_config,
        )
        return main_config, create_config, MuZeroModel, 'muzero'
    from lzero.model.muzero_model import MuZeroModel
    from zoo.earth_moving.push_planning_v1.config.push_planning_v1_muzero_config import (
        main_config, create_config,
    )
    return main_config, create_config, MuZeroModel, 'muzero'


def model_class_for(policy_type: str):
    """Map a compiled config's policy.type to its model class (lazy import)."""
    if policy_type == 'stochastic_muzero':
        from lzero.model.stochastic_muzero_model import StochasticMuZeroModel
        return StochasticMuZeroModel
    from lzero.model.muzero_model import MuZeroModel
    return MuZeroModel


def ensure_policy_registered(policy_type: str):
    """Import the policy module so POLICY_REGISTRY has `policy_type`.

    create_policy also imports via cfg.policy.import_names, but that key can be
    missing from a saved config dump — belt and suspenders for the saved path.
    """
    if policy_type == 'stochastic_muzero':
        import lzero.policy.stochastic_muzero  # noqa: F401
    elif policy_type == 'muzero':
        import lzero.policy.muzero  # noqa: F401


def load_saved_config(path) -> EasyDict:
    """Load a config that `compile_config(save_cfg=True)` wrote next to a run.

    Both total_config.py and formatted_total_config.py define a single
    fully-compiled `exp_config` dict (policy.type / policy.import_names /
    policy.model / env.* all present), so it can be used as-is — no
    recompilation and no training-config import needed.  We exec the file in a
    namespace that predefines `inf`/`nan` because DI-engine's str() dump emits
    those bare.
    """
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    ns = {
        'inf': float('inf'), 'nan': float('nan'),
        'Infinity': float('inf'), 'NaN': float('nan'),
    }
    try:
        import numpy as _np
        ns['np'] = _np
        ns['array'] = _np.array
    except Exception:
        pass
    exec(compile(text, str(path), 'exec'), ns)
    for name in ('exp_config', 'main_config', 'cfg', 'config'):
        if isinstance(ns.get(name), dict):
            return EasyDict(deepcopy(ns[name]))
    raise ValueError(f"no exp_config/main_config dict found in {path}")


def find_saved_config(ckpt_path: Path):
    """Locate the saved run config in the ckpt's run directory (or None)."""
    run_dir = ckpt_path.parent.parent if ckpt_path.parent.name == 'ckpt' else ckpt_path.parent
    for fn in ('total_config.py', 'formatted_total_config.py'):
        cand = run_dir / fn
        if cand.is_file():
            return cand
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Policy loader
# ─────────────────────────────────────────────────────────────────────────────

def load_policy(ckpt_path: str, num_simulations: int = None, algo: str = 'muzero',
                config_path: str = None):
    """Build the eval-mode policy from a checkpoint.

    If `config_path` is given, the run's own fully-compiled config is used as-is
    (no recompilation, no training-config import). Otherwise the repo `algo`
    config is imported and compiled — the legacy path.
    Returns (policy, cfg, policy_type).
    """
    from ding.policy import create_policy

    if config_path is not None:
        cfg = load_saved_config(config_path)
        policy_type = cfg.policy.type
        ModelClass = model_class_for(policy_type)
    else:
        from ding.config import compile_config
        main_config, create_config, ModelClass, policy_type = resolve_algo(algo)
        cfg_raw = deepcopy(main_config)
        cfg_raw.policy.type = policy_type
        cfg_raw.env.initial_grid_path = None
        cfg_raw.env.multi_initial_grids_path = None
        cfg = compile_config(cfg_raw, seed=42, env=None, auto=True,
                             create_cfg=create_config, save_cfg=False)

    # overrides common to both paths
    if num_simulations is not None:
        cfg.policy.num_simulations = num_simulations
    cfg.policy.type = policy_type
    cfg.policy.on_policy = False

    # train_muzero.py injects this around compile_config; MCTSCtree.__init__ reads cfg.device
    if cfg.policy.cuda and torch.cuda.is_available():
        cfg.policy.device = 'cuda'
    else:
        cfg.policy.device = 'cpu'

    model = ModelClass(**cfg.policy.model)
    state_dict = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(state_dict['model'])

    # 'learn' must be enabled: _init_learn creates the inverse-scalar-transform
    # handles that _forward_eval uses (upstream eval_muzero.py does the same)
    ensure_policy_registered(policy_type)
    policy = create_policy(cfg.policy, model=model, enable_field=['learn', 'eval']).eval_mode
    return policy, cfg, policy_type


# ─────────────────────────────────────────────────────────────────────────────
# Single-episode runner
# ─────────────────────────────────────────────────────────────────────────────

def run_episode(env: PushMuZeroEnv, policy, policy_cfg: EasyDict) -> dict:
    """
    Run one episode using the MuZero MCTS policy.

    Mirrors the MuZeroEvaluator's inner loop but for a single environment:
    observations are accumulated in a GameSegment and stacked before each
    policy forward call, exactly as during training evaluation.
    """
    obs = env.reset()

    game_segment = GameSegment(
        env.action_space,
        game_segment_length=policy_cfg.game_segment_length,
        config=policy_cfg,
    )
    game_segment.reset(
        [np.array(obs['observation']) for _ in range(policy_cfg.model.frame_stack_num)]
    )

    action_mask = np.array(obs['action_mask'])
    to_play = np.array(obs['to_play'])
    device = policy_cfg.device

    policy.reset([0])
    done = False
    ts = None

    while not done:
        stack_obs = game_segment.get_obs()
        stack_obs = prepare_observation([stack_obs], policy_cfg.model.model_type)
        stack_obs = torch.from_numpy(stack_obs).float().to(device)

        policy_output = policy.forward(
            stack_obs,
            [action_mask],
            [to_play],
            ready_env_id={0},
        )
        action = policy_output[0]['action']

        ts = env.step(action)
        obs, done = ts.obs, ts.done

        game_segment.append(
            action,
            np.array(obs['observation']),
            float(ts.reward),
            action_mask,
            to_play,
            -1,
        )
        action_mask = np.array(obs['action_mask'])
        to_play = np.array(obs['to_play'])

        if done:
            policy.reset([0])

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
    }


# ─────────────────────────────────────────────────────────────────────────────
# Grid-set evaluator
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_grid_set(
    policy,
    policy_cfg: EasyDict,
    base_env_cfg: EasyDict,
    grid_paths: list,
    n_per_grid: int = 1,
    optimal_returns: dict = None,
) -> list:
    """Returns one record dict per episode."""
    records = []
    for gp in grid_paths:
        gp = Path(gp)
        cfg = EasyDict(deepcopy(base_env_cfg))
        cfg.initial_grid_path = str(gp)
        cfg.multi_initial_grids_path = None
        env = PushMuZeroEnv(cfg)

        for _ in range(n_per_grid):
            m = run_episode(env, policy, policy_cfg)
            m['grid'] = gp.stem
            if optimal_returns and gp.stem in optimal_returns:
                opt = optimal_returns[gp.stem]
                m['regret']              = max(0.0, opt - m['episode_return'])
                m['fraction_of_optimal'] = m['episode_return'] / opt if opt > 0 else 0.0
            records.append(m)

        env.close()

    return records


def to_columns(records: list) -> dict:
    keys = {k for r in records for k in r}
    return {k: [r[k] for r in records if k in r] for k in keys}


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
    ('regret',               'Regret vs Optimal',      1, ''),
    ('fraction_of_optimal',  'Fraction of Optimal',  100, '%'),
]

_CSV_FIELDS = [
    'section', 'grid', 'success', 'episode_return', 'coverage', 'num_pushes',
    'path_length', 'coverage_per_push', 'regret', 'fraction_of_optimal',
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
    parser = argparse.ArgumentParser(description='Batch evaluation of a MuZero push-planning checkpoint.')
    parser.add_argument('--ckpt',            required=True,        help='Path to ckpt_best.pth.tar')
    parser.add_argument('--config',          type=str, default=None,
                        help='Saved run config (total_config.py). Default: auto-detect next to the ckpt.')
    parser.add_argument('--no_saved_config', action='store_true',
                        help='Ignore the saved config; import the repo --algo config instead.')
    parser.add_argument('--algo',            choices=['muzero', 'muzero_s', 'stochastic_muzero'],
                        default='muzero',
                        help='Repo config family for the fallback / --no_saved_config path (default muzero)')
    parser.add_argument('--eval_config',     type=str, default=None,
                        help='Evaluate on the distribution defined by this saved config '
                             '(cross-distribution probe; model still comes from --ckpt)')
    parser.add_argument('--stochastic',      dest='stochastic', action='store_true', default=None,
                        help='Force env stochasticity ON (default: inherit from eval config)')
    parser.add_argument('--deterministic',   dest='stochastic', action='store_false',
                        help='Force env stochasticity OFF')
    parser.add_argument('--num_simulations', type=int, default=None, help='Override MCTS simulations (default: from config)')
    parser.add_argument('--n_fixed_runs',    type=int, default=10,  help='Episodes per fixed grid')
    parser.add_argument('--n_train_grids',   type=int, default=100)
    parser.add_argument('--train_grids_dir', type=str, default=None,
                        help='Override training-grids dir (default: multi_initial_grids_path from the eval config)')
    parser.add_argument('--seed',            type=int, default=42)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt).resolve()

    # ── which config defines the MODEL? ─────────────────────────────────────
    # Prefer the run's own saved config (self-contained, exact); fall back to
    # importing the repo --algo config.
    config_path = args.config
    config_source = 'explicit --config'
    if config_path is None and not args.no_saved_config:
        auto = find_saved_config(ckpt_path)
        if auto is not None:
            config_path = str(auto)
            config_source = 'auto-detected next to ckpt'
    if config_path is not None:
        model_cfg = load_saved_config(config_path)
        policy_type = model_cfg.policy.type
    else:
        config_source = f'repo --algo {args.algo}'
        _mc, _, _, policy_type = resolve_algo(args.algo)
        model_cfg = EasyDict(deepcopy(_mc))

    # ── which config defines the EVAL distribution? ─────────────────────────
    # Default: the model's own env. --eval_config swaps in another run's env
    # (grids / optimal returns / stochasticity) for cross-distribution probes.
    eval_cfg = load_saved_config(args.eval_config) if args.eval_config else model_cfg
    eval_env = eval_cfg.env

    OPTIMAL = dict(eval_env.get('fixed_grid_optimal_returns') or {})
    fixed_grids_dir = Path(eval_env.fixed_eval_grids_path)
    if args.train_grids_dir:
        train_grids_dir = resolve_grids_dir(args.train_grids_dir, fixed_grids_dir)
    else:
        train_grids_dir = Path(eval_env.multi_initial_grids_path)

    # stochasticity: explicit flag overrides the eval config
    eval_stochastic = eval_env.get('stochasticity', False)
    if args.stochastic is not None:
        eval_stochastic = args.stochastic
    model_stochastic = model_cfg.env.get('stochasticity', False)
    eval_mode  = 'stochastic' if eval_stochastic  else 'deterministic'
    model_mode = 'stochastic' if model_stochastic else 'deterministic'
    cross = (args.eval_config is not None) or (eval_mode != model_mode)

    # Report files: clutter/results/<eval_mode>/<muzero|stochastic_muzero>/<run>/
    # everything printed goes to the .txt too
    ns_tag = args.num_simulations or model_cfg.policy.num_simulations
    ckpt_tag = ckpt_path.name.split('.')[0]
    run_name = ckpt_path.parent.parent.name if ckpt_path.parent.name == 'ckpt' else ckpt_path.parent.name
    clutter_dir = fixed_grids_dir.parents[3]          # .../clutter/alphazero/data/<mode>/<grids> → clutter
    algo_dir = 'stochastic_muzero' if policy_type == 'stochastic_muzero' else 'muzero'
    out_dir = clutter_dir / 'results' / eval_mode / algo_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f'_on-{eval_mode}' if cross else ''       # keep cross-distribution runs distinct
    txt_path = out_dir / f"eval_{ckpt_tag}_ns{ns_tag}{suffix}.txt"
    csv_path = out_dir / f"eval_{ckpt_tag}_ns{ns_tag}{suffix}.csv"
    txt_file = open(txt_path, 'w', encoding='utf-8')
    sys.stdout = _Tee(sys.__stdout__, txt_file)

    print(f"\nCheckpoint:        {args.ckpt}")
    print(f"Model config:      {config_source}")
    if config_path is not None:
        print(f"                   {config_path}")
    print(f"Policy type:       {policy_type}")
    print(f"MCTS simulations:  {ns_tag}")
    print(f"Eval distribution: {eval_mode}" + (f"   (model trained on {model_mode})" if cross else ""))
    if args.eval_config:
        print(f"Eval config:       {args.eval_config}")
    print(f"Fixed grids dir:   {fixed_grids_dir}")
    print(f"Train grids dir:   {train_grids_dir}")
    print(f"Optimal returns:   {OPTIMAL}")

    for _d in (fixed_grids_dir, train_grids_dir):
        if not _d.is_dir():
            sys.exit(f"ERROR: grid dir does not exist: {_d.resolve()}")

    policy, cfg, policy_type = load_policy(args.ckpt, args.num_simulations,
                                           algo=args.algo, config_path=config_path)
    policy_cfg = cfg.policy

    # Episodes run under the EVAL env so the dynamics/geometry/reward match the
    # distribution being measured; per-grid path is filled in per episode.
    base_env_cfg = EasyDict(deepcopy(eval_env))
    base_env_cfg.multi_initial_grids_path = None
    base_env_cfg.initial_grid_path = None
    base_env_cfg.stochasticity = eval_stochastic

    all_records = []

    # 1. Fixed held-out grids
    fixed_paths = sorted(fixed_grids_dir.glob('*.npy'))
    if fixed_paths:
        recs = evaluate_grid_set(policy, policy_cfg, base_env_cfg, fixed_paths,
                                 n_per_grid=args.n_fixed_runs, optimal_returns=OPTIMAL)
        for r in recs:
            r['section'] = 'fixed'
        all_records += recs
        print_summary(f'FIXED HELD-OUT GRIDS  ({len(fixed_paths)} grids × {args.n_fixed_runs} runs)',
                      to_columns(recs))

        print(f"\n{'─'*70}")
        print('  PER FIXED GRID BREAKDOWN')
        for gp in fixed_paths:
            sub = [r for r in recs if r['grid'] == gp.stem]
            print_summary(gp.stem, to_columns(sub))

    # 2. Training distribution
    train_paths = sorted(train_grids_dir.glob('*.npy'))
    rng = np.random.default_rng(args.seed)
    sample = rng.choice(train_paths,
                        size=min(args.n_train_grids, len(train_paths)),
                        replace=False).tolist()
    recs = evaluate_grid_set(policy, policy_cfg, base_env_cfg, sample, n_per_grid=1)
    for r in recs:
        r['section'] = 'train'
    all_records += recs
    print_summary(f'TRAINING DISTRIBUTION  ({len(sample)} grids × 1 episode)', to_columns(recs))

    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nSaved report: {txt_path}")
    print(f"Saved episodes CSV: {csv_path}")

    sys.stdout = sys.__stdout__
    txt_file.close()


if __name__ == '__main__':
    main()
