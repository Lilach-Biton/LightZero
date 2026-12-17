import copy
import sys
from pathlib import Path
from time import time
import os
from typing import Optional, Tuple

import gymnasium as gym
import numpy as np
from ding.envs import BaseEnv, BaseEnvTimestep
from ding.utils import ENV_REGISTRY
from easydict import EasyDict


def _ensure_clutter_module_on_path() -> None:
    """Find the repo-level earth_moving directory and add it to sys.path."""
    this_file = Path(__file__).resolve()
    for parent in this_file.parents:
        candidate = parent / 'clutter' / 'mcts_vanilla_v1' / 'push_environment_v1_upd.py'
        if candidate.exists():
            parent_str = str(parent)
            if parent_str not in sys.path:
                sys.path.append(parent_str)
            return

    raise ImportError(
        'Cannot locate clutter/mcts_vanilla_v1/push_environment_v1_upd.py relative to this file. '
        'Please check your repository layout or PYTHONPATH.'
    )


def _find_repo_root() -> Path:
    this_file = Path(__file__).resolve()
    for parent in this_file.parents:
        candidate = parent / 'clutter' / 'mcts_vanilla_v1' / 'push_environment_v1_upd.py'
        if candidate.exists():
            return parent
    raise ImportError(
        'Cannot locate repo root for clutter/mcts_vanilla_v1/push_environment_v1_upd.py.'
    )


_ensure_clutter_module_on_path()

from clutter.mcts_vanilla_v1.preprocess_environment_v1 import PreprocessEnvironment
from clutter.mcts_vanilla_v1.push_environment_v1_upd import PushEnvironment


def _default_boundary_points(grid_size: int) -> list:
    return (
        [(0, y) for y in np.linspace(0, 1, grid_size, endpoint=False)]
        + [(x, 1) for x in np.linspace(0, 1, grid_size, endpoint=False)]
        + [(1, y) for y in np.linspace(1, 0, grid_size, endpoint=False)]
        + [(x, 0) for x in np.linspace(1, 0, grid_size, endpoint=False)]
    )


@ENV_REGISTRY.register('push_lightzero')
class PushLightZeroEnv(BaseEnv):
    """
    LightZero-compatible wrapper over the custom push planning environment.

    This env is configured as a single-player, non-zero-sum environment, matching
    AlphaZero's single-player workflow in LightZero.
    """

    # Push-environment class to instantiate. Subclasses (e.g. the MuZero env)
    # override this to swap in a different reward; AlphaZero keeps the default
    # terminal-only-reward PushEnvironment.
    push_env_cls = PushEnvironment

    config = dict(
        env_id='PushLightZero',
        non_zero_sum=True,
        battle_mode='single_player_mode',
        # 'single_player_mode' routes the ptree AZ MCTS to the monotone (negate=False) backup;
        # 'self_play_mode' would sign-alternate values per tree level (two-player minimax).
        battle_mode_in_simulation_env='single_player_mode',
        bot_action_type='none',
        replay_path=None,
        channel_last=False,
        scale=True,
        alphazero_mcts_ctree=False,
        grid_size=20,
        push_width=0.25,
        initial_pos=0,
        max_pushes=3,
        coverage_thresh=0.95,
        # stochasticity=True,
        # binary_grid=False,
        random_fill_ratio=0.5,
        # Restrict legal actions to pushes that hit particles (shrinks the 720-action space).
        action_prune=False,
        # delta_s = absolute boundary index of the push start instead of an offset from the
        # current position (MuZero geometric-action mode; needs PushEnvironmentMuzero).
        absolute_actions=False,
        # Per-action angled shovel: action_space entries become 3-tuples (delta_s, theta, shovel)
        # instead of 2-tuples, growing the space x7 (flat + right/left x {22.5,45,67.5}deg).
        # STOCHASTIC-ONLY — the env self-gates (enable_angled_shovel and stochastic_push), so a
        # deterministic config leaves it a no-op. When True, bump action_space_size in the model
        # cfg to match (int((4*grid_size)*9*7)); total_num_actions auto-scales from the env.
        enable_angled_shovel=False,
        # Optional static inputs. If both are None, a random grid is generated.
        initial_grid_path=None,
        multi_initial_grids_path=None,
        initial_grid=None,
        total_occupied=None,
        total_pixels_in_cell=0.0,
        # Optional image preprocessing path.
        top_view_image_path=None,
        square_size=500,
        # Stochastic MuZero Option B (use_ture_chance_label_in_chance_encoder=True): include the
        # env's true chance label in every obs dict as obs['chance']. The label is read from
        # ``push_env.chance_label`` (an int in [0, chance_space_size)), which the push environment
        # must set each step to the discretized id of the stochastic outcome that just occurred
        # (and reset to 0 on episode reset). Off by default: the 'learned' chance mode (Option A)
        # and all non-stochastic algorithms don't want the extra key.
        emit_chance_label=False,
    )

    def _extra_push_env_kwargs(self) -> dict:
        """Extra kwargs forwarded to ``push_env_cls``. The base (AlphaZero) env adds
        none, unless absolute_actions swapped in PushEnvironmentMuzero (terminal reward);
        the MuZero subclass overrides this to pass its reward-shaping params."""
        return getattr(self, '_absact_push_env_kwargs', {})

    @classmethod
    def default_config(cls) -> EasyDict:
        cfg = EasyDict(copy.deepcopy(cls.config))
        cfg.cfg_type = cls.__name__ + 'Dict'
        return cfg

    def __init__(self, cfg: Optional[EasyDict] = None):
        default_cfg = self.default_config()
        if cfg is not None:
            default_cfg.update(cfg)
        self._cfg = default_cfg

        self.channel_last = self._cfg.channel_last
        self.scale = self._cfg.scale
        self.non_zero_sum = True
        self.battle_mode = 'single_player_mode'
        self.battle_mode_in_simulation_env = 'single_player_mode'
        self.players = [1]
        self._current_player = 1

        self.grid_size = int(self._cfg.grid_size)
        self.boundary_points = _default_boundary_points(self.grid_size)
        self._bp_array = np.array(self.boundary_points, dtype=np.float32)
        if bool(self._cfg.get('absolute_actions', False)):
            # delta_s = absolute boundary point index of the push start: action index k always
            # means the same world push (stationary policy-head semantics; same MDP, bijective
            # per-state relabeling).
            self.delta_s_options = list(np.arange(len(self.boundary_points)))
            if self.push_env_cls is PushEnvironment:
                # Base PushEnvironment resolves delta_s relative to s_idx; absolute indices need
                # the Muzero subclass's _resolve_push_start_idx/_boundary_walk_length overrides.
                # reward_mode='terminal' keeps the exact AlphaZero terminal-only reward, so only
                # the action labeling (and max_length normalization) changes.
                from clutter.mcts_vanilla_v1.push_environment_v1_muzero import PushEnvironmentMuzero
                self.push_env_cls = PushEnvironmentMuzero
                self._absact_push_env_kwargs = dict(reward_mode='terminal', absolute_actions=True)
        else:
            self.delta_s_options = list(np.arange(-int(len(self.boundary_points) / 2), int(len(self.boundary_points) / 2)))
        self.theta_options = np.linspace(0, np.pi, 9)

        occupancy_grid, total_occupied, total_pixels_in_cell = self._build_initial_grid()

        self.push_env = self.push_env_cls(
            boundary_points=self.boundary_points,
            delta_s_options=self.delta_s_options,
            theta_options=self.theta_options,
            push_width=float(self._cfg.push_width),
            initial_pos=int(self._cfg.initial_pos),
            max_pushes=int(self._cfg.max_pushes),
            coverage_thresh=float(self._cfg.coverage_thresh),
            occupancy_grid=occupancy_grid,
            total_occupied=float(total_occupied),
            total_pixels_in_cell=float(total_pixels_in_cell),
            stochasticity=bool(self._cfg.stochasticity),
            grid_size=self.grid_size,
            # Dynamic action pruning: restrict legal actions to pushes that actually hit
            # particles (drops the ~majority of pushes that miss). Off by default (AlphaZero).
            action_prune=bool(self._cfg.get('action_prune', False)),
            k=float(self._cfg.get('reward_k', 1.0)),
            # Per-action angled shovel (stochastic-only; env self-gates against stochastic_push).
            # Off -> 2-tuple action space unchanged; on -> 3-tuple space (x7), total_num_actions
            # below auto-scales from len(push_env.action_space).
            enable_angled_shovel=bool(self._cfg.get('enable_angled_shovel', False)),
            **self._extra_push_env_kwargs(),
        )

        self.total_num_actions = len(self.push_env.action_space)
        obs_shape = (5, self.grid_size, self.grid_size)
        self._observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=obs_shape, dtype=np.float32)
        self._action_space = gym.spaces.Discrete(self.total_num_actions)
        self._reward_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)

        self._eval_episode_return = 0.0
        self._last_step_reward = 0.0
        self._debug_step_calls = 0

    def _build_initial_grid(self) -> Tuple[np.ndarray, float, float]:
        total_pixels_in_cell = float(self._cfg.total_pixels_in_cell)

        if self._cfg.initial_grid is not None:
            grid = np.array(self._cfg.initial_grid)
        elif self._cfg.initial_grid_path:
            grid_path = Path(self._cfg.initial_grid_path)
            if not grid_path.is_absolute():
                grid_path = _find_repo_root() / grid_path
            grid = np.load(str(grid_path))
        elif self._cfg.top_view_image_path:
            img = np.load(self._cfg.top_view_image_path) if self._cfg.top_view_image_path.endswith('.npy') else None
            if img is None:
                import cv2
                img = cv2.imread(self._cfg.top_view_image_path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    raise ValueError(f'Cannot load top-view image from: {self._cfg.top_view_image_path}')
                if img.ndim == 2:
                    img = np.repeat(img[:, :, None], 3, axis=2)

            preprocess = PreprocessEnvironment(
                boundary_points=self.boundary_points,
                push_width=float(self._cfg.push_width),
                stochasticity=bool(self._cfg.stochasticity),
                grid_size=self.grid_size,
                binary_grid=bool(self._cfg.binary_grid),
            )
            grid, total_occupied = preprocess.transform_pybullet_image_to_grid(
                img,
                rect_size=np.shape(img)[:2],
                square_size=int(self._cfg.square_size),
                debug=False,
            )
            total_pixels_in_cell = preprocess.total_pixels_in_cell
            return grid, float(total_occupied), float(total_pixels_in_cell)
        elif self._cfg.multi_initial_grids_path:
            grids_path = Path(self._cfg.multi_initial_grids_path)
            if not grids_path.is_absolute():
                grids_path = _find_repo_root() / grids_path
            if grids_path.is_dir():
                grid_files = sorted(grids_path.glob('*.npy'))
                if not grid_files:
                    raise ValueError(f'No .npy files found in directory: {grids_path}')
                rng = np.random.default_rng()
                grids_path = grid_files[int(rng.integers(len(grid_files)))]
                grid = np.load(str(grids_path))
            else:
                raise ValueError(f'multi_initial_grids_path must be a directory, got: {grids_path}')

        else:
            rng = np.random.default_rng()
            if bool(self._cfg.stochasticity) and not bool(self._cfg.binary_grid):
                grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
                mask = rng.random((self.grid_size, self.grid_size)) < float(self._cfg.random_fill_ratio)
                grid[mask] = rng.uniform(0.3, 1.0, size=np.count_nonzero(mask)).astype(np.float32)
            else:
                grid = rng.random((self.grid_size, self.grid_size)) < float(self._cfg.random_fill_ratio)

        if self._cfg.total_occupied is not None:
            total_occupied = float(self._cfg.total_occupied)
        else:
            total_occupied = float(np.sum(grid) if grid.dtype != np.bool_ else np.count_nonzero(grid))

        if total_pixels_in_cell <= 0:
            ratio = max(int(self._cfg.square_size) // self.grid_size, 1)
            total_pixels_in_cell = float(ratio * ratio)

        if total_occupied <= 0:
            raise ValueError('total_occupied must be > 0; provide a non-empty initial grid.')

        return grid, total_occupied, total_pixels_in_cell

    @property
    def legal_actions(self):
        legal = self.push_env.legal_actions()
        if legal:
            return legal
        return list(range(self.total_num_actions))

    def get_available_actions(self):
        return self.legal_actions

    @property
    def current_player(self):
        return self._current_player

    @property
    def next_player(self):
        return self._current_player

    @property
    def observation_space(self):
        return self._observation_space

    @property
    def action_space(self):
        return self._action_space

    @property
    def reward_space(self):
        return self._reward_space

    def current_state(self):
        state = self.push_env.current_state
        grid = state['grid_mask'].astype(np.float32)

        s_idx = int(state['s_idx'])
        boundary_point = self._bp_array[s_idx]
        i = min(max(int(boundary_point[0] * self.grid_size), 0), self.grid_size - 1)
        j = min(max(int(boundary_point[1] * self.grid_size), 0), self.grid_size - 1)

        position_plane = np.zeros_like(grid, dtype=np.float32)
        position_plane[i, j] = 1.0

        remaining = 1.0 - (float(state['num_pushes']) / float(self.push_env.max_pushes))
        remaining_plane = np.full_like(grid, np.clip(remaining, 0.0, 1.0), dtype=np.float32)

        # accumulated length, normalized with the same constant denominator the terminal
        # reward uses (max_length * max_pushes), so the plane matches the length penalty.
        max_length_tot = self.push_env.max_length * self.push_env.max_pushes
        length_norm = np.clip(state['length'] / max_length_tot, 0.0, 1.0)
        length_plane = np.full_like(grid, length_norm, dtype=np.float32)

        # coverage so far (uses the total_occupied you're now serializing correctly)
        coverage = self.push_env.compute_coverage(grid)
        coverage_plane = np.full_like(grid, np.clip(coverage, 0.0, 1.0), dtype=np.float32)

        raw_obs = np.stack([grid, position_plane, remaining_plane, length_plane, coverage_plane], axis=0).astype(np.float32)

        # raw_obs = np.stack([grid, position_plane, remaining_plane], axis=0).astype(np.float32)

        assert np.isfinite(raw_obs).all(), f"CRITICAL: Invalid value (NaN/Inf) detected in observation!\nObs: {raw_obs}"

        scale_obs = np.clip(raw_obs, 0.0, 1.0) if self.scale else raw_obs

        if self.channel_last:
            return np.transpose(raw_obs, (1, 2, 0)), np.transpose(scale_obs, (1, 2, 0))
        return raw_obs, scale_obs

    def _build_obs(self):
        action_mask = np.zeros(self.total_num_actions, dtype='int8')
        action_mask[self.legal_actions] = 1
        obs = {
            'observation': self.current_state()[1],
            'action_mask': action_mask,
            'board': self._encode_board_state(),
            'current_player_index': 0,
            'to_play': -1,
        }
        if bool(self._cfg.get('emit_chance_label', False)):
            # True chance label of the outcome that produced the CURRENT state (the collector
            # stores it with this convention and the stochastic game buffer re-aligns by +1).
            obs['chance'] = int(getattr(self.push_env, 'chance_label', 0))
        return obs

    def _encode_board_state(self) -> np.ndarray:
        state = self.push_env.current_state
        grid = np.asarray(state['grid_mask'], dtype=np.float32).reshape(-1)
        header = np.array(
            [
                float(state['s_idx']),
                float(state['num_pushes']),
                float(state['length']),
                float(state['len_pushes']),
                float(state['len_path']),
                float(self.push_env.total_occupied),
            ],
            dtype=np.float32,
        )
        return np.concatenate([header, grid], axis=0)

    def _decode_board_state(self, init_state) -> dict:
        if isinstance(init_state, (bytes, bytearray, memoryview)):
            flat = np.frombuffer(init_state, dtype=np.float32)
        else:
            flat = np.asarray(init_state, dtype=np.float32).reshape(-1)

        expected_size = 6 + self.grid_size * self.grid_size
        if flat.size != expected_size:
            raise ValueError(
                f'Invalid init_state size {flat.size}; expected {expected_size} '
                f'(5 scalar state values + {self.grid_size * self.grid_size} grid cells).'
            )

        header = flat[:6]
        grid = flat[6:].reshape(self.grid_size, self.grid_size)
        state = {
            's_idx': int(header[0]),
            'num_pushes': int(header[1]),
            'length': float(header[2]),
            'len_pushes': float(header[3]),
            'len_path': float(header[4]),
            'grid_mask': grid.copy(),
        }
        return state, float(header[5])

    def reset(self, start_player_index: int = 0, init_state=None, katago_policy_init=False, katago_game_state=None):
        self._current_player = self.players[0]
        self._eval_episode_return = 0.0
        self._last_step_reward = 0.0

        if init_state is None:
            if self._cfg.get('multi_initial_grids_path') and not self._cfg.get('initial_grid_path'):
                # Re-pick a random grid each episode
                occupancy_grid, total_occupied, total_pixels_in_cell = self._build_initial_grid()
                self.push_env.initial_state['grid_mask'] = occupancy_grid.copy()
                self.push_env.total_occupied = float(total_occupied)
                self.push_env.total_pixels_in_cell = float(total_pixels_in_cell)
            self.push_env.reset()
        else:
            self.push_env.current_state, total_occupied = self._decode_board_state(init_state)
            self.push_env.total_occupied = max(total_occupied, 1e-6)

        return self._build_obs()

    def step(self, action: int) -> BaseEnvTimestep:
        if isinstance(action, np.ndarray):
            action = int(action.item())
        else:
            action = int(action)
        _, reward, done, info = self.push_env.step(action)
        assert np.isfinite(reward), f"CRITICAL: Invalid value (NaN/Inf) detected in reward!\nReward: {reward}"
        reward = float(reward)
        self._last_step_reward = reward
        self._eval_episode_return += reward

        obs = self._build_obs()
        info = dict(info)
        if done:
            info['eval_episode_return'] = float(self._eval_episode_return)
            state = self.push_env.current_state
            info['final_coverage'] = float(info.get('coverage', self.push_env.compute_coverage(state['grid_mask'])))
            info['total_path_length'] = float(state['length'])
            info['num_pushes_used'] = int(state['num_pushes'])
            info['success'] = float(info['final_coverage'] >= self.push_env.coverage_thresh)
        return BaseEnvTimestep(obs, np.array(reward, dtype=np.float32), done, info)

    def get_done_winner(self):
        done = self.push_env.is_terminal()
        winner = -1
        return done, winner, float(self._last_step_reward), float(self._eval_episode_return)

    def random_action(self) -> int:
        legal = self.legal_actions
        return int(np.random.choice(legal)) if legal else 0

    def clone(self):
        return copy.deepcopy(self)

    def seed(self, seed: int, dynamic_seed: bool = True):
        self._seed = seed
        self._dynamic_seed = dynamic_seed
        np.random.seed(self._seed)

    def render(self, mode: str = 'state_realtime_mode', save_path: Optional[str] = None):
        state = self.push_env.current_state
        coverage = self.push_env.compute_coverage(state['grid_mask'])
        if mode == 'state_realtime_mode':
            normed_point = self.push_env.transform_s_to_normed_world(state['s_idx'])
            print(
                f's_idx={state["s_idx"]}, normed_point={normed_point}, total_length={state["length"]:.4f}, '
                f'pushes={state["num_pushes"]}/{self.push_env.max_pushes}, coverage={coverage:.4f}, return={self._eval_episode_return:.4f}'
            )
        elif mode in ['image_realtime_mode', 'image_debug_mode']:
            self.push_env.draw_grid_environment(state['grid_mask'])
        elif mode == 'image_savefile_mode':
            # Create a default output directory if one isn't provided
            if save_path is None:
                os.makedirs('render_output', exist_ok=True)
                # Create a unique filename using pushes and a timestamp
                timestamp = int(time() * 100)
                save_path = f"render_output/step_{state['num_pushes']}_{timestamp}.png"
                
            # Pass the save path down to the updated plotting function
            self.push_env.draw_grid_environment(state['grid_mask'], save_path=save_path)
            # Optional: Print where it was saved for easy tracking
            # print(f"Saved render to: {save_path}")

    def close(self):
        pass

    def __repr__(self) -> str:
        return (
            f'<{self.__class__.__name__} '
            f'grid_size={self.grid_size} max_pushes={self.push_env.max_pushes} '
            f'coverage_thresh={self.push_env.coverage_thresh}>'
        )