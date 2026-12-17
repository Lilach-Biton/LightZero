import numpy as np
from ding.utils import ENV_REGISTRY

from .push_planning_v1_lightzero_env import PushLightZeroEnv
# NOTE: imported after the base env so its _ensure_clutter_module_on_path() has run.
from clutter.mcts_vanilla_v1.push_environment_v1_muzero import PushEnvironmentMuzero


@ENV_REGISTRY.register('push_lightzero_muzero')
class PushMuZeroEnv(PushLightZeroEnv):
    """
    MuZero-compatible variant of PushLightZeroEnv.

    Identical to the parent class but omits the 'board' field from observations.
    MuZero maintains its own latent dynamics model and never needs to restore
    the true environment state during tree search, so the serialised board state
    carried by AlphaZero is unnecessary overhead here.

    Reward: uses PushEnvironmentMuzero (dense per-step coverage shaping) instead
    of the terminal-only reward AlphaZero / vanilla MCTS use.
    """

    # Swap in the dense-reward push environment (AlphaZero keeps the base class).
    push_env_cls = PushEnvironmentMuzero

    def _extra_push_env_kwargs(self) -> dict:
        # Forward the reward setup from the env cfg to PushEnvironmentMuzero.
        return dict(
            w1=float(self._cfg.get('reward_w1', 2.5)),
            w2=float(self._cfg.get('reward_w2', 0.3)),
            reward_mode=str(self._cfg.get('reward_mode', 'dense')),
            absolute_actions=bool(self._cfg.get('absolute_actions', False)),
        )

    def _build_obs(self):
        action_mask = np.zeros(self.total_num_actions, dtype='int8')
        action_mask[self.legal_actions] = 1
        obs = {
            'observation': self.current_state()[1],
            'action_mask': action_mask,
            'to_play': -1,
        }
        if bool(self._cfg.get('emit_chance_label', False)):
            # Stochastic MuZero Option B: true chance label of the outcome that produced the
            # CURRENT state (convention expected by the collector; see the base class).
            obs['chance'] = int(getattr(self.push_env, 'chance_label', 0))
        return obs

    def reset(self, start_player_index: int = 0, init_state=None, **kwargs):
        # MuZero never passes init_state; forward to parent with None to stay compatible.
        return super().reset(start_player_index=start_player_index, init_state=None)
