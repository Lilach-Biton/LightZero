"""Stochastic MuZero training config for push planning with stochastic push dynamics.

The environment and most of the hyperparameters are the same as in push_planning_v1_muzero_config.py.
In addition, the model predicts an afterstate (the state after the action, before the random outcome)
and a chance code that selects one of chance_space_size possible outcomes.
"""
from easydict import EasyDict
import os

# ==============================================================
# Most frequently changed parameters
# ==============================================================
collector_env_num = 8
n_episode = 50
evaluator_env_num = 10
n_evaluator_episode = 50
num_simulations = 200
update_per_collect = 10
replay_ratio = 0.25
batch_size = 64
max_env_step = int(1e6)
chance_space_size = 2  # number of outcome codes

# Source of the chance codes:
#   'learned'    - an encoder learns the codes from consecutive observations, as in the paper
#                  (https://openreview.net/forum?id=X6D9bAHhBQ1).
#   'true_label' - the env gives the code of the outcome in obs['chance']. This needs
#                  push_env.chance_label to be an int in [0, chance_space_size) at each step
#                  (0 at reset), which the push env does not implement yet.
chance_mode = 'learned'
assert chance_mode in ('learned', 'true_label'), chance_mode
use_true_chance_labels = (chance_mode == 'true_label')

# Push environment setup
grid_size = 10  # action space: 4 * grid_size boundary points x 9 push angles
max_pushes = 3
coverage_threshold = 0.95
push_width = 0.2
stochasticity = True
binary_grid = not stochasticity
multi_initial_grids = True
reward_k = 4.0  # path-length penalty coefficient in the terminal reward

top_view_image_path = None
initial_grid_path = None
multi_initial_grids_path = None

script_dir = os.path.dirname(os.path.abspath(__file__))
# Repository package root (the directory that contains clutter/ and algorithms/).
root_dir = script_dir
for _ in range(6):
    root_dir = os.path.dirname(root_dir)

stoch_grids_dir = os.path.join(root_dir, "clutter", "alphazero", "data", "stochastic")
# Fixed held-out grids for per-grid evaluation tracking, with their optimal episode returns
# (for reward_k=4, max_pushes=3). With stochastic dynamics a single episode return is a sample,
# so the regret is only approximate.
fixed_eval_grids_path = os.path.join(stoch_grids_dir, "eval_grids_10gs")
fixed_grid_optimal_returns = {'edge_1_rect': 2.412, 'mid_1_rect': 1.916}
if multi_initial_grids:
    multi_initial_grids_path = os.path.join(stoch_grids_dir, "1_rect_occupancy_grids_gs10")
else:
    initial_grid_path = os.path.join(stoch_grids_dir, "simple_1_rect.npy")

# ==============================================================
# Main config
# ==============================================================
push_planning_stochastic_muzero_config = dict(
    exp_name=f'data_stochastic_mz/push_planning_v1_stochastic_muzero_cm-{chance_mode}_s{stochasticity}_ns{num_simulations}_upc{update_per_collect}_rk{reward_k}_cs{chance_space_size}_vlw025_lrdecay2e4_nopriority_pbrs_termfix095_obsfix_buf5e4_alpha0025_4res128ch_actionprune_gs10_absact_spatial_temp1to025dec2e4_rewfix_ssl2_unroll3_1Me_seed0',
    env=dict(
        battle_mode='single_player_mode',
        bot_action_type='none',
        channel_last=False,
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
        n_evaluator_episode=n_evaluator_episode,
        manager=dict(shared_memory=False),
        # Environment-specific parameters
        grid_size=grid_size,
        push_width=push_width,
        initial_pos=0,
        max_pushes=max_pushes,
        coverage_thresh=coverage_threshold,
        stochasticity=stochasticity,
        binary_grid=binary_grid,
        random_fill_ratio=0.5,
        top_view_image_path=top_view_image_path,
        initial_grid_path=initial_grid_path,
        multi_initial_grids_path=multi_initial_grids_path,
        square_size=500,
        fixed_eval_grids_path=fixed_eval_grids_path,
        fixed_grid_optimal_returns=fixed_grid_optimal_returns,
        # Potential-based shaping: Phi = w1*coverage - w2*length/max_length, Phi(terminal) = 0.
        # The episode return still equals the terminal reward (see push_environment_v1_muzero.py).
        reward_mode='pbrs',
        reward_w1=2.5,
        reward_w2=0.3,
        action_prune=True,  # restrict legal actions to pushes that hit particles
        # Each action index is a fixed push in the world, independent of the shovel position.
        # Required by the 'spatial' action encoding below.
        absolute_actions=True,
        # LightZero conventions
        agent_vs_human=False,
        prob_random_agent=0,
        prob_expert_agent=0,
        scale=True,
        save_replay_gif=False,
        replay_path_gif='./replay_gif',
        reward_k=reward_k,
        # Add the true chance label to every observation (only for chance_mode='true_label').
        emit_chance_label=use_true_chance_labels,
    ),
    policy=dict(
        model=dict(
            observation_shape=(5, grid_size, grid_size),
            action_space_size=int((4 * grid_size) * 9),
            chance_space_size=chance_space_size,
            # image_channel and frame_stack_num tell the game buffer the per-frame shape: each
            # stored obs is (5, grid_size, grid_size) with no temporal stacking.
            image_channel=5,
            frame_stack_num=1,
            num_res_blocks=4,
            num_channels=128,
            reward_head_channels=16,
            value_head_channels=16,
            policy_head_channels=16,
            reward_head_hidden_channels=[64],
            value_head_hidden_channels=[64, 64],
            policy_head_hidden_channels=[128, 128],
            # Support bins of the categorical heads, (min, max, step). The range is symmetric
            # because the 'pbrs' step rewards can be negative.
            reward_support_range=(-3.0, 3.0, 0.1),
            value_support_range=(-3.0, 3.0, 0.1),
            self_supervised_learning_loss=True,
            # 'spatial': each action enters the afterstate dynamics network as the area its push
            # sweeps on the grid. The table is created by envs/generate_swath_masks.py.
            discrete_action_encoding_type='spatial',
            action_encoding_table_path=os.path.join(script_dir, 'swath_masks_gs10.npy'),
            downsample=False,  # 'spatial' needs the latent at grid resolution
            # The chance code enters the chance dynamics as one-hot planes. Required by
            # train_chance_encoder below.
            chance_encoding_type='one_hot',
            # The stochastic model silently ignores unknown keys, so only keys that it reads are
            # passed here (it has no norm_type and no 'structured' encoding).
        ),
        model_path=None,
        cuda=True,
        env_type='not_board_games',
        # Episodes are very short and actions are masked.
        action_type='varied_action_space',
        # num_unroll_steps + td_steps
        game_segment_length=6,
        # td_steps = max_pushes: the value target is the return of the whole episode, without bootstrapping.
        td_steps=3,
        # num_unroll_steps = max_pushes: a longer unroll mostly trains on zero targets after the
        # episode has ended.
        num_unroll_steps=3,
        discount_factor=1.,
        update_per_collect=update_per_collect,
        replay_ratio=replay_ratio,
        batch_size=batch_size,
        optim_type='Adam',
        # Learning rate: 1e-3 until half of the threshold (iteration 10k), 1e-4 until the threshold
        # (20k), 1e-5 afterwards.
        piecewise_decay_lr_scheduler=True,
        threshold_training_steps_for_final_lr=int(2e4),
        learning_rate=0.001,
        value_loss_weight=0.25,
        ssl_loss_weight=2,
        # Stochastic MuZero loss weights (framework defaults).
        afterstate_policy_loss_weight=1,
        afterstate_value_loss_weight=0.25,
        commitment_loss_weight=1.0,
        # The key name is spelled 'ture' in LightZero.
        use_ture_chance_label_in_chance_encoder=use_true_chance_labels,
        # Pass the straight-through one-hot code to the chance dynamics and detach the commitment
        # target, so that the chance encoder receives gradients. Ignored for 'true_label'.
        train_chance_encoder=(not use_true_chance_labels),
        # Collection temperature: 1.0 until half of the threshold, 0.5 until 3/4 of it, then 0.25.
        # The early exploration gives the chance encoder varied transitions to learn from.
        manual_temperature_decay=True,
        fixed_temperature_value=0.25,  # ignored while manual_temperature_decay=True
        threshold_training_steps_for_final_temperature=int(2e4),
        num_simulations=num_simulations,
        reanalyze_ratio=0.,
        # A small alpha concentrates the root noise on a few random actions.
        root_dirichlet_alpha=0.025,
        root_noise_weight=0.25,
        # Uniform replay: prioritized replay over-samples failed episodes, which have a high TD error.
        use_priority=False,
        n_episode=n_episode,
        eval_freq=500,
        replay_buffer_size=int(5e4),
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
    ),
)

push_planning_stochastic_muzero_config = EasyDict(push_planning_stochastic_muzero_config)
main_config = push_planning_stochastic_muzero_config

push_planning_stochastic_muzero_create_config = dict(
    env=dict(
        type='push_lightzero_muzero',
        import_names=['zoo.earth_moving.push_planning_v1.envs.push_planning_v1_muzero_lightzero_env'],
    ),
    env_manager=dict(type='subprocess'),
    policy=dict(
        type='stochastic_muzero',
        import_names=['lzero.policy.stochastic_muzero'],
    ),
    # train_muzero always uses MuZeroCollector and MuZeroEvaluator, and selects the game buffer from
    # policy.type, so no collector entry is needed here.
)
push_planning_stochastic_muzero_create_config = EasyDict(push_planning_stochastic_muzero_create_config)
create_config = push_planning_stochastic_muzero_create_config

if __name__ == '__main__':
    from lzero.entry import train_muzero

    train_muzero([main_config, create_config], seed=0, max_env_step=max_env_step)
