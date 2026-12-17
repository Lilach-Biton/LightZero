"""MuZero training config for push planning with deterministic push dynamics."""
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
batch_size = 32  # limited by the GPU memory of the 8-block / 256-channel network
max_env_step = int(1e6)

# Push environment setup
grid_size = 10  # action space: 4 * grid_size boundary points x 9 push angles
max_pushes = 3
coverage_threshold = 0.95
push_width = 0.2
stochasticity = False
binary_grid = not stochasticity
multi_initial_grids = True
reward_k = 4.0  # path-length penalty coefficient in the terminal reward
# Entropy bonus on the predicted policy. The policy is also the search prior, so this keeps the
# prior broad and prevents it from collapsing onto a few actions.
policy_entropy_weight = 0.01

# Optional inputs for initialization (same semantics as AlphaZero config):
# - top_view_image_path: path to .npy or image file for occupancy via PreprocessEnvironment.
# - initial_grid_path: path to a precomputed .npy grid of shape (grid_size, grid_size).
# - multi_initial_grids_path: directory of grid .npy files; one is sampled for each episode.
# If all are None the env generates a random initial occupancy grid each episode.
top_view_image_path = None
initial_grid_path = None
multi_initial_grids_path = None
fixed_eval_grids_path = None
fixed_grid_optimal_returns = None

script_dir = os.path.dirname(os.path.abspath(__file__))
# Repository package root (the directory that contains clutter/ and algorithms/).
root_dir = script_dir
for _ in range(6):
    root_dir = os.path.dirname(root_dir)

if stochasticity:
    stoch_grids_dir = os.path.join(root_dir, "clutter", "alphazero", "data", "stochastic")
    if multi_initial_grids:
        multi_initial_grids_path = stoch_grids_dir
    else:
        initial_grid_path = os.path.join(stoch_grids_dir, "simple_1_rect.npy")
else:
    det_grids_dir = os.path.join(root_dir, "clutter", "alphazero", "data", "deterministic")
    # Fixed held-out grids for per-grid evaluation tracking, with their optimal episode returns
    # (for reward_k=4, max_pushes=3).
    fixed_eval_grids_path = os.path.join(det_grids_dir, "eval_grids_10gs")
    # fixed_grid_optimal_returns = {'simple_1_rect': 2.32, 'simple_1_rect_45': 2.444}
    fixed_grid_optimal_returns = {'simple_1_rect': 1.892, 'simple_1_rect_45': 2.061} #k=4
    if multi_initial_grids:
        # 2-rectangle training set: det_grids_dir/2_rect_occupancy_grids_gs10.
        # multi_initial_grids_path = os.path.join(det_grids_dir, "2_rect_occupancy_grids_gs10")
        multi_initial_grids_path = os.path.join(det_grids_dir, "1_rect_occupancy_grids_gs10")
    else:
        initial_grid_path = os.path.join(det_grids_dir, "eval_grids", "simple_1_rect_45.npy")

# ==============================================================
# Main config
# ==============================================================
push_planning_muzero_config = dict(
    exp_name=f'data_mz/push_planning_v1_muzero_s{stochasticity}_ns{num_simulations}_upc{update_per_collect}_rk{reward_k}_ew{policy_entropy_weight}_vlw025_lrdecay2e4_nopriority_pbrs_termfix095_obsfix_buf5e4_alpha0025_8res256ch_bs32_actionprune_gs10_absact_spatial_temp025const_rewfix_ssl2_unroll3_1Me_seed0',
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
        # Reward given to the learner at each step:
        # - 'pbrs': potential-based shaping with Phi = w1*coverage - w2*length/max_length and
        #   Phi(terminal) = 0. Every step carries a signal, and the episode return still equals
        #   the terminal reward, so the optimal policy does not change.
        # - 'terminal': zero at every step except the last one.
        # See push_environment_v1_muzero.py.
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
    ),
    policy=dict(
        model=dict(
            observation_shape=(5, grid_size, grid_size),
            action_space_size=int((4 * grid_size) * 9),
            # image_channel and frame_stack_num tell the game buffer the per-frame shape: each
            # stored obs is (5, grid_size, grid_size) with no temporal stacking. Without these the
            # buffer defaults to image_channel=1 and uses only 1 channel during the training unroll.
            image_channel=5,
            frame_stack_num=1,
            num_res_blocks=8,
            num_channels=256,
            reward_head_channels=16,
            value_head_channels=16,
            policy_head_channels=16,
            reward_head_hidden_channels=[64],
            value_head_hidden_channels=[64, 64],
            policy_head_hidden_channels=[128, 128],
            # Support bins of the categorical heads, (min, max, step), in the transformed space
            # h(x) = sign(x) * (sqrt(|x| + 1) - 1) + 0.001x. The range is symmetric because the
            # 'pbrs' step rewards can be negative.
            reward_support_range=(-3.0, 3.0, 0.1),
            value_support_range=(-3.0, 3.0, 0.1),
            self_supervised_learning_loss=True,
            # 'spatial': each action enters the dynamics network as the area its push sweeps on the
            # grid (1.0 at the push start, 0.1 at its end), aligned with the latent state. The table is
            # created by envs/generate_swath_masks.py; regenerate it when grid_size or push_width changes.
            # Other options: 'structured' (sin/cos coordinates), 'one_hot', 'not_one_hot'.
            discrete_action_encoding_type='spatial',
            action_encoding_table_path=os.path.join(script_dir, 'swath_masks_gs10.npy'),
            action_theta_bins=9,  # used by the 'structured' variant
            norm_type='BN',
            downsample=False,  # observations are already small; 'spatial' needs the latent at grid resolution
        ),
        model_path=None,
        cuda=True,
        env_type='not_board_games',
        # Episodes are very short and actions are masked; this relaxes the sampling constraints
        # in the game buffer.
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
        # (20k), 1e-5 afterwards. The decay keeps the policy from drifting away late in training.
        piecewise_decay_lr_scheduler=True,
        threshold_training_steps_for_final_lr=int(2e4),
        learning_rate=0.001,
        value_loss_weight=0.25,
        ssl_loss_weight=2,
        policy_entropy_weight=policy_entropy_weight,
        # Constant low temperature: with td_steps = max_pushes the value targets are the returns of
        # the collected episodes, so noisy play would give noisy value targets.
        manual_temperature_decay=False,
        fixed_temperature_value=0.25,
        threshold_training_steps_for_final_temperature=int(1e5),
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

push_planning_muzero_config = EasyDict(push_planning_muzero_config)
main_config = push_planning_muzero_config

push_planning_muzero_create_config = dict(
    env=dict(
        type='push_lightzero_muzero',
        import_names=['zoo.earth_moving.push_planning_v1.envs.push_planning_v1_muzero_lightzero_env'],
    ),
    env_manager=dict(type='subprocess'),
    policy=dict(
        type='muzero',
        import_names=['lzero.policy.muzero'],
    ),
    collector=dict(
        type='episode_muzero',
        import_names=['lzero.worker.muzero_collector'],
    ),
)
push_planning_muzero_create_config = EasyDict(push_planning_muzero_create_config)
create_config = push_planning_muzero_create_config

if __name__ == '__main__':
    from lzero.entry import train_muzero

    train_muzero([main_config, create_config], seed=0, max_env_step=max_env_step)
