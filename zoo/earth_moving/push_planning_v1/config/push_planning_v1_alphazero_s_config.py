"""AlphaZero training config for push planning with stochastic push dynamics.

Supports the flat blade and the angled shovel (enable_angled_shovel).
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
num_simulations = 400  # per move during collection; evaluation uses min(800, 4 * num_simulations)
update_per_collect = 10
replay_ratio = 0.25
batch_size = 64
entropy_weight = 0.01
max_env_step = int(45e4)
# Use the Python tree. The C++ tree is written for two-player board games: it takes terminal values
# from `winner` only and alternates the sign of the backups. The Python tree backs up the real
# terminal reward and supports 'single_player_mode' (see get_next_actions_batch in ptree_az.py).
mcts_ctree = False
reward_k = 4.0  # path-length penalty coefficient in the terminal reward

# Push environment setup
grid_size = 10  # action space: 4 * grid_size boundary points x 9 push angles (x 7 shovel angles)
max_pushes = 5  # also scales the length penalty, so fixed_grid_optimal_returns depend on it
coverage_threshold = 0.95
push_width = 0.2
stochasticity = True
binary_grid = not stochasticity
multi_initial_grids = True

# Angled shovel: each action also selects the blade angle, flat or {22.5, 45, 67.5} deg to the
# right/left, which makes the action space 7 times larger. Only available with stochastic dynamics.
enable_angled_shovel = True
n_shovel_actions = 7 if enable_angled_shovel else 1
# Added to exp_name so that angled and flat runs are saved in different directories.
angled_tag = '_angled7' if enable_angled_shovel else ''

# Optional inputs for initialization:
# - top_view_image_path: path to .npy (H,W,3)/(H,W) or image file used to build occupancy via PreprocessEnvironment.
# - initial_grid_path: path to a precomputed grid .npy of shape (grid_size, grid_size).
# - multi_initial_grids_path: directory of grid .npy files; one is sampled for each episode.
# If all are None, the env generates a random initial occupancy grid each episode.
top_view_image_path = None
initial_grid_path = None
multi_initial_grids_path = None

script_dir = os.path.dirname(os.path.abspath(__file__))

# Repository package root (the directory that contains clutter/ and algorithms/).
root_dir = script_dir
for _ in range(6):
    root_dir = os.path.dirname(root_dir)


# fixed_eval_grids_path: held-out grids for per-grid evaluation tracking (directory of .npy files).
# fixed_grid_optimal_returns maps grid filename stems to their optimal episode return; use None for
# grids whose optimum is unknown (regret is then not computed for them).
if stochasticity:
    stoch_grids_dir = os.path.join(root_dir, "clutter", "alphazero", "data", "stochastic")
    fixed_eval_grids_path = os.path.join(stoch_grids_dir, "eval_grids_10gs")
    # fixed_grid_optimal_returns = {'edge_1_rect': 2.412, 'mid_1_rect': 1.916} #k=4.0 mp=3
    # Optimal returns of the flat blade for reward_k=4, max_pushes=5. The angled shovel can exceed them.
    fixed_grid_optimal_returns = {'edge_1_rect': 2.617, 'mid_1_rect': 2.24} #k=4.0 , mp=5
    if multi_initial_grids:
        # multi_initial_grids_path = os.path.join(stoch_grids_dir, "1_rect_occupancy_grids_gs10")
        # 600 diverse grids from pybullet_diverse_data_creator.py with stochastic=True.
        # The 1-rectangle set is data/stochastic/1_rect_occupancy_grids_gs10.
        multi_initial_grids_path = os.path.join(root_dir, "clutter", "alphazero",
                                                "data", "pybullet_generalized",
                                                "diverse_occupancy_grids_gs10_stochastic")
    else:
        initial_grid_path = os.path.join(stoch_grids_dir, "simple_1_rect.npy")
else:
    det_grids_dir = os.path.join(root_dir, "clutter", "alphazero", "data", "deterministic")
    fixed_eval_grids_path = os.path.join(det_grids_dir, "eval_grids_10gs")
    # Optimal returns for reward_k=4, max_pushes=3.
    fixed_grid_optimal_returns = {'simple_1_rect': 1.892, 'simple_1_rect_45': 2.061}
    # fixed_eval_grids_path = os.path.join(det_grids_dir, "eval_grids")  # gs20
    # fixed_grid_optimal_returns = {'simple_1_rect': 1.586, 'simple_1_rect_45': 1.772}  # gs20
    if multi_initial_grids:
        # multi_initial_grids_path = os.path.join(det_grids_dir, "1_rect_occupancy_grids")
        # multi_initial_grids_path = os.path.join(det_grids_dir, "2_rect_occupancy_grids")  # gs20
        # multi_initial_grids_path = os.path.join(det_grids_dir, "2_rect_occupancy_grids_gs10")
        multi_initial_grids_path = os.path.join(det_grids_dir, "1_rect_occupancy_grids_gs10")
        # multi_initial_grids_path = os.path.join(det_grids_dir, "1_rect_occ_m")  # 10 grids
    else:
        # initial_grid_path = os.path.join(det_grids_dir, "eval_grids", "simple_1_rect.npy")
        initial_grid_path = os.path.join(det_grids_dir, "eval_grids", "simple_1_rect_45.npy")

# ==============================================================
# Main config
# ==============================================================
push_planning_alphazero_config = dict(
    exp_name=f'data_az/push_planning_v1_alphazero_s{stochasticity}_ns{num_simulations}_upc{update_per_collect}_rk{reward_k}_ew{entropy_weight}_finetuneflat_lr0001_vw15_rn01_600grid_diverse_gs10_mp5_prune_absact_obsfix_rewfix_ptree_spmod_qnorm{angled_tag}_seed0',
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
        action_prune=True,  # restrict legal actions to pushes that hit particles
        absolute_actions=True,  # each action index is a fixed push in the world, independent of the shovel position
        enable_angled_shovel=enable_angled_shovel,
        stochasticity=stochasticity,
        binary_grid=binary_grid,
        random_fill_ratio=0.5,
        top_view_image_path=top_view_image_path,
        initial_grid_path=initial_grid_path,
        multi_initial_grids_path=multi_initial_grids_path,
        square_size=500,
        fixed_eval_grids_path=fixed_eval_grids_path,
        fixed_grid_optimal_returns=fixed_grid_optimal_returns,
        # LightZero conventions
        agent_vs_human=False,
        prob_random_agent=0,
        prob_expert_agent=0,
        scale=True,
        alphazero_mcts_ctree=mcts_ctree,
        save_replay_gif=False,
        replay_path_gif='./replay_gif',
        reward_k=reward_k,
    ),
    policy=dict(
        mcts_ctree=mcts_ctree,
        simulation_env_id='push_lightzero',
        simulation_env_config_type='single_player_mode',
        model=dict(
            observation_shape=(5, grid_size, grid_size),
            # Must be equal to the number of actions in the env.
            action_space_size=int((4 * grid_size) * 9 * n_shovel_actions),
            num_res_blocks=4,
            num_channels=128,
            value_head_hidden_channels=[64, 64],
            policy_head_hidden_channels=[128, 128],
        ),
        cuda=True,
        update_per_collect=update_per_collect,
        replay_ratio=replay_ratio,
        batch_size=batch_size,
        optim_type='Adam',
        learning_rate=0.0001,
        value_weight=15.0,  # balances the value loss against the much larger policy loss
        entropy_weight=entropy_weight,
        n_episode=n_episode,
        eval_freq=500,
        # Temperature 1.0 keeps action sampling and policy targets equal to the raw visit counts.
        fixed_temperature_value=1.0,
        # use_minmax_qnorm rescales Q to [0, 1] inside the tree, so that the exploration term of the
        # PUCT score stays comparable to rewards that are larger than 1.
        mcts=dict(num_simulations=num_simulations, root_dirichlet_alpha=0.3, root_noise_weight=0.25, use_minmax_qnorm=True),
        # Sized for the 600-grid set, so that the buffer holds several episodes of every grid.
        other=dict(replay_buffer=dict(replay_buffer_size=int(3e4))),
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
    ),
)

push_planning_alphazero_config = EasyDict(push_planning_alphazero_config)
main_config = push_planning_alphazero_config

push_planning_alphazero_create_config = dict(
    env=dict(
        type='push_lightzero',
        import_names=['zoo.earth_moving.push_planning_v1.envs.push_planning_v1_lightzero_env'],
    ),
    env_manager=dict(type='subprocess'),
    policy=dict(
        type='alphazero',
        import_names=['lzero.policy.alphazero'],
    ),
    collector=dict(
        type='episode_alphazero',
        import_names=['lzero.worker.alphazero_collector'],
    ),
    evaluator=dict(
        type='alphazero',
        import_names=['lzero.worker.alphazero_evaluator'],
    ),
)
push_planning_alphazero_create_config = EasyDict(push_planning_alphazero_create_config)
create_config = push_planning_alphazero_create_config

if __name__ == '__main__':
    from lzero.entry import train_alphazero

    # Checkpoint to start from; None trains from scratch. The policy head of a flat checkpoint is
    # expanded to the angled action space, an angled checkpoint is used as it is.
    # single curriculum = flat diverse from scratch -> tag _finetuneflatscratch_
    # double curriculum = flat diverse fine-tune    -> tag _finetuneflat_
    # warm_start_ckpt = './data_az/push_planning_v1_alphazero_sTrue_ns400_upc10_rk4.0_ew0.01_lr0001_vw15_rn01_600grid_diverse_gs10_mp5_prune_absact_obsfix_rewfix_ptree_spmod_qnorm_seed0/ckpt/ckpt_best.pth.tar'
    warm_start_ckpt = './data_az/push_planning_v1_alphazero_sTrue_ns400_upc10_rk4.0_ew0.01_finetune_lr0001_vw15_rn01_600grid_diverse_gs10_mp5_prune_absact_obsfix_rewfix_ptree_spmod_qnorm_seed0/ckpt/ckpt_best.pth.tar'
    from zoo.earth_moving.push_planning_v1.tools.expand_policy_head_angled import prepare_warm_start
    # prepare_warm_start() checks the ckpt's policy-head size: a flat (360) head is expanded to angled (2520) once, saved next to it
    # as *_expanded_angled7.pth.tar and reused on relaunch; an already-angled ckpt passes through unchanged; None = from scratch.
    model_path = prepare_warm_start(warm_start_ckpt, n_flat=4 * grid_size * 9, n_shovel=n_shovel_actions)
    train_alphazero([main_config, create_config], seed=0, max_env_step=max_env_step, model_path=model_path)
