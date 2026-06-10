from easydict import EasyDict
import os

# ==============================================================
# Most frequently changed parameters
# ==============================================================
# collector_env_num = 16
collector_env_num = 8
# collector_env_num = 4
# n_episode = 8
# n_episode = 16
n_episode = 50
# n_episode = 64
# n_episode = 128
evaluator_env_num = 10
# evaluator_env_num = 1
n_evaluator_episode = 50  # H2: more eval episodes to reduce measurement noise
# num_simulations = 50
num_simulations = 200
# num_simulations = 400
# num_simulations = 100
# update_per_collect = 50
# update_per_collect = 5
# update_per_collect = 30
update_per_collect = 10
# update_per_collect = 200
# update_per_collect = None
replay_ratio = 0.25
# replay_ratio = 1.0
# batch_size = 256
batch_size = 64
# batch_size = 512
entropy_weight = 0.01
# entropy_weight = 0.0
max_env_step = int(3e5)
mcts_ctree = True
reward_k = 2.0

# Push environment setup (mirrors scratchpad_pybullet_v1.ipynb defaults)
# grid_size = 16
grid_size = 20
max_pushes = 3
coverage_threshold = 0.95
push_width = 0.25
stochasticity = False
# stochasticity = True
binary_grid = not stochasticity
multi_initial_grids = True

# Optional inputs for initialization:
# - top_view_image_path: path to .npy (H,W,3)/(H,W) or image file used to build occupancy via PreprocessEnvironment.
# - initial_grid_path: path to a precomputed grid .npy of shape (grid_size, grid_size).
# If both are None, the env generates a random initial occupancy grid each episode.
top_view_image_path = None
initial_grid_path = None
multi_initial_grids_path = None

# Relative to the LightZero root (where you run the training script).
script_dir = os.path.dirname(os.path.abspath(__file__))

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
    # Fixed held-out grids for deterministic evaluation diagnostics.
    # Set fixed_eval_grids_path to a directory of .npy grid files to enable per-grid tracking.
    # fixed_grid_optimal_returns maps grid filename stems to their known optimal episode return;
    # leave as None for grids whose optimal is unknown (regret won't be computed for those).
    fixed_eval_grids_path = os.path.join(det_grids_dir, "eval_grids")
    fixed_grid_optimal_returns = {'simple_1_rect': 1.586, 'simple_1_rect_45': 1.772}
    if multi_initial_grids:
        multi_initial_grids_path = os.path.join(det_grids_dir, "1_rect_occupancy_grids")
        # multi_initial_grids_path = os.path.join(det_grids_dir, "1_rect_occ_m")  # 10 grids
    else:
        # initial_grid_path = os.path.join(det_grids_dir, "eval_grids", "simple_1_rect.npy")
        initial_grid_path = os.path.join(det_grids_dir, "eval_grids", "simple_1_rect_45.npy")

# ==============================================================
# Main config
# ==============================================================
push_planning_alphazero_config = dict(
    exp_name=f'data_az/push_planning_v1_alphazero_s{stochasticity}_ns{num_simulations}_upc{update_per_collect}_ew{entropy_weight}_lr00003_rn01_100grid_seed0',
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
            action_space_size=int((4 * grid_size) * 9),
            num_res_blocks=4,
            num_channels=128,
            # value_head_hidden_channels=[64],
            # policy_head_hidden_channels=[64],
            value_head_hidden_channels=[64, 64],
            policy_head_hidden_channels=[128, 128],
            # num_res_blocks=8,
            # num_channels=256,
            # value_head_hidden_channels=[256, 256],
            # policy_head_hidden_channels=[256, 256],
        ),
        cuda=True,
        update_per_collect=update_per_collect,
        replay_ratio=replay_ratio,
        batch_size=batch_size,
        optim_type='Adam',
        # piecewise_decay_lr_scheduler=False,
        learning_rate=0.00003,
        # learning_rate=0.0001,
        # grad_clip_value=1.0,
        value_weight=5.0,  # H3: fix value head starvation (was 1.0)
        entropy_weight=entropy_weight,
        # entropy_weight=0.05,
        n_episode=n_episode,
        # eval_freq=int(5e3),
        eval_freq=500,
        mcts=dict(num_simulations=num_simulations, root_dirichlet_alpha=0.3, root_noise_weight=0.1),
        # other=dict(replay_buffer=dict(replay_buffer_size=int(1e4))),
        # other=dict(replay_buffer=dict(replay_buffer_size=int(2000))),  # 10 grids
        other=dict(replay_buffer=dict(replay_buffer_size=int(5000))),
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

    # train_alphazero([main_config, create_config], seed=0, max_env_step=max_env_step,
    #                 model_path='./data_az/push_planning_v1_alphazero_ns200_upc3_seed0/ckpt/ckpt_best.pth.tar')
    train_alphazero([main_config, create_config], seed=0, max_env_step=max_env_step)
