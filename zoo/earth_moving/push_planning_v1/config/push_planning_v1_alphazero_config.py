from easydict import EasyDict

# ==============================================================
# Most frequently changed parameters
# ==============================================================
# collector_env_num = 8
collector_env_num = 4
# n_episode = 8
n_episode = 32
# evaluator_env_num = 4
evaluator_env_num = 1
# num_simulations = 50
num_simulations = 200
# num_simulations = 100
# update_per_collect = 50
update_per_collect = 10
batch_size = 256
max_env_step = int(3e5)
mcts_ctree = True

# Push environment setup (mirrors scratchpad_pybullet_v1.ipynb defaults)
# grid_size = 16
grid_size = 20
max_pushes = 3
coverage_threshold = 0.95
push_width = 0.25

# Optional inputs for initialization:
# - top_view_image_path: path to .npy (H,W,3)/(H,W) or image file used to build occupancy via PreprocessEnvironment.
# - initial_grid_path: path to a precomputed grid .npy of shape (grid_size, grid_size).
# If both are None, the env generates a random initial occupancy grid each episode.
top_view_image_path = None
# Relative to the LightZero root (where you run the training script).
initial_grid_path = "clutter/alphazero/data/simple_1_rect.npy"

# ==============================================================
# Main config
# ==============================================================
push_planning_alphazero_config = dict(
    exp_name=f'data_az/push_planning_v1_alphazero_ns{num_simulations}_upc{update_per_collect}_seed0',
    env=dict(
        battle_mode='single_player_mode',
        bot_action_type='none',
        channel_last=False,
        collector_env_num=collector_env_num,
        evaluator_env_num=evaluator_env_num,
        n_evaluator_episode=evaluator_env_num,
        manager=dict(shared_memory=False),
        # Environment-specific parameters
        grid_size=grid_size,
        push_width=push_width,
        initial_pos=0,
        max_pushes=max_pushes,
        coverage_thresh=coverage_threshold,
        stochasticity=True,
        binary_grid=False,
        random_fill_ratio=0.5,
        top_view_image_path=top_view_image_path,
        initial_grid_path=initial_grid_path,
        square_size=500,
        # LightZero conventions
        agent_vs_human=False,
        prob_random_agent=0,
        prob_expert_agent=0,
        scale=True,
        alphazero_mcts_ctree=mcts_ctree,
        save_replay_gif=False,
        replay_path_gif='./replay_gif',
    ),
    policy=dict(
        mcts_ctree=mcts_ctree,
        simulation_env_id='push_lightzero',
        simulation_env_config_type='single_player_mode',
        model=dict(
            observation_shape=(3, grid_size, grid_size),
            action_space_size=int((2 * grid_size) * 9),
            num_res_blocks=2,
            num_channels=32,
            value_head_hidden_channels=[32],
            policy_head_hidden_channels=[32],
        ),
        cuda=True,
        update_per_collect=update_per_collect,
        batch_size=batch_size,
        optim_type='Adam',
        piecewise_decay_lr_scheduler=False,
        learning_rate=0.001,
        grad_clip_value=1.0,
        value_weight=1.0,
        entropy_weight=0.0,
        n_episode=n_episode,
        eval_freq=int(5e3),
        mcts=dict(num_simulations=num_simulations),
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

    train_alphazero([main_config, create_config], seed=0, max_env_step=max_env_step)
