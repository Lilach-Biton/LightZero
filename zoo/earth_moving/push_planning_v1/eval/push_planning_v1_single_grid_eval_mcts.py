import os
import torch
import numpy as np
import matplotlib.pyplot as plt

# LightZero / DI-engine imports
from ding.config import compile_config
from ding.policy import create_policy
from lzero.model.alphazero_model import AlphaZeroModel

# Your custom environment and configuration
from earth_moving.earth_moving.algorithms.LightZero.zoo.earth_moving.push_planning_v1.config.push_planning_v1_alphazero_config import main_config, create_config
# from envs.push_lightzero_env import PushLightZeroEnv
from ding.utils import ENV_REGISTRY

# def plot_initial_grid(grid_path):
#     """Loads and plots the initial grid numpy array."""
#     print(f"Loading initial grid from: {grid_path}")
#     grid = np.load(grid_path)
    
#     plt.figure(figsize=(6, 6))
#     plt.title("Initial Occupancy Grid")
#     plt.imshow(grid, cmap='viridis', interpolation='nearest')
#     plt.colorbar(label='Occupancy')
#     plt.show(block=False)
#     plt.pause(2) # Pause briefly so you can see it before the episode starts
#     plt.close()
    
#     return grid

def plot_initial_grid(grid_path):
    """Loads and plots the initial grid numpy array."""
    print(f"Loading initial grid from: {grid_path}")
    grid = np.load(grid_path)
    
    plt.figure(figsize=(6, 6))
    plt.title("Initial Occupancy Grid")
    plt.imshow(grid, cmap='viridis', interpolation='nearest')
    plt.colorbar(label='Occupancy')
    
    # Save the plot to a file instead of showing it
    save_path = "initial_grid_output.png"
    plt.savefig(save_path)
    print(f"Saved visualization to: {save_path}")
    plt.close()
    
    return grid

def run_evaluation(grid_path, checkpoint_path=None):
    # 1. Update config to use your specific grid
    main_config.env.initial_grid_path = grid_path
    main_config.env.top_view_image_path = None # Force it to use the grid

    # Override simulations just for this inference run
    main_config.policy.mcts.num_simulations = 20000

    # Crank up the exploration constant (Default is 1.25)
    # Setting this to 5.0 or 10.0 forces the MCTS to heavily prioritize unvisited nodes
    # main_config.policy.mcts.pb_c_init = 10.0
    main_config.policy.mcts.pb_c_init = 0.05
    
    # 2. Plot the grid
    plot_initial_grid(grid_path)

    # 3. Compile the config to inject all missing DI-engine defaults
    # This automatically adds missing flags like 'on_policy' to prevent errors!
    main_config.policy.type = 'alphazero'
    main_config.policy.on_policy = False
    
    cfg = compile_config(
        main_config,
        seed=42,
        env=None,
        auto=True,
        create_cfg=create_config,
        save_cfg=False
    )

    # 4. Initialize the Environment
    # env = PushLightZeroEnv(cfg.env)
    env = ENV_REGISTRY.get('push_lightzero')(cfg.env)
    
    # 5. Initialize the Neural Network Model
    model = AlphaZeroModel(**cfg.policy.model)
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading trained model weights from {checkpoint_path}...")
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict['model'])
    else:
        print("No checkpoint provided. Running MCTS with an untrained network (Random Weights).")

    # 6. Initialize the Policy using the safe create_policy registry
    cfg.policy.create_cfg = create_config 
    cfg.policy.full_cfg = cfg
    
    policy = create_policy(cfg.policy, model=model, enable_field=['eval']).eval_mode

    # 7. Start the Inference Loop
    obs = env.reset()
    done = False
    step = 0
    total_reward = 0.0

    # --- PRINT CONFIGURATION CHECKS ---
    print("\n--- MCTS Configuration ---")
    print(f"Algorithm Type: {cfg.policy.type}")
    print(f"Simulations per Step: {cfg.policy.mcts.num_simulations}")
    
    print("\n--- Full Compiled Dictionary ---")
    import pprint
    pprint.pprint(cfg)
    # ----------------------------------
    print("\n--- Starting Episode ---")
    env.render(mode='state_realtime_mode') 
    # env.render(mode='image_realtime_mode') 

    while not done:
        # Pass the observation into the batched evaluator dictionary format
        eval_obs = {0: obs}
        
        # Run 50 MCTS simulations
        policy_output = policy.forward(eval_obs)

        # Extract the chosen action
        action = policy_output[0]['action']
        # Extract MCTS visit distribution for debugging
        mcts_probs = policy_output[0].get('probs')
        
        # --- DEBUG: PEEK INSIDE THE MCTS TREE ---
        if mcts_probs is not None:
            # FORCE IT TO BE A NUMPY ARRAY FIRST
            mcts_probs = np.array(mcts_probs)
            
            # Find every single action that the tree decided to explore
            visited_actions = np.where(mcts_probs > 0)[0]
            
            # Sort them from most visited to least visited
            sorted_visited = visited_actions[np.argsort(mcts_probs[visited_actions])[::-1]]
            
            print(f"\n--- MCTS Tree Root Node (Step {step + 1}) ---")
            print(f"Total branches explored: {len(sorted_visited)} / {len(mcts_probs)}")
            
            # Print the top 10 most explored branches
            for a in sorted_visited[:10]:
                visit_count = mcts_probs[a] * cfg.policy.mcts.num_simulations
                print(f" |-- Branch (Action {a:03d}) : traversed ~{visit_count:.0f} times")
            
            if len(sorted_visited) > 10:
                print(f" |-- ... and {len(sorted_visited) - 10} other branches.")
        # ----------------------------------------
        
        # Extract the chosen action
        # action = policy_output[0]['action']
        
        # Execute the action in the environment
        timestep = env.step(action)
        
        obs = timestep.obs
        reward = timestep.reward.item()
        done = timestep.done
        total_reward += reward
        step += 1
        
        print(f"\nStep {step} Executed: Action={action}, Reward={reward:.4f}")
        
        # Render the state and the physical drawing
        env.render(mode='state_realtime_mode')
        # env.render(mode='image_realtime_mode')

    print("\n--- Episode Finished ---")
    print(f"Total Steps: {step}")
    print(f"Total Reward (Return): {total_reward:.4f}")
    
    env.close()

if __name__ == "__main__":
    # Pointing to the file you successfully loaded in your error log
    dummy_grid_path = "clutter/alphazero/data/simple_1_rect.npy"
    trained_checkpoint = None 
    
    run_evaluation(grid_path=dummy_grid_path, checkpoint_path=trained_checkpoint)