import matplotlib
matplotlib.use('Agg')   # Must be the very first matplotlib call — makes all figure
                        # rendering go to memory (no display server needed).
                        # Safe on headless servers and remote machines with X-forwarding.

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from ding.config import compile_config
from ding.policy import create_policy
from lzero.model.alphazero_model import AlphaZeroModel

from zoo.earth_moving.push_planning_v1.config.push_planning_v1_alphazero_config import main_config, create_config
from ding.utils import ENV_REGISTRY


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save_png(frame: np.ndarray, path: Path) -> None:
    """Save a uint8 RGB (H×W×3) array to PNG — no plt.show(), no display."""
    from PIL import Image
    Image.fromarray(frame).save(str(path))


def save_gif(frames: list, path: Path, duration_ms: int = 700) -> None:
    """Save a list of uint8 RGB arrays as an animated GIF."""
    from PIL import Image
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(
        str(path),
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"Saved GIF ({len(imgs)} frames, {duration_ms} ms/frame): {path}")


def plot_initial_grid(grid_path: str) -> np.ndarray:
    """Load and save a visualization of the initial grid (no display)."""
    print(f"Loading initial grid from: {grid_path}")
    grid = np.load(grid_path)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_title("Initial Occupancy Grid")
    im = ax.imshow(grid, cmap='viridis', interpolation='nearest')
    fig.colorbar(im, ax=ax, label='Occupancy')
    save_path = "initial_grid_output.png"
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved initial grid visualization: {save_path}")
    return grid


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(grid_path: str, checkpoint_path: str = None):
    # 1. Pin the grid in the config
    main_config.env.initial_grid_path = grid_path
    main_config.env.top_view_image_path = None
    main_config.env.multi_initial_grids_path = None

    # 2. Save initial grid PNG
    plot_initial_grid(grid_path)

    # 3. Compile config (injects all DI-Engine defaults)
    main_config.policy.type = 'alphazero'
    main_config.policy.on_policy = False
    cfg = compile_config(
        main_config, seed=42, env=None, auto=True,
        create_cfg=create_config, save_cfg=False,
    )

    # 4. Environment
    env = ENV_REGISTRY.get('push_lightzero')(cfg.env)

    # 5. Model + checkpoint
    model = AlphaZeroModel(**cfg.policy.model)
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict['model'])
    else:
        print("No checkpoint — running with untrained (random) weights.")

    # 6. Policy
    cfg.policy.create_cfg = create_config
    cfg.policy.full_cfg = cfg
    policy = create_policy(cfg.policy, model=model, enable_field=['eval']).eval_mode

    # 7. Output directory
    ckpt_tag = Path(checkpoint_path).parent.parent.name if checkpoint_path else 'no_ckpt'
    out_dir = Path('render_output') / ckpt_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving frames to: {out_dir}")

    # ── Episode loop ──────────────────────────────────────────────────────────
    obs = env.reset()
    done = False
    step = 0
    total_reward = 0.0
    gif_frames: list = []
    completed_pushes: list = []  # (start_point, direction) for each executed push

    print(f"\n--- MCTS: {cfg.policy.mcts.num_simulations} simulations/step ---")
    env.render(mode='state_realtime_mode')

    # Frame 0: initial state before any push
    grid0 = env.push_env.current_state['grid_mask'].copy()
    cov0  = env.push_env.compute_coverage(grid0)
    f0 = env.push_env.render_frame_to_array(grid0, title='Initial State', coverage=cov0)
    gif_frames.append(f0)
    _save_png(f0, out_dir / 'step_00_initial.png')

    while not done:
        # ── Policy forward ───────────────────────────────────────────────────
        policy_output = policy.forward({0: obs})
        action = policy_output[0]['action']
        mcts_probs = policy_output[0].get('probs')

        # MCTS visit-count debug
        if mcts_probs is not None:
            mcts_probs = np.array(mcts_probs)
            visited = np.where(mcts_probs > 0)[0]
            sorted_v = visited[np.argsort(mcts_probs[visited])[::-1]]
            print(f"\n--- MCTS Root (Step {step + 1}) ---")
            print(f"Branches explored: {len(sorted_v)} / {len(mcts_probs)}")
            for a in sorted_v[:10]:
                print(f" |-- Action {a:03d}: ~{mcts_probs[a] * cfg.policy.mcts.num_simulations:.0f} visits")
            if len(sorted_v) > 10:
                print(f" |-- ... and {len(sorted_v) - 10} more.")

        # ── Compute push geometry BEFORE stepping ────────────────────────────
        s_idx_now  = env.push_env.current_state['s_idx']
        # _decode_action returns (delta_s, theta, shovel) for both the 2-tuple (flat) and
        # 3-tuple (enable_angled_shovel) action spaces; carry shovel so render draws the blade.
        delta_s, theta, shovel = env.push_env._decode_action(action)
        sp, _, alpha   = env.push_env.transform_push_to_normed_world(s_idx_now, delta_s, theta)
        direction      = np.array([np.cos(alpha), np.sin(alpha)])
        push_geom      = (sp, direction, shovel)

        grid_before = env.push_env.current_state['grid_mask'].copy()
        cov_before  = env.push_env.compute_coverage(grid_before)

        # "Before" frame: grid + current push overlay (orange) + past pushes (blue)
        f_before = env.push_env.render_frame_to_array(
            grid_before,
            current_push=push_geom,
            pushes=completed_pushes,
            title=f'Push {step + 1}: About to Execute',
            coverage=cov_before,
        )
        gif_frames.append(f_before)
        _save_png(f_before, out_dir / f'step_{step + 1:02d}_before.png')

        # ── Execute push ─────────────────────────────────────────────────────
        timestep = env.step(action)
        obs    = timestep.obs
        reward = float(timestep.reward)
        done   = timestep.done
        total_reward += reward
        step += 1

        print(f"\nStep {step}: action={action}  delta_s={delta_s:.3f}  "
              f"theta={theta:.3f}  reward={reward:.4f}")
        env.render(mode='state_realtime_mode')

        # "After" frame: grid after push, all executed pushes shown in blue
        completed_pushes.append(push_geom)
        grid_after = env.push_env.current_state['grid_mask'].copy()
        cov_after  = env.push_env.compute_coverage(grid_after)

        f_after = env.push_env.render_frame_to_array(
            grid_after,
            pushes=completed_pushes,
            title=f'Push {step}: Done  reward={reward:.3f}',
            coverage=cov_after,
        )
        gif_frames.append(f_after)
        _save_png(f_after, out_dir / f'step_{step:02d}_after.png')

    print(f"\n--- Episode Finished ---")
    print(f"Total steps:  {step}")
    print(f"Total reward: {total_reward:.4f}")

    # Save animated GIF: initial → (before → after) × num_pushes
    save_gif(gif_frames, out_dir / 'episode.gif', duration_ms=700)
    env.close()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = script_dir
    for _ in range(6):
        root_dir = os.path.dirname(root_dir)

    grid_path = os.path.join(
        # root_dir, "clutter", "alphazero", "data", "deterministic", "eval_grids", "simple_1_rect.npy"
        # root_dir, "clutter", "alphazero", "data", "deterministic", "eval_grids", "simple_1_rect_45.npy"
        root_dir, "clutter", "alphazero", "data", "deterministic", "1_rect_occupancy_grids", "occ_0000.npy"
    )


    print(f"Grid: {grid_path}")

    # trained_checkpoint = './data_az/push_planning_v1_alphazero_sFalse_ns200_upc10_ew0.01_lr00003_rn01_100grid_seed0/ckpt/ckpt_best.pth.tar'
    # trained_checkpoint = './data_az/push_planning_v1_alphazero_sFalse_ns200_upc10_ew0.01_lr00003_rn01_100grid_seed0_260610_192613/ckpt/ckpt_best.pth.tar'
    # trained_checkpoint = './data_az/push_planning_v1_alphazero_sFalse_ns200_upc10_ew0.01_lr0001_rn01_100grid_seed0/ckpt/ckpt_best.pth.tar'
    trained_checkpoint = './data_az/push_planning_v1_alphazero_sFalse_ns200_upc10_ew0.01_lr0001_rn01_100grid_seed0_260610_154353/ckpt/ckpt_best.pth.tar'
    
    run_evaluation(grid_path=grid_path, checkpoint_path=trained_checkpoint)