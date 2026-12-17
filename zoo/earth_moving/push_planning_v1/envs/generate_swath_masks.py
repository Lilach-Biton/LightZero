"""Precompute the spatial action-encoding table for MuZero's 'spatial' encoding.

For every action (absolute boundary point b, theta) it rasterizes the push swath
(the push_width-wide rectangle along the ray from boundary_points[b] across the
domain) onto the occupancy grid, giving a (num_actions, grid_size, grid_size)
lookup table saved as .npy. The dynamics network then sees each action as WHERE
it acts on the grid (Go-style move plane) instead of an arbitrary index.

Requires env cfg absolute_actions=True (action index -> fixed world push);
geometry is delegated to PushEnvironment methods so masks match apply_push.

Action index convention (must match PushEnvironment.action_space with absolute
delta_s_options = range(4*grid_size)):  a = b * n_theta + theta_idx
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

# .../earth_moving (inner, contains `clutter`) is parents[6] of this file:
# envs -> push_planning_v1 -> earth_moving(zoo) -> zoo -> LightZero -> algorithms -> earth_moving
repo_root = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(repo_root))
from clutter.mcts_vanilla_v1.push_environment_v1_upd import PushEnvironment  # noqa: E402


def default_boundary_points(grid_size: int) -> list:
    # MUST match _default_boundary_points in push_planning_v1_lightzero_env.py.
    return (
        [(0, y) for y in np.linspace(0, 1, grid_size, endpoint=False)]
        + [(x, 1) for x in np.linspace(0, 1, grid_size, endpoint=False)]
        + [(1, y) for y in np.linspace(1, 0, grid_size, endpoint=False)]
        + [(x, 0) for x in np.linspace(1, 0, grid_size, endpoint=False)]
    )


def rasterize_swath(start: np.ndarray, direction: np.ndarray, length: float,
                    push_width: float, grid_size: int) -> np.ndarray:
    """Rasterize the push rectangle (normalized [0,1]^2 coords) as a DIRECTIONAL ramp.

    Cell value decays 1.0 -> 0.1 from the push start to the swath end. A plain binary
    mask would be ambiguous: two pushes from opposite edges can cover the exact same
    stripe with opposite push directions; the ramp's gradient disambiguates them.
    """
    mask = np.zeros((grid_size, grid_size), dtype=np.float32)
    if length <= 0:
        return mask
    normal = np.array([-direction[1], direction[0]])
    n_t = max(200, grid_size * 30)
    n_s = 11
    for t in np.linspace(0.0, length, n_t):
        value = 1.0 - 0.9 * (t / length)
        center = start + direction * t
        for s in np.linspace(-push_width / 2.0, push_width / 2.0, n_s):
            x, y = center + normal * s
            if x < 0.0 or x > 1.0 or y < 0.0 or y > 1.0:
                continue
            # Same convention as PushEnvironment._world_to_grid: mask[i=x-cell, j=y-cell].
            i = min(int(x * grid_size), grid_size - 1)
            j = min(int(y * grid_size), grid_size - 1)
            mask[i, j] = max(mask[i, j], value)
    return mask


def build_swath_mask_table(grid_size: int, push_width: float, n_theta: int = 9) -> np.ndarray:
    boundary_points = default_boundary_points(grid_size)
    theta_options = np.linspace(0, np.pi, n_theta)
    num_actions = len(boundary_points) * n_theta
    table = np.zeros((num_actions, grid_size, grid_size), dtype=np.float32)

    for b, point in enumerate(boundary_points):
        start = np.array(point, dtype=np.float64)
        for t_idx, theta in enumerate(theta_options):
            # These PushEnvironment methods use no instance state -> call unbound.
            alpha = PushEnvironment.transform_theta_to_absolute(None, theta, start)
            direction = np.array([np.cos(alpha), np.sin(alpha)])
            t_max = PushEnvironment._compute_ray_box_intersection(None, start, direction)
            table[b * n_theta + t_idx] = rasterize_swath(
                start, direction, t_max, push_width, grid_size
            )
    return table


def save_montage(table: np.ndarray, path: Path, n: int = 36) -> None:
    import matplotlib.pyplot as plt
    idxs = np.linspace(0, len(table) - 1, n, dtype=int)
    rows = cols = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2 * rows))
    for ax, a in zip(axes.flat, idxs):
        # Transpose + origin='lower' so x is horizontal, matching draw_grid_environment.
        ax.imshow(table[a].T, origin='lower', cmap='gray')
        ax.set_title(f'a={a}', fontsize=7)
        ax.axis('off')
    for ax in axes.flat[len(idxs):]:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    grid_size = 10
    push_width = 0.2  # must match the config's push_width
    n_theta = 9

    table = build_swath_mask_table(grid_size, push_width, n_theta)

    out_dir = Path(__file__).resolve().parents[1] / 'config'
    out_path = out_dir / f'swath_masks_gs{grid_size}.npy'
    np.save(out_path, table)
    save_montage(table, out_dir / f'swath_masks_gs{grid_size}_vis.png')

    cells = (table > 0).reshape(len(table), -1).sum(axis=1)
    print(f'Saved {out_path}  shape={table.shape}')
    print(f'Cells per swath: min={cells.min():.0f} mean={cells.mean():.1f} max={cells.max():.0f} '
          f'(empty masks: {(cells == 0).sum()})')


if __name__ == '__main__':
    main()
