"""
Expand a FLAT-shovel AlphaZero checkpoint (policy head = 360 actions at gs10) into an
ANGLED-shovel checkpoint (2520 = 360 x 7 actions) so angled training can warm-start from it.

Angled action index = base_index * n_shovel + shovel_idx  (shovel is the innermost index,
see push_environment_v1_upd.legal_actions_prune). So output row r of the angled head maps to
flat row r // n_shovel  ->  torch.repeat_interleave(n_shovel, dim=0) on the last policy layer.

Effect at load time: every blade of a push gets the SAME logit as the flat push, so the
softmax gives each blade p_flat / n_shovel and the per-push total equals the flat prior
exactly. The angled agent therefore starts as "the flat expert with a uniformly random blade";
the per-index policy targets differ by blade, so the copies separate during training.
Everything else (torso, value head) is copied unchanged. The optimizer entry is kept (the
learner's load_state_dict requires it) with the same param_groups/lr, but its Adam moments
are cleared (they have the old 360 shape), so Adam starts fresh.

Normally called from the training config via ``prepare_warm_start`` (automatic). Manual use,
from the LightZero root:
    python3 zoo/earth_moving/push_planning_v1/tools/expand_policy_head_angled.py \
        --src data_az/<flat run>/ckpt/ckpt_best.pth.tar
"""
import argparse
import os

import torch

_HEAD_KEY = 'fc_policy_head'


def _policy_head_size(ckpt):
    """Output size of the policy head stored in a checkpoint (the last fc_policy_head bias)."""
    sizes = [v.shape[0] for top_v in ckpt.values() if isinstance(top_v, dict)
             for k, v in top_v.items()
             if torch.is_tensor(v) and _HEAD_KEY in k and k.endswith('bias')]
    if not sizes:
        raise ValueError(f'no {_HEAD_KEY} bias found in checkpoint (keys: {list(ckpt.keys())})')
    return sizes[-1]


def _expand_state_dict(sd, n_flat, n_shovel):
    changed = []
    out = {}
    for k, v in sd.items():
        if torch.is_tensor(v) and _HEAD_KEY in k and v.dim() >= 1 and v.shape[0] == n_flat:
            out[k] = v.repeat_interleave(n_shovel, dim=0).clone()
            changed.append((k, tuple(v.shape), tuple(out[k].shape)))
        else:
            out[k] = v
    return out, changed


def expand_ckpt(src, dst, n_flat=360, n_shovel=7):
    """Write an angled (n_flat * n_shovel) copy of the flat checkpoint ``src`` to ``dst``."""
    ckpt = torch.load(src, map_location='cpu')

    new_ckpt = {}
    all_changed = []
    for top_k, top_v in ckpt.items():
        if top_k.startswith('optimizer'):
            # The learner's load_state_dict requires this key, but the Adam moments of the
            # policy layer have the old n_flat shape. Keep param_groups (same params, same lr),
            # clear the per-param state -> Adam re-initialises its moments on the first step.
            new_ckpt[top_k] = {'state': {}, 'param_groups': top_v['param_groups']}
            print(f'[expand] {top_k}: kept param_groups, cleared Adam state (fresh moments)')
            continue
        if isinstance(top_v, dict) and any(torch.is_tensor(t) for t in top_v.values()):
            new_v, changed = _expand_state_dict(top_v, n_flat, n_shovel)
            new_ckpt[top_k] = new_v
            all_changed += [(top_k,) + c for c in changed]
        else:
            new_ckpt[top_k] = top_v

    for c in all_changed:
        print(f'[expand] {c[0]}.{c[1]}: {c[2]} -> {c[3]}')
    # Exactly the last policy Linear (weight + bias) per model copy must change.
    assert len(all_changed) > 0 and len(all_changed) % 2 == 0, \
        f'expected weight+bias of the last policy layer, got {all_changed}'

    # Sanity: every one of the n_shovel copies equals the original flat row.
    for top_k, k, _, _ in all_changed:
        old, new = ckpt[top_k][k], new_ckpt[top_k][k]
        grouped = new.view(n_flat, n_shovel, *old.shape[1:])
        assert torch.equal(grouped, old.unsqueeze(1).expand_as(grouped)), f'copy mismatch in {k}'

    torch.save(new_ckpt, dst)
    print(f'[expand] saved {dst}')
    return dst


def prepare_warm_start(model_path, n_flat, n_shovel):
    """
    Return the checkpoint path to pass to ``train_alphazero(model_path=...)``.
    - None                         -> None (train from scratch)
    - head already n_flat*n_shovel -> model_path unchanged (e.g. an angled ckpt, or flat->flat)
    - head n_flat, n_shovel > 1    -> expanded copy next to it (``*_expanded_angled{n}.pth.tar``),
                                      built once and reused on later launches
    """
    if model_path is None:
        return None
    n_target = n_flat * n_shovel
    head = _policy_head_size(torch.load(model_path, map_location='cpu'))
    if head == n_target:
        print(f'[warm start] {model_path} (policy head {head}, no expansion needed)')
        return model_path
    if head != n_flat:
        raise ValueError(f'policy head {head} matches neither flat {n_flat} nor target {n_target}')

    root, _ = os.path.splitext(model_path)
    if root.endswith('.pth'):
        root = root[:-len('.pth')]
    dst = f'{root}_expanded_angled{n_shovel}.pth.tar'
    if os.path.exists(dst) and 'optimizer' in torch.load(dst, map_location='cpu'):
        print(f'[warm start] reusing {dst}')
    else:
        print(f'[warm start] expanding flat ckpt {model_path} ({n_flat} -> {n_target} actions)')
        expand_ckpt(model_path, dst, n_flat=n_flat, n_shovel=n_shovel)
    return dst


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True, help='flat ckpt (.pth.tar)')
    p.add_argument('--n_flat', type=int, default=360, help='flat action count (4*gs*9; 360 at gs10)')
    p.add_argument('--n_shovel', type=int, default=7)
    args = p.parse_args()
    prepare_warm_start(args.src, args.n_flat, args.n_shovel)


if __name__ == '__main__':
    main()
