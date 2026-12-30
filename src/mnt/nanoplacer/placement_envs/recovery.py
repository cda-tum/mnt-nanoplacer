"""Policy-guided beam search for runs that exhausted their PPO budget without a layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from mnt.nanoplacer.placement_envs.utils import map_to_multidiscrete
from mnt.pyfiction import verification

if TYPE_CHECKING:
    from collections.abc import Callable

    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

    from mnt.nanoplacer.placement_envs.nano_placement_env import NanoPlacementEnv

_BEAM_WIDTH = 48
_BRANCHES = 8


def _candidates(
    env: NanoPlacementEnv, choices: np.ndarray, logits: np.ndarray, rng: np.random.Generator, compact: bool
) -> list[tuple[int, float]]:
    """Propose legal placements and their log likelihood relative to a uniform policy."""
    # Mask each branch separately. A temperature of two softens overconfident predictions.
    legal = logits[choices] / 2
    log_ratio = legal - np.logaddexp.reduce(legal) + np.log(len(choices))
    # Mix in uniform exploration so even an overconfident policy can escape a blocked route.
    prior = np.logaddexp(log_ratio, 0) - np.log(2)
    if len(choices) <= _BRANCHES:
        selected = np.argsort(-prior)
    else:
        # Gumbel top-k samples without replacement. Bias half the proposals toward short routes.
        scores = prior + rng.gumbel(size=len(choices))
        x, y = choices % env.layout_width, choices // env.layout_width
        inputs = env._preceding_nodes[env.current_node]
        distance = np.zeros_like(choices)
        if env.clocking_scheme == "2DDWave" or (compact and not inputs):
            distance = x + y
        else:
            for node in inputs:
                tile = env.layout.get_tile(env.node_dict[node])
                distance += np.abs(x - tile.x) + np.abs(y - tile.y)
        nearby = np.argpartition(distance - scores, _BRANCHES // 2)[: _BRANCHES // 2]
        scores[nearby] = -np.inf
        explore = np.argpartition(-scores, _BRANCHES // 2)[: _BRANCHES // 2]
        selected = np.concatenate((nearby, explore))
    return [(int(choices[i]), float(prior[i])) for i in selected]


def _beam(
    env: NanoPlacementEnv,
    policy: MaskableActorCriticPolicy,
    rng: np.random.Generator,
    width_limit: int,
    budget: int,
    progress: Callable[[int], bool] | None,
) -> list[int] | None:
    """Search one grid. Only the winning actions are replayed through the trainer."""
    width, height = env.layout_width, env.layout_height
    compact = env.clocking_scheme == "2DDWave" or width * height < 8 * len(env.actions)
    # On sparse grids, long wires would otherwise drown out the policy and crowd out alternate routes.
    tile_cost = 0.125 if compact else 0.005
    # Limit concurrent copies on large grids and leave room to reach the output layer.
    beam_width = max(
        1,
        min(width_limit, 1_000_000 // (width * height), (budget - env.search_steps) // (_BRANCHES * len(env.actions))),
    )
    mask = env.action_masks()
    if not env.placement_possible:
        return None
    states = [(env, [], np.flatnonzero(mask), 0.0)]
    for index in range(len(env.actions)):
        # Even a width-one beam can exhaust a short budget on the first few gates.
        # Reserve at least one attempt for every gate still to come.
        limit = budget - (len(env.actions) - index - 1)
        # The observation is the node index. All branches at this depth share one forward pass.
        with torch.inference_mode():
            observation = torch.tensor([index], device=policy.device)
            logits = policy.get_distribution(observation).distribution.logits[0].cpu().numpy()
        following = []
        for parent, path, choices, likelihood in states:
            if compact:
                max_x = max((t % width for t in path), default=0)
                max_y = max((t // width for t in path), default=0)
            for action, prior in _candidates(parent, choices, logits, rng, compact):
                if env.search_steps >= limit:
                    break
                if progress and env.search_steps % 128 == 0 and not progress(env.search_steps):
                    return []  # Explicit cancellation. An exhausted beam returns None and may restart.
                env.search_steps += 1
                x, y = map_to_multidiscrete(action, width)
                child = parent._branch()
                if not child._place_node(x, y, len(choices)):
                    continue
                if child.current_node == len(env.actions):
                    if verification.equivalence_checking(child.layout, child.network).name in {"STRONG", "WEAK"}:
                        return [*path, action]
                    continue
                # Discount older decisions to keep a confident early move from dominating the beam.
                used = int(child.occupied_tiles.sum())
                path_likelihood = 0.75 * likelihood + prior
                score = tile_cost * used + rng.random() * 6 - path_likelihood
                if compact:
                    score += 0.5 * (max(x, max_x) + max(y, max_y))
                following.append((score, child, [*path, action], path_likelihood))
        states = []
        for _, child, path, likelihood in sorted(following, key=lambda entry: entry[0]):
            mask = child.action_masks()
            if child.placement_possible:
                states.append((child, path, np.flatnonzero(mask), likelihood))
                if len(states) == beam_width:
                    break
        if not states:
            break
    return None


def recover_layout(
    env: NanoPlacementEnv,
    policy: MaskableActorCriticPolicy,
    seed: int | None,
    budget: int,
    progress: Callable[[int], bool] | None = None,
) -> None:
    """Retry a failed run without adding search work to its PPO rewards or checkpoint."""
    if env.verified_solution or not env.actions or env.layout_width * env.layout_height < len(env.actions):
        return
    rng = np.random.default_rng(seed)
    policy.set_training_mode(False)
    # Try a narrow beam from each starting region before investing in wider searches.
    regions = 2 if env.clocking_scheme == "2DDWave" else 1
    restarts = 0
    while budget - env.search_steps >= len(env.actions):
        env._reset_placement()
        previous = env.search_steps
        width_limit = _BEAM_WIDTH // 2 if restarts < regions else _BEAM_WIDTH
        path = _beam(env, policy, rng, width_limit, budget, progress)
        restarts += 1
        if path == [] or (progress and not progress(env.search_steps)):
            return
        if path:
            for action in path:
                if not env.action_masks()[action] or not env.placement_possible:
                    msg = "Recovered placement could not be replayed"
                    raise RuntimeError(msg)
                env.step(action)
            return
        if previous == env.search_steps:
            return
        if env.clocking_scheme == "2DDWave":
            env._wave_start = 4 if env._wave_start == 8 else 8
