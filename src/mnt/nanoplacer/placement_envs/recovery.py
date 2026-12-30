"""Bounded beam search for runs that exhausted their PPO budget without a layout."""

from __future__ import annotations

from random import Random
from typing import TYPE_CHECKING

import numpy as np

from mnt.nanoplacer.placement_envs.utils import map_to_multidiscrete
from mnt.pyfiction import verification

if TYPE_CHECKING:
    from collections.abc import Callable

    from mnt.nanoplacer.placement_envs.nano_placement_env import NanoPlacementEnv

_BEAM_WIDTH = 48
_BRANCHES = 8


def _candidates(env: NanoPlacementEnv, choices: list[int], rng: Random, compact: bool) -> list[int]:
    """Mix nearby destinations with exploratory ones to avoid crowding the same corner."""
    if len(choices) <= _BRANCHES:
        return choices
    inputs = env._preceding_nodes[env.current_node]
    if not inputs and not compact:
        return rng.sample(choices, _BRANCHES)
    actions = np.asarray(choices)
    x, y = actions % env.layout_width, actions // env.layout_width
    noise = np.fromiter((rng.random() for _ in choices), float, count=len(choices))
    if env.clocking_scheme == "2DDWave" or not inputs:
        cost = x + y + noise * 5
    else:
        cost = noise * (6 if compact else 10)
        for node in inputs:
            tile = env.layout.get_tile(env.node_dict[node])
            cost += np.abs(x - tile.x) + np.abs(y - tile.y)
    nearby = actions[cost.argsort()[: _BRANCHES // 2]].tolist()
    return list(dict.fromkeys(nearby + rng.sample(choices, _BRANCHES - len(nearby))))


def _beam(env: NanoPlacementEnv, rng: Random, budget: int, progress: Callable[[int], bool] | None) -> list[int] | None:
    """Search one grid. Only the winning actions are replayed through the trainer."""
    width, height = env.layout_width, env.layout_height
    compact = env.clocking_scheme == "2DDWave" or width * height < 8 * len(env.actions)
    # Limit concurrent copies on large grids and leave room to reach the output layer.
    beam_width = max(1, min(_BEAM_WIDTH, 1_000_000 // (width * height), budget // (4 * len(env.actions))))
    mask = env.action_masks()
    if not env.placement_possible:
        return None
    states = [(env, [], np.flatnonzero(mask).tolist())]
    for _ in env.actions:
        following = []
        for parent, path, choices in states:
            if compact:
                max_x = max((t % width for t in path), default=0)
                max_y = max((t // width for t in path), default=0)
            for action in _candidates(parent, choices, rng, compact):
                if env.search_steps >= budget:
                    return None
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
                # Fewer occupied tiles leave room for future routes. Vary ties across restarts.
                used = int(child.occupied_tiles.sum())
                score = 0.025 * used + rng.random() * 6
                if compact:
                    score += 0.1 * used + 0.5 * (max(x, max_x) + max(y, max_y))
                following.append((score, child, [*path, action]))
        states = []
        for _, child, path in sorted(following, key=lambda entry: entry[0]):
            mask = child.action_masks()
            if child.placement_possible:
                states.append((child, path, np.flatnonzero(mask).tolist()))
                if len(states) == beam_width:
                    break
        if not states:
            break
    return None


def recover_layout(
    env: NanoPlacementEnv, seed: int | None, budget: int, progress: Callable[[int], bool] | None = None
) -> None:
    """Retry a failed run without adding search work to its PPO rewards or checkpoint."""
    if env.verified_solution or not env.actions or env.layout_width * env.layout_height < len(env.actions):
        return
    rng = Random(seed)
    while budget - env.search_steps >= len(env.actions):
        env._reset_placement()
        previous = env.search_steps
        path = _beam(env, rng, budget, progress)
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
