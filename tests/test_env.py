from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import pytest
import torch
from gymnasium.utils.env_checker import check_env
from mnt.pyfiction import layouts, verification
from mnt.pyfiction.layouts import io as layout_io
from mnt.pyfiction.networks import io as network_io
from mnt.pyfiction.physical_design import path_finding
from mnt.pyfiction.sidb import io as sidb_io
from sb3_contrib import MaskablePPO

from mnt.nanoplacer.placement_envs.nano_placement_env import NanoPlacementEnv
from mnt.nanoplacer.placement_envs.recovery import recover_layout
from mnt.nanoplacer.placement_envs.utils import map_to_discrete

MUX_ACTIONS = (3, 6, 0, 1, 7, 2, 5, 8, 11)


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Completed placements write layouts relative to the working directory.
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def env() -> NanoPlacementEnv:
    return NanoPlacementEnv(technology="Gate-level", verbose=0)


def test_environment_follows_gymnasium_contract(env: NanoPlacementEnv) -> None:
    check_env(env, skip_render_check=True)


def test_first_placement_is_quiet_and_rewards_progress(env: NanoPlacementEnv, capsys) -> None:
    assert env.reset(seed=42) == (0, {})
    observation, reward, terminated, truncated, info = env.step(0)
    assert isinstance(observation, int)
    assert observation == 1
    assert isinstance(reward, float)
    assert reward == 1.0
    assert terminated is False
    assert truncated is False
    assert info == {}
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("action", [-1, 12])
def test_step_rejects_actions_outside_action_space(env: NanoPlacementEnv, action: int) -> None:
    with pytest.raises(ValueError, match="outside the action space"):
        env.step(action)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"technology": "InvalidTech"}, "Not a supported technology"),
        ({"layout_width": 0}, "Layout dimensions must be positive"),
        ({"layout_height": -1}, "Layout dimensions must be positive"),
    ],
)
def test_environment_rejects_invalid_configuration(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        NanoPlacementEnv(**kwargs)


def test_save_layout_rejects_unsupported_technology(env: NanoPlacementEnv) -> None:
    env.technology = "InvalidTech"
    with pytest.raises(ValueError, match="Not a supported technology"):
        env.save_layout()


def test_place_and_serialize_mux(env: NanoPlacementEnv, tmp_path: Path) -> None:
    for action in MUX_ACTIONS[:-1]:
        env.step(action)
    _, reward, terminated, _, info = env.step(MUX_ACTIONS[-1])

    assert reward > 1000
    assert terminated is True
    assert info == {
        "complete_candidate": True,
        "verified": True,
        "routing_failed": False,
        "target_reproduced": False,
        "target_equivalent": None,
    }
    assert env.verified_solution
    assert env.first_solution_time is not None
    assert env.best_metrics["area"] <= env.best_metrics["initial_area"]
    assert (tmp_path / "layouts/mux21_ONE_2DDWave_NanoPlaceR_Opt_UnOrd_area.fgl").is_file()

    env.technology = "QCA"
    env.save_layout()
    assert ET.parse(tmp_path / "layouts/mux21_2DDWave_qca.svg").getroot().tag.endswith("svg")

    with patch("mnt.pyfiction.physical_design.apply_qca_one_library", side_effect=ValueError("unsupported gate")):
        env.save_layout()
    assert env.qca_unavailable
    fallback = layout_io.read_fgl_layout(str(tmp_path / "layouts/mux21_2DDWave_qca.fgl"))
    assert verification.equivalence_checking(fallback, env.network).name == "STRONG"

    env.technology = "SiDB"
    env.save_layout()
    dot = tmp_path / "layouts/mux21_ROW_sidb.dot"
    assert dot.is_file()
    assert ET.parse(dot.with_suffix(".svg")).getroot().tag.endswith("svg")
    assert sidb_io.read_sqd_layout(str(dot.with_suffix(".sqd"))).num_dots() == env.best_metrics["sidbs"] > 0

    with patch("mnt.pyfiction.physical_design.apply_bestagon_library", side_effect=ValueError("unsupported gate")):
        env.save_layout()
    assert dot.is_file()
    assert "sidbs" not in env.best_metrics
    assert not dot.with_suffix(".sqd").exists()
    assert not dot.with_suffix(".svg").exists()


def test_repeated_sidb_runs_keep_their_own_gate_and_cell_exports(tmp_path: Path) -> None:
    first = NanoPlacementEnv(technology="SiDB", verbose=0)
    for action in MUX_ACTIONS:
        first.step(action)
    files = tmp_path / "layouts"
    previous = {path: path.read_bytes() for path in files.glob("mux21_ROW_sidb.*")}
    assert len(previous) == 3
    with patch.object(layout_io, "write_dot_layout", side_effect=RuntimeError), pytest.raises(RuntimeError):
        first.save_layout()
    assert all(path.read_bytes() == data for path, data in previous.items())

    second = NanoPlacementEnv(technology="SiDB", verbose=0, optimize=False)
    with patch("mnt.pyfiction.physical_design.apply_bestagon_library", side_effect=ValueError("unsupported gate")):
        for action in MUX_ACTIONS:
            second.step(action)
    assert second.verified_solution
    assert "sidbs" not in second.best_metrics
    (new_dot,) = set(files.glob("*.dot")) - previous.keys()
    assert not new_dot.with_suffix(".svg").exists()
    assert not new_dot.with_suffix(".sqd").exists()

    second.save_layout()
    assert sidb_io.read_sqd_layout(str(new_dot.with_suffix(".sqd"))).num_dots() == second.best_metrics["sidbs"]
    assert all(path.read_bytes() == data for path, data in previous.items())


def test_step_reuses_mask_count_for_both_gate_arities(env: NanoPlacementEnv) -> None:
    for action in MUX_ACTIONS:
        masks = env.action_masks()
        gate_type = env.node_to_action[env.actions[env.current_node]]
        with patch.object(env, "action_masks", wraps=env.action_masks) as calculate_mask:
            env.step(action)
        calculate_mask.assert_not_called()
        if gate_type != "INPUT":
            assert env.max_tries == sum(masks)
        assert env._action_mask_count is None
    assert env.equivalent == "STRONG"


def test_direct_steps_recalculate_mask_count(env: NanoPlacementEnv) -> None:
    for action in (3, 6, 0):
        env.step(action)
    for action in (1, 7):
        with patch.object(env, "action_masks", wraps=env.action_masks) as calculate_mask:
            env.step(action)
        calculate_mask.assert_called_once()
        assert env._action_mask_count is None


def test_mask_count_is_invalidated_by_failed_step_and_reset(env: NanoPlacementEnv) -> None:
    env.step(0)
    env.action_masks()
    assert env._action_mask_count is not None
    assert env.step(0)[2]  # An occupied tile terminates without placing another node.
    assert env._action_mask_count is None
    env.action_masks()
    env.reset()
    assert env._action_mask_count is None
    assert env.layout_mask_width == env.layout_mask_height == 4


def test_action_masks_recheck_occupied_tiles_and_return_safe_fallback(env: NanoPlacementEnv) -> None:
    masks = env.action_masks()
    assert len(masks) == env.action_space.n
    assert all(isinstance(mask, bool) for mask in masks)
    assert any(masks)

    env.occupied_tiles.fill(1)
    assert env.action_masks() == [True] * env.action_space.n
    assert not env.placement_possible
    assert env._action_mask_count is None


def test_reported_target_is_verified_and_saved_before_optimization(tmp_path) -> None:
    target_env = NanoPlacementEnv(technology="Gate-level", layout_width=4, layout_height=3, verbose=0)
    for action in (1, 2, 0, 4, 6, 8, 9, 10, 11):
        target_env.step(action)
    assert target_env.reported_dimensions == [4, 3]
    assert target_env.target_reproduced
    assert target_env.target_equivalent == "STRONG"
    target_file = tmp_path / "layouts/mux21_2DDWave_reported_target.fgl"
    layout = layout_io.read_fgl_layout(str(target_file))
    assert (layout.width(), layout.height()) == (4, 3)
    assert not layout.obstructed_coordinates()
    assert verification.equivalence_checking(layout, target_env.network).name == "STRONG"
    target_env.reset()
    assert target_env.target_reproduced, "Later episodes must not erase a proven target."


def test_optimized_success_does_not_prove_an_unverified_reported_grid(env, tmp_path) -> None:
    env.current_node = len(env.actions)
    env.reported_dimensions = [3, 4]
    with (
        patch(
            "mnt.pyfiction.verification.equivalence_checking",
            side_effect=[SimpleNamespace(name="NO"), SimpleNamespace(name="STRONG")],
        ),
        patch("mnt.pyfiction.physical_design.post_layout_optimization"),
        patch.object(env, "save_layout"),
    ):
        env.calculate_reward(0, 0, placed_node=True)
    assert env.verified_solution
    assert not env.target_reproduced
    assert env.target_equivalent is None
    assert not list(tmp_path.glob("layouts/*reported_target*"))


def _use_output_env(width: int, height: int) -> NanoPlacementEnv:
    env = NanoPlacementEnv(
        clocking_scheme="USE", technology="Gate-level", layout_width=width, layout_height=height, verbose=0
    )
    env.current_node = len(env.actions) - 1
    predecessor = next(iter(env.DG.predecessors(env.actions[-1])))
    source = (2, height // 2)
    env.node_dict[predecessor] = env.layout.create_pi("source", source)
    env.occupied_tiles[source] = 1
    return env


def test_action_masks_accept_all_four_edges_for_use_outputs() -> None:
    env = _use_output_env(5, 5)
    with patch.object(path_finding, "a_star", return_value=[object()]):
        masks = env.action_masks()
    assert sum(masks) == 16
    assert all(masks[map_to_discrete(4, y, 5)] for y in range(5))


def test_action_masks_use_height_for_rectangular_routing_goal() -> None:
    env = _use_output_env(5, 3)
    with patch.object(path_finding, "a_star", return_value=[object()]) as a_star:
        env.action_masks()
    assert a_star.call_args.args[2] == (0, 3)


def test_route_failure_restores_grid_dimensions() -> None:
    env = _use_output_env(5, 3)
    with (
        patch.object(path_finding, "a_star", side_effect=RuntimeError("routing failed")),
        pytest.raises(RuntimeError, match="routing failed"),
    ):
        env.action_masks()
    assert (env.layout.width(), env.layout.height()) == (5, 3)


@pytest.mark.parametrize("routes", [([object()], []), ([], [object()])])
def test_action_masks_accept_any_reachable_routing_goal(routes) -> None:
    env = _use_output_env(4, 3)
    with patch.object(path_finding, "a_star", side_effect=routes):
        env.action_masks()
    assert env.placement_possible


def test_action_masks_exclude_failed_route_position() -> None:
    retry_env = NanoPlacementEnv(technology="Gate-level", layout_width=5, layout_height=6, verbose=0)
    for action in (3, 20, 10, 11, 28, 27):
        retry_env.step(action)

    assert retry_env.current_tries == 2
    masks = retry_env.action_masks()
    assert masks[28] is False
    assert masks[27] is False


def _routing_env(tmp_path: Path, *, width: int = 4, fallback: bool = False, buffer: bool = False) -> NanoPlacementEnv:
    circuit = tmp_path / "circuit.v"
    inputs, expression = ("a", "a") if buffer else ("a, b", "a & b")
    circuit.write_text(f"module top({inputs}, f);\ninput {inputs};\noutput f;\nassign f = {expression};\nendmodule\n")
    with patch.object(network_io, "read_network", return_value=network_io.read_network(str(circuit))):
        return NanoPlacementEnv(
            layout_width=width,
            layout_height=3,
            technology="Gate-level",
            routing_fallback=fallback,
            optimize=False,
            verbose=0,
        )


def test_failed_corner_placement_can_retry_and_complete(tmp_path) -> None:
    retry_env = _routing_env(tmp_path)
    retry_env.step(1)
    retry_env.step(4)
    retry_env.action_masks()
    # Control the failure, not a native equal-cost A* route choice.
    with patch.object(retry_env, "_two_input_paths", return_value=([], [])):
        assert not retry_env.step(11)[2]
    assert retry_env.current_tries == 1
    masks = retry_env.action_masks()
    assert retry_env.placement_possible
    assert masks[5]
    assert not masks[11]
    retry_env.step(5)  # Adjacent to both inputs: no platform-dependent A* tie-breaking.
    assert retry_env.current_node == 3
    assert retry_env.action_masks()[7]
    assert retry_env.step(7)[2]
    assert retry_env.equivalent == "STRONG"


def test_output_mask_keeps_routes_from_row_and_column_zero(tmp_path) -> None:
    output_env = _routing_env(tmp_path, buffer=True)
    output_env.step(0)
    masks = output_env.action_masks()
    assert all(masks[map_to_discrete(3, y, 4)] for y in range(3))
    assert all(masks[map_to_discrete(x, 2, 4)] for x in range(4))
    assert output_env.step(3)[2]
    assert output_env.equivalent == "STRONG"


def test_action_masks_allow_terminal_observation(env: NanoPlacementEnv) -> None:
    env.current_node = len(env.actions)

    assert env.observation_space.contains(env.current_node)
    assert env.action_masks() == [True] * env.action_space.n


@pytest.mark.parametrize(("fallback", "blocked"), [(False, False), (True, False), (True, True)])
def test_reverse_routing_preserves_inputs_and_failed_obstructions(
    tmp_path: Path, fallback: bool, blocked: bool
) -> None:
    routing_env = _routing_env(tmp_path, width=6, fallback=fallback)
    # Native fanin order may differ from PI order; fix the routing source positions.
    for pi in routing_env.actions[:2]:
        routing_env.step(1 if pi == routing_env._preceding_nodes[2][0] else 6)
    layout = routing_env.layout
    layout.obstruct_coordinate((1, 0))  # An explicit mark hidden by the occupied input tile.
    layout.obstruct_coordinate((5, 2, 1))  # An unrelated, pre-existing empty-tile mark.
    if blocked:
        layout.obstruct_coordinate((3, 0))  # Also blocks the alternative path for a.
    before = {
        (x, y, z): layout.is_obstructed_coordinate((x, y, z)) for x in range(6) for y in range(3) for z in range(2)
    }
    native_a_star = path_finding.a_star
    route_sources = []

    def first_route_conflict(current_layout, source, target, **kwargs):
        if target == (4, 1):
            route_sources.append((source.x, source.y))
            if len(route_sources) == 1:
                # Pin one valid path instead of relying on native equal-cost tie-breaking.
                return [layouts.coordinate(x, y, 0) for x, y in ((1, 0), (2, 0), (2, 1), (3, 1), (4, 1))]
        return native_a_star(current_layout, source, target, **kwargs)

    with patch.object(path_finding, "a_star", side_effect=first_route_conflict):
        routing_env.step(10)  # AND at (4, 1); only the first route is controlled.
    assert route_sources == [(1, 0), (0, 1)] + ([(0, 1), (1, 0)] if fallback else [])
    if fallback and not blocked:
        assert routing_env.current_node == 3
        ancestors = []
        for fanin in layout.incoming_data_flow((4, 1)):
            ancestor = fanin
            while not layout.is_pi(layout.find_object(ancestor)):
                ancestor = layout.incoming_data_flow(ancestor)[0]
            ancestors.append((ancestor.x, ancestor.y, ancestor.z))
        assert sorted(ancestors) == [(0, 1, 0), (1, 0, 0)]
        routing_env.step(11)  # PO at (5, 1).
        assert routing_env.equivalent == "STRONG"
    else:
        assert routing_env.current_node == 2
        assert routing_env.current_tries == 1
        if fallback:
            for coordinate, obstructed in before.items():
                assert layout.is_obstructed_coordinate(coordinate) == obstructed
            # Moving a PI exposes its explicit mark, otherwise hidden by occupancy.
            layout.move_object(layout.find_object((1, 0)), (5, 2))
            assert layout.is_obstructed_coordinate((1, 0))


def test_later_verified_candidates_improve_area_then_wires_then_crossings(env: NanoPlacementEnv) -> None:
    env.current_node = len(env.actions)
    env.layout = Mock()
    env.layout.width.return_value = 4
    env.layout.height.return_value = 4
    env.layout.num_wires.return_value = 8
    env.layout.num_crossings.return_value = 2
    snapshots = []
    env.on_best = lambda current: snapshots.append(dict(current.best_metrics))
    with (
        patch("mnt.pyfiction.physical_design.post_layout_optimization"),
        patch(
            "mnt.pyfiction.verification.equivalence_checking", return_value=SimpleNamespace(name="STRONG")
        ) as equivalence,
        patch.object(env, "save_layout") as save,
    ):
        env.calculate_reward(0, 0, placed_node=True)
        first_solution_time = env.first_solution_time
        env.layout.width.return_value = 3
        env.calculate_reward(0, 0, placed_node=True)
        env.layout.num_wires.return_value = 7
        env.calculate_reward(0, 0, placed_node=True)
        env.layout.num_crossings.return_value = 1
        env.calculate_reward(0, 0, placed_node=True)
        # Equal or worse candidates are still checked, but cannot overwrite the best export.
        env.calculate_reward(0, 0, placed_node=True)
        env.layout.num_wires.return_value = 9
        env.calculate_reward(0, 0, placed_node=True)

    assert equivalence.call_count == 6
    assert save.call_count == 4
    assert [(m["area"], m["wires"], m["crossings"]) for m in snapshots] == [
        (16, 8, 2),
        (12, 8, 2),
        (12, 7, 2),
        (12, 7, 1),
    ]
    assert env.first_solution_time == first_solution_time
    assert env.verified_solution


def test_failed_equivalence_never_exports_or_hides_later_verified_solution(env: NanoPlacementEnv) -> None:
    env.current_node = len(env.actions)
    env.optimize = False
    snapshots = []
    env.on_best = lambda current: snapshots.append((current.equivalent, current.verified_solution))
    with (
        patch(
            "mnt.pyfiction.verification.equivalence_checking",
            side_effect=[SimpleNamespace(name=name) for name in ("NO", "WEAK", "NO")],
        ),
        patch.object(env, "save_layout") as save,
    ):
        env.calculate_reward(0, 0, placed_node=True)
        assert not env.verified_solution
        assert env.first_solution_time is None
        save.assert_not_called()
        env.reset()
        env.current_node = len(env.actions)
        env.calculate_reward(0, 0, placed_node=True)
        env.reset()
        assert env.verified_solution
        env.current_node = len(env.actions)
        env.calculate_reward(0, 0, placed_node=True)

    save.assert_called_once()
    assert snapshots == [("NO", False), ("WEAK", True)]
    assert env.equivalent == "WEAK"
    assert env.verified_solution
    assert not env._candidate_verified


def test_terminal_info_distinguishes_routing_failure(env: NanoPlacementEnv) -> None:
    env.placement_possible = False
    _, _, terminated, _, info = env.step(0)
    assert terminated
    assert info == {
        "complete_candidate": False,
        "verified": False,
        "routing_failed": True,
        "target_reproduced": False,
        "target_equivalent": None,
    }


@pytest.mark.parametrize(("size", "allowed"), [(10, False), (13, True)])
def test_fanout_needs_two_exits_when_adjacent_children_are_placed(size, allowed) -> None:
    env = NanoPlacementEnv(function="HA", layout_width=size, layout_height=size, verbose=0)
    env.step(map_to_discrete(0, 7, size))
    mask = env.action_masks()
    # The second child needs (0, 9). Only the larger grid unlocks that row in time.
    assert mask[map_to_discrete(0, 8, size)] is allowed
    assert mask[map_to_discrete(1, 7, size)]


def test_stalled_wave_restarts_compactly_and_reseeding_restores_region() -> None:
    env = NanoPlacementEnv(layout_width=15, layout_height=15, verbose=0)
    env.reset(seed=42)
    original = env.action_masks()
    for _ in range(128):
        env.placement_possible = False
        assert env.step(0)[2]
        env.reset()
    assert sum(env.action_masks()) < sum(original)
    env.reset(seed=42)
    assert env.action_masks() == original


def test_routing_attempts_are_bounded_on_large_grids() -> None:
    env = _use_output_env(20, 20)
    with (
        patch.object(env, "_can_route_remaining_outputs", return_value=True),
        patch.object(env, "_find_path", return_value=[]),
    ):
        for attempt in range(1, 17):
            mask = env.action_masks()
            assert sum(mask) > 16
            assert env.step(mask.index(True))[2] is (attempt == 16)
    assert env.current_tries == 16


@pytest.fixture
def policy(env):
    return MaskablePPO("MlpPolicy", env, seed=42, device="cpu", n_steps=8, batch_size=8).policy


def test_beam_search_follows_policy_within_legal_tiles(env, policy) -> None:
    # Give a forbidden interior tile the highest probability, then prefer one legal input.
    with torch.no_grad():
        policy.action_net.weight.zero_()
        policy.action_net.bias.zero_()
        policy.action_net.bias[map_to_discrete(1, 1, env.layout_width)] = 100
        policy.action_net.bias[map_to_discrete(0, 2, env.layout_width)] = 20

    with patch.object(NanoPlacementEnv, "_place_node", return_value=False) as place:
        recover_layout(env, policy, seed=42, budget=len(env.actions))
    assert place.call_args_list[0].args[:2] == (0, 2)
    assert all(call.args[:2] != (1, 1) for call in place.call_args_list)


def test_beam_search_reserves_one_attempt_per_remaining_gate(env, policy) -> None:
    def distribution(observation):
        logits = torch.zeros(1, env.action_space.n)
        logits[0, MUX_ACTIONS[observation.item()]] = 100
        return SimpleNamespace(distribution=SimpleNamespace(logits=logits))

    with patch.object(policy, "get_distribution", side_effect=distribution):
        recover_layout(env, policy, seed=42, budget=len(env.actions))
    assert env.search_steps == len(env.actions)
    assert env.verified_solution


def test_beam_search_only_exports_verified_winner(env, policy, tmp_path) -> None:
    env.optimize = False
    saved = []
    env.on_best = lambda current: saved.append(current.current_node)
    recover_layout(env, policy, seed=42, budget=2000)
    assert 0 < env.search_steps <= 2000
    assert saved == list(range(1, len(env.actions) + 1))
    (path,) = (tmp_path / "layouts").glob("*.fgl")
    layout = layout_io.read_fgl_layout(str(path))
    assert verification.equivalence_checking(layout, env.network).name == "STRONG"
    assert verification.gate_level_drvs(layout) == (0, 0)


def test_beam_search_honors_budget_and_cancellation(env, policy, tmp_path) -> None:
    env.on_best = Mock()
    recover_layout(env, policy, seed=42, budget=16)
    assert 0 < env.search_steps <= 16
    env.on_best.assert_not_called()
    assert not (tmp_path / "layouts").exists()
    env = NanoPlacementEnv(technology="Gate-level", verbose=0, on_best=Mock())
    attempts = []

    def cancel(count):
        attempts.append(count)
        return len(attempts) != 2

    recover_layout(env, policy, seed=42, budget=2000, progress=cancel)
    assert env.search_steps == 128
    assert attempts == [0, 128]
    env.on_best.assert_not_called()
