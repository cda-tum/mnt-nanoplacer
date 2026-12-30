from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import pytest
from gymnasium.utils.env_checker import check_env
from mnt.pyfiction import layouts, verification
from mnt.pyfiction.layouts import io as layout_io
from mnt.pyfiction.networks import io as network_io
from mnt.pyfiction.physical_design import path_finding
from mnt.pyfiction.sidb import io as sidb_io
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from mnt.nanoplacer.placement_envs.nano_placement_env import NanoPlacementEnv
from mnt.nanoplacer.placement_envs.utils import map_to_discrete


@pytest.fixture
def env() -> NanoPlacementEnv:
    return NanoPlacementEnv(
        clocking_scheme="2DDWave",
        technology="Gate-level",
        layout_width=3,
        layout_height=4,
        benchmark="trindade16",
        function="mux21",
        verbose=0,
        optimize=True,
    )


def test_reset_initializes_random_generator(env: NanoPlacementEnv) -> None:
    observation, info = env.reset(seed=42)

    assert observation == 0
    assert info == {}
    assert env.np_random is not None


def test_environment_follows_gymnasium_contract(
    env: NanoPlacementEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    check_env(env, skip_render_check=True)


def test_step_returns_gymnasium_values(env: NanoPlacementEnv) -> None:
    env.reset()
    observation, reward, terminated, truncated, info = env.step(0)

    assert isinstance(observation, int)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert truncated is False
    assert info == {}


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


def test_save_layout_dispatches_by_technology(
    env: NanoPlacementEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    env.technology = "QCA"
    with (
        patch("mnt.pyfiction.physical_design.apply_qca_one_library") as apply_qca,
        patch("mnt.pyfiction.qca.io.write_qca_layout_svg") as write_qca,
    ):
        env.save_layout()
    apply_qca.assert_called_once_with(env.layout)
    assert write_qca.call_args.args[1] == str(Path("layouts/mux21_2DDWave_qca.svg"))

    env.technology = "SiDB"
    with (
        patch("mnt.pyfiction.physical_design.hexagonalization") as hexagonalization,
        patch("mnt.pyfiction.layouts.io.write_dot_layout", side_effect=lambda _, name: Path(name).write_text("dot")),
        patch.object(env, "_save_sidb_cells") as write_cells,
    ):
        env.save_layout()
    hexagonalization.assert_called_once_with(env.layout)
    write_cells.assert_called_once_with(hexagonalization.return_value, Path("layouts/mux21_ROW_sidb.dot"))
    assert Path("layouts/mux21_ROW_sidb.dot").read_text() == "dot"

    env.technology = "Gate-level"
    with patch("mnt.pyfiction.layouts.io.write_fgl_layout") as write_fgl:
        env.save_layout()
    assert write_fgl.call_args.args[1] == str(Path("layouts/mux21_ONE_2DDWave_NanoPlaceR_Opt_UnOrd_area.fgl"))

    env.technology = "InvalidTech"
    with pytest.raises(ValueError, match="Not a supported technology"):
        env.save_layout()


def test_place_and_serialize_mux(env: NanoPlacementEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    for action in (3, 6, 0, 1, 7, 2, 5, 8):
        env.step(action)
    _, reward, terminated, _, info = env.step(11)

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
    assert (tmp_path / "layouts/mux21_2DDWave_qca.svg").is_file()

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


def test_repeated_sidb_runs_keep_their_own_gate_and_cell_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    actions = (3, 6, 0, 1, 7, 2, 5, 8, 11)
    first = NanoPlacementEnv(technology="SiDB", verbose=0)
    for action in actions:
        first.step(action)
    files = tmp_path / "layouts"
    previous = {path: path.read_bytes() for path in files.glob("mux21_ROW_sidb.*")}
    assert len(previous) == 3
    with patch.object(layout_io, "write_dot_layout", side_effect=RuntimeError), pytest.raises(RuntimeError):
        first.save_layout()
    assert all(path.read_bytes() == data for path, data in previous.items())

    second = NanoPlacementEnv(technology="SiDB", verbose=0, optimize=False)
    with patch("mnt.pyfiction.physical_design.apply_bestagon_library", side_effect=ValueError("unsupported gate")):
        for action in actions:
            second.step(action)
    assert second.verified_solution
    assert "sidbs" not in second.best_metrics
    (new_dot,) = set(files.glob("*.dot")) - previous.keys()
    assert not new_dot.with_suffix(".svg").exists()
    assert not new_dot.with_suffix(".sqd").exists()

    second.save_layout()
    assert sidb_io.read_sqd_layout(str(new_dot.with_suffix(".sqd"))).num_dots() == second.best_metrics["sidbs"]
    assert all(path.read_bytes() == data for path, data in previous.items())


def test_action_masks_are_plain_booleans(env: NanoPlacementEnv) -> None:
    masks = env.action_masks()

    assert len(masks) == env.action_space.n
    assert all(isinstance(mask, bool) for mask in masks)
    assert any(masks)


def test_step_reuses_mask_count_for_both_gate_arities(env: NanoPlacementEnv, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for action in (3, 6, 0, 1, 7, 2, 5, 8, 11):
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


def test_repeated_mask_requests_recheck_mutated_placement(env: NanoPlacementEnv) -> None:
    env.action_masks()
    env.occupied_tiles.fill(1)
    assert env.action_masks() == [True] * env.action_space.n
    assert not env.placement_possible
    assert env._action_mask_count is None


def test_reported_target_is_verified_and_saved_before_optimization(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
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


def test_optimized_success_does_not_prove_an_unverified_reported_grid(env, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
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


def test_best_hook_precedes_partial_and_complete_vecenv_resets(
    env: NanoPlacementEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    snapshots = []
    env.on_best = lambda current: snapshots.append((current.current_node, current.equivalent, str(current.layout)))
    wrapped = DummyVecEnv([lambda: env])
    wrapped.reset()
    wrapped.step([0])
    _, _, done, _ = wrapped.step([0])  # Occupied tile ends this partial placement.
    assert done[0]
    assert env.current_node == 0
    assert snapshots[0][0] == 1
    assert snapshots[0][2] != str(env.layout)
    for action in (3, 6, 0, 1, 7, 2, 5, 8, 11):
        _, _, done, _ = wrapped.step([action])
    assert done[0]
    assert env.current_node == 0
    assert [snapshot[0] for snapshot in snapshots] == list(range(1, len(env.actions) + 1))
    assert snapshots[-1][1] == "STRONG"
    assert snapshots[-1][2] != str(env.layout)
    wrapped.close()


def test_action_masks_return_safe_fallback_when_no_unoccupied_positions_remain(env: NanoPlacementEnv) -> None:
    env.occupied_tiles.fill(1)

    masks = env.action_masks()

    assert masks == [True] * env.action_space.n
    assert env.placement_possible is False


def test_action_masks_accept_all_four_edges_for_use_outputs() -> None:
    use_env = NanoPlacementEnv(
        clocking_scheme="USE",
        technology="Gate-level",
        layout_width=5,
        layout_height=5,
        benchmark="trindade16",
        function="mux21",
        verbose=0,
    )
    use_env.current_node = len(use_env.actions) - 1
    predecessor = next(iter(use_env.DG.predecessors(use_env.actions[use_env.current_node])))
    use_env.node_dict[predecessor] = use_env.layout.create_pi("source", (2, 2))
    use_env.occupied_tiles[2, 2] = 1

    with patch("mnt.pyfiction.physical_design.path_finding.a_star", return_value=[object()]):
        masks = use_env.action_masks()

    assert sum(masks) == 16
    assert all(masks[map_to_discrete(4, y, 5)] for y in range(5))


def test_action_masks_use_height_for_rectangular_routing_goal() -> None:
    use_env = NanoPlacementEnv(
        clocking_scheme="USE",
        technology="Gate-level",
        layout_width=5,
        layout_height=3,
        benchmark="trindade16",
        function="mux21",
        verbose=0,
    )
    use_env.current_node = len(use_env.actions) - 1
    predecessor = next(iter(use_env.DG.predecessors(use_env.actions[use_env.current_node])))
    use_env.node_dict[predecessor] = use_env.layout.create_pi("source", (2, 1))

    with patch("mnt.pyfiction.physical_design.path_finding.a_star", return_value=[object()]) as a_star:
        use_env.action_masks()

    assert a_star.call_args.args[2] == (0, 3)


def test_action_masks_accept_any_reachable_routing_goal() -> None:
    use_env = NanoPlacementEnv(
        clocking_scheme="USE",
        technology="Gate-level",
        layout_width=4,
        layout_height=3,
        benchmark="trindade16",
        function="mux21",
        verbose=0,
    )
    use_env.current_node = len(use_env.actions) - 1
    predecessor = next(iter(use_env.DG.predecessors(use_env.actions[use_env.current_node])))
    use_env.node_dict[predecessor] = use_env.layout.create_pi("source", (2, 1))

    with patch("mnt.pyfiction.physical_design.path_finding.a_star", side_effect=([object()], [])):
        use_env.action_masks()

    assert use_env.placement_possible is True


def test_action_masks_exclude_failed_route_position() -> None:
    retry_env = NanoPlacementEnv(
        clocking_scheme="2DDWave",
        technology="Gate-level",
        layout_width=5,
        layout_height=6,
        benchmark="trindade16",
        function="mux21",
        verbose=0,
    )
    for action in (3, 20, 10, 11, 28, 27):
        retry_env.step(action)

    assert retry_env.current_tries == 2
    masks = retry_env.action_masks()
    assert masks[28] is False
    assert masks[27] is False


def test_failed_corner_placement_can_retry_and_complete(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    circuit = tmp_path / "and.v"
    circuit.write_text("module top(a, b, f);\ninput a, b;\noutput f;\nassign f = a & b;\nendmodule\n")
    network = network_io.read_network(str(circuit))
    with patch("mnt.pyfiction.networks.io.read_network", return_value=network):
        retry_env = NanoPlacementEnv(
            layout_width=4, layout_height=3, technology="Gate-level", optimize=False, verbose=0
        )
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


def test_output_mask_keeps_routes_from_row_and_column_zero(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    circuit = tmp_path / "buffer.v"
    circuit.write_text("module top(a, f);\ninput a;\noutput f;\nassign f = a;\nendmodule\n")
    network = network_io.read_network(str(circuit))
    with patch("mnt.pyfiction.networks.io.read_network", return_value=network):
        output_env = NanoPlacementEnv(
            layout_width=4, layout_height=3, technology="Gate-level", optimize=False, verbose=0
        )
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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: bool, blocked: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    circuit = tmp_path / "and.v"
    circuit.write_text("module top(a, b, f);\ninput a, b;\noutput f;\nassign f = a & b;\nendmodule\n")
    network = network_io.read_network(str(circuit))
    with patch("mnt.pyfiction.networks.io.read_network", return_value=network):
        routing_env = NanoPlacementEnv(
            layout_width=6,
            layout_height=3,
            technology="Gate-level",
            routing_fallback=fallback,
            optimize=False,
            verbose=0,
        )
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

    with patch("mnt.pyfiction.physical_design.path_finding.a_star", side_effect=first_route_conflict):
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


def test_maskable_ppo_can_learn(env: NanoPlacementEnv, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    model = MaskablePPO("MlpPolicy", env, n_steps=8, batch_size=8, seed=0, verbose=0)

    model.learn(total_timesteps=8)


def test_calculate_reward_is_deterministic_and_quiet(env: NanoPlacementEnv, capsys: pytest.CaptureFixture[str]) -> None:
    env.current_node = 1
    reward, terminated = env.calculate_reward(0, 0, placed_node=True)

    assert reward == 1.0
    assert terminated is False
    assert capsys.readouterr().out == ""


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
