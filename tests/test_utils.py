import pytest

from mnt.nanoplacer.placement_envs.utils.placement_utils import (
    create_action_list,
    map_to_discrete,
    map_to_multidiscrete,
)


@pytest.mark.parametrize(("action", "tile"), [(0, (0, 0)), (5, (2, 1))])
def test_action_coordinates(action, tile) -> None:
    assert map_to_multidiscrete(action, 3) == tile
    assert map_to_discrete(*tile, 3) == action


def test_create_action_list() -> None:
    _, node_to_action, actions, graph, pi_names, po_names = create_action_list("trindade16", "mux21")

    assert node_to_action == {
        2: "INPUT",
        3: "INPUT",
        4: "INPUT",
        5: "FAN-OUT",
        6: "INV",
        7: "AND",
        8: "AND",
        9: "OR",
        10: "OUTPUT",
    }
    assert actions == [2, 3, 4, 5, 8, 6, 7, 9, 10]
    assert list(graph.edges()) == [(2, 7), (3, 8), (4, 5), (5, 6), (5, 8), (6, 7), (7, 9), (8, 9), (9, 10)]
    assert pi_names == ["in0", "in1", "in2"]
    assert po_names == ["out"]


def test_create_action_list_rejects_unknown_function() -> None:
    with pytest.raises(ValueError, match="EPFL/mux21 does not exist"):
        create_action_list("EPFL", "mux21")


def test_constant_output_is_rejected_before_training() -> None:
    with pytest.raises(ValueError, match="ISCAS85/c2670 contains constant-driven gates or outputs"):
        create_action_list("ISCAS85", "c2670")
