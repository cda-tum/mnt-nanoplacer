from collections import deque
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import networkx as nx

from mnt.pyfiction import networks, synthesis
from mnt.pyfiction.networks import io as network_io

MAX_TIMESTEPS = 10_000_000


def recommended_timesteps(placement_nodes: int) -> int:
    """Size-based starting budget, not a guarantee of a successful placement."""
    return min(MAX_TIMESTEPS, max(10_000, 1_000 * placement_nodes))


@lru_cache(maxsize=128)
def placement_node_count(benchmark: str, function: str) -> int:
    """Count placement decisions, including I/O and substituted fanout nodes."""
    return len(create_action_list(benchmark, function)[2])


def map_to_multidiscrete(action: int, layout_width: int) -> tuple[int, int]:
    """Map a discrete action to the corresponding coordinate on a Cartesian grid.

    :param action:         Discrete action used by the RL agent
    :param layout_width    Width of the layout

    :return:               Coordinate on Cartesian grid
    """
    y, x = divmod(action, layout_width)
    return x, y


def map_to_discrete(x: int, y: int, layout_width: int) -> int:
    """Inverse function of 'map_to_multidiscrete'.
    Takes the coordinate on a Cartesian grid and maps it to a single discrete number.

    :param x:               X-coordinate
    :param y:               Y-coordinate
    :param layout_width:    Width of the layout

    :return:                Discrete representation of the coordinate
    """
    return x + y * layout_width


def topological_generations(dg: nx.DiGraph) -> Iterator[int]:
    """Create a topological ordering of a network in a depth-first way and yields each node.

    :param dg:         Logic network (graph)

    :return:           Current node from the network
    """
    indegree_map = {v: d for v, d in dg.in_degree() if d > 0}
    zero_indegree = deque(v for v, d in dg.in_degree() if d == 0)

    while zero_indegree:
        node = zero_indegree.popleft()

        for child in dg.neighbors(node):
            indegree_map[child] -= 1
            if indegree_map[child] == 0:
                zero_indegree.appendleft(child)
                del indegree_map[child]
        yield node


def topological_sort(dg: nx.DiGraph) -> Iterator[int]:
    """Create a topological ordering of a network in a depth-first way and yields each node.

    :param dg:         Logic network

    :return:           Current node
    """

    yield from topological_generations(dg)


def create_action_list(
    benchmark: str, function: str
) -> tuple[networks.technology_network, dict[int, str], list[int], nx.DiGraph, list[str], list[str]]:
    """Create a topological ordering of the network and a mapping of node to gate type.

    :param benchmark:    Benchmark set
    :param function:     Function in the benchmark set

    :return:    network:           Network of the logic function
    :return:    node_to_action:    Dictionary mapping node to gate type
    :return:    actions:           Topological sort of the network nodes
    :return:    dg:                Digraph representation of the logic network
    """
    dir_path = Path(__file__).parents[2].resolve()
    path = dir_path / "benchmarks" / benchmark / f"{function}.v"
    if not path.is_file():
        msg = f"Benchmark function {benchmark}/{function} does not exist"
        raise ValueError(msg)
    network = network_io.read_network(str(path))

    if any(network.is_constant(driver) for driver in network.pos()) or any(
        network.is_constant(pre) for gate in network.gates() for pre in network.fanins(gate)
    ):
        msg = f"Benchmark {benchmark}/{function} contains constant-driven gates or outputs, which NanoPlaceR does not support"
        raise ValueError(msg)

    pi_names = [network.get_name(pi) for pi in network.pis()]
    po_names = [network.get_output_name(i) for i in range(network.num_pos())]

    network = synthesis.fanout_substitution(network, strategy=synthesis.substitution_strategy.DEPTH)
    dg = nx.DiGraph()
    dg.add_nodes_from(network.pis())
    dg.add_nodes_from(network.gates())
    for gate in network.gates():
        for pre in network.fanins(gate):
            dg.add_edge(pre, gate)

    actions = list(topological_sort(dg))
    node_to_action = {}
    for action in actions:
        if network.is_pi(action):
            node_to_action[action] = "INPUT"
        elif network.is_inv(action):
            node_to_action[action] = "INV"
        elif network.is_and(action):
            node_to_action[action] = "AND"
        elif network.is_or(action):
            node_to_action[action] = "OR"
        elif network.is_nand(action):
            node_to_action[action] = "NAND"
        elif network.is_nor(action):
            node_to_action[action] = "NOR"
        elif network.is_xor(action):
            node_to_action[action] = "XOR"
        elif network.is_xnor(action):
            node_to_action[action] = "XNOR"
        elif network.is_maj(action):
            node_to_action[action] = "MAJ"
        elif network.is_fanout(action):
            node_to_action[action] = "FAN-OUT"
        elif network.is_buf(action):
            node_to_action[action] = "BUF"
        else:
            msg = f"Unknown action: {action}"
            raise ValueError(msg)

    # pyfiction returns the drivers of the outputs. Each output still needs its own tile,
    # including when several outputs share a driver or are driven directly by an input.
    for output, driver in enumerate(network.pos(), start=network.size()):
        dg.add_edge(driver, output)
        node_to_action[output] = "OUTPUT"
        actions.append(output)

    return network, node_to_action, actions, dg, pi_names, po_names
