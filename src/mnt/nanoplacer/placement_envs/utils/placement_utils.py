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
    """Convert a row-major action index to a Cartesian (x, y) tile."""
    y, x = divmod(action, layout_width)
    return x, y


def map_to_discrete(x: int, y: int, layout_width: int) -> int:
    """Return the row-major action index for a Cartesian tile."""
    return x + y * layout_width


def topological_generations(dg: nx.DiGraph) -> Iterator[int]:
    """Yield ready nodes, prioritizing children whose last input just became available."""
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
    """Yield the network in placement order."""
    yield from topological_generations(dg)


def create_action_list(
    benchmark: str, function: str
) -> tuple[networks.technology_network, dict[int, str], list[int], nx.DiGraph, list[str], list[str]]:
    """Build the placement graph after fanout substitution.

    Return the network, node-to-gate mapping, placement order, directed graph,
    input names and output names. Each primary output gets a separate placement
    node after its driver, even when multiple outputs share the same driver.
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
