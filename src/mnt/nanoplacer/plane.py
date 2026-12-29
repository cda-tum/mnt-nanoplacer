"""Optional, crossing-free reference placement for a completed experiment."""

from collections import Counter
from pathlib import Path

from mnt.pyfiction.layouts import cartesian_gate_layout
from mnt.pyfiction.layouts.io import write_fgl_layout
from mnt.pyfiction.networks import technology_network
from mnt.pyfiction.physical_design import plane
from mnt.pyfiction.synthesis import network_balancing, planarization, planarization_strategy
from mnt.pyfiction.verification import eq_type, equivalence_checking, gate_level_drvs

_MAX_NODES = 150
_MAX_EXPANDED = 500


def _bounded_placement(network: technology_network) -> tuple[cartesian_gate_layout, list[int]] | None:
    # Duplication can grow exponentially. Balancing can add buffers beyond the duplication limit.
    balanced = network_balancing(network, unify_outputs=True, buffer_constant_outputs=False)
    if balanced.size() > _MAX_EXPANDED:
        return None
    try:
        planar, mapping = planarization(
            balanced, strategy=planarization_strategy.DUPLICATION, max_duplications=_MAX_EXPANDED, seed=0
        )
    except RuntimeError:
        # The native routine aborts as soon as the duplication budget is exhausted.
        return None
    if planar.size() > _MAX_EXPANDED:
        return None
    layout = plane(planar)
    if layout.width() * layout.height() > 10_000:
        return None
    return layout, mapping


def plane_limit_error(nodes: int, outputs: int) -> str | None:
    """Check the input network before training, independent of placement grid size."""
    if nodes > _MAX_NODES or outputs > _MAX_NODES:
        return (
            f"PLANE supports up to {_MAX_NODES} network nodes and {_MAX_NODES} outputs. "
            f"This circuit has {nodes} network nodes and {outputs} output{'s' if outputs != 1 else ''}."
        )
    return None


def plane_baseline(network: technology_network, directory: Path) -> dict:
    """Use the agent's fanout-substituted network on PLANE's own 2DDWave grid."""
    if error := plane_limit_error(network.size(), network.num_pos()):
        return {"error": error}

    result = _bounded_placement(network)
    if result is None:
        return {"error": f"PLANE could not place this circuit within {_MAX_EXPANDED} expanded nodes and 10,000 tiles."}
    layout, mapping = result
    if layout.num_crossings() or gate_level_drvs(layout)[1]:
        return {"error": "PLANE could not produce a valid crossing-free layout."}

    # PLANE may reorder pins and duplicate signals. Use its explicit correspondence
    # for verification and Designer's numbered input convention for the saved FGL.
    equivalent = equivalence_checking(network, layout, input_mapping=mapping)
    if equivalent == eq_type.NO:
        return {"error": "The PLANE reference failed equivalence checking."}
    copies = layout.num_pis() - network.num_pis()
    if copies:
        inputs = [network.get_name(pi) for pi in network.pis()]
        if (
            set(mapping) != set(range(len(inputs)))
            or len(set(inputs)) != len(inputs)
            or any(not name or "#P" in name for name in inputs)
        ):
            return {"error": "PLANE requires a unique name for every duplicated signal."}
        layout.set_layout_name(f"[PLANE copies] {layout.get_layout_name()}".rstrip())
        seen = Counter()
        for pin, original in enumerate(mapping):
            seen[original] += 1
            if seen[original] > 1:
                layout.set_input_name(pin, f"{inputs[original]}#P{seen[original]}")

    directory.mkdir(exist_ok=True)
    temporary = directory / "plane.tmp.fgl"
    write_fgl_layout(layout, str(temporary))
    temporary.replace(directory / "plane.fgl")
    return {
        "width": layout.width(),
        "height": layout.height(),
        "area": layout.width() * layout.height(),
        "wires": layout.num_wires(),
        "crossings": layout.num_crossings(),
        "extra_inputs": copies,
        "equivalent": equivalent.name,
    }
