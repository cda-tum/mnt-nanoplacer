from __future__ import annotations

import logging
from contextlib import suppress
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from typing import TYPE_CHECKING
from uuid import uuid4

import gymnasium as gym
import numpy as np

from mnt.nanoplacer.placement_envs.utils import create_action_list, layout_dimensions, map_to_multidiscrete
from mnt.pyfiction import layouts, physical_design, verification
from mnt.pyfiction.layouts import io as layout_io
from mnt.pyfiction.physical_design import path_finding
from mnt.pyfiction.qca import io as qca_io
from mnt.pyfiction.sidb import io as sidb_io

if TYPE_CHECKING:
    from collections.abc import Callable


class NanoPlacementEnv(gym.Env):
    """Place gates in topological order and route their inputs with A*."""

    def __init__(
        self,
        clocking_scheme: str = "2DDWave",
        technology: str = "QCA",
        layout_width: int = 3,
        layout_height: int = 4,
        benchmark: str = "trindade16",
        function: str = "mux21",
        verbose: int = 1,
        optimize: bool = True,
        *,
        routing_fallback: bool = False,
        on_best: Callable[[NanoPlacementEnv], None] | None = None,
        on_target: Callable[[NanoPlacementEnv], None] | None = None,
    ) -> None:
        super().__init__()

        if technology.lower() not in {"qca", "sidb", "gate-level"}:
            msg = f"Not a supported technology: {technology}"
            raise ValueError(msg)
        if layout_width <= 0 or layout_height <= 0:
            msg = "Layout dimensions must be positive"
            raise ValueError(msg)

        self.technology = technology
        self.clocking_scheme = (
            "2DDWave"
            if (self.technology.lower() == "sidb" or clocking_scheme.upper() == "2DDWAVE")
            else clocking_scheme.upper()
        )

        self.layout_width = layout_width
        self.layout_height = layout_height

        self.benchmark = benchmark
        self.function = function
        (
            self.network,
            self.node_to_action,
            self.actions,
            self.DG,
            self.pi_names,
            self.po_names,
        ) = create_action_list(self.benchmark, self.function)
        self._preceding_nodes = tuple(tuple(self.DG.predecessors(node)) for node in self.actions)
        self.observation_space = gym.spaces.Discrete(len(self.actions) + 1)

        self.action_space = gym.spaces.Discrete(self.layout_width * self.layout_height)

        # A splitter feeding two local gates needs two different exit tiles.
        indices = {node: i for i, node in enumerate(self.actions)}
        self._local_children = {
            node: sorted(
                indices[child]
                for child in self.DG.successors(node)
                if self.node_to_action[child] != "OUTPUT" and self.DG.in_degree(child) == 1
            )
            for node in self.actions
            if self.node_to_action[node] == "FAN-OUT"
        }
        self.search_steps = 0
        self._wave_start = 8
        self._stalled_episodes = 0
        self.max_placed_nodes = 0
        self.tried_positions: set[tuple[int, int]] = set()
        self._reset_placement()
        self.start = time()
        self.placement_times = []
        self.verbose = verbose
        self.optimize = optimize and self.clocking_scheme == "2DDWave"
        self.routing_fallback = routing_fallback
        self.on_best = on_best
        self.on_target = on_target
        self.equivalent: str | None = None
        self.verified_solution = False
        self.best_metrics: dict[str, int] = {}
        self.qca_unavailable = False
        self.sidb_dot: Path | None = None
        self.first_solution_time: float | None = None
        dimensions = layout_dimensions.get(self.clocking_scheme, {}).get(benchmark, {}).get(function)
        self.reported_dimensions = list(dimensions) if dimensions else None
        self.target_reproduced = False
        self.target_equivalent: str | None = None

    def reset(self, seed: int | None = None, options: dict[str, object] | None = None) -> tuple[int, dict[str, object]]:  # noqa: ARG002
        """Start a new episode at node zero, retaining the best placement across episodes."""
        super().reset(seed=seed)
        if seed is not None:
            self._wave_start = 8
            self._stalled_episodes = 0
        elif self._stalled_episodes >= 128 and not self.verified_solution:
            # Switch between the regular and compact regions only at episode boundaries.
            self._wave_start = 4 if self._wave_start == 8 else 8
            self._stalled_episodes = 0
        self._reset_placement()
        return self.current_node, {}

    def _reset_placement(self) -> None:
        self.layout = layouts.cartesian_gate_layout((self.layout_width, self.layout_height, 2), self.clocking_scheme)
        self._routing_obstructions = layouts.obstructions()

        self.current_node = 0
        self.current_pi = 0
        self.current_po = 0
        self.current_tries = 0
        self.placement_possible = True
        self.node_dict: dict[int, layouts.layout_object_id] = {}
        self.occupied_tiles = np.zeros([self.layout_width, self.layout_height], dtype=bool)

        self.max_tries = 0
        self.tried_positions.clear()
        self._action_mask_count: tuple[int, int, int, int] | None = None
        self.layout_mask_width = 4
        self.layout_mask_height = 4
        self._candidate_verified = False

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, object]]:
        """Try to route all inputs to the chosen tile before placing the next node.

        Return the next node index, reward, termination and truncation flags, and
        terminal diagnostics. A failed route leaves the node available for retry.
        """
        if not self.action_space.contains(action):
            msg = f"Action {action} is outside the action space"
            raise ValueError(msg)

        x, y = map_to_multidiscrete(action, self.layout_width)

        cached_count = self._action_mask_count
        self._action_mask_count = None
        mask_count = (
            cached_count[3]
            if cached_count is not None and cached_count[:3] == (id(self.layout), self.current_node, self.current_tries)
            else None
        )

        if not self.placement_possible or not self.layout.is_empty_tile((x, y)):
            done = True
            reward = 0.0
        else:
            placed_node = self._place_node(x, y, mask_count)
            reward, done = self.calculate_reward(
                x=x,
                y=y,
                placed_node=placed_node,
            )

        if done and self.clocking_scheme == "2DDWave":
            self._stalled_episodes += 1
        observation = self.current_node

        info = (
            {
                "complete_candidate": self.current_node == len(self.actions),
                "verified": self._candidate_verified,
                "routing_failed": not self.placement_possible and self.current_node < len(self.actions),
                "target_reproduced": self.target_reproduced,
                "target_equivalent": self.target_equivalent,
            }
            if done
            else {}
        )
        return observation, reward, done, False, info

    def _place_node(self, x: int, y: int, mask_count: int | None) -> bool:
        """Attempt one placement without scoring, exporting or notifying the trainer."""
        preceding_nodes = self._preceding_nodes[self.current_node]
        action_node = self.actions[self.current_node]
        gate = self.node_to_action[action_node]
        if gate == "INPUT":
            self.node_dict[action_node] = self.layout.create_pi(self.pi_names[self.current_pi], (x, y))
            self.current_pi += 1
            placed_node = True
        elif gate in {"AND", "OR", "XOR", "INV", "FAN-OUT", "BUF", "OUTPUT"}:
            if self.current_tries == 0:
                # Avoid spending a full episode retrying hundreds of destinations for one blocked gate.
                self.max_tries = min(16, mask_count if mask_count is not None else sum(self.action_masks()))
                self._action_mask_count = None
            self.tried_positions.add((x, y))

            inputs = tuple(self.node_dict[node] for node in preceding_nodes)
            source_tile = self.layout.get_tile(inputs[0])
            if len(inputs) == 2:
                second_tile = self.layout.get_tile(inputs[1])
                first_path, second_path = self._two_input_paths(source_tile, second_tile, (x, y))
                if self.routing_fallback and first_path and not second_path:
                    second_path, first_path = self._two_input_paths(second_tile, source_tile, (x, y))
                paths = (first_path, second_path)
            else:
                paths = (self._find_path(source_tile, (x, y)),)

            # A* can target an empty tile. Failed attempts leave no placeholder to move or disconnect.
            placed_node = all(paths)
            if placed_node:
                if len(inputs) == 2:
                    destination = self.place_node_with_2_inputs(x, y, inputs[0], inputs[1])
                else:
                    destination = self.place_node_with_1_input(x, y, inputs[0])
                self.node_dict[action_node] = destination
                for index, path in enumerate(paths):
                    physical_design.route_path(self.layout, path, layouts.layout_input_port(destination, index))
                    for wire in path[1:-1]:
                        self.occupied_tiles[wire.x][wire.y] = 1
                if gate == "OUTPUT":
                    self.current_po += 1
                self.current_tries = 0
            else:
                self.current_tries += 1
                if self.current_tries == self.max_tries:
                    self.placement_possible = False
        else:
            msg = f"Not a valid node: {gate}"
            raise ValueError(msg)

        if placed_node:
            self.current_node += 1
            self.tried_positions.clear()
            self.occupied_tiles[x][y] = 1
            # A partially connected fanout looks like a crossable wire until its second output is routed.
            if gate in {"FAN-OUT", "BUF"}:
                self._routing_obstructions.obstruct_coordinate((x, y, 1))

        return placed_node

    def _branch(self) -> NanoPlacementEnv:
        """Fork a legal partial placement for search, sharing only read-only circuit data."""
        child = copy(self)
        child.layout = self.layout.clone()
        child.node_dict = self.node_dict.copy()
        child.occupied_tiles = self.occupied_tiles.copy()
        child.tried_positions = set()
        child._action_mask_count = None
        child._routing_obstructions = layouts.obstructions()
        for tile in self._routing_obstructions.obstructed_coordinates():
            child._routing_obstructions.obstruct_coordinate(tile)
        return child

    def _find_path(self, source, target):
        return path_finding.a_star(self.layout, source, target, crossings=True, obstructions=self._routing_obstructions)

    def _two_input_paths(self, source_1, source_2, target):
        """Reserve the first route only for the second search, leaving the layout unchanged."""
        path_1 = self._find_path(source_1, target)
        if not path_1:
            return path_1, []
        reserved = path_1[1:-1]
        try:
            for coordinate in reserved:
                self._routing_obstructions.obstruct_coordinate(coordinate)
            path_2 = self._find_path(source_2, target)
        finally:
            for coordinate in reserved:
                self._routing_obstructions.clear_obstructed_coordinate(coordinate)
        return path_1, path_2

    def save_layout(self) -> None:
        """Save the retained placement in its requested technology."""
        output_dir = Path("layouts")
        output_dir.mkdir(parents=True, exist_ok=True)

        self.qca_unavailable = False
        if self.technology.lower() == "qca":
            path = output_dir / f"{self.function}_{self.clocking_scheme}_qca.svg"
            try:
                cell_layout = physical_design.apply_qca_one_library(self.layout)
            except ValueError as exc:
                # QCA ONE cannot map every native gate, e.g. the XOR in trindade16/FA.
                path = path.with_suffix(".fgl")
                layout_io.write_fgl_layout(self.layout, str(path))
                self.qca_unavailable = True
                logging.getLogger(__name__).warning(
                    "QCA mapping unavailable. Saved the gate layout in %s. %s", path, exc
                )
            else:
                qca_io.write_qca_layout_svg(cell_layout, str(path), simple=len(self.actions) > 200)
        elif self.technology.lower() == "sidb":
            hex_layout = physical_design.hexagonalization(self.layout)
            path = self._save_sidb_dot(hex_layout, output_dir)
            self._save_sidb_cells(hex_layout, path)
        elif self.technology.lower() == "gate-level":
            path = output_dir / (
                f"{self.function}_ONE_{self.clocking_scheme}_NanoPlaceR_"
                f"{'Un' if not self.optimize else ''}Opt_UnOrd_area.fgl"
            )
            layout_io.write_fgl_layout(
                self.layout,
                str(path),
            )
        else:
            msg = f"Not a supported technology: {self.technology}"
            raise ValueError(msg)

    def _save_sidb_dot(self, hex_layout: layouts.hexagonal_gate_layout, directory: Path) -> Path:
        """Finish writing the new gate layout before retiring a previous set of drawings."""
        with TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / "layout.dot"
            layout_io.write_dot_layout(hex_layout, str(staged))
            if not staged.stat().st_size:
                msg = "The SiDB gate layout could not be written."
                raise OSError(msg)

            if self.sidb_dot is not None and self.sidb_dot.parent == directory.absolute():
                # Keep the old drawings recoverable until the DOT has been replaced. A locked
                # drawing or DOT requires a separate basename for the new result.
                previous = self.sidb_dot
                try:
                    for suffix in (".svg", ".sqd"):
                        drawing = previous.with_suffix(suffix)
                        if drawing.exists():
                            drawing.replace(Path(temp) / drawing.name)
                    staged.replace(previous)
                except OSError:
                    for backup in Path(temp).glob("*_ROW_sidb.*"):
                        backup.replace(directory / backup.name)
                else:
                    return directory / previous.name

            run = 0
            while True:
                run += 1
                stem = self.function if run == 1 else f"{self.function}_{run}"
                dot = directory / f"{stem}_ROW_sidb.dot"
                if any(dot.with_suffix(ext).exists() for ext in (".svg", ".sqd")):
                    continue
                try:
                    dot.touch(exist_ok=False)
                except FileExistsError:
                    continue
                try:
                    staged.replace(dot)
                except OSError:
                    dot.unlink(missing_ok=True)
                    raise
                self.sidb_dot = dot.absolute()
                return dot

    def _save_sidb_cells(self, hex_layout: layouts.hexagonal_gate_layout, dot: Path) -> None:
        """Map the same hexagonal gate layout to Bestagon once per new verified best."""
        svg, sqd = dot.with_suffix(".svg"), dot.with_suffix(".sqd")
        try:
            cells = physical_design.apply_bestagon_library(hex_layout)
            # Stage both drawings together. Empty lattice sites can dwarf the actual circuit.
            with TemporaryDirectory(dir=dot.parent) as temp:
                drawing, design = Path(temp) / svg.name, Path(temp) / sqd.name
                sidb_io.write_sidb_layout_svg(cells, str(drawing), lattice_mode=sidb_io.sidb_lattice_mode.HIDE_LATTICE)
                sidb_io.write_sqd_layout(cells, str(design))
                for staged, destination in ((drawing, svg), (design, sqd)):
                    staged.replace(destination)
            self.best_metrics["sidbs"] = cells.num_dots()
        except (ValueError, OverflowError, RuntimeError, OSError) as exc:
            self.best_metrics.pop("sidbs", None)
            # Clean up only this run's files. A locked drawing must not interrupt the best-layout callback.
            for path in (svg, sqd):
                with suppress(OSError):
                    path.unlink(missing_ok=True)
            logging.getLogger(__name__).warning("SiDB export unavailable. Kept the gate layout in %s. %s", dot, exc)

    def place_node_with_1_input(self, x: int, y: int, signal: layouts.layout_object_id) -> layouts.layout_object_id:
        """Place gate with a single input on a Cartesian grid."""
        if self.node_to_action[self.actions[self.current_node]] == "INV":
            return self.layout.create_not(signal, (x, y))
        if self.node_to_action[self.actions[self.current_node]] in ("FAN-OUT", "BUF"):
            return self.layout.create_buf(signal, (x, y))
        if self.node_to_action[self.actions[self.current_node]] == "OUTPUT":
            return self.layout.create_po(signal, self.po_names[self.current_po], (x, y))
        msg = "Current node does not have exactly one input"
        raise ValueError(msg)

    def place_node_with_2_inputs(
        self, x: int, y: int, signal_1: layouts.layout_object_id, signal_2: layouts.layout_object_id
    ) -> layouts.layout_object_id:
        """Place gate with two inputs on a Cartesian grid."""
        if self.node_to_action[self.actions[self.current_node]] == "AND":
            return self.layout.create_and(signal_1, signal_2, (x, y))
        if self.node_to_action[self.actions[self.current_node]] == "OR":
            return self.layout.create_or(signal_1, signal_2, (x, y))
        if self.node_to_action[self.actions[self.current_node]] == "XOR":
            return self.layout.create_xor(signal_1, signal_2, (x, y))
        msg = "Current node does not have exactly two inputs"
        raise ValueError(msg)

    def _wave_bounds(self, index: int) -> tuple[int, int]:
        start = self._wave_start
        return (
            int(start + index * (self.layout_width - start) / len(self.actions)) + 1,
            int(start + index * (self.layout_height - start) / len(self.actions)) + 1,
        )

    def _open_exit(self, zone: layouts.coordinate) -> bool:
        ground = (zone.x, zone.y, 0)
        return self.layout.is_empty_tile(ground) or (
            self.layout.is_empty_tile((zone.x, zone.y, 1))
            and self.layout.find_object(ground) not in self.node_dict.values()
        )

    def _fanout_fits(self, x: int, y: int) -> bool:
        """Check each outgoing branch can still leave this splitter."""
        exits = self.layout.outgoing_clocked_zones((x, y))
        # A wire can still be crossed. Do not require both exits to be empty on the ground layer.
        if sum(self._open_exit(tile) for tile in exits) < 2:
            return False
        if self.clocking_scheme == "2DDWave":
            # Unary children must occupy adjacent tiles. Account for growth before each is placed.
            for needed, index in enumerate(self._local_children[self.actions[self.current_node]], 1):
                width, height = self._wave_bounds(index)
                if sum(t.x < width and t.y < height and self.layout.is_empty_tile(t) for t in exits) < needed:
                    return False
        return True

    def action_masks(self) -> list[bool]:
        """Return the legal tiles in action order and mark unroutable episodes for termination."""
        self._action_mask_count = None
        if self.current_node >= len(self.actions):
            return [True] * self.action_space.n

        inputs = self._preceding_nodes[self.current_node]
        gate = self.node_to_action[self.actions[self.current_node]]
        wave = self.clocking_scheme == "2DDWave"
        width, height = self.layout_width, self.layout_height
        self.layout_mask_width, self.layout_mask_height = self._wave_bounds(self.current_node)

        # The action index is x + y * width, so x varies fastest.
        mask = np.zeros((width, height), dtype=bool, order="F")
        if gate in {"INPUT", "OUTPUT"}:
            if not wave:
                if self.clocking_scheme not in {"USE", "RES", "ESR"}:
                    msg = f"Unsupported clocking scheme: {self.clocking_scheme}"
                    raise ValueError(msg)
                mask[0, :] = mask[-1, :] = True
                mask[:, 0] = mask[:, -1] = True
            elif gate == "INPUT":
                mask[0, : self.layout_mask_height] = True
                mask[: self.layout_mask_width, 0] = True
            else:
                loc = self.layout.get_tile(self.node_dict[inputs[0]])
                mask[-1, max(0, loc.y - 1) : self.layout_mask_height] = True
                mask[max(0, loc.x - 1) : self.layout_mask_width, -1] = True
        elif len(inputs) == 1:
            loc = self.layout.get_tile(self.node_dict[inputs[0]])
            for zone in self.layout.outgoing_clocked_zones(loc):
                if wave:
                    if (
                        zone.x < self.layout_mask_width
                        and zone.y < self.layout_mask_height
                        and self.layout.is_empty_tile((zone.x, zone.y, 0))
                    ):
                        mask[zone.x, zone.y] = True
                else:
                    if 0 <= zone.x < width and 0 <= zone.y < height and self.layout.is_empty_tile((zone.x, zone.y, 0)):
                        mask[zone.x, zone.y] = True
                    for second in self.layout.outgoing_clocked_zones((zone.x, zone.y, 0)):
                        if (
                            0 <= second.x < width
                            and 0 <= second.y < height
                            and self.layout.is_empty_tile((second.x, second.y, 0))
                        ):
                            mask[second.x, second.y] = True
        elif len(inputs) == 2:
            if wave:
                first, second = (self.layout.get_tile(self.node_dict[node]) for node in inputs)
                min_x = max(first.x, second.x) + (first.x == second.x)
                min_y = max(first.y, second.y) + (first.y == second.y)
                mask[min_x : self.layout_mask_width, min_y : self.layout_mask_height] = True
            else:
                mask.fill(True)

        mask &= self.occupied_tiles == 0
        for position in self.tried_positions:
            mask[position] = False
        if gate == "FAN-OUT":
            for x, y in zip(*mask.nonzero(), strict=True):
                mask[x, y] = self._fanout_fits(int(x), int(y))
        if not mask.any():
            # The policy needs at least one action. step() will end the episode without placing it.
            self.placement_possible = False
            return [True] * self.action_space.n
        if not self._can_route_remaining_outputs():
            self.placement_possible = False
        if self.current_tries == 0:
            # Only hand the count to the next step; feasibility is recomputed on every mask request.
            self._action_mask_count = (
                id(self.layout),
                self.current_node,
                self.current_tries,
                int(np.count_nonzero(mask)),
            )
        return mask.ravel(order="F").tolist()

    def _can_route_remaining_outputs(self) -> bool:
        """Check that each unfinished connection can still reach a routing goal."""
        sources = []
        for node, obj in self.node_dict.items():
            fanout = self.layout.fanout_size(obj)
            if not (
                (fanout == 0 and not self.layout.is_po(obj)) or (fanout == 1 and self.node_to_action[node] == "FAN-OUT")
            ):
                continue
            tile = self.layout.get_tile(obj)
            # Check the real boundary before expanding it. A new neighbor outside the
            # grid cannot provide an exit for a blocked 2DDWave gate.
            if self.clocking_scheme == "2DDWave" and not any(
                self._open_exit(zone)
                for zone in self.layout.outgoing_clocked_zones(tile)
                if zone.x != self.layout_width and zone.y != self.layout_height
            ):
                return False
            sources.append(tile)
        if not sources:
            return True

        width, height = self.layout_width + 1, self.layout_height + 1
        if self.clocking_scheme in {"RES", "ESR"}:
            if width % 4 == 1:
                width += 1
            elif height % 4 == 2:
                height += 1
        if self.clocking_scheme == "2DDWave":
            goals = [(min(self.layout_width, self.layout_mask_width), min(self.layout_height, self.layout_mask_height))]
        elif width % 2 == 0:
            goals = [(0 if height % 2 == 0 else width - 1, height - 1)]
        else:
            goals = [(width - 1, 0)]
            if height % 2 == 0:
                goals.append((0, height - 1))

        # A* reads the layout. All sources can share the same temporary border.
        self.layout.resize((width, height, 2))
        try:
            return all(any(self._find_path(source, goal) for goal in goals) for source in sources)
        finally:
            self.layout.resize((self.layout_width, self.layout_height, 2))

    def calculate_reward(self, x: int, y: int, placed_node: bool) -> tuple[float, bool]:
        """Score the placement and save improvements, including verified terminal layouts."""
        reward = 10000.0 if self.current_node == len(self.actions) else float(placed_node)
        if placed_node and self.clocking_scheme == "2DDWave":
            reward *= 1 - ((x + y) / (self.layout_mask_width * self.layout_mask_height))

        complete = self.current_node == len(self.actions)
        done = bool(complete or not self.placement_possible)
        improved = self.current_node > self.max_placed_nodes
        metrics = {}
        equivalent = None
        if complete:
            initial_width, initial_height = self.layout.width(), self.layout.height()
            target_equivalent = None
            if not self.target_reproduced and self.reported_dimensions == [initial_width, initial_height]:
                # A smaller optimized result alone does not prove the reported starting grid.
                target_equivalent = verification.equivalence_checking(self.layout, self.network).name
                if target_equivalent in {"STRONG", "WEAK"}:
                    output = Path("layouts")
                    output.mkdir(parents=True, exist_ok=True)
                    target = output / f"{self.function}_{self.clocking_scheme}_reported_target.fgl"
                    temporary = target.with_suffix(".tmp.fgl")
                    layout_io.write_fgl_layout(self.layout, str(temporary))
                    temporary.replace(target)
                    self.target_reproduced = True
                    self.target_equivalent = target_equivalent
                    if self.on_target is not None:
                        self.on_target(self)
            if self.optimize:
                physical_design.post_layout_optimization(self.layout)
            if target_equivalent is not None and not self.optimize:
                equivalent = target_equivalent
            else:
                equivalent = verification.equivalence_checking(self.layout, self.network).name
            self._candidate_verified = equivalent in {"STRONG", "WEAK"}
            metrics = {
                "width": self.layout.width(),
                "height": self.layout.height(),
                "area": self.layout.width() * self.layout.height(),
                "wires": self.layout.num_wires(),
                "crossings": self.layout.num_crossings(),
                "initial_width": initial_width,
                "initial_height": initial_height,
                "initial_area": initial_width * initial_height,
            }
            if self._candidate_verified:
                if self.first_solution_time is None:
                    self.first_solution_time = time() - self.start
                improved = not self.verified_solution or tuple(
                    metrics[key] for key in ("area", "wires", "crossings")
                ) < tuple(self.best_metrics[key] for key in ("area", "wires", "crossings"))
            else:
                improved = improved and not self.verified_solution
            if self.verbose:
                print(f"Complete candidate after {time() - self.start:.2f}s; equivalence: {equivalent}")

        if improved:
            if self.verbose:
                print(f"New best placement: {self.current_node}/{len(self.actions)} ({time() - self.start:.2f}s)")
            if self.verbose == 1:
                print(self.layout)
            self._stalled_episodes = 0
            self.max_placed_nodes = self.current_node
            self.placement_times.append(time() - self.start)
            self.equivalent = equivalent
            self.best_metrics = metrics
            pending = None
            if complete and self._candidate_verified:
                self.verified_solution = True
                if self.on_best is not None:
                    # Technology files change before the callback publishes the matching FGL and metadata.
                    # Leave the marker in place if either writer fails or the worker is killed.
                    pending = Path("layouts").absolute() / f".layout-{uuid4().hex}.pending"
                    pending.parent.mkdir(exist_ok=True)
                    pending.touch(exist_ok=False)
                self.save_layout()
            if self.on_best is not None:
                # VecEnv resets terminal layouts immediately after step(), so snapshot here.
                self.on_best(self)
            if pending is not None:
                pending.unlink()

        return float(reward), done

    def render(self) -> None:
        """Render current placement (not implemented)."""
