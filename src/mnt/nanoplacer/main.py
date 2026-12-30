from __future__ import annotations

import argparse
from contextlib import closing
from numbers import Real
from os import fdopen
from pathlib import Path
from tempfile import mkstemp
from time import time_ns
from typing import TYPE_CHECKING

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import CallbackList, ConvertCallback
from stable_baselines3.common.logger import KVWriter, configure
from stable_baselines3.common.utils import get_latest_run_id
from tensorboardX import SummaryWriter

from mnt.nanoplacer.placement_envs.nano_placement_env import NanoPlacementEnv
from mnt.nanoplacer.placement_envs.recovery import recover_layout
from mnt.nanoplacer.placement_envs.utils import layout_dimensions
from mnt.nanoplacer.placement_envs.utils.placement_utils import recommended_timesteps

if TYPE_CHECKING:
    from collections.abc import Callable

    from stable_baselines3.common.callbacks import BaseCallback


class _TrainingScalars(KVWriter):
    """Write PPO metrics in TensorBoard format without installing the dashboard."""

    def __init__(self, directory: str) -> None:
        # tensorboardX filenames have second precision. Rapid resumes must not overwrite earlier events.
        self.writer = SummaryWriter(log_dir=directory, filename_suffix=f".{time_ns()}")

    def write(self, key_values: dict[str, object], key_excluded: dict[str, tuple[str, ...]], step: int = 0) -> None:
        for key, value in key_values.items():
            if isinstance(value, Real) and "tensorboard" not in key_excluded.get(key, ()):
                self.writer.add_scalar(key, value, step)
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()


def _save_checkpoint(model: MaskablePPO, path: Path) -> None:
    """Replace a checkpoint only after its complete archive has been written."""
    descriptor, filename = mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    temporary = Path(filename)
    try:
        with fdopen(descriptor, "wb") as archive:
            model.save(archive)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def create_layout(
    benchmark: str = "trindade16",
    function: str = "mux21",
    clocking_scheme: str = "2DDWave",
    technology: str = "Gate-level",
    minimal_layout_dimension: bool = True,
    layout_width: int = 3,
    layout_height: int = 4,
    time_steps: int | None = None,
    reset_model: bool = True,
    verbose: int = 1,
    optimize: bool = True,
    *,
    seed: int | None = None,
    routing_fallback: bool = False,
    beam_search: bool = True,
    on_search: Callable[[int], bool] | None = None,
    on_best: Callable[[NanoPlacementEnv], None] | None = None,
    on_target: Callable[[NanoPlacementEnv], None] | None = None,
    callback: BaseCallback | None = None,
    stop_on_solution: bool = False,
) -> None:
    """Train a placer and save its best layout and model checkpoint.

    The Python defaults use the preset grid, a fresh model and post-layout
    optimization for 2DDWave. An omitted budget scales with the placement node count.
    The on_target callback receives the verified preset grid before optimization.
    The optional routing fallback retries both inputs in reverse order when only
    the second route fails. It uses a separate checkpoint.
    If training exhausts its budget without a verified solution, a bounded
    beam search uses the trained policy to guide placement without further training.
    Return False from on_search to cancel the search.
    """
    if time_steps is not None and (type(time_steps) is not int or time_steps <= 0):
        msg = "Timesteps must be a positive integer or None for an automatic budget"
        raise ValueError(msg)
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        msg = "Seed must be between 0 and 4294967295"
        raise ValueError(msg)
    effective_clocking_scheme = "2DDWave" if technology.lower() == "sidb" else clocking_scheme

    for folder in (Path("layouts"), Path("models")):
        folder.mkdir(parents=True, exist_ok=True)

    if minimal_layout_dimension:
        dimensions = layout_dimensions.get(effective_clocking_scheme, {}).get(benchmark, {}).get(function)
        if dimensions is None:
            msg = (
                f"No predefined layout dimensions for {benchmark}/{function} with the "
                f"{effective_clocking_scheme} clocking scheme"
            )
            raise ValueError(msg)
        layout_width, layout_height = dimensions

    env = NanoPlacementEnv(
        clocking_scheme=effective_clocking_scheme,
        technology=technology,
        layout_width=layout_width,
        layout_height=layout_height,
        benchmark=benchmark,
        function=function,
        verbose=1 if verbose in (1, 3) else 0,
        optimize=optimize,
        routing_fallback=routing_fallback,
        on_best=on_best,
        on_target=on_target,
    )
    if time_steps is None:
        time_steps = recommended_timesteps(len(env.actions))

    routing_suffix = "_routing-fallback" if routing_fallback else ""
    model_path = Path("models") / (
        f"ppo_{technology}_{benchmark}_{function}_"
        f"{'ROW' if technology.lower() == 'sidb' else effective_clocking_scheme}_"
        f"{layout_width}x{layout_height}{routing_suffix}.zip"
    )
    if reset_model or not model_path.exists():
        model = MaskablePPO(
            "MlpPolicy",
            env,
            batch_size=512,
            verbose=1 if verbose in (2, 3) else 0,
            gamma=0.995,
            learning_rate=0.001,
            **({"seed": seed} if seed is not None else {}),
        )
        reset_num_timesteps = True
    else:
        model = MaskablePPO.load(model_path, env=env)
        if seed is not None:
            model.set_random_seed(seed)
        reset_num_timesteps = False

    if stop_on_solution:
        stop_callback = ConvertCallback(lambda _locals, _globals: not env.verified_solution)
        callback = CallbackList([callback, stop_callback]) if callback is not None else stop_callback

    log_root = Path("tensorboard") / (
        f"{technology}_{benchmark}_{function}_{effective_clocking_scheme}_{layout_width}x{layout_height}{routing_suffix}"
    )
    last_run = get_latest_run_id(str(log_root), "MaskablePPO")
    run_id = last_run + 1 if reset_num_timesteps else max(1, last_run)
    log_dir = str(log_root / f"MaskablePPO_{run_id}")
    with closing(configure(log_dir, ["stdout"] if verbose in (2, 3) else [])) as logger:
        logger.output_formats.append(_TrainingScalars(log_dir))
        model.set_logger(logger)
        model.learn(
            total_timesteps=time_steps,
            log_interval=1,
            reset_num_timesteps=reset_num_timesteps,
            **({"callback": callback} if callback is not None else {}),
        )

    _save_checkpoint(model, model_path)
    # SB3 increments its timestep counter before callbacks can stop a rollout.
    # Only a completed rollout reaches the PPO update, even at the exact budget.
    if beam_search and not env.verified_solution and model.rollout_buffer.full:
        if verbose:
            print("PPO finished without a verified layout. Trying policy-guided beam search.")
        recover_layout(env, model.policy, seed, min(time_steps, 50_000), on_search)
        if verbose:
            print(f"Beam search tried {env.search_steps} placements. Verified layout: {env.verified_solution}")


def start() -> None:
    parser = argparse.ArgumentParser(description="Place and route an FCN circuit with reinforcement learning.")
    parser.add_argument(
        "-b",
        "--benchmark",
        type=str,
        choices=["fontes18", "trindade16", "EPFL", "TOY", "ISCAS85"],
        default="trindade16",
        help="Benchmark set.",
    )
    parser.add_argument(
        "-f",
        "--function",
        type=str,
        default="mux21",
        help="Logic function to generate layout for.",
    )
    parser.add_argument(
        "-c",
        "--clocking-scheme",
        "--clocking_scheme",
        type=str,
        choices=["2DDWave", "USE", "RES", "ESR"],
        default="2DDWave",
        help="Underlying clocking scheme.",
    )
    parser.add_argument(
        "-t",
        "--technology",
        type=str,
        choices=["QCA", "SiDB", "Gate-level"],
        default="Gate-level",
        help="Underlying technology (QCA, SiDB or technology-independent Gate-level).",
    )
    parser.add_argument(
        "-l",
        "--minimal-layout-dimension",
        "--minimal_layout_dimension",
        action="store_true",
        help="Use the verified grid preset for the selected circuit and clocking scheme.",
    )
    parser.add_argument(
        "-lw",
        "--layout-width",
        "--layout_width",
        type=int,
        default=3,
        help="User defined layout width.",
    )
    parser.add_argument(
        "-lh",
        "--layout-height",
        "--layout_height",
        type=int,
        default=4,
        help="User defined layout height.",
    )
    parser.add_argument(
        "-ts",
        "--time-steps",
        "--time_steps",
        type=int,
        default=None,
        help="Training timesteps (default: 1,000 per placement node, minimum 10,000, maximum 10 million).",
    )
    parser.add_argument(
        "-r",
        "--reset-model",
        "--reset_model",
        action="store_true",
        help="If True, reset saved model and train from scratch (defaults to False).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        choices=[0, 1, 2, 3],
        default=1,
        help="0: No information. 1: Print layout after every new best placement. "
        "2: Print training metrics. 3: 1 and 2 combined.",
    )
    parser.add_argument(
        "-o",
        "--optimize",
        action="store_true",
        help="If True, layout will be further optimized after placement.",
    )
    parser.add_argument(
        "--routing-fallback",
        action="store_true",
        help="Experimentally retry blocked two-input routes in reverse order; use a separate checkpoint.",
    )
    parser.add_argument(
        "--no-beam-search",
        action="store_false",
        dest="beam_search",
        help="Skip policy-guided beam search after unsuccessful training.",
    )
    parser.add_argument("--seed", type=int, help="Random seed for training and checkpoint resumption.")
    parser.add_argument(
        "--stop-on-solution",
        action="store_true",
        help="Stop training after the first equivalent layout and save the model checkpoint.",
    )
    args = parser.parse_args()
    if args.time_steps is not None and args.time_steps <= 0:
        parser.error("--time-steps must be a positive integer")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    create_layout(
        benchmark=args.benchmark,
        function=args.function,
        clocking_scheme=args.clocking_scheme,
        technology=args.technology,
        minimal_layout_dimension=args.minimal_layout_dimension,
        layout_width=args.layout_width,
        layout_height=args.layout_height,
        time_steps=args.time_steps,
        reset_model=args.reset_model,
        verbose=args.verbose,
        optimize=args.optimize,
        routing_fallback=args.routing_fallback,
        beam_search=args.beam_search,
        seed=args.seed,
        stop_on_solution=args.stop_on_solution,
    )


if __name__ == "__main__":
    start()
