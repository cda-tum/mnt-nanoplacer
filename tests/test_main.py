import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from stable_baselines3.common.callbacks import ConvertCallback

from mnt.nanoplacer.main import create_layout, start

MODEL = Path("models/ppo_Gate-level_trindade16_mux21_2DDWave_3x4.zip")


@pytest.fixture
def training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    with patch("mnt.nanoplacer.main.NanoPlacementEnv") as env, patch("mnt.nanoplacer.main.MaskablePPO") as ppo:
        env.return_value.actions = range(9)
        yield env, ppo


@pytest.mark.parametrize("budget", [0, -1, True, 1.5, float("nan"), float("inf"), "100"])
def test_invalid_budget_cannot_replace_a_checkpoint(training, tmp_path: Path, budget) -> None:
    env, ppo = training
    MODEL.parent.mkdir()
    MODEL.write_bytes(b"saved checkpoint")
    with pytest.raises(ValueError, match="positive integer"):
        create_layout(minimal_layout_dimension=False, time_steps=budget)
    env.assert_not_called()
    ppo.assert_not_called()
    assert MODEL.read_bytes() == b"saved checkpoint"
    assert list(tmp_path.iterdir()) == [tmp_path / "models"]


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_create_layout_rejects_seed_before_setup(training, tmp_path: Path, seed) -> None:
    env, _ = training
    with pytest.raises(ValueError, match="Seed must be between 0 and 4294967295"):
        create_layout(seed=seed)
    env.assert_not_called()
    assert not any(tmp_path.iterdir())


def test_create_layout_starts_and_saves_a_new_model(training) -> None:
    env, ppo = training
    create_layout(minimal_layout_dimension=False, time_steps=42)
    ppo.assert_called_once_with(
        "MlpPolicy", env.return_value, batch_size=512, verbose=0, gamma=0.995, learning_rate=0.001
    )
    run = Path("tensorboard/Gate-level_trindade16_mux21_2DDWave_3x4/MaskablePPO_1")
    assert list(run.glob("events.out.tfevents.*"))
    ppo.return_value.learn.assert_called_once_with(total_timesteps=42, log_interval=1, reset_num_timesteps=True)
    ppo.return_value.save.assert_called_once()
    assert MODEL.is_file()
    assert Path("layouts").is_dir()


@pytest.mark.parametrize(("nodes", "expected"), [(9, 10_000), (26, 26_000), (10_001, 10_000_000)])
def test_create_layout_defaults_to_network_size(training, nodes: int, expected: int) -> None:
    env, ppo = training
    env.return_value.actions = range(nodes)
    create_layout()
    assert ppo.return_value.learn.call_args.kwargs["total_timesteps"] == expected


@pytest.mark.parametrize("resume", [False, True])
def test_optional_seed_and_gui_hooks(training, resume: bool) -> None:
    env, ppo = training
    MODEL.parent.mkdir()
    MODEL.touch()
    on_best, callback = Mock(), Mock()
    create_layout(
        minimal_layout_dimension=False,
        reset_model=not resume,
        time_steps=8,
        seed=42,
        on_best=on_best,
        callback=callback,
    )
    assert env.call_args.kwargs["on_best"] is on_best
    if resume:
        ppo.assert_not_called()
        ppo.load.assert_called_once_with(MODEL, env=env.return_value)
        model = ppo.load.return_value
        model.set_random_seed.assert_called_once_with(42)
    else:
        ppo.load.assert_not_called()
        model = ppo.return_value
        assert ppo.call_args.kwargs["seed"] == 42
    model.learn.assert_called_once_with(
        total_timesteps=8, log_interval=1, reset_num_timesteps=not resume, callback=callback
    )
    model.save.assert_called_once()
    assert MODEL.is_file()


@pytest.mark.parametrize(
    ("settings", "dimensions"),
    [({"benchmark": "ISCAS85", "function": "c17"}, (7, 7)), ({"technology": "SiDB", "clocking_scheme": "USE"}, (4, 3))],
)
def test_create_layout_uses_published_dimensions(training, settings, dimensions) -> None:
    env, _ = training
    create_layout(**settings, time_steps=1)
    args = env.call_args.kwargs
    assert args["clocking_scheme"] == "2DDWave"
    assert (args["layout_width"], args["layout_height"]) == dimensions


def test_create_layout_rejects_unknown_minimal_dimensions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="No predefined layout dimensions"):
        create_layout(clocking_scheme="ESR")


@pytest.mark.parametrize("resume", [False, True])
def test_routing_fallback_uses_separate_checkpoints(training, resume: bool) -> None:
    env, ppo = training
    MODEL.parent.mkdir()
    MODEL.touch()
    fallback = MODEL.with_stem(MODEL.stem + "_routing-fallback")
    if resume:
        fallback.touch()
    create_layout(minimal_layout_dimension=False, time_steps=8, reset_model=False, routing_fallback=True)
    assert env.call_args.kwargs["routing_fallback"] is True
    if resume:
        ppo.assert_not_called()
        ppo.load.assert_called_once_with(fallback, env=env.return_value)
        model = ppo.load.return_value
        model.set_random_seed.assert_not_called()
    else:
        ppo.load.assert_not_called()
        model = ppo.return_value
    model.learn.assert_called_once_with(total_timesteps=8, log_interval=1, reset_num_timesteps=not resume)
    assert list(Path("tensorboard").glob("*3x4_routing-fallback/MaskablePPO_1/events.out.tfevents.*"))
    model.save.assert_called_once()
    assert fallback.is_file()


@pytest.mark.parametrize("with_callback", [False, True])
def test_stop_on_verified_solution_preserves_callback_and_checkpoint(training, with_callback: bool) -> None:
    env, ppo = training
    env.return_value.verified_solution = False
    on_step = Mock(return_value=True)
    callback = ConvertCallback(on_step) if with_callback else None
    model = ppo.return_value
    model.num_timesteps = 0

    def learn(**kwargs: object) -> None:
        training_callback = kwargs["callback"]
        training_callback.init_callback(model)
        assert training_callback.on_step() is True
        env.return_value.verified_solution = True
        assert training_callback.on_step() is False

    model.learn.side_effect = learn
    create_layout(minimal_layout_dimension=False, stop_on_solution=True, callback=callback)
    assert on_step.call_count == (2 if with_callback else 0)
    model.save.assert_called_once()
    assert MODEL.is_file()


def test_cli_defaults_to_automatic_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["mnt.nanoplacer"])
    with patch("mnt.nanoplacer.main.create_layout") as create:
        start()
    assert create.call_args.kwargs["time_steps"] is None


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--time-steps", "0", "a positive integer"),
        ("--time-steps", "-1", "a positive integer"),
        ("--seed", "-1", "between 0 and 4294967295"),
        ("--seed", str(2**32), "between 0 and 4294967295"),
    ],
)
def test_cli_rejects_invalid_budget_and_seed(monkeypatch, capsys, option, value, message) -> None:
    monkeypatch.setattr(sys, "argv", ["mnt.nanoplacer", option, value])
    with patch("mnt.nanoplacer.main.create_layout") as create, pytest.raises(SystemExit) as exc:
        start()
    assert exc.value.code == 2
    assert f"{option} must be {message}" in capsys.readouterr().err
    create.assert_not_called()


def test_start_forwards_cli_arguments_by_keyword(monkeypatch: pytest.MonkeyPatch) -> None:
    command = (
        "mnt.nanoplacer --benchmark TOY --function xor2 --clocking-scheme USE --technology QCA "
        "--minimal-layout-dimension --layout-width 8 --layout-height 9 --time-steps 12 --reset-model "
        "--verbose 3 --optimize --routing-fallback --seed 42 --stop-on-solution --no-beam-search"
    )
    monkeypatch.setattr(sys, "argv", command.split())
    with patch("mnt.nanoplacer.main.create_layout") as create:
        start()

    create.assert_called_once_with(
        benchmark="TOY",
        function="xor2",
        clocking_scheme="USE",
        technology="QCA",
        minimal_layout_dimension=True,
        layout_width=8,
        layout_height=9,
        time_steps=12,
        reset_model=True,
        verbose=3,
        optimize=True,
        routing_fallback=True,
        beam_search=False,
        seed=42,
        stop_on_solution=True,
    )
