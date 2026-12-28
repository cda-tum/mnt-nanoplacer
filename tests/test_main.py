import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from stable_baselines3.common.callbacks import ConvertCallback

from mnt.nanoplacer.main import _save_checkpoint, create_layout, start


@pytest.mark.parametrize("budget", [0, -1, True, 1.5, float("nan"), float("inf"), "100"])
def test_invalid_budget_cannot_replace_a_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget) -> None:
    monkeypatch.chdir(tmp_path)
    model_path = Path("models/ppo_Gate-level_trindade16_mux21_2DDWave_3x4.zip")
    model_path.parent.mkdir()
    model_path.write_bytes(b"saved checkpoint")
    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv") as env,
        patch("mnt.nanoplacer.main.MaskablePPO") as ppo,
        pytest.raises(ValueError, match="positive integer"),
    ):
        create_layout(minimal_layout_dimension=False, time_steps=budget)
    env.assert_not_called()
    ppo.assert_not_called()
    assert model_path.read_bytes() == b"saved checkpoint"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["models"]


def test_create_layout_starts_and_saves_a_new_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    env = Mock()
    model = Mock()

    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv", return_value=env),
        patch("mnt.nanoplacer.main.MaskablePPO", return_value=model) as ppo,
    ):
        create_layout(minimal_layout_dimension=False, time_steps=42, reset_model=True)

    ppo.assert_called_once_with(
        "MlpPolicy",
        env,
        batch_size=512,
        verbose=0,
        gamma=0.995,
        learning_rate=0.001,
    )
    run = Path("tensorboard/Gate-level_trindade16_mux21_2DDWave_3x4/MaskablePPO_1")
    assert list(run.glob("events.out.tfevents.*"))
    model.learn.assert_called_once_with(total_timesteps=42, log_interval=1, reset_num_timesteps=True)
    model.save.assert_called_once()
    assert Path("models/ppo_Gate-level_trindade16_mux21_2DDWave_3x4.zip").exists()
    assert all((tmp_path / directory).is_dir() for directory in ("layouts", "models", "tensorboard"))


def test_create_layout_resumes_the_saved_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    model_path = Path("models/ppo_Gate-level_trindade16_mux21_2DDWave_3x4.zip")
    model_path.parent.mkdir()
    model_path.touch()
    env = Mock()
    model = Mock()

    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv", return_value=env),
        patch("mnt.nanoplacer.main.MaskablePPO") as ppo,
    ):
        ppo.load.return_value = model
        create_layout(minimal_layout_dimension=False, time_steps=42, reset_model=False)

    ppo.assert_not_called()
    ppo.load.assert_called_once_with(model_path, env=env)
    model.learn.assert_called_once_with(total_timesteps=42, log_interval=1, reset_num_timesteps=False)
    model.save.assert_called_once()
    assert model_path.exists()


@pytest.mark.parametrize(("nodes", "expected"), [(9, 10_000), (26, 26_000), (10_001, 10_000_000)])
def test_create_layout_defaults_to_network_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nodes: int, expected: int
) -> None:
    monkeypatch.chdir(tmp_path)
    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv", return_value=Mock(actions=range(nodes))),
        patch("mnt.nanoplacer.main.MaskablePPO") as ppo,
    ):
        create_layout()
    assert ppo.return_value.learn.call_args.kwargs["total_timesteps"] == expected


def test_cli_defaults_to_automatic_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["mnt.nanoplacer"])
    with patch("mnt.nanoplacer.main.create_layout") as create:
        start()
    assert create.call_args.kwargs["time_steps"] is None


@pytest.mark.parametrize("budget", ["0", "-1"])
def test_cli_rejects_invalid_budget(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, budget: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["mnt.nanoplacer", "--time-steps", budget])
    with patch("mnt.nanoplacer.main.create_layout") as create, pytest.raises(SystemExit) as exc:
        start()
    assert exc.value.code == 2
    assert "--time-steps must be a positive integer" in capsys.readouterr().err
    create.assert_not_called()


@pytest.mark.parametrize("resume", [False, True])
def test_optional_seed_and_gui_hooks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool) -> None:
    monkeypatch.chdir(tmp_path)
    model_path = Path("models/ppo_Gate-level_trindade16_mux21_2DDWave_3x4.zip")
    model_path.parent.mkdir()
    model_path.touch()
    on_best, callback = Mock(), Mock()
    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv") as env,
        patch("mnt.nanoplacer.main.MaskablePPO") as ppo,
    ):
        create_layout(
            minimal_layout_dimension=False,
            reset_model=not resume,
            time_steps=8,
            seed=42,
            on_best=on_best,
            callback=callback,
        )
    assert env.call_args.kwargs["on_best"] is on_best
    model = ppo.load.return_value if resume else ppo.return_value
    if resume:
        model.set_random_seed.assert_called_once_with(42)
    else:
        assert ppo.call_args.kwargs["seed"] == 42
    model.learn.assert_called_once_with(
        total_timesteps=8, log_interval=1, reset_num_timesteps=not resume, callback=callback
    )
    model.save.assert_called_once()
    assert model_path.exists()


def test_create_layout_uses_iscas85_dimensions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv") as env,
        patch("mnt.nanoplacer.main.MaskablePPO"),
    ):
        create_layout(benchmark="ISCAS85", function="c17", time_steps=1)

    assert env.call_args.kwargs["layout_width"] == 7
    assert env.call_args.kwargs["layout_height"] == 7


@pytest.mark.parametrize("resume", [False, True])
def test_routing_fallback_uses_separate_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resume: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    legacy = Path("models/ppo_Gate-level_trindade16_mux21_2DDWave_3x4.zip")
    legacy.parent.mkdir()
    legacy.touch()
    fallback = legacy.with_stem(legacy.stem + "_routing-fallback")
    if resume:
        fallback.touch()
    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv") as env,
        patch("mnt.nanoplacer.main.MaskablePPO") as ppo,
    ):
        create_layout(minimal_layout_dimension=False, time_steps=8, reset_model=False, routing_fallback=True)
    assert env.call_args.kwargs["routing_fallback"] is True
    if resume:
        ppo.assert_not_called()
        ppo.load.assert_called_once_with(fallback, env=env.return_value)
        model = ppo.load.return_value
    else:
        ppo.load.assert_not_called()
        model = ppo.return_value
    assert list(Path("tensorboard").glob("*3x4_routing-fallback/MaskablePPO_1/events.out.tfevents.*"))
    model.save.assert_called_once()
    assert fallback.is_file()


@pytest.mark.parametrize("with_callback", [False, True])
def test_stop_on_verified_solution_preserves_callback_and_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_callback: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    env = Mock(verified_solution=False, actions=range(9))
    on_step = Mock(return_value=True)
    callback = ConvertCallback(on_step) if with_callback else None
    model = Mock(num_timesteps=0)

    def learn(**kwargs: object) -> None:
        training_callback = kwargs["callback"]
        training_callback.init_callback(model)
        assert training_callback.on_step() is True
        env.verified_solution = True
        assert training_callback.on_step() is False

    model.learn.side_effect = learn
    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv", return_value=env),
        patch("mnt.nanoplacer.main.MaskablePPO", return_value=model) as ppo,
    ):
        create_layout(
            minimal_layout_dimension=False,
            seed=42,
            stop_on_solution=True,
            callback=callback,
        )

    assert ppo.call_args.kwargs["seed"] == 42
    assert on_step.call_count == (2 if with_callback else 0)
    model.save.assert_called_once()
    assert Path("models/ppo_Gate-level_trindade16_mux21_2DDWave_3x4.zip").exists()


def test_checkpoint_replaces_only_a_complete_archive(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.zip"
    checkpoint.write_bytes(b"previous checkpoint")

    def failed_save(archive) -> None:
        archive.write(b"incomplete archive")
        msg = "disk failure"
        raise OSError(msg)

    with pytest.raises(OSError, match="disk failure"):
        _save_checkpoint(Mock(save=failed_save), checkpoint)
    assert checkpoint.read_bytes() == b"previous checkpoint"
    assert list(tmp_path.iterdir()) == [checkpoint]

    _save_checkpoint(Mock(save=lambda archive: archive.write(b"complete checkpoint")), checkpoint)
    assert checkpoint.read_bytes() == b"complete checkpoint"
    assert list(tmp_path.iterdir()) == [checkpoint]


def test_create_layout_uses_2ddwave_dimensions_for_sidb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv") as env,
        patch("mnt.nanoplacer.main.MaskablePPO"),
    ):
        create_layout(technology="SiDB", clocking_scheme="USE", time_steps=1)

    assert env.call_args.kwargs["clocking_scheme"] == "2DDWave"
    assert env.call_args.kwargs["layout_width"] == 4
    assert env.call_args.kwargs["layout_height"] == 3


def test_create_layout_rejects_unknown_minimal_dimensions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="No predefined layout dimensions"):
        create_layout(clocking_scheme="ESR")


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5])
def test_create_layout_rejects_seed_before_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    monkeypatch.chdir(tmp_path)
    with (
        patch("mnt.nanoplacer.main.NanoPlacementEnv") as env,
        pytest.raises(ValueError, match="Seed must be between 0 and 4294967295"),
    ):
        create_layout(seed=seed)
    env.assert_not_called()
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_start_rejects_invalid_seed_with_argument_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], seed: int
) -> None:
    monkeypatch.setattr(sys, "argv", ["mnt.nanoplacer", "--seed", str(seed)])
    with patch("mnt.nanoplacer.main.create_layout") as create, pytest.raises(SystemExit) as error:
        start()
    assert error.value.code == 2
    assert "--seed must be between 0 and 4294967295" in capsys.readouterr().err
    create.assert_not_called()


def test_start_forwards_cli_arguments_by_keyword(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mnt.nanoplacer",
            "--benchmark",
            "TOY",
            "--function",
            "xor2",
            "--clocking-scheme",
            "USE",
            "--technology",
            "QCA",
            "--minimal-layout-dimension",
            "--layout-width",
            "8",
            "--layout-height",
            "9",
            "--time-steps",
            "12",
            "--reset-model",
            "--verbose",
            "3",
            "--optimize",
            "--routing-fallback",
            "--seed",
            "42",
            "--stop-on-solution",
        ],
    )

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
        seed=42,
        stop_on_solution=True,
    )
