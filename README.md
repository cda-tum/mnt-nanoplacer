[![PyPI](https://img.shields.io/pypi/v/mnt.nanoplacer?logo=pypi&style=flat-square)](https://pypi.org/project/mnt.nanoplacer/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/github/actions/workflow/status/cda-tum/mnt-nanoplacer/deploy.yml?branch=main&style=flat-square&logo=github&label=python)](https://github.com/cda-tum/mnt-nanoplacer/actions/workflows/deploy.yml)
[![Ruff](https://img.shields.io/badge/lint%20%26%20format-Ruff-D7FF64?style=flat-square&logo=ruff)](https://docs.astral.sh/ruff/)

# NanoPlaceR: Reinforcement-learning placement and routing for FCN

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cda-tum/mnt-nanoplacer/main/docs/_static/mnt_light.svg" width="60%">
    <img src="https://raw.githubusercontent.com/cda-tum/mnt-nanoplacer/main/docs/_static/mnt_dark.svg" width="60%" alt="Munich Nanotech Toolkit logo">
  </picture>
</p>

NanoPlaceR is an open-source placement and routing tool for field-coupled nanocomputing (FCN). It uses masked
Proximal Policy Optimization (PPO) to choose a tile for each logic element and A\* search to route its inputs.
The [published experiments](#references) report layouts for networks of roughly 200 gates and an area reduction
of about 50% compared with the heuristic baseline.

![Overview of the NanoPlaceR methodology](https://raw.githubusercontent.com/cda-tum/mnt-nanoplacer/main/docs/_static/lbr.png)

## Installation

NanoPlaceR supports Python 3.11 through 3.14 and requires `mnt.pyfiction` 0.9.x.

### Install the app with uv (recommended)

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer to install both interfaces
and launch the [browser interface](#browser-interface). Omit `[gui]` for the command-line interface (CLI) alone.

```console
uv tool install --python 3.13 "mnt.nanoplacer[gui]"
mnt.nanoplacer.gui
```

uv downloads Python 3.13 if needed and manages an isolated environment without manual activation.
If the commands are missing from your PATH, run `uv tool update-shell` and restart your terminal.
Update the app with `uv tool upgrade mnt.nanoplacer`.

To try the GUI without installing the tool permanently, use `uvx`. It caches dependencies after the first run.

```console
uvx --python 3.13 --from "mnt.nanoplacer[gui]" mnt.nanoplacer.gui
```

### Install the Python library

To import NanoPlaceR from Python, install it in your project environment. The isolated tool exposes only its commands.

```console
uv venv --python 3.13
uv pip install --python .venv mnt.nanoplacer
uv run --no-project --python .venv python -c "from mnt.nanoplacer import create_layout"
```

You can also use pip with a virtual environment.

```console
python -m venv .venv
source .venv/bin/activate
python -m pip install mnt.nanoplacer
```

For fish, activate with `source .venv/bin/activate.fish`. For Windows PowerShell, use `.venv\Scripts\Activate.ps1`.
To include the GUI, run `python -m pip install "mnt.nanoplacer[gui]"`.

## Usage

To place the `trindade16/mux21` circuit on its preset 4 × 3 grid, run the CLI with `--minimal-layout-dimension`.

```console
mnt.nanoplacer --help
mnt.nanoplacer --benchmark trindade16 --function mux21 \
  --clocking-scheme 2DDWave --technology Gate-level \
  --minimal-layout-dimension --seed 42 --verbose 1
```

This Python example trains a fresh agent on a custom 3 × 4 grid and exports the first verified layout as QCA.

```python
from mnt.nanoplacer import create_layout

create_layout(
    benchmark="trindade16",
    function="mux21",
    clocking_scheme="2DDWave",
    technology="QCA",
    minimal_layout_dimension=False,
    layout_width=3,
    layout_height=4,
    time_steps=None,
    reset_model=True,
    verbose=1,
    optimize=True,
    seed=42,
    stop_on_solution=True,
)
```

| Setting | CLI default | Python default |
| --- | --- | --- |
| Grid | 3 × 4. Pass `--minimal-layout-dimension` for the preset grid. | Preset grid. Set `minimal_layout_dimension=False` for a custom grid. |
| Training | Resume a matching model if available. Pass `--reset-model` to start fresh. | Start fresh. Set `reset_model=False` to resume if available. |
| Post-layout optimization | Off. Enable with `--optimize`. | On. Disable with `optimize=False`. |

Presets are verified starting grids. They can improve on published dimensions and carry no guarantee of optimality.
For example, the `fontes18/2bitAdderMaj` preset on `2DDWave` is 23 × 23. To reproduce the book's 29 × 28
or the thesis's 29 × 29 experiment, specify the original grid explicitly.

Choose a custom grid if the circuit and clocking scheme have no preset. On the CLI, set
`--layout-width` and `--layout-height`. NanoPlaceR rejects circuits with constant-driven gates or outputs,
including `ISCAS85/c2670`, before training.

Supported clocking schemes are `2DDWave`, `USE`, `RES` and `ESR`. Only `2DDWave` supports post-layout
optimization. SiDB always uses `2DDWave` during training.

### Training budget and stopping

All interfaces default to 1,000 timesteps per placement node, with a minimum of 10,000 and a cap of 10 million.
The count includes inputs, outputs and fanout nodes after substitution. For example, `trindade16/mux21` has 9 nodes
(10,000 steps) and `fontes18/parity` has 150 (150,000 steps). Both the automatic budget and the preset grid
are starting points. A run can finish without finding a solution. PPO may exceed the budget to finish a rollout.

Override the budget with a positive integer via `--time-steps` or `time_steps` (default `None`). Seeds must be
integers from 0 through 4,294,967,295. The CLI and Python API validate both settings before creating folders
or changing checkpoints.

NanoPlaceR verifies complete gate layouts against the circuit. Strong equivalence requires matching logic and
throughput. Weak equivalence means the logic matches but throughput differs. Both count as verified.

Use `--stop-on-solution` or `stop_on_solution=True` to stop and save a checkpoint at the first verified solution.
Otherwise, training continues and NanoPlaceR keeps the verified layout with the smallest area, breaking ties by
wire count and then crossing count. This ranking is independent of the PPO reward.

If PPO finishes its budget without a verified layout, NanoPlaceR runs policy-guided beam search on the same grid.
For each partial layout, the trained policy scores the legal tiles for the next gate. The search also explores
other legal choices and favors short routes. NanoPlaceR verifies the winning placement before export.
This adds at most one search attempt per requested training step, up to 50,000 attempts. Search attempts do
not train the agent or change its checkpoint. The GUI labels these solutions separately. For PPO-only experiments,
use `--no-beam-search` or `beam_search=False` in Python.

### Layouts and training files

Runs save layouts in `layouts/`, agents in `models/` and scalar metrics in `tensorboard/`. To view the metrics,
run `tensorboard --logdir tensorboard/` from the run directory using a separate environment with TensorBoard installed.

| Technology | Files for a verified solution |
| --- | --- |
| `Gate-level` | Gate layout in FGL v2 (`.fgl`) |
| `QCA` | QCA cell drawing (`.svg`). If QCA ONE cannot map a gate, as in `trindade16/FA`, NanoPlaceR saves the verified gate layout (`.fgl`) and warns you. |
| `SiDB` | Hexagonal gate layout (`.dot`), Bestagon cell drawing (`.svg`) and SiQAD design (`.sqd`) |

With `--technology SiDB`, NanoPlaceR verifies the gate layout before converting it to a hexagonal grid.
The SVG omits empty lattice sites. The SiQAD file contains the geometry without input or output labels for
simulation. If cell mapping fails, NanoPlaceR logs the reason and keeps the gate layout. Repeated SiDB runs
in one directory use numbered filenames such as `mux21_2_ROW_sidb.dot` to keep each set together.

The GUI also saves `layout.fgl` for verified solutions in every technology. To read FGL v2 files,
use fiction 0.9.0 or newer with support for the layout's topology and clocking scheme.

## Browser interface

Run `mnt.nanoplacer.gui` to open the local interface at `http://127.0.0.1:5056`. The server binds to loopback
for use on one workstation. Use `--port 5057` to change the port, `--no-browser` to suppress automatic opening
or `--runs-dir PATH` to choose a storage directory. Press Ctrl+C to stop the server.

1. Choose a bundled circuit, technology and clocking scheme. Clear **Use preset grid** to enter a custom grid
   up to 128 × 128 tiles. The GUI requires at least one tile per placement node. Routing usually needs extra space.
2. To override the [default budget](#training-budget-and-stopping), clear **Automatic timestep budget** and
   enter a value from 1 to 10 million steps.
3. In **Advanced settings**, choose a seed, enable early stopping, adjust optimization or resume a model.
   Choose up to ten consecutive seeds for a series. Each seed gets a fresh agent and its own budget.
4. Select **Start experiment** or **Start seed series**. Each GUI instance runs one training worker at a time.

Circuit sizing runs separately with a 10-second timeout and caches successful results so progress and stop
controls stay responsive. Stopping cancels the active run and queued seeds, even while you view a saved run.
The GUI requests a final checkpoint. If a native operation blocks the save, the GUI terminates the worker
after a short grace period.

### Inspect results

The canvas shows the best placement and its clock phases, distinguishing complete candidates from verified
solutions. Replay stores up to 128 sampled improvements. Use the slider or **Play** to inspect saved frames.
**Live** returns to the current best even after recording fills up. For a finished run, choose **Latest**.
Expand the canvas or download a lossless PNG of the whole layout at any zoom level.

- **Layout statistics** follows the verified layout on screen, including during replay. It shows gates, ports,
  wires, fanouts, crossings and design-rule checks. The critical path counts gates, wires and terminals along
  the longest output path. Cycles per result measures throughput. Timing can be unavailable if design rules fail.
- **Training statistics** plots a rolling mean return over up to 100 completed episodes against timesteps in
  this run. It shows placement progress, dimensions before and after optimization, wires, crossings and verified
  episodes. These success counts come from training and cannot establish performance on independent tests.
- **Preset grid reproduced** requires a verified layout at the exact preset width and height **before**
  optimization. NanoPlaceR saves it as `*_reported_target.fgl`. A smaller layout optimized from another grid
  does not establish this result. Older runs without this evidence show an unknown result.

The GUI counts PPO epochs for this run and the checkpoint's lifetime. Each epoch can include multiple optimizer
steps. Check the first solution's timestep and epoch count to see whether a fresh agent found it before training.

### Compare and resume experiments

**History** lets you inspect and compare runs during training. By default, each run has a folder under
`nanoplacer-runs/` in your working directory. Settings, resolved budget, manifest, log, previews, layouts and
checkpoints persist across server restarts. Older runs can only show the metrics and replay frames they recorded.

**Compare experiments** shows requested and actual timesteps, layout quality and timing. The matching filter
uses circuit, clocking, technology, grid, budget, optimization, stopping rule and fresh or resumed training.
Summaries also separate different circuit hashes, software versions and source checkpoints.
Only the first completed fresh run per seed counts toward verification rates. Repeats, resumes, failures,
cancellations and unfinished runs appear separately.

After the worker finishes, open **Downloads and log** for layouts, models, a sampled reward CSV, metadata JSON
or an experiment ZIP. The JSON includes `status.layout_analysis` and a manifest with Python and package versions,
the circuit hash and, for resumed runs, the source checkpoint identity and hash. A seed and manifest help reproduce
an experiment, but results can vary across hardware and software versions.

When training is idle, select **Repeat settings** for a fresh run or **Continue this run** to copy the selected
checkpoint into a new run. Set the additional timestep budget and select **Resume** for that circuit.
The original files stay unchanged. **Resume saved model** without a selected source uses the latest compatible
checkpoint. The circuit, technology, clocking scheme and grid must match. Changes to the circuit hash or software
versions trigger warnings. Keep only trusted model files in local run folders.

The GUI replaces `models/recovery.zip` atomically about every 60 seconds, subject to delays during native operations.
It saves a final checkpoint on completion or graceful cancellation and shows save status and errors. Failed saves
leave the previous checkpoint intact. Interrupted runs stay stopped until you resume them in a new episode.

## Development

From a clone of this repository, create an editable installation, run the tests and launch the GUI.

```console
uv venv --python 3.13
uv pip install --python .venv -e ".[gui,test]"
uv run --no-project --python .venv python -m pytest
uv run --no-project --python .venv mnt.nanoplacer.gui
```

With pip, activate a virtual environment, run `python -m pip install -e ".[gui,test]"` and then `python -m pytest`.
Editable installs share the `mnt` namespace with pyfiction without modifying its files.

```text
src/mnt/nanoplacer/
├── benchmarks/                   Verilog benchmark circuits
├── main.py                       Python and command-line entry points
├── gui.py                        Local server and experiment management
├── gui_worker.py                 Training worker and layout analysis
└── placement_envs/
    ├── nano_placement_env.py     Gymnasium placement environment
    ├── recovery.py               Policy-guided beam search
    └── utils/
        ├── layout_dimensions.py  Verified starting grids
        └── placement_utils.py    Network and action helpers
tests/                            Unit and integration tests
```

Run the Chromium smoke test in the development environment with Playwright.

```console
uv pip install --python .venv pytest-playwright
uv run --no-project --python .venv python -m playwright install chromium
uv run --no-project --python .venv python -m pytest tests/browser_smoke.py
```

The test uses temporary data, starts a worker, waits for progress, stops training and exports the run.
It requires no successful layout. CI retains failure traces for seven days.

CI builds with uv and setuptools. Linux jobs test a pip source installation on Python 3.11, a uv wheel
installation on 3.14, `uv tool install` and `uvx`. Windows x64 and macOS Arm jobs check the wheel on Python 3.13.
The [macOS check](.github/workflows/ci-macos.yml) is advisory due to
[hosted runner capacity](https://github.com/actions/runner-images/issues/15291). On pull requests, pushes to
`main` and weekly, [integration checks](.github/workflows/checks.yml) run the browser test and audit freshly
resolved runtime dependencies, including transitive dependencies, with `pip-audit`.

### Search-performance experiments

NanoPlaceR tries up to 16 destinations per gate before restarting an episode. It checks that a fanout
can feed both branches, allowing wire crossings and accounting for when adjacent gates become placeable.
On 2DDWave, after 128 episodes without improving the placement count, the starting coordinate limit
switches between 8 and 4. Each region grows toward the full grid over the course of the episode.

When the first input route blocks the second, `routing_fallback=True` in Python or `--routing-fallback` on the CLI
retries the inputs in reverse order. Extra attempts can cost time and may yield no improvement. This experiment
uses separate checkpoints and TensorBoard logs. The GUI uses the default routing order.

To compare default routing with the fallback, run the paired benchmark on an idle machine. Use a new output
directory and a trusted local Git revision compatible with the installed pyfiction API. The script runs the
baseline revision's environment with utilities from the current checkout.

```console
uv run --no-project --python .venv python scripts/benchmark_search.py \
  --baseline-ref HEAD --trace-steps 0 --routing-fallback \
  --circuits trindade16/mux21 fontes18/cm82a_5 \
  --seeds 42 43 44 --seconds 30 --output /tmp/nanoplacer-benchmark
```

Each pair uses fresh agents, the usual PPO settings, one CPU thread and equal wall-clock budgets. Timing includes
PPO updates and excludes setup. `results.json` records source identity, dependency versions, steps per second,
verified layout quality and deadline overruns.

Use `--trace-steps 0` when search behavior intentionally differs. For changes expected to preserve behavior, omit
both `--routing-fallback` and `--trace-steps`. The script feeds both environments identical masked actions and checks
masks, observations, rewards, termination and layout state, ignoring version-specific diagnostics.

## References

If you use NanoPlaceR in your work, please cite both publications.

- [Late Breaking Results From Hybrid Design Automation for Field-coupled Nanotechnologies (DAC 2023)](https://www.cda.cit.tum.de/files/eda/2023_dac_late_breaking_results_from_hybrid_design_automation_for_field_coupled_nanotechnologies.pdf)
- [Thinking Outside the Clock: Physical Design for Field-coupled Nanocomputing with Deep Reinforcement Learning (ISQED 2024)](https://www.cda.cit.tum.de/files/eda/2024_isqed_thinking_outside_the_clock_physical_design_for_field-coupled_nanocomputing_with_deep_reinforcement_learning.pdf)

```bibtex
@INPROCEEDINGS{hofmann2023nanoplacer,
  author        = {S. Hofmann and M. Walter and L. Servadei and R. Wille},
  title         = {{Late Breaking Results From Hybrid Design Automation for Field-coupled Nanotechnologies}},
  booktitle     = {{2023 60th ACM/IEEE Design Automation Conference (DAC)}},
  year          = {2023},
}
```

```bibtex
@INPROCEEDINGS{hofmann2024nanoplacer,
  author        = {S. Hofmann and M. Walter and L. Servadei and R. Wille},
  title         = {{Thinking Outside the Clock: Physical Design for Field-coupled Nanocomputing with Deep Reinforcement Learning}},
  booktitle     = {{2024 25th International Symposium on Quality Electronic Design (ISQED)}},
  year          = {2024},
}
```
