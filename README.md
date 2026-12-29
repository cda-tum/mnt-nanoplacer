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

NanoPlaceR is an open-source physical-design tool for field-coupled nanocomputing (FCN). It uses masked Proximal Policy Optimization to place logic elements and routes each partial placement with A\* search. It can generate layouts for logic networks of roughly 200 gates while using about 50% less area than the state-of-the-art heuristic approach described in the publications below.

![Overview of the NanoPlaceR methodology](https://raw.githubusercontent.com/cda-tum/mnt-nanoplacer/main/docs/_static/lbr.png)

## Installation

NanoPlaceR supports Python 3.11 through 3.14 and requires `mnt.pyfiction` 0.9.x. The CI suite covers both ends of that range.

### Recommended: install the app with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer, then run:

```console
uv tool install --python 3.13 "mnt.nanoplacer[gui]"
mnt.nanoplacer.gui
```

## Installation, browser, and dependency checks

CI tests the installed wheel on Windows x64 and macOS ARM with Python 3.13. The [macOS check](.github/workflows/ci-macos.yml)
is advisory while [hosted runners are unreliable](https://github.com/actions/runner-images/issues/15291). Linux jobs
cover the minimum and maximum supported Python versions. Chromium checks the real interface, and a separate
job audits freshly resolved runtime dependencies (including transitive dependencies) with `pip-audit` on PRs,
main, and weekly. Browser failure traces are retained for seven days; these tests use temporary data only.

To run the browser check locally after creating the development environment:

```console
uv pip install --python .venv pytest-playwright
uv run --no-project --python .venv python -m playwright install chromium
uv run --no-project --python .venv python -m pytest tests/browser_smoke.py
```

The browser test starts a real worker, waits for its first progress update, then stops and exports the run.
It does not benchmark placement quality or require a successful layout.

This installs both the CLI and browser interface in an isolated environment, without manual activation. uv can download
Python if it is missing; selecting Python 3.13 avoids unsupported interpreter versions. If the commands are not on your
PATH, run `uv tool update-shell` and restart your terminal. Update with `uv tool upgrade mnt.nanoplacer`.
For a CLI-only installation, omit `[gui]`.

To try the GUI without a persistent tool installation:

```console
uvx --python 3.13 --from "mnt.nanoplacer[gui]" mnt.nanoplacer.gui
```

The first run downloads dependencies; later runs reuse uv's cache. Experiments remain in `nanoplacer-runs/` in your working
directory, outside the tool environment. Stop the server with Ctrl+C. uv manages installation, not the training algorithm.

### Python library or pip installation

For the Python API, use a project environment: `uv tool install` intentionally does not expose its libraries to other
Python interpreters.

```console
uv venv --python 3.13
uv pip install --python .venv mnt.nanoplacer
uv run --no-project --python .venv python -c "from mnt.nanoplacer import create_layout"
```

Standard pip installations remain supported:

```console
python -m venv .venv
source .venv/bin/activate
python -m pip install mnt.nanoplacer
```

For fish, activate with `source .venv/bin/activate.fish`; for Windows PowerShell, use `.venv\Scripts\Activate.ps1`.

## Usage

Use NanoPlaceR from Python:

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
    time_steps=None,  # Automatic network-size budget; set an integer to override.
    reset_model=True,
    verbose=1,
    optimize=True,
    seed=42,
    stop_on_solution=True,
)
```

Or use the command-line interface:

```console
mnt.nanoplacer --help
mnt.nanoplacer --benchmark trindade16 --function mux21 \
  --clocking-scheme 2DDWave --technology Gate-level \
  --minimal-layout-dimension --seed 42 --verbose 1
```

Runs store generated layouts in `layouts/` and trained agents in `models/`. By default, the CLI resumes a matching saved model when one exists. Pass `--reset-model` to train from scratch.

Use `--technology SiDB` to save a verified result as a hexagonal gate layout (`.dot`), a Bestagon cell drawing (`.svg`) and a SiQAD design (`.sqd`). The drawing omits empty lattice sites. Repeated runs in the same directory use numbered filenames such as `mux21_2_ROW_sidb.dot` to keep each result together. If the cell library cannot map a placement, the gate layout remains available and the log explains why.

The GUI shows training statistics directly. NanoPlaceR also writes scalar metrics to `tensorboard/`. To view them in the TensorBoard dashboard, run `tensorboard --logdir tensorboard/` from the run directory using a separate environment with TensorBoard installed.

An explicit timestep budget must be a positive integer. Invalid budgets and seeds are rejected before creating output folders or changing a checkpoint; `time_steps=None` keeps the automatic budget.

Pass `--stop-on-solution` (or `stop_on_solution=True` in Python) to stop after the first equivalent layout and save the checkpoint. Otherwise training continues, retaining equivalent solutions that improve area, then wire count, then crossing count. Complete candidates are checked for equivalence before they can replace solution exports. Both strong and weak equivalence count as verified; weak equivalence permits different timing. This does not change the agent's reward function.

## Browser interface

The recommended uv installation above includes the GUI. If using a pip-managed project environment instead,
install the optional GUI and launch it locally:

```console
python -m pip install "mnt.nanoplacer[gui]"
mnt.nanoplacer.gui
```

The interface opens at `http://127.0.0.1:5056`. Use `--port 5057` to choose another port, `--no-browser` to suppress automatic opening, or `--runs-dir PATH` to choose where experiments are saved.

Choose a bundled circuit, technology and clocking scheme, then configure its grid, random seed and training budget. The canvas shows the best partial placement, including the actual clock phases; complete candidates and verified solutions are identified separately. SiDB uses 2DDWave during training and converts its output to a hexagonal layout. Optimization is available for 2DDWave only. Predefined minimum dimensions are experimental targets, not a guarantee that every seed or budget will find a solution.

The GUI, Python API, and CLI default to 1,000 timesteps per placement node, with a 10,000-step minimum and a 10-million-step cap. The count includes inputs, outputs, and fanout nodes after substitution: `mux21` has 9 nodes (10,000 steps), while `fontes18/parity` has 150 (150,000 steps). This is a size-based starting heuristic, not a measured minimum or a guarantee of success. Uncheck **Automatic timestep budget** in the GUI, pass `time_steps` in Python, or use `--time-steps` on the CLI to set your own budget. Saved runs retain their exact resolved budget. The GUI rejects grids with fewer tiles than placement nodes; additional space is usually needed for routing.

GUI circuit sizing runs in a separate process with a 10-second timeout and caches successful results, keeping status and Stop controls responsive even while a large circuit is being parsed. Circuits with constant-driven gates or outputs (including `ISCAS85/c2670`) are currently unsupported and are rejected before training starts, rather than failing partway through placement.

Training runs in a separate process, one run at a time per GUI instance. Select up to ten consecutive seeds to test the same dimensions with independent fresh agents. The timestep budget applies to each seed, and seeds run sequentially. Stop cancels the active run and the remaining queue, requesting a graceful checkpoint save; if a native operation prevents that, the worker is terminated after a short grace period. A finished training budget without a solution is reported honestly as such. PPO may finish its current rollout beyond the requested timestep budget.

Run history lets you inspect previous results and compare seeds, layout quality, and time to a verified solution while another experiment continues. You can repeat a run's settings without changing its saved files. History survives a server restart; interrupted work is not automatically restarted. The training statistics panel plots the mean return of the latest 100 completed episodes (fewer at the start), with sampled history and timesteps relative to the current run. Separate quality metrics show dimensions before and after optimization, wires, crossings, and verified episode counts: reward itself is not an independent quality score.

Comparison can be restricted to matching circuit, clocking, technology, grid, budget, optimization, stopping, and fresh/resumed settings. Recorded circuit hashes, software versions, and source checkpoints keep different experiment conditions separate. The table shows requested and actual timesteps. Seed summaries count distinct seeds from completed fresh runs; repeated seeds, resumed runs, failures, cancellations, and unfinished runs are identified separately rather than pooled into an apparent success rate.

For new runs, **Reported target reproduced** requires a verified layout on the exact reported width and height **before** post-layout optimization. The unoptimized proof is saved as `*_reported_target.fgl`; a smaller optimized layout obtained from a different starting grid does not establish this result. Older runs without this evidence are marked unknown. Learning statistics also show best placement progress and PPO training epochs, both for this run and over the checkpoint's lifetime. These epochs are not individual optimizer steps. A fresh agent can find a solution before any PPO training has occurred; the first-solution timestep and epoch count make that distinction visible. Episode success is measured during training, not on an independent evaluation set.

**Compare with PLANE** adds a crossing-free reference to a 2DDWave experiment. The GUI checks the limit of 150 network nodes and 150 outputs after fanout substitution before training starts. After training, PLANE balances and planarizes the same network the agent used, then selects its own grid without post-layout optimization. The comparison uses gate-level tiles, including for SiDB experiments. PLANE may duplicate logic and input pins. In `layouts/plane.fgl`, connect numbered copies such as `b#P2` to the same signal as `b`. Only verified references are saved. The baseline uses a fixed planarization seed, runs separately from the training budget and never counts as an agent solution.

Replay shows up to 128 sampled best-placement improvements, not every action or episode. Its immutable milestones can be inspected with a slider or played back; Live always returns to the latest best layout, even after recording reaches its limit. Expand the canvas for inspection or export a lossless PNG of the full layout, independent of the current pan and zoom.

**Layout statistics** follows the verified layout on screen, including during replay. It reports gate counts, ports, wires, fanouts, crossings and design-rule checks. The critical path counts gates, wires and terminals along the longest output path. Cycles per result measures throughput. Compare these timing values across seeds in **Compare experiments** or read `status.layout_analysis` in the metadata JSON.

Each run has its own folder under `nanoplacer-runs/`, with configuration, a reproducibility manifest, log, previews, generated layouts and a saved agent. The manifest records the Python/package versions, circuit hash, and source checkpoint identity and hash when resuming. Downloads become available when the worker stops writing its outputs: individual layouts/models, sampled reward CSV, metadata, or an experiment ZIP. A seed and manifest help reproduce experiments, but do not guarantee identical results across different software versions or hardware.

**Continue this run** copies a checkpoint from the selected experiment into a new run. Set the additional timestep budget and press Start; the source files stay unchanged. The general resume option still selects the latest compatible agent when no source run is specified. Circuit, technology, clocking scheme and grid size must match; changed circuit hashes or software versions produce a warning. Multi-seed experiments always start fresh. Only checkpoints in local run folders are accepted; never add untrusted model files to them.

During GUI training, one `models/recovery.zip` is atomically replaced approximately every 60 seconds, and a final checkpoint is saved on normal completion or graceful cancellation. A failed or interrupted save leaves the previous checkpoint intact. Long native operations can delay recovery saves, and resumption starts a new episode rather than replaying an interrupted rollout exactly. Checkpoint status and save failures are shown in the interface. Gate-level FGL output is also kept for verified solutions alongside the selected technology's usual output. NanoPlaceR writes FGL v2. Reading these layouts requires fiction 0.9.0 or newer and support for the layout’s topology and clocking scheme. Old run folders remain readable, but metrics or replay frames not recorded by earlier versions are unavailable.

This is a **local workstation interface**, bound to loopback, not a multi-user hosted service. It supports bundled benchmarks, grids up to 128 × 128, and budgets up to 10 million timesteps. The Python API and original CLI remain available without the GUI dependency.

## Repository structure

For development, clone this repository and run:

```console
uv venv --python 3.13
uv pip install --python .venv -e ".[gui,test]"
uv run --no-project --python .venv python -m pytest
uv run --no-project --python .venv mnt.nanoplacer.gui
```

Alternatively, activate a virtual environment, install with `python -m pip install -e ".[gui,test]"`, and run
`python -m pytest`. Editable installs share the `mnt` namespace with pyfiction, without modifying its installed files.
CI builds with uv and the existing setuptools backend, tests wheel installs with uv and source installs with pip,
and checks both `uv tool install` and `uvx`. Publishing is unchanged.

```text
src/mnt/nanoplacer/
├── benchmarks/                  Verilog benchmark circuits
├── main.py                      Python and command-line entry point
└── placement_envs/
    ├── nano_placement_env.py    Gymnasium placement environment
    └── utils/
        ├── layout_dimensions.py Predefined minimal dimensions
        └── placement_utils.py   Network and action helpers
tests/                           Unit and integration tests
```

## Search-performance experiments

NanoPlaceR places a gate only after finding routes to all of its inputs. Output masks also retain reachable border positions when their source lies on row or column zero. These correctness fixes can change search trajectories compared with older versions.

The environment reuses the current action-mask count when starting a routing attempt, avoiding a second feasibility scan of the same placement. Masks are still recalculated for every policy request; routing paths are not cached across layout changes. Mask-count reuse does not alter rewards, observations, or routing order.

To try routing the other input first when a two-input route is blocked, pass `routing_fallback=True` to `create_layout`, or `--routing-fallback` to the CLI. This is an **opt-in experiment**, not a guarantee of smaller layouts: the extra routing attempts can also cost time. Its checkpoints and TensorBoard logs are separate from normal runs. The browser interface keeps the default routing behavior.

The repository includes a paired benchmark using the usual PPO settings:

```console
python scripts/benchmark_search.py --baseline-ref HEAD --trace-steps 0 --routing-fallback \
  --circuits trindade16/mux21 fontes18/cm82a_5 \
  --seeds 42 43 44 --seconds 30 --output /tmp/nanoplacer-benchmark
```

It compares fresh, single-CPU-thread runs at equal wall-clock budgets. Results include dependency versions, source identity, throughput, verified layout quality, and actual deadline overruns. Run it on an otherwise idle machine. The baseline must be a trusted local Git revision; the comparison loads its environment implementation using the current checkout's utilities. Choose a revision compatible with the installed pyfiction API. The example compares the default routing order with the optional fallback. Use `--trace-steps 0` for comparisons where search behavior intentionally differs. For behavior-preserving changes, omit both routing and trace flags to compare masked-action trajectories. The comparison ignores version-specific diagnostics and checks observations, rewards, termination, and layouts.

## References

If you use NanoPlaceR in your work, please cite the following publications:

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
