#!/usr/bin/env bash
set -euo pipefail

interpreter="$(python -c 'import sys; print(sys.executable)')"
uv build --no-sources --python "$interpreter" --wheel --out-dir "$RUNNER_TEMP/wheels"
uv pip install --python "$interpreter" --only-binary=mnt.pyfiction "$RUNNER_TEMP"/wheels/*.whl "mnt.nanoplacer[gui]"
python -c "from mnt.nanoplacer import create_layout; import mnt.pyfiction; import z3; assert str(z3.Solver().check()) == 'sat'"
mnt.nanoplacer --help
mnt.nanoplacer.gui --help
