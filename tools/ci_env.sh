#!/usr/bin/env bash
# Create the project environment from the frozen lockfile with the CPU build of torch.
#
# usage: ci_env.sh PYTHON [--no-group GROUP] [--extra EXTRA]... [--editable DIR]...
#
# The lockfile pins torch's CUDA build (the training machines need it), and a CI
# runner has neither a GPU nor the disk for its wheels. uv chooses a torch backend
# only for `uv pip install`, so the locked requirements are exported, torch's
# CUDA-only companions (the nvidia-* wheels and triton) are dropped, and the list
# is installed as is, without resolving anything again, with the CPU build in
# place of the CUDA one. The project the script runs from and every --editable
# member are then installed editable without dependencies, as `uv sync` would.
# The other arguments select what the export covers, like `uv sync` (--no-group,
# --extra). An existing .venv is left alone (the script stops).
set -euo pipefail

python=$1
shift

export_args=()
members=(.)
while [ $# -gt 0 ]; do
  case $1 in
    --editable) members+=("$2"); shift 2 ;;
    *) export_args+=("$1"); shift ;;
  esac
done

requirements="$(mktemp)"
trap 'rm -f "$requirements"' EXIT
uv export --locked --no-emit-project --no-emit-workspace --no-hashes --no-header --no-annotate \
  "${export_args[@]}" | grep -v -E '^(nvidia-|triton)' > "$requirements"

uv venv --python "$python"
uv pip install --torch-backend cpu --no-deps --requirement "$requirements"
for member in "${members[@]}"; do
  uv pip install --no-deps --editable "$member"
done
