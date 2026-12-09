APP = tasks/g1_super_mimic
LINT_PATHS = src tests tools $(APP)

.PHONY: check check-docstrings test test-all build
.PHONY: rocm-profile lock lock-rocm sync-rocm sync-default clean

check:
	uv run ruff check $(LINT_PATHS)
	uv run ruff format --check $(LINT_PATHS)
	uv run mypy src/unisupermimic $(APP)/src/unisupermimic_g1
	uv run pyright

check-docstrings:
	uv run interrogate src/unisupermimic

test:
	uv run pytest

test-all:
	uv run pytest -m ''

# Build the library and application distributions (sdists and wheels) into dist/.
build:
	uv build --all-packages --clear --out-dir dist
	uvx --from twine twine check dist/*
	uv run --no-sync python tools/check_dist.py dist

# Regenerate the ROCm dependency profile from pyproject.toml.
rocm-profile:
	uv run --no-sync python tools/rocm_profile.py

# Re-resolve the default lockfile after a dependency change. Regenerate the ROCm
# lockfile in the same change when the dependency set moved.
lock:
	uv lock

# Maintainer path: regenerate uv.rocm.lock from the ROCm profile. The default
# pyproject.toml and uv.lock are set aside under .tmp/ and restored afterwards
# (also when the resolve fails), so uncommitted edits to them survive. Refuses
# while the tree is synced to the ROCm profile: `make sync-default` first.
lock-rocm: rocm-profile
	@test ! -f .tmp/rocm-active || { echo "tree is on the ROCm profile: run make sync-default first" >&2; exit 1; }
	mkdir -p .tmp
	cp pyproject.toml .tmp/pyproject.lock.toml
	cp uv.lock .tmp/uv.lock.lock
	cp pyproject.rocm.toml pyproject.toml
	uv lock && cp uv.lock uv.rocm.lock; status=$$?; \
	mv .tmp/pyproject.lock.toml pyproject.toml; \
	mv .tmp/uv.lock.lock uv.lock; \
	exit $$status

# ROCm hosts: swap in the ROCm dependency profile and install its lockfile.
# The default profile is parked under .tmp/ and marked active; repeating the
# target keeps the parked default, `make sync-default` restores it.
sync-rocm:
	mkdir -p .tmp
	@if [ -f .tmp/rocm-active ] && [ -f .tmp/pyproject.default.toml ] && [ -f .tmp/uv.default.lock ] \
		&& cmp -s pyproject.toml pyproject.rocm.toml && cmp -s uv.lock uv.rocm.lock; then \
		echo "already on the ROCm profile"; \
	else \
		cp pyproject.toml .tmp/pyproject.default.toml; \
		cp uv.lock .tmp/uv.default.lock; \
		touch .tmp/rocm-active; \
	fi
	cp pyproject.rocm.toml pyproject.toml
	cp uv.rocm.lock uv.lock
	uv sync --locked

sync-default:
	test -f .tmp/rocm-active
	test -f .tmp/pyproject.default.toml && test -f .tmp/uv.default.lock
	mv .tmp/pyproject.default.toml pyproject.toml
	mv .tmp/uv.default.lock uv.lock
	rm -f .tmp/rocm-active
	uv sync --locked

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	find . -type f -name "*.pyc" -not -path "./.venv/*" -delete
	find . -type d -name "*.egg-info" -not -path "./.venv/*" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
	find . -type d -name ".pyright" -exec rm -rf {} +
	rm -f .coverage train_supermimic.log MUJOCO_LOG.TXT
