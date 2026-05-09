# Development Guide

This project uses [uv](https://docs.astral.sh/uv/) for environment and dependency management. `uv` replaces the need for manual `pip install`, `virtualenv`, and `pip-compile` workflows. All resolved dependencies are pinned in `uv.lock`, which is committed to the repo so every collaborator gets an identical environment.

---

## Prerequisites

Install `uv` (one-time, system-wide):

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

You do **not** need to install Python separately — `uv` will download and manage the right version automatically.

---

## Environment extras

`pyproject.toml` defines four dependency groups:

| Extra | What it installs | When you need it |
|-------|-----------------|-----------------|
| *(none)* | Core runtime only (`numpy`, `scipy`, `zarr`, `dask`, `matplotlib`) | Production / CI |
| `dev` | `pytest`, `ruff`, `mypy` | Running tests and linting |
| `notebooks` | `jupyter`, `jupyterlab`, `ipykernel`, `ipywidgets` | Interactive analysis |
| `interactive` | `plotly` | Interactive 3-D viewers |
| `all` | Everything above | Full local development |

---

## Setting up the environment

### Typical day-to-day setup (all extras)

```bash
git clone https://github.com/ken1223/neurolight.git
cd neurolight
uv sync --extra all
```

`uv sync` reads `uv.lock`, creates a `.venv` inside the project folder, and installs every pinned package. It also installs `neurolight` itself in editable mode so your local source changes are reflected immediately.

### Minimal install (runtime only)

```bash
uv sync
```

### Dev tools only (no Jupyter)

```bash
uv sync --extra dev
```

### Notebooks only

```bash
uv sync --extra notebooks
```

---

## Running things with uv

You never need to activate the virtual environment manually. Instead, prefix any command with `uv run`:

```bash
# Run a Python script
uv run python examples/mouse_brain_example.py

# Open a Python REPL
uv run python

# Run the test suite
uv run pytest

# Run tests with coverage
uv run pytest --cov=neurolight --cov-report=term-missing

# Lint with ruff
uv run ruff check neurolight/

# Type-check with mypy
uv run mypy neurolight/
```

`uv run` automatically uses the `.venv` that `uv sync` created, so there is no activation step.

---

## Running Jupyter in the uv environment

> **Prerequisites:** Jupyter packages must be installed in the venv first. Run `uv sync --extra notebooks` (or `uv sync --extra all`) before any of the commands below, otherwise `uv run` won't find `jupyter` or `ipykernel`.

```bash
uv sync --extra notebooks   # install jupyter, jupyterlab, ipykernel, ipywidgets
```

### JupyterLab (recommended)

```bash
uv run jupyter lab
```

This starts JupyterLab using the packages installed in the project's `.venv`. Any import of `neurolight` inside a notebook will resolve to your local editable copy.

### Classic Jupyter Notebook

```bash
uv run jupyter notebook
```

### Registering as a named kernel (optional)

If you use a system-wide JupyterLab or VS Code and want to select this project's environment from the kernel picker, register it as a named kernel:

```bash
uv run python -m ipykernel install --user --name neurolight --display-name "neurolight (uv)"
```

After registering, restart JupyterLab and select **neurolight (uv)** from the kernel list. To remove the kernel later:

```bash
jupyter kernelspec remove neurolight
```

### Opening a specific notebook

```bash
uv run jupyter lab notebooks/my_analysis.ipynb
```

---

## Updating dependencies

### Add a new runtime dependency

```bash
uv add some-package
```

### Add a new dev/notebook dependency

```bash
uv add --optional dev some-dev-tool
uv add --optional notebooks some-notebook-package
```

### Upgrade all packages to their latest allowed versions

```bash
uv lock --upgrade
uv sync --extra all
```

### Upgrade a single package

```bash
uv lock --upgrade-package numpy
uv sync --extra all
```

Always commit both `pyproject.toml` and `uv.lock` after any dependency change so collaborators stay in sync.

---

## Reproducing the exact locked environment

On a fresh clone, `uv sync` will always produce the exact same environment as defined in `uv.lock`, regardless of what versions are available on PyPI at that moment:

```bash
git clone https://github.com/ken1223/neurolight.git
cd neurolight
uv sync --extra all        # locked, deterministic install
uv run pytest              # should be green immediately
```

---

## Common issues

**`uv: command not found`** — Re-run the install script above and make sure `~/.cargo/bin` (or the uv install directory) is on your `PATH`.

**Notebook can't import `neurolight`** — Make sure you ran `uv sync` (not plain `pip install`) and that JupyterLab was launched via `uv run jupyter lab`, not a system-level `jupyter`.

**Wrong kernel selected in VS Code** — Open the command palette → *Python: Select Interpreter* → choose the one at `.venv/bin/python` inside the project folder.
