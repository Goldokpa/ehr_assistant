# Using uv with Voice EHR Assistant

This project is configured to work with [uv](https://github.com/astral-sh/uv), a fast Python package installer and resolver written in Rust.

## Quick Start

### Install uv

```bash
# macOS and Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Or with pip
pip install uv
```

### Setup Project

```bash
# Create virtual environment (automatically uses uv)
uv venv

# Activate virtual environment
source .venv/bin/activate  # Linux/macOS
# or
.venv\Scripts\activate  # Windows

# Install project with all dependencies
uv pip install -e ".[all]"

# Or install selectively
uv pip install -e ".[rl-env,hf-grpo]"  # For RL training
uv pip install -e ".[liquid-ai]"       # For Liquid AI LFM2
```

### Sync Dependencies

To create/update the lock file:

```bash
uv sync
```

This creates `uv.lock` with exact versions of all dependencies for reproducible builds.

## Dependency Groups

The project uses optional dependency groups in `pyproject.toml`:

- **Core**: Installed by default (FastAPI, Whisper, Playwright, etc.)
- **llm**: Alternative LLM backends (llama-cpp, ollama, onnxruntime)
- **liquid-ai**: Liquid AI LFM2 for policy model
- **rl-env**: BrowserGym and OpenEnv for RL training environment
- **hf-grpo**: Hugging Face Transformers and TRL for GRPO training
- **all**: All optional dependencies
- **dev**: Development tools (pytest, black, ruff, mypy)

## Benefits of uv

1. **Fast**: 10-100x faster than pip for dependency resolution
2. **Reproducible**: `uv.lock` ensures exact same dependency versions
3. **Drop-in replacement**: Works with existing `requirements.txt` and `pyproject.toml`
4. **Built-in venv**: `uv venv` creates virtual environments quickly
5. **Better error messages**: Clearer dependency conflict resolution

## Migration from pip

If you're currently using pip, you can seamlessly switch to uv:

```bash
# Old way
pip install -r requirements.txt

# New way
uv pip install -r requirements.txt

# Or use pyproject.toml
uv pip install -e .
```

## Lock File

The `uv.lock` file ensures reproducible builds. You have two options:

1. **Commit `uv.lock`** (recommended): Ensures everyone uses exact same versions
2. **Ignore `uv.lock`**: Each user generates their own lock file

To commit the lock file:
```bash
git add uv.lock
```

To ignore it (add to `.gitignore`):
```
uv.lock
```

## Workflow

```bash
# Daily development
uv sync                    # Install/update dependencies
uv pip install -e ".[dev]" # Install dev tools

# Adding new dependency
uv pip install <package>   # Install package
# Then update pyproject.toml manually

# Update all dependencies
uv sync --upgrade

# Check outdated packages
uv pip list --outdated
```

## Troubleshooting

### Lock file conflicts

If `uv.lock` has merge conflicts:
```bash
rm uv.lock
uv sync
git add uv.lock
```

### Virtual environment issues

```bash
# Remove and recreate
rm -rf .venv
uv venv
source .venv/bin/activate
uv sync
```

## Resources

- [uv Documentation](https://github.com/astral-sh/uv)
- [uv GitHub](https://github.com/astral-sh/uv)
- [PEP 621](https://peps.python.org/pep-0621/) - Pyproject.toml standard



