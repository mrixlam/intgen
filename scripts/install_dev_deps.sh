#!/usr/bin/env bash
# Install development dependencies for intgen
set -euo pipefail

# If a virtual environment is active this will install into it. Otherwise,
# it installs into the current Python environment.
if python -c "import sys; print(sys.prefix)" | grep -q "venv"; then
    echo "Installing into active virtualenv..."
fi

# Prefer editable install to pick up local package and extras defined in setup.cfg
python -m pip install --upgrade pip
python -m pip install -e .[dev]

# Fall back: also install requirements-dev if the extras were not available
if [ -f requirements-dev.txt ]; then
    python -m pip install -r requirements-dev.txt
fi

echo "Development dependencies installed."
