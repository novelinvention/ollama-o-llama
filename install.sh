#!/usr/bin/env bash
# Sets up ollama-o-llama to run as a systemd service on this machine.
# See INSTALL.md for the full guide -- this is the automatable half of
# it. Safe to re-run: every step skips what's already done rather than
# redoing it or overwriting your own config.
#
# What THIS SCRIPT automates:
#   - a Python venv (.venv) + this project's dependencies
#   - router.yaml scaffolded from router.yaml.example, but ONLY if
#     router.yaml doesn't already exist -- never overwrites your config
#   - the systemd unit, installed from ollama-o-llama.service.example
#     with User/Group/WorkingDirectory/ExecStart filled in for wherever
#     this script actually ran from, then `daemon-reload`d
#
# What this does NOT automate (genuinely can't be done safely/generically
# -- see INSTALL.md's "Prerequisites"):
#   - building llama.cpp itself (a separate project, hardware/driver-
#     dependent build flags)
#   - downloading/placing your actual .gguf model files
#   - editing router.yaml's models: section for your real paths, ports,
#     and GPU layout
#   - actually STARTING the service (deliberately left to you, since you
#     almost always need to edit router.yaml first -- see the printed
#     next-steps at the end, or pass --enable-now to do it anyway)
#
# Usage:
#   ./install.sh                 # install everything short of starting it
#   ./install.sh --enable-now    # also `systemctl enable --now` at the end

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

echo "==> ollama-o-llama install"
echo "    repo: $REPO_DIR"
echo

# --- 1. Python venv + dependencies ------------------------------------
if [[ ! -d .venv ]]; then
  echo "==> Creating virtual environment (.venv)…"
  python3 -m venv .venv
else
  echo "==> .venv already exists -- skipping creation"
fi

echo "==> Installing dependencies…"
.venv/bin/pip install --upgrade pip --quiet
.venv/bin/pip install -e ".[dev]" --quiet
echo "    done"
echo

# --- 2. router.yaml scaffold -------------------------------------------
NEW_CONFIG=0
if [[ ! -f router.yaml ]]; then
  cp router.yaml.example router.yaml
  NEW_CONFIG=1
  echo "==> Created router.yaml from router.yaml.example"
else
  echo "==> router.yaml already exists -- leaving it untouched"
fi
echo

# --- 3. systemd unit -----------------------------------------------------
UNIT_PATH=/etc/systemd/system/ollama-o-llama.service
USER_NAME="$(whoami)"
GROUP_NAME="$(id -gn)"
VENV_PYTHON="$REPO_DIR/.venv/bin/python"

echo "==> Installing systemd unit at $UNIT_PATH (sudo may prompt for your password)…"
sed \
  -e "s#^User=.*#User=$USER_NAME#" \
  -e "s#^Group=.*#Group=$GROUP_NAME#" \
  -e "s#^WorkingDirectory=.*#WorkingDirectory=$REPO_DIR#" \
  -e "s#^ExecStart=.*#ExecStart=$VENV_PYTHON -m router.main router.yaml#" \
  ollama-o-llama.service.example | sudo tee "$UNIT_PATH" > /dev/null
sudo systemctl daemon-reload
echo "    done"
echo

echo "==> Next steps:"
step=1
if [[ "$NEW_CONFIG" == "1" ]] || grep -q "/path/to/models" router.yaml 2>/dev/null; then
  echo "    $step. Edit router.yaml -- fill in your real .gguf model paths,"
  echo "       ports, and cuda_visible_devices for your actual GPU layout."
  step=$((step + 1))
fi
echo "    $step. Make sure llama-server (from a CUDA-or-similar-built"
echo "       llama.cpp) actually exists at the path your router.yaml"
echo "       config expects it to find models under."
step=$((step + 1))
echo "    $step. Start it:"
echo "         sudo systemctl enable --now ollama-o-llama.service"
step=$((step + 1))
echo "    $step. Check it came up (startup preloads every model -- be"
echo "       patient on slow storage, see INSTALL.md):"
echo "         systemctl status ollama-o-llama.service"
echo "         journalctl -u ollama-o-llama.service -f"
echo

if [[ "${1:-}" == "--enable-now" ]]; then
  echo "==> --enable-now passed: starting the service now…"
  sudo systemctl enable --now ollama-o-llama.service
  sleep 2
  systemctl status ollama-o-llama.service --no-pager || true
fi
