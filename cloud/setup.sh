#!/usr/bin/env bash
# Run inside an existing Ubuntu VM. No gcloud, provisioning or credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $(uname -s) != Linux ]]; then echo "Use README.md for macOS"; exit 1; fi
sudo apt-get update
sudo apt-get install -y build-essential cmake python3-venv python3-dev git tmux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python cpso.py test
