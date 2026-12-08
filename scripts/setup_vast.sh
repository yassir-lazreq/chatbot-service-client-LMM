#!/usr/bin/env bash
set -euo pipefail

# Minimal environment setup for a Linux GPU instance.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# TODO: Add hardware checks and any instance-specific setup when selected.
