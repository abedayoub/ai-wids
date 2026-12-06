#!/usr/bin/env bash

set -euo pipefail

python -m pip install -r requirements.txt

if ! command -v tshark >/dev/null 2>&1; then
    printf '%s\n' \
        "Python dependencies installed. tshark is not installed." \
        "Install tshark with your operating system's package manager before running capture inference."
else
    printf '%s\n' "Python dependencies and tshark are available."
fi