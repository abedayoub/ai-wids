#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "========================================"
echo "Installing System Dependencies (tshark)"
echo "========================================"

# Update the package lists
sudo apt-get update -y

# Pre-answer "yes" to the non-superuser capture question for tshark/wireshark
echo "wireshark-common wireshark-common/install-setuid boolean true" | sudo debconf-set-selections

# Install tshark non-interactively
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y tshark

echo ""
echo "========================================"
echo "Installing Python Dependencies"
echo "========================================"

# Install the Python packages required for data processing and ML
pip install -r requirements.txt
pip install --upgrade --force-reinstall numpy matplotlib

echo ""
echo "========================================"
echo "All requirements installed successfully!"
echo "========================================"