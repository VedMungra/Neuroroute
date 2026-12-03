#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 VM for NeuroRoute. Run it on the VM as the admin user:
#
#   git clone https://github.com/VedMungra/Neuroroute.git neuroroute && cd neuroroute
#   bash deploy/setup.sh
#
# Then copy .env to ~/neuroroute/.env (see deploy/azure.md) and run deploy/up.sh.
set -euo pipefail

# Docker Engine and the Compose plugin from Docker's own apt repository.
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
sudo apt-get update -y
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin \
  docker-compose-plugin
sudo usermod -aG docker "$USER"

# 2 GB of swap, so image builds do not run out of memory on a 4 GB VM.
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

echo "Done. Log out and back in (for the docker group), copy .env, then run: bash deploy/up.sh"
