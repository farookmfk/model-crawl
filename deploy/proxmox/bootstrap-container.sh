#!/usr/bin/env bash
# Run INSIDE the LXC container after setup-lxc.sh.
# Installs Docker, mounts Synology NAS, deploys ModelCrawl.
set -euo pipefail

REPO_URL="https://github.com/farookmfk/model-crawl"
APP_DIR="/opt/modelcrawl"

echo "=== 1. System update ==="
apt-get update && apt-get upgrade -y

echo "=== 2. Install Docker ==="
apt-get install -y ca-certificates curl gnupg
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/debian/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] \
  https://download.docker.com/linux/debian $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
systemctl enable --now docker

echo "=== 3. Install NFS client ==="
apt-get install -y nfs-common git

echo "=== 4. Clone app ==="
mkdir -p "$APP_DIR"
git clone "$REPO_URL" "$APP_DIR"
cd "$APP_DIR"

echo "=== 5. Mount Synology NAS ==="
bash deploy/nfs/mount-syn.sh

echo "=== 6. Configure .env ==="
cp .env.example .env
echo ""
echo ">>> Edit /opt/modelcrawl/.env now — set ALLOWED_HOSTS, HF_TOKEN, etc."
echo ">>> Then run:  cd /opt/modelcrawl && docker compose up -d"
echo ""
echo "=== 7. Set download_dir via API after first start ==="
echo "After 'docker compose up -d', the UI at http://<container-ip>:8765 lets you"
echo "set Settings > Download folder to /nas/models"
