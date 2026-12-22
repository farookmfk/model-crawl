#!/usr/bin/env bash
# Run this ONCE on the ProxMox LXC/VM (as root) to mount the Synology NAS share.
# Edit the variables below to match your network.
set -euo pipefail

SYN_IP="192.168.1.XXX"          # Synology LAN IP
SYN_SHARE="/volume1/models"      # NFS export path on the Synology (DSM: Control Panel > File Services > NFS)
MOUNT_POINT="/mnt/syn/models"    # Must match NAS_MOUNT_PATH in .env

# --- NFS mount (recommended — faster than SMB for large files) ---
apt-get install -y nfs-common

mkdir -p "$MOUNT_POINT"

# Persist across reboots
if ! grep -q "$SYN_IP:$SYN_SHARE" /etc/fstab; then
  echo "${SYN_IP}:${SYN_SHARE}  ${MOUNT_POINT}  nfs  defaults,_netdev,nfsvers=4.1,rsize=131072,wsize=131072  0  0" >> /etc/fstab
fi

mount "$MOUNT_POINT"
echo "Mounted ${SYN_IP}:${SYN_SHARE} → ${MOUNT_POINT}"

# Verify
df -h "$MOUNT_POINT"
