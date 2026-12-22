#!/usr/bin/env bash
# Run on the ProxMox HOST to create the ModelCrawl LXC container.
# Adjust variables to match your cluster.
set -euo pipefail

CTID=200                        # Container ID — pick one free in your cluster
HOSTNAME="modelcrawl"
TEMPLATE="local:vztmpl/debian-12-standard_12.7-1_amd64.tar.zst"
STORAGE="local-lvm"             # ProxMox storage pool for the rootfs
ROOTFS_SIZE="8G"
MEMORY=2048                     # MB
CORES=4
BRIDGE="vmbr0"                  # LAN bridge
IP="192.168.1.XXX/24"           # Static IP for the container on your LAN
GW="192.168.1.1"                # Default gateway

# Download template if not already present
pveam update
pveam download local debian-12-standard_12.7-1_amd64.tar.zst || true

# Create unprivileged LXC
pct create $CTID "$TEMPLATE" \
  --hostname "$HOSTNAME" \
  --storage "$STORAGE" \
  --rootfs ${STORAGE}:${ROOTFS_SIZE} \
  --memory $MEMORY \
  --cores $CORES \
  --net0 name=eth0,bridge=$BRIDGE,ip=$IP,gw=$GW \
  --unprivileged 1 \
  --features nesting=1 \
  --start 1

echo ""
echo "Container $CTID ($HOSTNAME) created."
echo "Next: pct enter $CTID  — then run deploy/proxmox/bootstrap-container.sh inside it."
