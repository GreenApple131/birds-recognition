#!/usr/bin/env bash
# First boot of the server (EC2 user data, runs as root): Docker, swap, security updates, backups.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y ca-certificates curl git unattended-upgrades

# Docker from its own repository: the one of Ubuntu lags behind and has no compose plugin
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
# shellcheck disable=SC1091 # a file of the server
codename="$(. /etc/os-release && echo "$VERSION_CODENAME")"
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $codename stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
usermod -aG docker ubuntu

# 8 GB of memory are enough; this is for the moment when two workers run during a deploy
fallocate -l 2G /swapfile
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile
echo "/swapfile none swap sw 0 0" >> /etc/fstab

git clone https://github.com/GreenApple131/birds-recognition.git /opt/birdsound
chown -R ubuntu:ubuntu /opt/birdsound

# 03:15 UTC every night; a failure shows up as the alert BackupMissing
echo "15 3 * * * ubuntu /opt/birdsound/infra/backup/backup.sh 2>&1 | logger -t birdsound-backup" \
  > /etc/cron.d/birdsound-backup
