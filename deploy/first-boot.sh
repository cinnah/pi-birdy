#!/usr/bin/env bash
# Installs birdy on a card made by deploy/prepare-card.sh. Runs as the Pi user from
# birdy-first-boot.service (written by cloud-init) on every boot, and again 10 min after a
# failure, until it succeeds; nobody can log in to help. Each run appends to ~/birdy-install.log,
# copied to the boot partition as birdy-install.log, which any computer can read.
set -euo pipefail
B=/boot/firmware/birdy
LOG="$HOME/birdy-install.log"
exec >>"$LOG" 2>&1
save_log() {
  local rc=$?
  [ $rc -eq 0 ] || echo "=== failed (exit $rc) $(date -Is); trying again in 10 minutes and at every boot ==="
  sudo cp "$LOG" /boot/firmware/birdy-install.log 2>/dev/null || true
}
trap save_log EXIT
echo "=== first boot $(date -Is) ==="
. "$B/env"

# Wi-Fi and the clock (no battery: TLS fails until NTP has set it) can take a while.
online=
for i in $(seq 120); do curl -fsI https://github.com >/dev/null 2>&1 && online=1 && break; sleep 5; done
if [ -z "$online" ]; then
  echo "no internet after 10 minutes: check the Wi-Fi name and key in network-config"
  ip -brief address || true
  exit 1
fi

# cloud-init or the daily apt timer may hold the apt lock at first boot: wait for it, here and in install.sh.
echo 'DPkg::Lock::Timeout "600";' | sudo tee /etc/apt/apt.conf.d/90birdy-lock-wait >/dev/null
sudo apt-get update
sudo apt-get install -y git

# Clone into a side folder, so a clone cut short is never mistaken for a finished one.
if [ ! -d ~/pi-birdy/.git ]; then
  rm -rf ~/pi-birdy ~/pi-birdy.part
  git clone --branch "$BRANCH" "$REPO" ~/pi-birdy.part
  mv ~/pi-birdy.part ~/pi-birdy
fi
git -C ~/pi-birdy pull --ff-only

[ -f ~/pi-birdy/birdy.toml ] || install -m 600 "$B/birdy.toml" ~/pi-birdy/birdy.toml
mkdir -p ~/.ssh && chmod 700 ~/.ssh
[ -f ~/.ssh/birdy_publish ] || install -m 600 "$B/birdy_publish" ~/.ssh/birdy_publish
[ -f ~/.ssh/birdy_publish.pub ] || install -m 644 "$B/birdy_publish.pub" ~/.ssh/birdy_publish.pub
cd ~/pi-birdy && deploy/install.sh

# Done: no secrets stay on the partition any computer can read. The block-style
# "password:" lines keep their indentation, so both files stay valid YAML.
sudo rm -f "$B/birdy.toml" "$B/birdy_publish" "$B/birdy_publish.pub"
# network-config keeps the Wi-Fi key: if the system reads that file again at a later boot, a blanked
# key would take the feeder off the network for good, and it is the household's own key on their own card.
sudo sed -i 's/^\( *\)password: .*/\1password: "removed"/' /boot/firmware/user-data
touch ~/.birdy-installed
echo "=== birdy installed $(date -Is) ==="
