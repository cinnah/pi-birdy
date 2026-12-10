#!/usr/bin/env bash
# Update birdy in place: git pull, deploy/install.sh, restart the service.
# Started by "Update birdy" on /settings (birdy/update.py) in its own transient unit, birdy-update,
# so it outlives the restart it ends with. Usage: deploy/update.sh <log file>
# A failed pull or install stops here: the running service is left as it is.
set -Eeuo pipefail
exec >"$1" 2>&1
trap 'echo "update failed: see above"' ERR
cd "$(dirname "$0")/.."

# systemd-run --uid sets these; be safe when started some other way.
export USER="${USER:-$(id -un)}"
export HOME="${HOME:-$(getent passwd "$USER" | cut -d: -f6)}"

# A power cut in the middle leaves half-written files (the service then cannot start and the page
# is gone). The marker says so: birdy-repair.service runs this script again at the next boot.
MARK=.update-in-progress
if [ -f "$MARK" ]; then
  echo "finishing an update that was interrupted"
  for _ in $(seq 120); do git ls-remote -q origin HEAD >/dev/null 2>&1 && break; sleep 5; done   # the network, after a boot
  git reset --hard -q   # a pull cut short leaves files half written
  repairing=1
else
  repairing=
fi
echo "$1" >"$MARK"

echo "updating from $(git log -1 --format='%h · %cs')"
# "Already up to date" is not a reason to stop: running install.sh and restarting again is
# how a half-failed earlier update is repaired.
git pull --ff-only || { [ -n "$repairing" ] || rm -f "$MARK"; false; }   # nothing was touched: no repair needed
deploy/install.sh
sync   # on the card before the marker goes
rm -f "$MARK"
echo "updated to $(git log -1 --format='%h · %cs')"
sudo -n systemctl restart birdy
