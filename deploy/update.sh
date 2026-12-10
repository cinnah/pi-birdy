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

echo "updating from $(git log -1 --format='%h · %cs')"
# "Already up to date" is not a reason to stop: running install.sh and restarting again is
# how a half-failed earlier update is repaired.
git pull --ff-only
deploy/install.sh
echo "updated to $(git log -1 --format='%h · %cs')"
sudo -n systemctl restart birdy
