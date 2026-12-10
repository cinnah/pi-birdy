"""Update birdy from the settings page: git pull, install, restart, for a feeder nobody can log in to.

The update runs `deploy/update.sh` in its own transient systemd unit (`birdy-update`), so it
outlives the service restart it ends with. Its output goes to `<data_dir>/update.log`.
Possible only in a git clone whose user may `sudo` without a password (the ready-made card);
a Pi deployed by rsync from the Mac has no `.git` and shows its version as "deployed from the Mac".
"""

from __future__ import annotations

import getpass
import subprocess
import threading
from pathlib import Path

LOG_NAME = "update.log"
FAILED = "update failed"          # the script's last line when a step failed (deploy/update.sh)


class UpdateError(Exception):
    pass


class Updater:
    UNIT = "birdy-update"

    def __init__(self, repo: Path, data_dir: Path, runner=subprocess.run, user: str | None = None):
        self.repo = Path(repo)
        self.log_path = Path(data_dir) / LOG_NAME
        self._runner = runner
        self._user = user or getpass.getuser()   # the service's user; the script runs as it
        self._lock = threading.Lock()
        self._version: str | None = None
        self._version_known = False
        self._available: bool | None = None

    def _run(self, argv: list[str], timeout: float = 10) -> subprocess.CompletedProcess | None:
        """The command's result, or None when it could not run at all (no such program, timeout)."""
        try:
            return self._runner(argv, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError):
            return None

    def _is_clone(self) -> bool:
        return (self.repo / ".git").exists()

    def version(self) -> str | None:
        """'b44c9bb · 2026-12-02' (short commit and its date), or None when not a git clone. Cached."""
        with self._lock:
            if not self._version_known:
                self._version_known = True
                if self._is_clone():
                    r = self._run(["git", "-C", str(self.repo), "log", "-1", "--format=%h · %cs"])
                    if r is not None and r.returncode == 0 and r.stdout.strip():
                        self._version = r.stdout.strip()
            return self._version

    def available(self) -> bool:
        """A git clone, and sudo works without a password (needed for the unit and the restart). Cached."""
        with self._lock:
            if self._available is None:
                r = self._run(["sudo", "-n", "true"]) if self._is_clone() else None
                self._available = r is not None and r.returncode == 0
            return self._available

    def running(self) -> bool:
        """Whether an update is running now (one quick systemctl call)."""
        r = self._run(["systemctl", "is-active", "--quiet", self.UNIT], timeout=5)
        return r is not None and r.returncode == 0

    def start(self) -> None:
        """Start deploy/update.sh in its own unit. Raises UpdateError when it cannot or is running."""
        if not self.available():
            raise UpdateError("this feeder cannot update itself (not a git clone, or sudo asks for a password)")
        if self.running():
            raise UpdateError("an update is already running")
        r = self._run([
            "sudo", "-n", "systemd-run", "--unit", self.UNIT, "--collect", "--uid", self._user,
            "--working-directory", str(self.repo), "/bin/bash", "deploy/update.sh", str(self.log_path),
        ], timeout=30)
        if r is None:
            raise UpdateError("could not start the update")
        if r.returncode != 0:
            first = next((x for x in (r.stderr or "").splitlines() if x.strip()), f"exit {r.returncode}")
            raise UpdateError(f"could not start the update: {first}")

    def _lines(self) -> list[str]:
        try:
            text = self.log_path.read_text(errors="replace")
        except OSError:
            return []
        return [x for x in text.splitlines() if x.strip()]

    def last_log(self, lines: int = 12) -> str:
        """The end of the last update's log, "" when there is none."""
        return "\n".join(self._lines()[-lines:])

    def last_failed(self) -> bool:
        """Whether the last update stopped on a failed step (the running service was left as it was)."""
        tail = self._lines()[-1:]
        return bool(tail) and tail[0].startswith(FAILED)
