"""Writing a file so that a crash or a power cut leaves the old one or the new one, never half."""

from __future__ import annotations

import os
from pathlib import Path


def write_text_atomic(path: Path, text: str) -> None:
    """Write through `<name>.tmp.<pid>` beside `path`, fsync, then `os.replace`. The fsync matters:
    without it ext4 can commit the rename before the data, and a power cut leaves a 0-byte file
    (seen on the gallery mirror, 2026-11-11). The temp name matches the publisher's `*.tmp*` exclude."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)      # no-op after a successful replace
