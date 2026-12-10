"""birdy.update.Updater with a fake runner (no git, sudo or systemd on the Mac), and deploy/update.sh."""

import os
import stat
import subprocess
from pathlib import Path

import pytest

from birdy.update import UpdateError, Updater

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "deploy" / "update.sh"


class FakeRunner:
    """Records argv; the exit code (and stdout) per command, matched on the argv's leading words."""

    def __init__(self, **codes):
        self.calls: list[list[str]] = []
        self.codes = {"git": (0, "b44c9bb · 2026-12-02\n"), "sudo -n true": (0, ""), "systemctl": (3, ""),
                      "sudo -n systemd-run": (0, "")}
        self.codes.update(codes)

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        line = " ".join(argv)
        key = max((k for k in self.codes if line.startswith(k)), key=len, default=None)
        code = self.codes.get(key, (0, ""))
        if isinstance(code, BaseException):
            raise code
        rc, out = code
        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="no luck\n" if rc else "")


def clone(tmp_path: Path) -> Path:
    repo = tmp_path / "pi-birdy"
    (repo / ".git").mkdir(parents=True)
    return repo


def test_version_from_git_and_cached(tmp_path):
    run = FakeRunner()
    u = Updater(clone(tmp_path), tmp_path / "data", runner=run)
    assert u.version() == "b44c9bb · 2026-12-02"
    assert u.version() == "b44c9bb · 2026-12-02"
    git = [c for c in run.calls if c[0] == "git"]
    assert len(git) == 1 and "--format=%h · %cs" in git[0]


def test_no_version_and_no_update_without_a_git_clone(tmp_path):
    run = FakeRunner()
    repo = tmp_path / "pi-birdy"
    repo.mkdir()
    u = Updater(repo, tmp_path / "data", runner=run)
    assert u.version() is None and u.available() is False
    assert run.calls == []          # rsync'd from the Mac: nothing asked


def test_available_needs_sudo_without_a_password(tmp_path):
    run = FakeRunner(**{"sudo -n true": (1, "")})
    u = Updater(clone(tmp_path), tmp_path / "data", runner=run)
    assert u.available() is False and u.available() is False
    assert run.calls.count(["sudo", "-n", "true"]) == 1      # cached
    assert Updater(clone(tmp_path / "b"), tmp_path / "data", runner=FakeRunner()).available() is True


def test_running_asks_systemd_each_time(tmp_path):
    run = FakeRunner(systemctl=(0, ""))
    u = Updater(clone(tmp_path), tmp_path / "data", runner=run)
    assert u.running() and u.running()
    assert run.calls.count(["systemctl", "is-active", "--quiet", "birdy-update"]) == 2
    assert Updater(clone(tmp_path / "b"), tmp_path / "data", runner=FakeRunner(systemctl=(3, ""))).running() is False


def test_running_is_false_where_there_is_no_systemctl(tmp_path):
    u = Updater(clone(tmp_path), tmp_path / "data", runner=FakeRunner(systemctl=FileNotFoundError("systemctl")))
    assert u.running() is False


def test_start_runs_the_script_in_its_own_unit(tmp_path):
    run = FakeRunner()
    repo = clone(tmp_path)
    u = Updater(repo, tmp_path / "data", runner=run, user="otman")
    u.start()
    assert run.calls[-1] == [
        "sudo", "-n", "systemd-run", "--unit", "birdy-update", "--collect", "--uid", "otman",
        "--working-directory", str(repo), "/bin/bash", "deploy/update.sh", str(tmp_path / "data" / "update.log"),
    ]


def test_start_user_defaults_to_the_service_user(tmp_path):
    import getpass

    run = FakeRunner()
    Updater(clone(tmp_path), tmp_path / "data", runner=run).start()
    assert run.calls[-1][run.calls[-1].index("--uid") + 1] == getpass.getuser()


def test_start_refused_while_running_or_unavailable(tmp_path):
    run = FakeRunner(systemctl=(0, ""))
    u = Updater(clone(tmp_path), tmp_path / "data", runner=run)
    with pytest.raises(UpdateError, match="already running"):
        u.start()
    assert not any("systemd-run" in c for c in run.calls)
    u = Updater(clone(tmp_path / "b"), tmp_path / "data", runner=FakeRunner(**{"sudo -n true": (1, "")}))
    with pytest.raises(UpdateError):
        u.start()


def test_start_reports_a_failed_systemd_run(tmp_path):
    u = Updater(clone(tmp_path), tmp_path / "data", runner=FakeRunner(**{"sudo -n systemd-run": (1, "")}))
    with pytest.raises(UpdateError, match="no luck"):
        u.start()


def test_last_log_and_last_failed(tmp_path):
    data = tmp_path / "data"
    u = Updater(clone(tmp_path), data, runner=FakeRunner())
    assert u.last_log() == "" and u.last_failed() is False
    data.mkdir()
    (data / "update.log").write_text("".join(f"line {i}\n" for i in range(30)) + "error: cannot pull\nupdate failed: see above\n\n")
    assert u.last_failed() is True
    tail = u.last_log(3)
    assert tail == "line 29\nerror: cannot pull\nupdate failed: see above"
    (data / "update.log").write_text("Already up to date.\nupdated to b44c9bb · 2026-12-02\n")
    assert u.last_failed() is False


def test_update_script_is_executable_and_parses():
    assert os.stat(SCRIPT).st_mode & stat.S_IXUSR
    assert oct(stat.S_IMODE(os.stat(SCRIPT).st_mode)) == "0o755"
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def _fake_repo(tmp_path: Path, pull_rc: int, install_rc: int) -> tuple[Path, Path]:
    """A copy of update.sh in a folder whose git, install.sh and sudo are stand-ins recording their calls."""
    repo = tmp_path / "repo"
    (repo / "deploy").mkdir(parents=True)
    (repo / "deploy" / "update.sh").write_text(SCRIPT.read_text())
    calls = tmp_path / "calls"
    (repo / "deploy" / "install.sh").write_text(f'#!/bin/bash\necho install >> "{calls}"\nexit {install_rc}\n')
    (repo / "deploy" / "install.sh").chmod(0o755)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "git").write_text(
        f'#!/bin/bash\necho "git $*" >> "{calls}"\n'
        f'[ "$1" = pull ] && {{ echo "Already up to date."; exit {pull_rc}; }}\necho "b44c9bb · 2026-12-02"\n'
    )
    (bin_ / "sudo").write_text(f'#!/bin/bash\necho "sudo $*" >> "{calls}"\n')
    for f in bin_.iterdir():
        f.chmod(0o755)
    return repo, calls


@pytest.mark.parametrize("pull_rc,install_rc", [(0, 0), (1, 0), (0, 1)])
def test_update_script_restarts_only_after_a_good_pull_and_install(tmp_path, pull_rc, install_rc):
    repo, calls = _fake_repo(tmp_path, pull_rc, install_rc)
    log = tmp_path / "update.log"
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", "deploy/update.sh", str(log)], cwd=repo, env=env)
    done = calls.read_text()
    lines = [x for x in log.read_text().splitlines() if x.strip()]
    if pull_rc == 0 and install_rc == 0:
        # "Already up to date" still installs and restarts: that repairs a half-failed earlier update
        assert r.returncode == 0 and "install" in done and "sudo -n systemctl restart birdy" in done
        assert any(x.startswith("updated to b44c9bb") for x in lines)
        assert not (repo / ".update-in-progress").exists()
    else:
        # a failed install may have left the venv half written: the marker stays, for the repair at boot
        assert (repo / ".update-in-progress").exists() == (pull_rc == 0)
        assert r.returncode != 0 and "restart" not in done
        assert lines[-1].startswith("update failed")
        assert ("install" in done) == (pull_rc == 0)


def test_update_script_finishes_an_interrupted_update(tmp_path):
    """The marker of a run a power cut interrupted: tidy the tree, then pull, install and restart as usual."""
    repo, calls = _fake_repo(tmp_path, 0, 0)
    log = tmp_path / "update.log"
    (repo / ".update-in-progress").write_text(f"{log}\n")
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", "deploy/update.sh", str(log)], cwd=repo, env=env)
    done = calls.read_text().splitlines()
    assert r.returncode == 0
    assert done.index("git reset --hard -q") < done.index("git pull --ff-only") < done.index("install")
    assert "sudo -n systemctl restart birdy" in done
    assert not (repo / ".update-in-progress").exists()
    assert "finishing an update that was interrupted" in log.read_text()


def test_repair_unit_runs_the_update_script_with_the_marker(tmp_path):
    unit = (REPO / "deploy" / "birdy-repair.service").read_text()
    assert "ConditionPathExists=/home/yassine/pi-birdy/.update-in-progress" in unit
    assert 'deploy/update.sh "$(cat .update-in-progress)"' in unit
    assert "birdy-repair.service" in (REPO / "deploy" / "install.sh").read_text()
