"""deploy/prepare-card.sh run against a temporary folder standing in for the card's boot partition."""

import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from birdy.config import load_config

try:
    import yaml
except ImportError:  # not a dependency: fall back to checking key lines
    yaml = None

pytestmark = pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="needs ssh-keygen")

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "deploy" / "prepare-card.sh"
SSID = "FRITZ!Box 7530 XX"
WIFI_KEY = 'se"cret\\key!'


def boot(tmp_path: Path) -> Path:
    b = tmp_path / "bootfs"
    b.mkdir()
    (b / "cmdline.txt").write_text("")
    (b / "config.txt").write_text("")
    return b


def run(b: Path, **over) -> subprocess.CompletedProcess:
    args = {
        "boot": str(b), "name": "Otman", "place": "Gent, BE", "site-id": "gent", "lat": "51.05",
        "lon": "3.72", "wifi-ssid": SSID, "wifi-key": WIFI_KEY, "user": "otman", "password": "pw-test-123",
    }
    args.update(over)
    argv = ["bash", str(SCRIPT)]
    for k, v in args.items():
        argv += [f"--{k}", v]
    return subprocess.run(argv, capture_output=True, text=True, stdin=subprocess.DEVNULL)


def test_writes_all_files(tmp_path):
    b = boot(tmp_path)
    r = run(b)
    assert r.returncode == 0, r.stderr
    for f in ["user-data", "network-config", "meta-data", "birdy/birdy.toml", "birdy/birdy_publish",
              "birdy/birdy_publish.pub", "birdy/first-boot.sh", "birdy/env"]:
        assert (b / f).is_file(), f
    user_data = (b / "user-data").read_text()
    net = (b / "network-config").read_text()
    assert "  ethernets:\n    eth0:\n      dhcp4: true" in net   # a cable to the router works when the Wi-Fi does not
    assert user_data.startswith("#cloud-config\n")
    assert (b / "birdy/first-boot.sh").read_text() == (REPO / "deploy/first-boot.sh").read_text()
    assert "REPO=https://github.com/cinnah/pi-birdy.git" in (b / "birdy/env").read_text()
    if yaml:
        ud = yaml.safe_load(user_data)
        assert ud["hostname"] == "birdy"
        assert ud["users"][0]["name"] == "otman"
        assert ud["chpasswd"]["users"][0]["password"] == "pw-test-123"
        assert "User=otman" in ud["write_files"][0]["content"]
        ap = yaml.safe_load(net)["network"]["wifis"]["wlan0"]["access-points"]
        assert ap == {SSID: {"password": WIFI_KEY}}
    else:
        assert "  - name: otman\n" in user_data
        assert '      password: "pw-test-123"\n' in user_data
        assert "      User=otman\n" in user_data
        assert '        "FRITZ!Box 7530 XX":\n' in net
        assert '          password: "se\\"cret\\\\key!"\n' in net
    assert 'regulatory-domain: "BE"' in net
    assert "timezone: Europe/Brussels" in user_data


def test_toml_loads(tmp_path):
    b = boot(tmp_path)
    assert run(b, name='Ot"man').returncode == 0
    cfg = load_config(b / "birdy" / "birdy.toml")
    assert cfg.site.name == 'Ot"man'
    assert (cfg.site.lat, cfg.site.lon) == (51.05, 3.72)
    assert cfg.publish.enabled is True
    assert cfg.publish.site_id == "gent"
    assert cfg.publish.host == "91.98.229.209"


def test_key_and_printed_lines(tmp_path):
    b = boot(tmp_path)
    r = run(b)
    key = b / "birdy" / "birdy_publish"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    pub = (b / "birdy" / "birdy_publish.pub").read_text().strip()
    assert "birdy-publish@gent" in pub
    assert f'command="/usr/bin/rrsync /srv/birdy/sites/gent",restrict {pub}' in r.stdout
    assert '{"id":"gent","name":"Otman","place":"Gent, BE"}' in r.stdout
    assert "otman" in r.stdout and "pw-test-123" in r.stdout
    assert WIFI_KEY not in r.stdout + r.stderr


def test_refuses_a_folder_that_is_not_a_boot_partition(tmp_path):
    b = tmp_path / "bootfs"
    b.mkdir()
    (b / "config.txt").write_text("")
    r = run(b)
    assert r.returncode != 0
    assert sorted(p.name for p in b.iterdir()) == ["config.txt"]


@pytest.mark.parametrize("over", [{"site-id": "Gent!"}, {"lat": "51,05"}, {"lon": "east"}, {"lat": "91"}])
def test_refuses_bad_values(tmp_path, over):
    b = boot(tmp_path)
    r = run(b, **over)
    assert r.returncode != 0
    assert sorted(p.name for p in b.iterdir()) == ["cmdline.txt", "config.txt"]


def test_missing_value_without_a_terminal_fails(tmp_path):
    b = boot(tmp_path)
    r = subprocess.run(["bash", str(SCRIPT), "--boot", str(b)], capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    assert r.returncode != 0
    assert "missing --name" in r.stderr


def test_second_run_keeps_the_key(tmp_path):
    b = boot(tmp_path)
    assert run(b).returncode == 0
    first = (b / "birdy" / "birdy_publish").read_text()
    assert run(b).returncode == 0
    assert (b / "birdy" / "birdy_publish").read_text() == first


def test_scripts_parse():
    for name in ["first-boot.sh", "prepare-card.sh", "install.sh"]:
        r = subprocess.run(["bash", "-n", str(REPO / "deploy" / name)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_second_wifi_and_radio_unblock(tmp_path):
    b = boot(tmp_path)
    r = run(b, **{"also-wifi-ssid": "Home Net", "also-wifi-key": "home-key-123"})
    assert r.returncode == 0, r.stderr
    net = (b / "network-config").read_text()
    assert net.endswith('        "Home Net":\n          password: "home-key-123"\n')
    assert f'        "{SSID}":\n' in net   # the feeder's own Wi-Fi is still there
    user_data = (b / "user-data").read_text()
    assert "  - raspi-config nonint do_wifi_country BE || true" in user_data
    assert "  - rfkill unblock wifi || true\n" in user_data


def test_second_wifi_needs_a_valid_key(tmp_path):
    b = boot(tmp_path)
    r = run(b, **{"also-wifi-ssid": "Home Net", "also-wifi-key": "short"})
    assert r.returncode != 0 and not (b / "user-data").exists()
