# Second Feeder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Otman's Pi 4 + Camera Module 3 runs birdy from a card Yassine prepares, with no SSH; birdy recognises a v2 or a Camera 3 at start; fixes reach it through an Update button.

**Architecture:** `cmd_run` asks the camera what it is once (`capture.sensor_info`) and tells `config.py` (`set_sensor`), so every `load_config` in the process (start, watcher, settings save) resolves the same frame sizes. Focus and refocus live in `capture.py`. Updates run in a transient systemd unit. The card is stock Raspberry Pi OS plus cloud-init files and a first-boot script on the boot partition.

**Tech Stack:** Python 3.11/3.13, picamera2 (Pi only, `capture.py` only), FastAPI + Jinja, bash, cloud-init (`user-data`, `network-config` on `bootfs`), systemd.

Spec: `docs/superpowers/specs/2026-12-10-second-feeder-design.md`. Read it and `CLAUDE.md` first.
Every task: TDD (failing test first), `.venv/bin/pytest` green before the commit, commit message
in the repo's style (`Area: what changed`).

Order: 1 → 2 → 3 → 4 share files and run in sequence. 5 and 6 touch other files.

---

### Task 1: Frame sizes follow the sensor (config + settings)

**Files:** `birdy/config.py`, `birdy/settings.py`, `birdy.toml.example`, `tests/test_config.py`, `tests/test_settings.py`

Interfaces:

```python
# config.py
V2_SENSOR = (3280, 2464)
_sensor: tuple[int, int] | None = None          # set once per process by cmd_run

def set_sensor(size: tuple[int, int] | None) -> None: ...

def auto_sizes(sensor: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    """(main, lores): the full sensor, and 320 wide with its aspect ratio, even height."""
    w, h = sensor
    return (w, h), (320, round(320 * h / w / 2) * 2)      # 3280x2464 -> 320x240, 4608x2592 -> 320x180

@dataclass(frozen=True)
class CameraConfig:
    main_size: tuple[int, int]
    lores_size: tuple[int, int]
    jpeg_quality: int
    auto: bool = field(default=False, metadata={"toml": False})   # sizes came from the sensor, not the file

@dataclass(frozen=True)
class MotionConfig:
    ...
    roi_reset: bool = field(default=False, metadata={"toml": False})  # stored polygon did not fit the frame
```

Rules in `load_config`:

- No `main_size` and no `lores_size` in the file → auto: `auto_sizes(_sensor or V2_SENSOR)`, `auto=True`.
- Only one of the two in the file → `ConfigError("camera.main_size and camera.lores_size must be set together (or both left out)")`.
- Both in the file → existing aspect check between them. Then, when `_sensor` is set and their
  aspect differs from the sensor's by more than 1 %: one `log.warning` per process
  (`camera sizes in birdy.toml (3280x2464) do not match the camera (4608x2592); using 4608x2592 / 320x180`),
  auto sizes, `auto=True`.
- ROI: a point outside the resolved lores frame no longer raises. The ROI becomes the whole frame
  `((0,0),(lw-1,0),(lw-1,lh-1),(0,lh-1))`, `roi_reset=True`, one warning per process.
- `settings.config_to_dict` skips fields whose `metadata.get("toml") is False`, and skips
  `main_size`/`lores_size` when `config.camera.auto`.
- `settings.save_settings` raises `ConfigError` naming the point when a `patch.roi` point is
  outside `current.camera.lores_size` (the load no longer does).
- `birdy.toml.example`: both size keys commented out, with the explanation of auto and the
  `[1640, 1232]` + `[320, 240]` fallback pair for a v2.

Tests (each resets `config._sensor` with `monkeypatch.setattr`):

- [ ] `auto_sizes((3280, 2464)) == ((3280, 2464), (320, 240))`, `auto_sizes((4608, 2592)) == ((4608, 2592), (320, 180))`
- [ ] no sizes + no sensor → v2 sizes, `auto` True; no sizes + Camera 3 sensor → 4608×2592 / 320×180
- [ ] file sizes 3280×2464/320×240 + v2 sensor → kept, `auto` False; + Camera 3 sensor → auto sizes, `auto` True, warning logged once over two loads
- [ ] file sizes 1640×1232/320×240 + v2 sensor → kept
- [ ] one size only → ConfigError
- [ ] ROI `[[40,60],[280,60],[280,220],[40,220]]` + Camera 3 sensor → whole-frame ROI for 320×180, `roi_reset` True
- [ ] `config_to_dict` of an auto config has no `main_size`, `lores_size`, `auto`, `roi_reset` keys; of a non-auto config it has both sizes
- [ ] `save_settings` with an ROI point `[300, 200]` on a 320×180 config raises ConfigError and leaves the file untouched
- [ ] existing suite passes (update the test that expected the out-of-frame ROI ConfigError at load)
- [ ] Commit: `Config: frame sizes follow the camera's sensor; a watch area that no longer fits falls back to the whole frame`

### Task 2: Ask the camera what it is; focus once per session; refocus on request

**Files:** `birdy/capture.py`, `birdy/state.py`, `birdy/cli.py`, `tests/test_capture.py`, `tests/test_cli.py`, `tests/test_state.py` (create if absent)

```python
# capture.py
SENSOR_NAMES = {"imx219": "Camera Module 2", "imx708": "Camera Module 3", "imx477": "HQ Camera", "ov5647": "Camera Module 1"}

@dataclass(frozen=True)
class SensorInfo:
    model: str                 # "Camera Module 3" (the sensor id when unknown, e.g. "imx296")
    size: tuple[int, int]
    has_focus: bool

def camera_name(sensor_id: str) -> str:
    """'imx708_wide_noir' -> 'Camera Module 3'; unknown ids are returned as they are."""

def sensor_info() -> SensorInfo | None:
    """What camera is attached, or None when there is none. Opens and closes it. Pi only."""
    from picamera2 import Picamera2
    if not Picamera2.global_camera_info():
        return None
    picam2 = Picamera2()
    try:
        return SensorInfo(camera_name(str(picam2.camera_properties.get("Model", ""))),
                          tuple(picam2.sensor_resolution), "AfMode" in picam2.camera_controls)
    finally:
        picam2.close()

def focus_window(roi, lores_size, max_crop) -> tuple[int, int, int, int]:
    """The ROI's bounding box as an AfWindows rectangle: fractions of the lores frame mapped
    into `max_crop` (x, y, w, h = the camera's ScalerCropMaximum). Pure."""

FOCUS_TIMEOUT = 10.0

def focus_once(picam2, roi, lores_size) -> float | None:
    """One autofocus cycle on the watch area, then the lens stays. Returns the lens position
    (dioptres) or None when the camera has no focus motor. Raises on failure/timeout."""
    if "AfMode" not in picam2.camera_controls:
        return None
    from libcamera import controls
    window = focus_window(roi, lores_size, picam2.camera_properties["ScalerCropMaximum"])
    picam2.set_controls({"AfMode": controls.AfModeEnum.Auto,
                         "AfMetering": controls.AfMeteringEnum.Windows, "AfWindows": [window]})
    job = picam2.autofocus_cycle(wait=False)
    if not picam2.wait(job, timeout=FOCUS_TIMEOUT):
        raise RuntimeError("autofocus did not find focus")
    return picam2.capture_metadata().get("LensPosition")
```

- `run_capture`: after `camera_session` opens (and at each `state.take_refocus_request()` in the
  frame loop) call `_focus(picam2, config, state)`: wraps `focus_once`; None → `state.update(camera_focus="fixed")`;
  a number → `camera_focus="ok"`, `log.info("camera: focused at %.1f dioptres", pos)`; exception →
  `camera_focus="failed"`, one `log.warning`. Never raises. After a refocus the motion detector is
  rebuilt (the picture changed; warm-up suppresses triggers).
- `state.py`: fields `camera_model: str | None = None`, `camera_size: tuple[int,int] | None = None`,
  `camera_focus: str | None = None`, `refocus_requested`; `request_refocus()`, `take_refocus_request()`
  (same shape as the capture request); `snapshot()` gains
  `"camera": {"model": ..., "size": [w, h] or None, "focus": ...}`.
- `cli.cmd_run`, first thing after the socket bind: `info = _sensor()` (a module-level helper that
  imports `capture.sensor_info`, returns None and logs one warning on any exception);
  when found: `config_mod.set_sensor(info.size)`, `config = load_config(config_path)`,
  `log.info("camera: %s, %dx%d stills, %dx%d analysis", ...)`; after `state` is built:
  `state.update(camera_model=..., camera_size=...)`. `birdy roi`/`grab_lores_frame` callers do the same resolve.

Tests (no picamera2: fake objects / monkeypatch):

- [ ] `camera_name`: `imx708_wide_noir` → Camera Module 3, `imx219` → Camera Module 2, `imx296` → `imx296`
- [ ] `focus_window(roi=((80,45),(240,45),(240,135),(80,135)), (320,180), (0,0,4608,2592)) == (1152, 648, 2304, 1296)`; with a max-crop offset `(16, 0, 4608, 2592)` x starts at 1168
- [ ] `focus_once` with a fake picam2 lacking `AfMode` → None, no controls set; with `AfMode` (stub `libcamera.controls` via `sys.modules`) → sets the three controls and returns the fake LensPosition; `wait` False → RuntimeError
- [ ] `run_capture` with the stubbed session: focus runs once at session start; `state.request_refocus()` runs it again within the loop; a raising `focus_once` sets `camera_focus == "failed"` and capture continues
- [ ] state: refocus request is consumed once; snapshot has the `camera` dict
- [ ] `cmd_run` with a monkeypatched `_sensor` returning a Camera 3 builds the pipeline with `lores_size == (320, 180)`
- [ ] Commit: `Camera: recognised at start (v2 or 3); one autofocus on the watch area per session, refocus on request`

### Task 3: The page: camera line, "draw the watch area again", Refocus

**Files:** `birdy/web/app.py`, `birdy/web/templates/settings.html`, `birdy/web/templates/_camera.html` (if the button fits there), `tests/test_web.py`

- `POST /camera/refocus` (form `next`, same rule as `POST /camera`): 409 unless `state.state == "capturing"`;
  404-free; calls `state.request_refocus()`; 303 to `next`.
- Settings page, Camera part: a **Refocus** button, rendered only when `state.camera_focus in ("ok", "failed")`;
  next to it the readout `focus: ok` / an ERR-style `focus failed, press Refocus`.
- Settings page, top of the Camera part, when `live.get().motion.roi_reset`: the line
  "The camera changed. Draw the watch area again." (existing notice/ERR styling from `DESIGN.md`).
- System part: read-only row **Camera** = `Camera Module 3 · 4608×2592 · analysis 320×180`
  (`not found` when `state.camera_model` is None), replacing the two raw size rows if they exist.
- `create_app` reads `lores_size` once already; keep that (sizes are fixed per process).
- `/status` passes the snapshot's `camera` dict through.

Tests: route 409 when not capturing, 303 + request set when capturing, bad `next` → `/`; page shows
the button only with a focus motor; shows the redraw line only when `roi_reset`; System row text;
`/status` has `camera.model`.

- [ ] Commit: `Settings page: the camera found, Refocus, and a prompt to redraw the watch area after a camera change`

### Task 4: Update birdy from the page

**Files:** create `birdy/update.py`, `deploy/update.sh`, `tests/test_update.py`; modify `birdy/web/app.py`, `birdy/web/templates/settings.html`, `birdy/cli.py`, `tests/test_web.py`

```python
# update.py
class Updater:
    UNIT = "birdy-update"
    def __init__(self, repo: Path, data_dir: Path, runner=subprocess.run): ...
    def version(self) -> str | None      # "b44c9bb · 2026-12-02" from `git log -1 --format=%h · %cs`; None when not a git clone (cached)
    def available(self) -> bool          # (repo/".git").exists() and `sudo -n true` exits 0 (cached per process)
    def running(self) -> bool            # `systemctl is-active --quiet birdy-update` exits 0
    def start(self) -> None              # raises UpdateError when not available or already running
    def last_log(self, lines: int = 12) -> str   # tail of data_dir/"update.log", "" when absent
    def last_failed(self) -> bool        # the log's last line starts with "update failed"
```

`start()` runs
`sudo -n systemd-run --unit birdy-update --collect --uid <user> --working-directory <repo> /bin/bash deploy/update.sh <data_dir>/update.log`.

`deploy/update.sh <log>`: `exec >"$1" 2>&1`; `set -e`; trap ERR → `echo "update failed: see above"`;
`git pull --ff-only`; `deploy/install.sh`; `echo "updated to $(git log -1 --format='%h · %cs')"`;
`sudo systemctl restart birdy`. (`install.sh` itself does `enable --now`, which does not restart a running service.)

- `cmd_run` builds `Updater(repo=Path(__file__).resolve().parent.parent, data_dir=config.storage.data_dir)` and passes it to `create_app(updater=...)` (default None → no version row logic breaks; tests pass a fake).
- System part: row **Version** = the version, or `deployed from the Mac` when `version()` is None.
  **Update birdy** button (two-tap confirm like Delete) when `available()`; while `running()` the row says
  `updating… the page comes back in a few minutes`; when `last_failed()` an ERR line with `last_log()` in a `<pre>`.
- `POST /settings/update`: 503 without an updater or when not `available()`, 409 while running, else `start()` and 303 to `/settings#system`.

Tests with a fake runner recording argv and returning chosen exit codes: version parsing and None
without `.git`; `available` false when sudo fails; `start` argv; `start` raises while running;
`last_failed`; the three route outcomes; the page states.

- [ ] Commit: `Settings page: Update birdy (git pull, install, restart) for feeders nobody can log in to`

### Task 5: The card

**Files:** create `deploy/prepare-card.sh`, `deploy/first-boot.sh`, `tests/test_prepare_card.py`; modify `deploy/install.sh`

`deploy/prepare-card.sh` (bash, macOS and Linux). Flags, each asked for interactively when absent
(the Wi-Fi key with `read -s`): `--boot` (default `/Volumes/bootfs`), `--name`, `--place`,
`--site-id`, `--lat`, `--lon`, `--wifi-ssid`, `--wifi-key`, `--country` (default `BE`),
`--timezone` (default `Europe/Brussels`), `--user`, `--password` (default: 4 random words-free
`openssl rand -base64 9`), `--gallery-host` (default `91.98.229.209`), `--repo`
(default `https://github.com/cinnah/pi-birdy.git`), `--branch` (default `master`).

It refuses unless `$BOOT/cmdline.txt` and `$BOOT/config.txt` exist; refuses a site id not matching
`[a-z0-9-]{1,32}`; then writes:

`$BOOT/user-data`:

```yaml
#cloud-config
hostname: birdy
manage_etc_hosts: true
timezone: Europe/Brussels
enable_ssh: true
ssh_pwauth: true
users:
  - name: otman
    groups: users,adm,dialout,audio,netdev,video,plugdev,cdrom,games,input,gpio,spi,i2c,render,sudo
    shell: /bin/bash
    lock_passwd: false
    sudo: ALL=(ALL) NOPASSWD:ALL
chpasswd:
  expire: false
  users:
    - {name: otman, password: "<password>", type: text}
write_files:
  - path: /etc/systemd/system/birdy-first-boot.service
    content: |
      [Unit]
      Description=Install birdy (first boot)
      After=network-online.target
      Wants=network-online.target
      ConditionPathExists=!/home/otman/.birdy-installed
      [Service]
      Type=oneshot
      User=otman
      ExecStart=/bin/bash /boot/firmware/birdy/first-boot.sh
      TimeoutStartSec=3600
      [Install]
      WantedBy=multi-user.target
runcmd:
  - systemctl daemon-reload
  - systemctl enable birdy-first-boot.service
  - systemctl start --no-block birdy-first-boot.service
```

`$BOOT/network-config`:

```yaml
network:
  version: 2
  wifis:
    wlan0:
      dhcp4: true
      optional: true
      regulatory-domain: "BE"
      access-points:
        "FRITZ!Box 7530 RJ":
          password: "<key>"
```

(values YAML-quoted with `"` and `\` escaped), `$BOOT/meta-data` left as the image has it (created
with `instance-id: birdy-<site-id>` only when absent), and `$BOOT/birdy/`:
`birdy.toml` (`[site] name/lat/lon`, `[motion] roi = [[0, 0], [319, 0], [319, 179], [0, 179]]`,
`[publish] enabled = true, host, user = "birdy", remote_dir = "/", site_id`), `birdy_publish` +
`birdy_publish.pub` (`ssh-keygen -t ed25519 -N "" -C "birdy-publish@<site-id>"`, never overwriting),
`first-boot.sh` (a copy of `deploy/first-boot.sh`), `env` (`REPO=…`, `BRANCH=…`).

It ends by printing: the Pi user and password, the `authorized_keys` line
`command="/usr/bin/rrsync /srv/birdy/sites/<site-id>",restrict <pubkey>`, the `sites.json` entry
`{"id":"<site-id>","name":"<name>","place":"<place>"}`, and "eject the card".

`deploy/first-boot.sh` (runs as the user on the Pi, on every boot until it succeeds):

```bash
#!/usr/bin/env bash
set -uo pipefail
B=/boot/firmware/birdy; LOG="$HOME/birdy-install.log"
. "$B/env"
save_log() { sudo cp "$LOG" /boot/firmware/birdy-install.log 2>/dev/null || true; }
trap save_log EXIT
exec >>"$LOG" 2>&1
echo "=== first boot $(date -Is) ==="
for i in $(seq 120); do curl -fsI https://github.com >/dev/null 2>&1 && break; sleep 5; done
set -e
sudo apt-get update && sudo apt-get install -y git
if [ -d ~/pi-birdy/.git ]; then git -C ~/pi-birdy pull --ff-only; else git clone --branch "$BRANCH" "$REPO" ~/pi-birdy; fi
[ -f ~/pi-birdy/birdy.toml ] || install -m 600 "$B/birdy.toml" ~/pi-birdy/birdy.toml
mkdir -p ~/.ssh && chmod 700 ~/.ssh
[ -f ~/.ssh/birdy_publish ] || { install -m 600 "$B/birdy_publish" ~/.ssh/birdy_publish; install -m 644 "$B/birdy_publish.pub" ~/.ssh/birdy_publish.pub; }
cd ~/pi-birdy && deploy/install.sh
# done: no secrets stay on the partition any computer can read
sudo rm -f "$B/birdy.toml" "$B/birdy_publish" "$B/birdy_publish.pub"
sudo sed -i 's/password: .*/password: "removed"/' /boot/firmware/network-config /boot/firmware/user-data
touch ~/.birdy-installed
echo "=== birdy installed $(date -Is) ==="
```

`deploy/install.sh`: add `git` to the apt line.

Tests (`tests/test_prepare_card.py`, run the script with `subprocess` against `tmp_path` holding
empty `cmdline.txt` and `config.txt`; skip when `ssh-keygen` is missing):

- [ ] writes all files; `user-data` starts with `#cloud-config` and both YAML files parse (`yaml` if importable, else assert key lines); the SSID with `!` and spaces survives quoting
- [ ] `birdy/birdy.toml` loads with `birdy.config.load_config` (after `set_sensor((4608, 2592))`): site name, lat/lon, publish enabled, `site_id`
- [ ] the private key is mode 600 and the printed `authorized_keys` line contains the `.pub` content and the site id
- [ ] refuses a folder without `cmdline.txt` (exit ≠ 0, nothing written); refuses site id `Gent!`
- [ ] a second run keeps the existing key
- [ ] `bash -n deploy/first-boot.sh deploy/prepare-card.sh deploy/update.sh` clean
- [ ] Commit: `Deploy: prepare-card.sh writes a feeder's Wi-Fi, settings and first-boot install onto a fresh card`

### Task 6: Gallery with a feeder that has no photos yet; Otman's guide; docs

**Files:** `gallery/*.js` (only if needed), `tests/test_gallery.py`, create `docs/feeder-guide.md`; modify `README.md`, `CLAUDE.md`, `gallery/sites.example.json`

- [ ] Read how the gallery pages fetch `sites/<id>/manifest.json`. A site in `sites.json` whose
  manifest 404s must leave the home sheet, `site.html?site=<id>` and the species page working
  (the feeder shown with no entries / "no photos yet"). Fix with the smallest change if it does not; add a test in the style of `tests/test_gallery.py` if that file tests JS behaviour, else describe the manual check in the commit body.
- [ ] `docs/feeder-guide.md`: the eight steps of spec section 5, one page, plain words, with blank
  lines for the Pi user and password. The camera cable: Pi unplugged, the Pi 4's CAMERA port
  (between HDMI and audio), lift the black clip, contacts facing the HDMI ports, press the clip down.
- [ ] `README.md`: Camera Module 3 supported; a short "Preparing a card for someone else" section (`deploy/prepare-card.sh`); the Update button.
- [ ] `CLAUDE.md`: commands (`deploy/prepare-card.sh`), architecture notes for sensor detection, focus, `Updater`, the card; conventions (`camera.main_size/lores_size` optional = auto).
- [ ] Commit: `Docs: the feeder guide, card preparation, Camera Module 3 and updates`

### Task 7: Hardware test on Yassine's Pi (with Yassine)

- [ ] Yassine: power off the Pi, swap in the Camera 3, power on.
- [ ] `ssh yassine@birdy.local 'cp ~/pi-birdy/birdy.toml ~/birdy.toml.v2-backup'`, then `deploy/deploy.sh`.
- [ ] `journalctl -u birdy -n 40`: `camera: Camera Module 3, 4608x2592 stills, 320x180 analysis`, `camera: focused at … dioptres`, no CMA/allocation error.
- [ ] `/settings`: live frame 16:9 and sharp, the redraw line, **Refocus** works, System row.
- [ ] **Take a photo** → a capture goes through the pipeline; open the full photo, check sharpness.
- [ ] Put the v2 back, restart: 320×240, old watch area, no redraw line. `diff` the backup against `birdy.toml`.

### Task 8: Ship

- [ ] Merge to `master`, push (the card clones `master`).
- [ ] Yassine flashes Raspberry Pi OS Lite 64-bit (Trixie); check `/Volumes/bootfs` holds `user-data`/`network-config`/`meta-data` as the plan assumes; run `deploy/prepare-card.sh`.
- [ ] Yassine adds the key line, the folder and the `sites.json` entry on the server.
- [ ] Print `docs/feeder-guide.md` with the password filled in.
