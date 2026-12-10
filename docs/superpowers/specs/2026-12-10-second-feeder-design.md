# A second feeder: ready-made card, Camera Module 3, updates from the page

Date: 2026-12-10

## Goal

Otman in Gent (Belgium) gets a working birdy with no SSH and no typing. Yassine prepares a 32 GB
card on his Mac and posts it with a Camera Module 3. Otman owns a Pi 4. He attaches the camera,
inserts the card, plugs in power, waits, and opens `http://birdy.local:8000/settings`.

Decided with Yassine:

- Yassine flashes the card; Otman does not.
- Nobody can log in to Otman's Pi from outside his home.
- The feeder is on the public gallery from day one, as site `gent`.
- The Camera 3 is tried on Yassine's own Pi before the card is posted.

Out of scope: a custom OS image, remote access, e-ink, a multi-site admin page.

## 1. Camera: v2 or 3, recognised at start

Today `camera.main_size` defaults to the v2 sensor (3280×2464) and `lores_size` to 320×240.
The Camera Module 3 (IMX708) is 4608×2592 (16:9) and has a focus motor.

### Frame sizes

- `camera.main_size` and `camera.lores_size` become optional. Absent means **auto**.
- At service start, before anything else is built, `cmd_run` asks the camera for its sensor
  resolution through a new `capture.sensor_size()` (the only new picamera2 call site, in
  `capture.py`). Auto is: `main_size` = the full sensor, `lores_size` = 320 wide with the
  sensor's aspect ratio, height rounded to an even number (v2: 320×240, Camera 3: 320×180).
- Sizes written in `birdy.toml` are used when their aspect ratio matches the sensor's (within
  1 %, the rule `load_config` already uses between the two sizes). Otherwise they are ignored
  for this run with one warning and auto is used. So an existing `birdy.toml` with the v2
  numbers keeps working on a v2 and adapts to a Camera 3 with no edit, and the documented
  `[1640, 1232]` fallback still works on a v2.
- When no camera answers, the configured sizes (or the v2 defaults) are used and the capture
  loop reports `camera_error` as it does today.
- The resolved sizes are what every consumer sees (`config.camera`), so the settings page,
  `crop_box` and the motion detector need no change. A settings-page save does not write
  sizes that came from auto: the keys stay absent.
- `birdy.toml.example` ships with both keys commented out and explains auto.
- `/settings` → System shows the camera found (`Camera Module 3 · 4608×2592`) and the sizes.

### Watch area after a camera change

`motion.roi` is in lores pixels. A polygon drawn for 320×240 can have points outside 320×180.

- `load_config` no longer rejects ROI points outside the frame at load time for the height it
  cannot know yet; the check moves to after the sizes are resolved.
- When the stored polygon does not fit the resolved frame, the service runs with the whole
  frame as the watch area, logs one warning, and `/settings` shows a line at the top of the
  Camera part: "The camera changed. Draw the watch area again."
- `birdy.toml` is not rewritten by this. Putting the old camera back restores the old polygon.
- The settings page keeps rejecting a posted polygon with points outside the current frame.

### Focus

- When the camera has a focus motor (`AfMode` in `picam2.camera_controls`), each camera session
  runs one autofocus cycle after the exposure settles, then leaves the lens where it stopped.
  Continuous autofocus is not used: it hunts on window glass and reflections.
- The cycle looks at the watch area, not the whole frame (`AfMetering` windows set to the ROI's
  bounding box, scaled to the sensor), so it focuses on the feeder and not on the window frame.
- A failed or timed-out cycle is one warning; the session carries on.
- A **Refocus** button in the Camera part of `/settings` (`POST /camera/refocus`, same `next`
  rule as `POST /camera`; 409 unless the camera is capturing; hidden when the camera has no
  focus motor) sets `RuntimeState.request_refocus()`; the capture loop runs a cycle on its next
  frame. `/status` carries `camera.model` and `camera.focus` (`fixed`, `ok`, `failed`).
- The lens position found is logged (`camera: focused at 1.8 dioptres`).

### Test on Yassine's Pi

Attach the Camera 3 to the Pi in Sintra, `deploy/deploy.sh`, then check: the log line naming
the camera and sizes, a sharp frame on `/settings`, the "draw the watch area again" line, one
capture through the pipeline, **Refocus**. Then put the v2 back and confirm the old watch area
and 320×240 return with no edit.

## 2. The card

### What Yassine does

1. Flash Raspberry Pi OS Lite (64-bit, Trixie) with Raspberry Pi Imager, no customisation.
2. Run `deploy/prepare-card.sh` with the card still mounted (`/Volumes/bootfs`).
3. Add the printed line to the gallery server and the feeder to `sites.json` (section 4).
4. Eject, post the card and the camera with the printed guide.

### `deploy/prepare-card.sh` (Mac)

Asks for, or takes as flags: feeder name, place, site id, latitude and longitude, Wi-Fi name,
Wi-Fi key, Wi-Fi country, Pi user name. Nothing it is given is stored in the repo.

It writes to the card's boot partition only (the Mac cannot write the Linux partition):

- cloud-init `user-data` and `network-config` (Raspberry Pi OS Trixie applies these at first
  boot): hostname `birdy`, the user with password-less `sudo` and a generated password (printed
  once for Yassine to note on the guide), Wi-Fi, time zone `Europe/Brussels`, SSH on for the
  home network only as a last resort.
- `birdy/birdy.toml`: `site.name`, `site.lat/lon`, a whole-frame `motion.roi`, no camera sizes
  (auto), `[publish] enabled = true`, the gallery host, `site_id`, `remote_dir = "/"`.
  Mode 600 once it is on the Pi.
- `birdy/birdy_publish` and `.pub`: a fresh ed25519 key made on the Mac with `ssh-keygen`.
- `birdy/first-boot.sh` and a systemd unit that cloud-init installs and enables.

It prints the `authorized_keys` line and the `sites.json` entry for section 4, and refuses to
run when the volume does not look like a freshly flashed Raspberry Pi OS boot partition.

The plan's first task verifies the cloud-init file names and keys against the image actually
downloaded, before any code is written around them.

### First boot on the Pi

`birdy-first-boot.service` runs `first-boot.sh` as the user on every boot until it succeeds:

1. Wait for the network (up to 10 min), then `git clone` the public repo to `~/pi-birdy`
   (or `git pull` when a previous try got that far).
2. Move `birdy.toml` and the publish key from the boot partition into place (never overwriting
   ones already there).
3. Run `deploy/install.sh`.
4. On success: remove the Wi-Fi key, the publish key and `birdy.toml` from the boot partition,
   write a marker so the unit does not run again.
5. Every run appends to a log that is copied to the boot partition as `birdy-install.log`.
   If the Pi never comes up, Otman puts the card in any computer and sends that file.

`install.sh` changes: it installs `git`, and it keeps an existing `~/.ssh/birdy_publish`
(already the case).

## 3. Update birdy from the page

With no remote access this is how a fix reaches Otman.

- `/settings` → System shows the running version (short commit and its date).
- **Update birdy** (`POST /settings/update`) starts `deploy/update.sh` in its own transient
  systemd unit (`sudo systemd-run --unit birdy-update`), so it survives the service restart it
  ends with. The script: `git pull --ff-only`, `deploy/install.sh`, `systemctl restart birdy`.
  Output goes to `data/update.log`.
- The page shows "updating…" and, after the restart, the new version or the last lines of the
  log when it failed. A failed pull or install leaves the running service untouched.
- The button shows only when the folder is a git clone and `sudo -n true` works. Yassine's Pi
  (rsync deploy, no `.git`) shows the version line "deployed from the Mac" and no button.
- 409 while an update is running.

## 4. Gallery

Site `gent`, shown as "Otman · Gent, BE". Before posting the card Yassine runs on the server:

- append the printed `command="/usr/bin/rrsync /srv/birdy/sites/gent",restrict …` line to
  `/srv/birdy/sites/.ssh/authorized_keys`;
- `mkdir -p /srv/birdy/sites/gent && chown birdy:birdy /srv/birdy/sites/gent`;
- add `{"id":"gent","name":"Otman","place":"Gent, BE"}` to `/srv/birdy/sites.json`.

Until the first photo is published the gallery must not break on a site with no manifest; the
plan checks the pages for that and fixes them if needed.

## 5. Otman's guide

One printed page, `docs/feeder-guide.md` (English), with a line for the Pi password:

1. Attach the camera cable (which way the blue side faces, with the Pi unplugged).
2. Insert the card, place the Pi at the window, plug in power.
3. Wait 20 minutes the first time.
4. Open `http://birdy.local:8000/settings` on a phone on the home Wi-Fi (and what to try when
   it does not open: the router's device list at `http://fritz.box` for the address).
5. Camera part: draw the watch area, press **Refocus** if the picture is soft.
6. Messages part: follow the steps on the page.
7. When Yassine says there is a new version: System → **Update birdy**.
8. If nothing works after an hour: card into a computer, send `birdy-install.log`.

## Testing

- Unit tests (Mac): size resolution for v2, Camera 3, mismatched configured sizes and no
  camera; ROI fallback; settings save keeps auto sizes absent; refocus request and route;
  update route (git/sudo absent, running, started) with a fake runner; `prepare-card.sh` run
  against a temporary folder standing in for the boot partition.
- Real camera: the test on Yassine's Pi above.
- First boot cannot be tested without a second Pi. The risk is covered by the retry on every
  boot and the log on the boot partition.

## Risks

- First boot is unproven on hardware before posting. Yassine may choose to boot the card once
  in his own Pi after all (20 min with his birdy offline); the script is the same.
- `birdy.local` may not resolve on some phones; the guide gives the router fallback.
