#!/usr/bin/env bash
# Prepare a freshly flashed Raspberry Pi OS (Trixie, Lite 64-bit) card for a new feeder.
# Run on the Mac with the card mounted; it writes to the boot partition only:
#   user-data, network-config (cloud-init: user, Wi-Fi, a unit that runs first-boot.sh),
#   meta-data (only when absent) and birdy/ (birdy.toml, publish key, first-boot.sh, env).
# Every value can be given as a flag; a missing one is asked for (the Wi-Fi key without echo).
# Pass the Wi-Fi name in single quotes: an interactive shell expands "!" in double quotes.
#   deploy/prepare-card.sh --name Otman --place 'Gent, BE' --site-id gent --lat 51.05 --lon 3.72 \
#     --wifi-ssid 'FRITZ!Box 7530 XX' --user otman
# Nothing given to it is stored in the repo. Runs on macOS's bash 3.2.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)

BOOT=/Volumes/bootfs NAME= PLACE= SITE= LAT= LON= SSID= WIFI_KEY= COUNTRY=BE TZONE=Europe/Brussels
PI_USER= PASSWORD= SSID2= WIFI_KEY2= GALLERY=91.98.229.209 REPO=https://github.com/cinnah/pi-birdy.git BRANCH=master

die() { echo "prepare-card: $*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || die "$1 needs a value"
  case $1 in
    --boot) BOOT=$2 ;; --name) NAME=$2 ;; --place) PLACE=$2 ;; --site-id) SITE=$2 ;;
    --lat) LAT=$2 ;; --lon) LON=$2 ;; --wifi-ssid) SSID=$2 ;; --wifi-key) WIFI_KEY=$2 ;;
    --country) COUNTRY=$2 ;; --timezone) TZONE=$2 ;; --user) PI_USER=$2 ;; --password) PASSWORD=$2 ;;
    --also-wifi-ssid) SSID2=$2 ;; --also-wifi-key) WIFI_KEY2=$2 ;;
    --gallery-host) GALLERY=$2 ;; --repo) REPO=$2 ;; --branch) BRANCH=$2 ;;
    *) die "unknown option $1" ;;
  esac
  shift 2
done

# ask VAR flag "prompt" [secret]: only when the value was not given and there is someone to ask
ask() {
  eval "[ -n \"\${$1}\" ]" && return 0
  [ -t 0 ] || die "missing --$2"
  local v
  if [ -n "${4:-}" ]; then read -r -s -p "$3: " v; echo >&2; else read -r -p "$3: " v; fi
  eval "$1=\$v"
}

[ -f "$BOOT/cmdline.txt" ] && [ -f "$BOOT/config.txt" ] ||
  die "$BOOT does not look like a Raspberry Pi boot partition (no cmdline.txt and config.txt)"

ask NAME name "Feeder name (shown in the gallery, e.g. Otman)"
ask PLACE place "Place (e.g. Gent, BE)"
ask SITE site-id "Site id (a-z, 0-9, -; e.g. gent)"
ask LAT lat "Latitude (e.g. 51.05)"
ask LON lon "Longitude (e.g. 3.72)"
ask SSID wifi-ssid "Wi-Fi name"
ask WIFI_KEY wifi-key "Wi-Fi key" secret
ask PI_USER user "Pi user name (e.g. otman)"
# A second Wi-Fi the Pi may also join: yours, to boot the card once at home before posting it.
[ -z "$SSID2" ] || ask WIFI_KEY2 also-wifi-key "Key of the second Wi-Fi ($SSID2)" secret
[ -n "$PASSWORD" ] || PASSWORD=$(openssl rand -base64 9)
COUNTRY=$(echo "$COUNTRY" | tr 'a-z' 'A-Z')

# Everything is checked before anything is written.
for v in "$NAME" "$PLACE" "$SSID" "$WIFI_KEY" "$SSID2" "$WIFI_KEY2" "$PASSWORD" "$REPO" "$BRANCH" "$GALLERY" "$TZONE"; do
  case $v in *[[:cntrl:]]*) die "values may not contain control characters or line breaks" ;; esac
done
re_site='^[a-z0-9-]{1,32}$'; re_num='^-?[0-9]+(\.[0-9]+)?$'; re_user='^[a-z_][a-z0-9_-]{0,31}$'
re_cc='^[A-Z][A-Z]$'; re_tz='^[A-Za-z0-9_+/-]+$'; re_host='^[A-Za-z0-9.-]+$'; re_hex='^[0-9A-Fa-f]{64}$'
[[ $SITE =~ $re_site ]] || die "site id must match [a-z0-9-]{1,32}: $SITE"
[[ $LAT =~ $re_num ]] && awk -v x="$LAT" 'BEGIN { exit !(x >= -90 && x <= 90) }' || die "latitude must be a number between -90 and 90: $LAT"
[[ $LON =~ $re_num ]] && awk -v x="$LON" 'BEGIN { exit !(x >= -180 && x <= 180) }' || die "longitude must be a number between -180 and 180: $LON"
[[ $PI_USER =~ $re_user ]] && [ "$PI_USER" != root ] || die "user name must be lower case letters, digits, - or _: $PI_USER"
[[ $COUNTRY =~ $re_cc ]] || die "country must be a two-letter code: $COUNTRY"
[[ $TZONE =~ $re_tz ]] || die "time zone looks wrong: $TZONE"
[[ $GALLERY =~ $re_host ]] || die "gallery host must be a plain host name or IP: $GALLERY"
[ -n "$NAME" ] && [ -n "$SSID" ] && [ -n "$PASSWORD" ] || die "feeder name, Wi-Fi name and password may not be empty"
[ ${#WIFI_KEY} -ge 8 ] && [ ${#WIFI_KEY} -le 63 ] || [[ $WIFI_KEY =~ $re_hex ]] ||
  die "a Wi-Fi (WPA) key is 8 to 63 characters, or 64 hex digits"
[ -z "$SSID2" ] || { [ ${#WIFI_KEY2} -ge 8 ] && [ ${#WIFI_KEY2} -le 63 ]; } || [[ $WIFI_KEY2 =~ $re_hex ]] ||
  die "the second Wi-Fi key is 8 to 63 characters, or 64 hex digits"

# Double-quoted YAML, TOML and JSON strings all take \ and " escaped the same way.
q() { printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'; }

cat >"$BOOT/user-data" <<EOF
#cloud-config
hostname: birdy
manage_etc_hosts: true
timezone: $TZONE
enable_ssh: true
ssh_pwauth: true
users:
  - name: $PI_USER
    groups: users,adm,dialout,audio,netdev,video,plugdev,cdrom,games,input,gpio,spi,i2c,render,sudo
    shell: /bin/bash
    lock_passwd: false
    sudo: ALL=(ALL) NOPASSWD:ALL
chpasswd:
  expire: false
  users:
    - name: $PI_USER
      password: "$(q "$PASSWORD")"
      type: text
write_files:
  - path: /etc/systemd/system/birdy-first-boot.service
    content: |
      [Unit]
      Description=Install birdy (first boot)
      After=network-online.target
      Wants=network-online.target
      ConditionPathExists=!/home/$PI_USER/.birdy-installed
      [Service]
      Type=oneshot
      User=$PI_USER
      ExecStart=/bin/bash /boot/firmware/birdy/first-boot.sh
      TimeoutStartSec=3600
      Restart=on-failure
      RestartSec=600
      [Install]
      WantedBy=multi-user.target
runcmd:
  - raspi-config nonint do_wifi_country $COUNTRY || true   # Raspberry Pi OS keeps the Wi-Fi radio blocked until a country is set
  - rfkill unblock wifi || true
  - systemctl daemon-reload
  - systemctl enable birdy-first-boot.service
  - systemctl start --no-block birdy-first-boot.service
EOF

cat >"$BOOT/network-config" <<EOF
network:
  version: 2
  ethernets:
    eth0:
      dhcp4: true
      optional: true
  wifis:
    wlan0:
      dhcp4: true
      optional: true
      regulatory-domain: "$COUNTRY"
      access-points:
        "$(q "$SSID")":
          password: "$(q "$WIFI_KEY")"
EOF
if [ -n "$SSID2" ]; then
  printf '        "%s":\n          password: "%s"\n' "$(q "$SSID2")" "$(q "$WIFI_KEY2")" >>"$BOOT/network-config"
fi

[ -f "$BOOT/meta-data" ] || echo "instance-id: birdy-$SITE" >"$BOOT/meta-data"

mkdir -p "$BOOT/birdy"
cat >"$BOOT/birdy/birdy.toml" <<EOF
[site]
name = "$(q "$NAME")"
lat = $LAT
lon = $LON

[motion]
roi = [[0, 0], [319, 0], [319, 179], [0, 179]]

[publish]
enabled = true
host = "$GALLERY"
user = "birdy"
remote_dir = "/"
site_id = "$SITE"
EOF

KEY="$BOOT/birdy/birdy_publish"
[ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -C "birdy-publish@$SITE" -f "$KEY"
[ -f "$KEY.pub" ] || ssh-keygen -y -f "$KEY" >"$KEY.pub"
chmod 600 "$KEY"
cp "$HERE/first-boot.sh" "$BOOT/birdy/first-boot.sh"
printf 'REPO=%q\nBRANCH=%q\n' "$REPO" "$BRANCH" >"$BOOT/birdy/env"

echo
echo "Pi user: $PI_USER"
echo "Pi password: $PASSWORD"
echo
echo "authorized_keys line for the gallery server (/srv/birdy/sites/.ssh/authorized_keys):"
echo "command=\"/usr/bin/rrsync /srv/birdy/sites/$SITE\",restrict $(cat "$KEY.pub")"
echo
echo "sites.json entry:"
echo "{\"id\":\"$SITE\",\"name\":\"$(q "$NAME")\",\"place\":\"$(q "$PLACE")\"}"
echo
echo "Done: eject the card."
