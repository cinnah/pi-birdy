"""Editable settings: form parsing, config serialisation and atomic save."""

from __future__ import annotations

import json
import dataclasses
import os
import shutil
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import tomli_w

from birdy.config import Config, ConfigError, load_config, roi_point_outside

Point = tuple[int, int]

HEADER = "# Written by the birdy settings page. Comments live in birdy.toml.example.\n\n"

# form field -> config key (used for error messages and field highlighting)
FIELD_KEYS = {
    "roi": "motion.roi",
    "pixel_threshold": "motion.pixel_threshold",
    "min_area": "motion.min_area",
    "background_alpha": "motion.background_alpha",
    "cooldown_seconds": "motion.cooldown_seconds",
    "classifier_threshold": "classifier.threshold",
    "species_threshold": "species.threshold",
    "species_include": "species.include",
    "species_exclude": "species.exclude",
    "detector_threshold": "detector.threshold",
    "visits_gap_seconds": "visits.gap_seconds",
    "site_name": "site.name",
    "region_radius_km": "species.region_radius_km",
    "publish_enabled": "publish.enabled",
    "publish_host": "publish.host",
    "publish_user": "publish.user",
    "publish_remote_dir": "publish.remote_dir",
    "publish_site_id": "publish.site_id",
    "lat": "site.lat",
    "lon": "site.lon",
    "margin_minutes": "daylight.margin_minutes",
    "non_bird_days": "retention.non_bird_days",
    "telegram_enabled": "telegram.enabled",
    "bot_token": "telegram.bot_token",
    "chat_id": "telegram.chat_id",
    "base_url": "telegram.base_url",
    "no_alert": "telegram.no_alert",
    "cooldown_minutes": "telegram.cooldown_minutes",
    "publish_min_confidence": "publish.min_confidence",
    "per_species_per_day": "publish.per_species_per_day",
    "dslr_enabled": "dslr.enabled",
    "dslr_auto_shutter": "dslr.auto_shutter",
    "dslr_region": "dslr.region",
    "dslr_daily_cap": "dslr.daily_cap",
    "dslr_shots_per_visit": "dslr.shots_per_visit",
    "dslr_second_looks": "dslr.second_looks",
}


@dataclass(frozen=True)
class SettingsPatch:
    """Exactly the keys the settings page may change."""

    roi: tuple[Point, ...]
    pixel_threshold: int
    min_area: int
    background_alpha: float
    cooldown_seconds: float
    classifier_threshold: float
    species_threshold: float
    species_include: tuple[str, ...]
    species_exclude: tuple[str, ...]
    detector_threshold: float
    visits_gap_seconds: int
    site_name: str
    region_radius_km: int
    publish_enabled: bool
    publish_host: str
    publish_user: str
    publish_remote_dir: str
    publish_site_id: str
    lat: float | None
    lon: float | None
    margin_minutes: int
    non_bird_days: int
    telegram_enabled: bool
    bot_token: str | None      # None = keep the stored token (the page never shows it, so it can't send it back)
    chat_id: str
    base_url: str
    no_alert: tuple[str, ...]
    cooldown_minutes: int
    publish_min_confidence: float
    per_species_per_day: int
    dslr_enabled: bool
    dslr_region: tuple[float, float, float, float]
    dslr_daily_cap: int
    dslr_auto_shutter: bool
    dslr_shots_per_visit: int = 0
    dslr_second_looks: int = 30


def _plain(value):
    """A config value as TOML takes it: paths as strings, tuples as lists."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def _written(config: Config, section: str, f: dataclasses.Field) -> bool:
    """Whether a field belongs in birdy.toml: not the flags load_config derives
    (metadata toml=False), not frame sizes that came from the sensor."""
    if f.metadata.get("toml") is False:
        return False
    return not (section == "camera" and config.camera.auto and f.name in ("main_size", "lores_size"))


def config_to_dict(config: Config) -> dict:
    """Every key of the config as plain TOML-serialisable values (paths absolute, no None).
    Read off the dataclasses, so a new key needs no line here."""
    return {
        section.name: {
            f.name: _plain(value)
            for f in dataclasses.fields(getattr(config, section.name))
            if _written(config, section.name, f)
            and (value := getattr(getattr(config, section.name), f.name)) is not None
        }
        for section in dataclasses.fields(config)
    }


def apply_patch(data: dict, patch: SettingsPatch) -> dict:
    data["motion"].update(
        roi=[list(p) for p in patch.roi],
        pixel_threshold=patch.pixel_threshold,
        min_area=patch.min_area,
        background_alpha=patch.background_alpha,
        cooldown_seconds=patch.cooldown_seconds,
    )
    data["classifier"]["threshold"] = patch.classifier_threshold
    data["species"]["threshold"] = patch.species_threshold
    data["species"]["include"] = list(patch.species_include)
    data["species"]["exclude"] = list(patch.species_exclude)
    data["detector"]["threshold"] = patch.detector_threshold
    data.setdefault("visits", {})["gap_seconds"] = patch.visits_gap_seconds
    data["site"]["name"] = patch.site_name
    data["species"]["region_radius_km"] = patch.region_radius_km
    data["site"].pop("lat", None)
    data["site"].pop("lon", None)
    # Write whichever is given; load_config rejects one-without-the-other with a clear message.
    if patch.lat is not None:
        data["site"]["lat"] = patch.lat
    if patch.lon is not None:
        data["site"]["lon"] = patch.lon
    data["daylight"]["margin_minutes"] = patch.margin_minutes
    data["retention"]["non_bird_days"] = patch.non_bird_days
    data["telegram"].update(
        enabled=patch.telegram_enabled,
        chat_id=patch.chat_id,
        no_alert=list(patch.no_alert),
        cooldown_minutes=patch.cooldown_minutes,
    )
    if patch.bot_token:
        data["telegram"]["bot_token"] = patch.bot_token
    if patch.base_url:
        data["telegram"]["base_url"] = patch.base_url
    else:
        data["telegram"].pop("base_url", None)      # emptied: back to the default
    data["publish"].update(
        enabled=patch.publish_enabled,
        host=patch.publish_host,
        user=patch.publish_user or "birdy",
        remote_dir=patch.publish_remote_dir or "/",
        site_id=patch.publish_site_id,
        min_confidence=patch.publish_min_confidence,
        per_species_per_day=patch.per_species_per_day,
    )
    data.setdefault("dslr", {}).update(
        enabled=patch.dslr_enabled, region=list(patch.dslr_region), daily_cap=patch.dslr_daily_cap,
        auto_shutter=patch.dslr_auto_shutter, shots_per_visit=patch.dslr_shots_per_visit,
        second_looks=patch.dslr_second_looks,
    )
    return data


def _stored_roi(path: Path) -> list | None:
    """The motion.roi in the file on disk now, as written there; None when it cannot be read."""
    try:
        with open(path, "rb") as f:
            roi = tomllib.load(f).get("motion", {}).get("roi")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return roi if isinstance(roi, list) else None


def save_settings(path: Path, current: Config, patch: SettingsPatch) -> Config:
    """Validate `current` + `patch`, write `path` atomically, return the new Config.

    On any failure the original file is untouched and the temp file is removed.
    """
    # load_config no longer rejects a polygon outside the frame (it falls back to the whole
    # frame after a camera change), so a drawn one is checked here against the running frame.
    outside = roi_point_outside(patch.roi, current.camera.lores_size)
    if outside is not None:
        lw, lh = current.camera.lores_size
        raise ConfigError(f"motion.roi point [{outside[0]}, {outside[1]}] is outside camera.lores_size {lw}x{lh}")
    # Resolve so a symlinked birdy.toml has its target rewritten, not the link replaced.
    path = Path(path).resolve()
    data = apply_patch(config_to_dict(current), patch)
    if current.motion.roi_reset and tuple(map(tuple, patch.roi)) == tuple(current.motion.roi):
        # After a camera change the running watch area is the whole-frame fallback; the file still
        # holds the polygon drawn for the other camera. Unless a new one was drawn, keep that one.
        stored = _stored_roi(path)
        if stored is not None:
            data["motion"]["roi"] = stored
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # holds the bot token
        with os.fdopen(fd, "w") as f:
            f.write(HEADER + tomli_w.dumps(data))
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            shutil.copymode(path, tmp)
        new = load_config(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return new


_TYPE_WORDS = {int: "an integer", float: "a number"}


def _num(form: Mapping[str, str], field: str, cast: type, optional: bool = False):
    key = FIELD_KEYS[field]
    raw = form.get(field)
    if raw is None or raw.strip() == "":
        if optional:
            return None
        raise ConfigError(f"{key} is required")
    try:
        # int("7.5") raises, so fractional input for an int field is rejected rather than truncated.
        return cast(raw.strip())
    except ValueError:
        raise ConfigError(f"{key} must be {_TYPE_WORDS[cast]}") from None


def _roi(form: Mapping[str, str]) -> tuple[Point, ...]:
    key = FIELD_KEYS["roi"]
    raw = form.get("roi", "")
    try:
        pts = json.loads(raw)
    except json.JSONDecodeError:
        raise ConfigError(f"{key} must be JSON like [[x, y], ...]") from None
    if not isinstance(pts, list):
        raise ConfigError(f"{key} must be a list of [x, y] points")
    out = []
    for p in pts:
        if not (isinstance(p, list) and len(p) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in p)):
            raise ConfigError(f"{key} points must be [x, y] integers")
        out.append((p[0], p[1]))
    return tuple(out)


def _required(form: Mapping[str, str], field: str) -> str:
    value = form.get(field, "").strip()
    if not value:
        raise ConfigError(f"{FIELD_KEYS[field]} is required")
    return value


def _lines(form: Mapping[str, str], field: str) -> tuple[str, ...]:
    return tuple(s.strip() for s in form.get(field, "").splitlines() if s.strip())


def _region(form: Mapping[str, str]) -> tuple[float, float, float, float]:
    parts = form.get("dslr_region", "").replace(",", " ").split()
    try:
        vals = tuple(float(p) for p in parts)
    except ValueError:
        vals = ()
    if len(vals) != 4:
        raise ConfigError(f"{FIELD_KEYS['dslr_region']} must be four numbers: x, y, w, h")
    return vals


def parse_settings_form(form: Mapping[str, str]) -> SettingsPatch:
    """Turn the POSTed form into a SettingsPatch; raises ConfigError naming the config key."""
    return SettingsPatch(
        roi=_roi(form),
        pixel_threshold=_num(form, "pixel_threshold", int),
        min_area=_num(form, "min_area", int),
        background_alpha=_num(form, "background_alpha", float),
        cooldown_seconds=_num(form, "cooldown_seconds", float),
        classifier_threshold=_num(form, "classifier_threshold", float),
        species_threshold=_num(form, "species_threshold", float),
        species_include=_lines(form, "species_include"),
        species_exclude=_lines(form, "species_exclude"),
        detector_threshold=_num(form, "detector_threshold", float),
        visits_gap_seconds=_num(form, "visits_gap_seconds", int),
        site_name=_required(form, "site_name"),
        region_radius_km=_num(form, "region_radius_km", int),
        publish_enabled=form.get("publish_enabled") is not None,
        publish_host=form.get("publish_host", "").strip(),
        publish_user=form.get("publish_user", "").strip(),
        publish_remote_dir=form.get("publish_remote_dir", "").strip(),
        publish_site_id=form.get("publish_site_id", "").strip(),
        lat=_num(form, "lat", float, optional=True),
        lon=_num(form, "lon", float, optional=True),
        margin_minutes=_num(form, "margin_minutes", int),
        non_bird_days=_num(form, "non_bird_days", int),
        telegram_enabled=form.get("telegram_enabled") is not None,
        bot_token=form.get("bot_token", "").strip() or None,
        chat_id=form.get("chat_id", "").strip(),
        base_url=form.get("base_url", "").strip(),
        no_alert=_lines(form, "no_alert"),
        cooldown_minutes=_num(form, "cooldown_minutes", int),
        publish_min_confidence=_num(form, "publish_min_confidence", float),
        per_species_per_day=_num(form, "per_species_per_day", int),
        dslr_enabled=form.get("dslr_enabled") is not None,
        dslr_auto_shutter=form.get("dslr_auto_shutter") is not None,
        dslr_region=_region(form),
        dslr_daily_cap=_num(form, "dslr_daily_cap", int),
        dslr_shots_per_visit=_num(form, "dslr_shots_per_visit", int),
        dslr_second_looks=_num(form, "dslr_second_looks", int),
    )
