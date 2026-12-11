"""LAN web page over the store: capture grid, status JSON, species summary and the settings page."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from birdy.classifier import CropLoader, Prediction
from birdy.config import ConfigError
from birdy.daylight import DaylightGate
from birdy.dslr import MODEL_META, DslrError, short_model, species_crop
from birdy.images import draw_box, encode, roi_overlay, shrink
from birdy.live import LiveConfig
from birdy.motion import crop_box
from birdy.notify import TelegramError, fetch_chat_ids
from birdy.publish import authorized_keys_line, check_connection, create_publish_key
from birdy.settings import FIELD_KEYS, parse_settings_form, save_settings
from birdy.state import RuntimeState
from birdy.store import FILTERS, Store
from birdy.update import UpdateError

log = logging.getLogger(__name__)

DSLR_PREVIEW_SIDE = 1280   # longest side of the test frame shown on /settings

PAGE_SIZE = 50
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


_TIME_FORMATS = {
    "full": "%d/%m/%Y %H:%M:%S",
    "short": "%d/%m %H:%M:%S",
    "minute": "%d/%m %H:%M",
    "clock": "%H:%M:%S",
    "day": "%Y-%m-%d",
}


def _local_time(dt: datetime | str | None, fmt: str = "full") -> str:
    """Render a datetime (or its ISO string) in the Pi's local time, European
    day-first (``12/11/2026 11:11:07``; ``short`` drops the year, ``minute`` the
    seconds too).

    Naive datetimes are assumed to be UTC, matching how the store records times.
    None renders as a dash.
    """
    if dt is None:
        return "–"
    if isinstance(dt, str):
        dt = datetime.fromisoformat(dt)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone().strftime(_TIME_FORMATS[fmt])


def _visit_groups(captures: list, visits: dict) -> list[dict]:
    """The grid's photos as runs, in page order: each run of neighbours from one visit of several
    photos (`visits`: {id: (Visit, photo count)}) is a group with that visit's times; the photos
    between such runs (one-photo visits, non-birds) form a group with `visit` None."""
    groups: list[dict] = []
    for c in captures:
        vid = c.visit_id if c.visit_id in visits else None
        if not groups or groups[-1]["id"] != vid:
            group = {"id": vid, "visit": None, "captures": []}
            if vid is not None:
                v, n = visits[vid]
                start, end = v.started_at, v.ended_at
                same_day = _local_time(start, "day") == _local_time(end, "day")
                secs = max(0, int((end - start).total_seconds()))
                group.update(
                    visit=v, size=n,
                    start=_local_time(start, "short"),
                    end=_local_time(end, "clock" if same_day else "short"),
                    length=f"{secs // 60} min {secs % 60:02d} s" if secs >= 60 else f"{secs} s",
                )
            groups.append(group)
        groups[-1]["captures"].append(c)
    return groups


def create_app(
    store: Store,
    state: RuntimeState,
    live: LiveConfig,
    config_path: Path,
    queue_depth: Callable[[], int] = lambda: 0,
    classifier: Any | None = None,
    notifier: Any | None = None,
    publisher: Any | None = None,
    visits: Any | None = None,
    dslr: Any | None = None,
    updater: Any | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    `classifier` is an object with `classify_image(img_rgb) -> (Prediction, top)`, normally a
    `TwoStageClassifier`; None disables `/classify`.

    `notifier` is an object with `send_test()`; normally a `TelegramNotifier`; None = no test message
    (the service always builds one: the [telegram] settings are live).

    `publisher` has `set_manual(capture_id, state)`; None = no publisher. Publishing is on when there is
    one and `publish.enabled` is true (a live switch on /settings).

    `visits` is a `birdy.visits.Visits` (`correct`, `photo_removed`); None = no visits: the grid
    still takes `not_bird`/`clear` corrections photo by photo, and species corrections are 503.

    `dslr` has `status()`; normally a `birdy.dslr.Dslr`; None = no second camera.

    `updater` is a `birdy.update.Updater` (`version`, `available`, `running`, `start`, `last_log`,
    `last_failed`); None = no Version row and no Update birdy button.
    """
    app = FastAPI(title="birdy")
    templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
    templates.env.filters["local_time"] = _local_time

    app.mount("/photos", StaticFiles(directory=str(store.photos_dir)), name="photos")
    app.mount("/thumbs", StaticFiles(directory=str(store.thumbs_dir)), name="thumbs")
    app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

    # Camera keys are restart-only: crop with the size the running process started with.
    lores_size = live.get().camera.lores_size

    def _crop_jpeg(c) -> bytes | None:
        """What the classifier saw: the motion crop (else the ROI crop), with the stored detector box drawn;
        for a capture whose main photo is the DSLR frame, the species crop of that frame."""
        if c.dslr_box is not None:
            # The species model saw a square around the bird in the DSLR frame.
            frame = cv2.imread(str(store.photos_dir / c.dslr_path))
            if frame is None:
                return None
            return encode(species_crop(frame, c.dslr_box))
        crop = crop_box(c.motion_box, live.get().motion.roi, lores_size)
        try:
            rgb = CropLoader(lores_size).load(store.photos_dir / c.path, crop.bbox, crop.pad)
        except ValueError:
            return None
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if c.det_box is not None:
            # The ROI is live-tunable: for a ROI-fallback crop the box is only exact while the ROI is unchanged since classification (debugging view).
            draw_box(bgr, c.det_box)
        return encode(bgr)

    # The extra camera's last test frame (also what `birdy dslr shot` writes) and a web-sized copy of it.
    dslr_test = store.data_dir / "dslr-test.jpg"
    dslr_preview = store.data_dir / "dslr-test-web.jpg"

    def _dslr_preview() -> Path | None:
        """The web-sized copy of the last test frame, remade when the frame is newer; None when there is none."""
        if not dslr_test.exists():
            return None
        if not dslr_preview.exists() or dslr_preview.stat().st_mtime < dslr_test.stat().st_mtime:
            img = cv2.imread(str(dslr_test))
            if img is None:
                return None
            img = shrink(img, DSLR_PREVIEW_SIDE)
            tmp = dslr_preview.with_name("dslr-test-web.tmp.jpg")
            if not cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                return None
            os.replace(tmp, dslr_preview)
        return dslr_preview

    def _species_list():
        """The local species list, when the classifier has one."""
        return getattr(classifier, "species_list", None)

    def _next(form, settings: bool = False) -> str:
        """Where a form sends the browser back to: the review grid itself (`/` or `/?…`), or
        `/settings` where allowed. Rules out //host, /\\host and absolute URLs."""
        nxt = str(form.get("next", "/"))
        return nxt if nxt == "/" or nxt.startswith("/?") or (settings and nxt == "/settings") else "/"

    def _note(request: Request, ok: bool, message: str, status_code: int = 200, **context):
        """The settings page with the outcome of one of its buttons at the top."""
        ctx = settings_context(test=(ok, message), **context)
        return templates.TemplateResponse(request, "settings.html", ctx, status_code=status_code)

    def _species_error(request: Request, message: str, status_code: int):
        return templates.TemplateResponse(request, "species.html", species_context(error=message), status_code=status_code)

    def status_payload() -> dict:
        snap = state.snapshot()
        last = store.last_capture_at()
        ls = store.last_species()
        snap.update(
            queue_depth=queue_depth(),
            pending_count=store.count_pending(),
            disk_free_bytes=store.disk_free_bytes(),
            last_capture_at=None if last is None else last.isoformat(),
            last_species=None if ls is None else ls[0],
            min_area=live.get().motion.min_area,
        )
        if dslr is not None:
            st = dslr.status()
            state_name = st.state if live.get().dslr.enabled else "off"
            snap["dslr"] = {"state": state_name, "shots_today": st.shots_today, "model": store.get_meta(MODEL_META),
                            # what the connected camera can do (None = not asked yet); see Dslr.probe
                            "can_capture": getattr(st, "can_capture", None), "shutter": getattr(st, "shutter", None)}
        return snap

    def publishing() -> bool:
        return publisher is not None and live.get().publish.enabled

    def xcam() -> dict:
        """How the pages name the extra camera: by the model gphoto2 last reported, else generically."""
        model = store.get_meta(MODEL_META)
        short = short_model(model)
        return {
            "model": model,
            "short": short,
            "tag": short or "extra cam",
            "the": f"the {short}" if short else "the extra camera",
            "The": f"The {short}" if short else "The extra camera",
            "frame": f"{short} frame" if short else "Extra camera frame",
        }

    def _species_names(summary) -> list[str]:
        """The Fix panel's datalist: the local list (most observations first), then species seen."""
        sl = getattr(visits, "species_list", None) or _species_list()
        cur = sl.current() if sl is not None else None
        local = sorted(cur.species, key=lambda s: -(s.get("count") or 0)) if cur is not None else []
        names = [s.get("common") or s.get("latin") for s in local] + [r.species for r in summary]
        return list(dict.fromkeys(n for n in names if n))

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request, filter: str = "birds", page: int = 1, species: str | None = None,
              visit: int | None = None):
        if filter not in FILTERS:
            raise HTTPException(status_code=400, detail="filter must be one of " + ", ".join(FILTERS))
        summary = store.species_summary()
        if species == "":
            species = None
        if visit is not None:
            # one visit's photos, whatever their label (a person may have said "not a bird" on some)
            filter, species = "all", None
        total = store.count(filter, species=species, visit=visit)
        pages = max(1, -(-total // PAGE_SIZE))
        page = min(max(1, page), pages)
        captures = store.list_captures(filter, limit=PAGE_SIZE, offset=(page - 1) * PAGE_SIZE, species=species,
                                       visit=visit)
        sizes = store.visit_sizes(list({c.visit_id for c in captures if c.visit_id is not None}))
        # visits of several photos get a heading in the grid; a one-photo visit is just a photo
        shown = {vid: (v, n) for vid, n in sizes.items() if n > 1 and (v := store.get_visit(vid)) is not None}
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "captures": captures,
                "groups": _visit_groups(captures, shown),
                "filter": filter,
                "page": page,
                "pages": pages,
                "total": total,
                "species": species,
                "visit": visit,
                "species_names": _species_names(summary),
                "species_rows": summary,
                "status": status_payload(),
                "xcam": xcam(),
                "publishing": publishing(),
                "non_bird_days": live.get().retention.non_bird_days,
            },
        )

    @app.get("/status")
    def status():
        return status_payload()

    @app.get("/roi.png")
    def roi_png():
        frame = state.lores_frame()
        if frame is None:
            raise HTTPException(status_code=404, detail="no frame yet")
        png = encode(roi_overlay(frame, live.get().motion.roi), ".png")
        if png is None:
            raise HTTPException(status_code=500, detail="encode failed")
        return Response(content=png, media_type="image/png")

    @app.get("/frame.jpg")
    def frame_jpg():
        frame = state.lores_frame()
        if frame is None:
            raise HTTPException(status_code=404, detail="no frame yet")
        jpg = encode(frame, quality=80)
        if jpg is None:
            raise HTTPException(status_code=500, detail="encode failed")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/captures/{capture_id}/crop.jpg")
    async def capture_crop(capture_id: int):
        """What the model saw: the motion crop, or the ROI crop for captures without a motion box."""
        c = await run_in_threadpool(store.get, capture_id)
        if c is None:
            raise HTTPException(status_code=404, detail="unknown capture")
        jpg = await run_in_threadpool(_crop_jpeg, c)   # decodes the full-size still: off the event loop
        if jpg is None:
            raise HTTPException(status_code=404, detail="photo unreadable")
        return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def species_context(result: dict | None = None, error: str | None = None) -> dict:
        return {
            "rows": store.species_summary(),
            "result": result,
            "error": error,
            "status": status_payload(),
            "candidates": getattr(getattr(classifier, "species", None), "candidate_count", None),
        }

    def _decode_and_classify(data: bytes) -> tuple[Prediction, list] | None:
        """Decode an uploaded image and run both models; None if the bytes aren't an image."""
        try:
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            return None
        if img is None:
            return None
        return classifier.classify_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    @app.get("/species", response_class=HTMLResponse)
    def species_page(request: Request):
        return templates.TemplateResponse(request, "species.html", species_context())

    @app.post("/classify", response_class=HTMLResponse)
    async def classify_upload(request: Request):
        if classifier is None:
            raise HTTPException(status_code=503, detail="classifier not available")
        # Starlette spools the whole upload before the size check below (fine on a LAN-only service).
        form = await request.form()
        upload = form.get("image")
        if upload is None or not hasattr(upload, "read"):
            return _species_error(request, "choose a photo first", 422)
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            return _species_error(request, "choose a photo first", 422)
        if len(data) > MAX_UPLOAD_BYTES:
            return _species_error(request, "photo larger than 10 MB", 413)
        # decode + inference can take a while on the Pi; keep the event loop free for /status etc.
        outcome = await run_in_threadpool(_decode_and_classify, data)
        if outcome is None:
            return _species_error(request, "could not decode that file as an image", 422)
        pred, top = outcome
        result = {
            "is_bird": pred.is_bird,
            "confidence": pred.confidence,
            "species": pred.species,
            "detector": pred.detector_confidence,
            "top": [(label.common, label.latin, p) for label, p in top[:3]],
            "filename": upload.filename or "photo",
        }
        return templates.TemplateResponse(request, "species.html", species_context(result=result))

    def _species_list_state() -> str:
        sl = _species_list()
        cur = sl.current() if sl is not None else None
        if cur is None:
            if live.get().site.lat is None:
                return "no local list — set a location to enable it"
            return "no local list yet (fetched at start)"
        age = (datetime.now(timezone.utc) - cur.fetched_at).days
        return f"{len(cur.species)} species within {cur.radius_km} km (fetched {age} days ago)"

    def camera_line(cfg) -> str:
        if state.camera_model is None:
            return "not found"
        (mw, mh), (lw, lh) = cfg.camera.main_size, cfg.camera.lores_size
        return f"{state.camera_model} · {mw}×{mh} · analysis {lw}×{lh}"

    def update_state() -> dict | None:
        """What the System part shows about updating: None without an updater."""
        if updater is None:
            return None
        running = updater.running()
        return {
            "version": updater.version(),
            "available": updater.available(),
            "running": running,
            # while one runs its log is being rewritten: say nothing about the last one
            "failed": not running and updater.last_failed(),
            "log": "" if running else updater.last_log(),
        }

    def settings_context(
        form: dict | None = None,
        error: tuple[str | None, str] | None = None,
        saved: bool = False,
        test: tuple[bool, str] | None = None,
        chats: list[tuple[int, str, str]] | None = None,
    ) -> dict:
        cfg = live.get()
        values = (
            form
            if form is not None
            else {
                "roi": [list(p) for p in cfg.motion.roi],
                "pixel_threshold": cfg.motion.pixel_threshold,
                "min_area": cfg.motion.min_area,
                "background_alpha": cfg.motion.background_alpha,
                "cooldown_seconds": cfg.motion.cooldown_seconds,
                "classifier_threshold": cfg.classifier.threshold,
                "species_threshold": cfg.species.threshold,
                "species_include": "\n".join(cfg.species.include),
                "species_exclude": "\n".join(cfg.species.exclude),
                "detector_threshold": cfg.detector.threshold,
                "visits_gap_seconds": cfg.visits.gap_seconds,
                "site_name": cfg.site.name,
                "region_radius_km": cfg.species.region_radius_km,
                "publish_enabled": cfg.publish.enabled,
                "publish_host": cfg.publish.host,
                "publish_user": cfg.publish.user,
                "publish_remote_dir": cfg.publish.remote_dir,
                "publish_site_id": cfg.publish.site_id,
                "lat": "" if cfg.site.lat is None else cfg.site.lat,
                "lon": "" if cfg.site.lon is None else cfg.site.lon,
                "margin_minutes": cfg.daylight.margin_minutes,
                "non_bird_days": cfg.retention.non_bird_days,
                "telegram_enabled": cfg.telegram.enabled,
                "chat_id": cfg.telegram.chat_id,
                "base_url": cfg.telegram.base_url,
                "no_alert": "\n".join(cfg.telegram.no_alert),
                "cooldown_minutes": cfg.telegram.cooldown_minutes,
                "publish_min_confidence": cfg.publish.min_confidence,
                "per_species_per_day": cfg.publish.per_species_per_day,
                "dslr_enabled": cfg.dslr.enabled,
                "dslr_auto_shutter": cfg.dslr.auto_shutter,
                "dslr_region": ", ".join(f"{x:g}" for x in cfg.dslr.region),
                "dslr_daily_cap": cfg.dslr.daily_cap,
                "dslr_shots_per_visit": cfg.dslr.shots_per_visit,
                "dslr_second_looks": cfg.dslr.second_looks,
            }
        )
        roi = values.get("roi", "")
        if isinstance(roi, str):
            # re-rendering a failed POST: keep the raw string the browser sent
            roi_json = roi
        else:
            roi_json = json.dumps(roi)
        return {
            "v": values,
            "roi_json": roi_json,
            # what is actually in effect, regardless of what the (possibly rejected) form sent
            "saved_roi_json": json.dumps([list(p) for p in cfg.motion.roi]),
            "lores_w": cfg.camera.lores_size[0],
            "lores_h": cfg.camera.lores_size[1],
            # the camera found at start, the photo size and the frame motion is looked for in
            "camera_line": camera_line(cfg),
            # Refocus only for a camera with a focus motor ("fixed" = none, None = not known yet)
            "has_focus": state.camera_focus in ("ok", "failed"),
            "focus_failed": state.camera_focus == "failed",
            # the stored watch area did not fit this camera's frame: the whole frame is watched
            "roi_reset": cfg.motion.roi_reset,
            "update": update_state(),
            "readonly": {
                "camera.jpeg_quality": cfg.camera.jpeg_quality,
                "web.host": cfg.web.host,
                "web.port": cfg.web.port,
                "storage.data_dir": str(cfg.storage.data_dir),
                "classifier.model": str(cfg.classifier.model),
                "species.model": str(cfg.species.model),
                "species.bank": str(cfg.species.bank),
                "publish.ssh_key": str(cfg.publish.ssh_key),
            },
            "species_seen": [r.species for r in store.species_summary()],
            "species_list": _species_list_state(),
            "alerts_enabled": cfg.telegram.enabled,
            # never the token itself: only whether one is stored
            "token_set": bool(cfg.telegram.bot_token),
            "alerts_ready": notifier is not None and bool(cfg.telegram.bot_token) and bool(cfg.telegram.chat_id),
            "chat_candidates": chats or [],
            "publish_on": cfg.publish.enabled,
            # the line the gallery's keeper adds for this feeder; None until a key exists
            "publish_key_line": authorized_keys_line(cfg.publish),
            "has_species_list": _species_list() is not None,
            "dslr_available": dslr is not None,
            # mtime of the last test frame: its presence, its caption and the image's cache buster
            "dslr_frame": int(dslr_test.stat().st_mtime) if dslr_test.exists() else None,
            "dslr_frame_at": datetime.fromtimestamp(dslr_test.stat().st_mtime, timezone.utc) if dslr_test.exists() else None,
            "test_ok": None if test is None else test[0],
            "test_result": None if test is None else test[1],
            "error_field": None if error is None else error[0],
            "error_message": None if error is None else error[1],
            "saved": saved,
            "version": live.version,
            "status": status_payload(),
            "xcam": xcam(),
        }

    @app.get("/settings", response_class=HTMLResponse)
    def settings_get(request: Request, saved: int = 0):
        return templates.TemplateResponse(request, "settings.html", settings_context(saved=bool(saved)))

    @app.post("/settings")
    async def settings_post(request: Request):
        form = {k: str(v) for k, v in (await request.form()).items()}
        try:
            patch = parse_settings_form(form)
            sl = _species_list()
            if sl is not None:
                for key, names in (
                    ("species.include", patch.species_include),
                    ("species.exclude", patch.species_exclude),
                ):
                    unknown = sl.unknown_names(names)
                    if unknown:
                        raise ConfigError(f"{key}: unknown species {', '.join(unknown)} (not in the name bank)")
                # alerts match the stored species name (common, or latin when there is none), so only that works here
                unknown = sl.unknown_names(patch.no_alert, reported_only=True)
                if unknown:
                    raise ConfigError(f"telegram.no_alert: unknown species {', '.join(unknown)} (use the English name shown on /species)")
            new = save_settings(config_path, live.get(), patch)
        except ConfigError as e:
            msg = str(e)
            field = next((f for f, key in FIELD_KEYS.items() if msg.startswith(key)), None)
            ctx = settings_context(form=form, error=(field, msg))
            return templates.TemplateResponse(request, "settings.html", ctx, status_code=422)
        except OSError as e:
            ctx = settings_context(form=form, error=(None, f"could not write {config_path}: {e}"))
            return templates.TemplateResponse(request, "settings.html", ctx, status_code=500)
        old = live.get()
        was_on = old.dslr.enabled
        live.replace(new)
        sl = _species_list()
        place = lambda c: (c.site.lat, c.site.lon, c.species.region_radius_km)  # noqa: E731
        if sl is not None and place(new) != place(old):
            # The feeder moved or the radius changed: fetch its species list in the background.
            sl.start_refresh(new.site.lat, new.site.lon, new.species.region_radius_km)
        if dslr is not None and new.dslr.enabled and not was_on:
            # Just switched on: ask the camera once, so the page says ready / not connected right away.
            try:
                await run_in_threadpool(dslr.info)
            except Exception:
                pass   # Dslr logged it and its status says why
        return RedirectResponse("/settings?saved=1", status_code=303)

    @app.get("/settings/dslr-frame.jpg")
    async def settings_dslr_frame_jpg(full: int = 0):
        """The last test frame: the web-sized copy, or with `?full=1` the camera's file as is (the lightbox)."""
        if full:
            path = dslr_test if dslr_test.exists() else None
        else:
            path = await run_in_threadpool(_dslr_preview)   # may decode a 15 MP frame: off the event loop
        if path is None:
            raise HTTPException(status_code=404, detail="no test frame yet")
        return Response(content=path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/settings/dslr-frame", response_class=HTMLResponse)
    async def settings_dslr_frame(request: Request):
        """Fire the extra camera once and keep the frame as the test frame the region is drawn on.
        Works with the switch off (for aiming before enabling); the daily cap still applies."""
        if dslr is None:
            return _note(request, False, "no extra camera in this process", 503)
        try:
            await run_in_threadpool(dslr.capture, dslr_test)
            probe = getattr(dslr, "probe", None)
            if probe is not None:
                await run_in_threadpool(probe)   # the mode dial may have moved since it connected
        except DslrError as e:
            return _note(request, False, f"extra camera: {e}", 502)
        # Redirect: a page refresh must not fire the shutter again.
        return RedirectResponse("/settings#extra-camera", status_code=303)

    @app.post("/settings/update", response_class=HTMLResponse)
    async def settings_update(request: Request):
        """Update birdy: git pull, install, restart, in a unit of its own (deploy/update.sh)."""
        if updater is None or not await run_in_threadpool(updater.available):
            return _note(request, False, "this feeder cannot update itself from this page", 503)
        if await run_in_threadpool(updater.running):
            return _note(request, False, "an update is already running", 409)
        try:
            await run_in_threadpool(updater.start)
        except UpdateError as e:
            return _note(request, False, f"update: {e}", 502)
        log.info("update started from the web page")
        return RedirectResponse("/settings#system", status_code=303)

    @app.post("/settings/test-alert", response_class=HTMLResponse)
    async def settings_test_alert(request: Request):
        tg = live.get().telegram
        if notifier is None or not tg.bot_token or not tg.chat_id:
            return _note(request, False, "no test message sent: save a bot token and a chat under Messages first", 503)
        try:
            await run_in_threadpool(notifier.send_test)
        except TelegramError as e:
            # TelegramError also wraps transport failures (DNS, timeouts, connection resets)
            return _note(request, False, f"Telegram error: {e.description}", 502)
        return _note(request, True, "test alert sent — check Telegram")

    @app.post("/settings/publish-key", response_class=HTMLResponse)
    async def settings_publish_key(request: Request):
        """Make the key this Pi shows the gallery server, when the installer has not."""
        try:
            await run_in_threadpool(create_publish_key, live.get().publish)
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            return _note(request, False, f"could not create the key: {e}", 502)
        return RedirectResponse("/settings#gallery", status_code=303)

    @app.post("/settings/publish-check", response_class=HTMLResponse)
    async def settings_publish_check(request: Request):
        """Check connection: list this feeder's folder on the gallery server with the saved settings."""
        cfg = live.get().publish
        if not cfg.host:
            return _note(request, False, "save the gallery server's address first", 422)
        ok, line = await run_in_threadpool(check_connection, cfg)
        if ok:
            return _note(request, True, f"gallery: {line}")
        return _note(request, False, f"gallery: {line}. Has the gallery's keeper added this feeder's key?", 502)

    @app.post("/settings/species-refresh", response_class=HTMLResponse)
    async def settings_species_refresh(request: Request):
        """Refresh the list now: fetch the local species list from iNaturalist with the saved place and radius."""
        sl = _species_list()
        cfg = live.get()
        if sl is None or cfg.site.lat is None:
            return _note(request, False, "no list fetched: save the feeder's location first", 422)
        saved = await run_in_threadpool(sl.refresh_if_needed, cfg.site.lat, cfg.site.lon, cfg.species.region_radius_km, True)
        if not saved:
            return _note(request, False, "the species list could not be fetched; the current one is kept", 502)
        return _note(request, True, f"species list: {_species_list_state()}")

    @app.post("/settings/telegram-chats", response_class=HTMLResponse)
    async def settings_telegram_chats(request: Request):
        """Find my chat: the chats that have messaged the bot (saved token), offered under the Chat field."""
        token = live.get().telegram.bot_token
        if not token:
            return _note(request, False, "save a bot token first, then send your bot a message in Telegram", 422)
        try:
            chats = await run_in_threadpool(fetch_chat_ids, token)
        except (TelegramError, OSError) as e:
            return _note(request, False, f"Telegram error: {getattr(e, 'description', e)}", 502)
        if not chats:
            return _note(request, False, "no chat yet: open your bot in Telegram, send it any message, then press Find my chat again")
        return _note(request, True, f"found {len(chats)} chat{'s' if len(chats) > 1 else ''}: pick one under Chat, then Save", chats=chats)

    @app.post("/camera")
    async def camera_switch(request: Request):
        """Manual camera on/off, held until the next daylight change (sunrise/sunset ± margin);
        `mode=auto` goes back to the schedule. Without lat/lon it holds until switched back."""
        form = await request.form()
        mode = str(form.get("mode", ""))
        if mode not in ("on", "off", "auto"):
            raise HTTPException(status_code=400, detail="mode must be on, off or auto")
        nxt = _next(form, settings=True)
        if mode == "auto":
            state.set_override(None)
        else:
            cfg = live.get()
            gate = DaylightGate(cfg.site.lat, cfg.site.lon, cfg.daylight.margin_minutes)
            state.set_override(mode, gate.next_change(datetime.now().astimezone()))
        return RedirectResponse(nxt, status_code=303)

    @app.post("/camera/capture")
    async def camera_capture(request: Request):
        """Take a photo now: the capture loop shoots on its next frame (~0.1 s) and the
        pipeline classifies it like a motion capture. 409 while the camera is off."""
        form = await request.form()
        nxt = _next(form, settings=True)
        if state.state != "capturing":
            raise HTTPException(status_code=409, detail="the camera is off; turn it on first")
        state.request_capture()
        return RedirectResponse(nxt, status_code=303)

    @app.post("/camera/refocus")
    async def camera_refocus(request: Request):
        """Refocus: the capture loop runs one autofocus cycle on the watch area on its next frame.
        409 while the camera is off."""
        form = await request.form()
        nxt = _next(form, settings=True)
        if state.state != "capturing":
            raise HTTPException(status_code=409, detail="the camera is off; turn it on first")
        state.request_refocus()
        return RedirectResponse(nxt, status_code=303)

    @app.post("/captures/{capture_id}/publish")
    async def capture_publish(capture_id: int, request: Request):
        if not publishing():
            raise HTTPException(status_code=503, detail="publishing is off: switch it on under Gallery on the settings page")
        form = await request.form()
        wanted = str(form.get("state", ""))
        if wanted not in ("forced", "hidden", "auto"):
            raise HTTPException(status_code=400, detail="state must be forced, hidden or auto")
        nxt = _next(form)
        try:
            await run_in_threadpool(publisher.set_manual, capture_id, None if wanted == "auto" else wanted)
        except KeyError:
            raise HTTPException(status_code=404, detail="unknown capture") from None
        return RedirectResponse(nxt, status_code=303)

    def _forget(captures) -> None:
        if publisher is None:
            return
        for c in captures:
            try:
                publisher.forget(c)
            except Exception:  # the photo is gone either way; the next full rank catches up
                log.exception("publish: forget failed for capture %d", c.id)

    def _removed(captures) -> None:
        """Deleted photos leave their visits: re-resolve each (an emptied visit is deleted)."""
        if visits is None:
            return
        for vid in dict.fromkeys(c.visit_id for c in captures if c.visit_id is not None):
            try:
                visits.photo_removed(vid)
            except Exception:  # the photo is gone either way; the visit is re-resolved on its next change
                log.exception("visits: re-resolve failed for visit %d", vid)

    @app.post("/captures/{capture_id}/delete")
    async def capture_delete(capture_id: int, request: Request):
        """Delete one photo for good (row, photo, thumbnail), bird or not."""
        form = await request.form()
        deleted = await run_in_threadpool(store.delete_capture, capture_id)
        if deleted is None:
            raise HTTPException(status_code=404, detail="unknown capture")
        await run_in_threadpool(_removed, [deleted])
        await run_in_threadpool(_forget, [deleted])
        log.info("deleted capture %d (%s) from the web page", deleted.id, deleted.path)
        return RedirectResponse(_next(form), status_code=303)

    @app.post("/captures/{capture_id}/label")
    async def capture_label(capture_id: int, request: Request):
        """A person's correction of the photo's visit: `label` = `not_bird`, `bird_unknown`,
        `species` (name in `species_name`; `species:<name>` also works) or `clear` (back to the model)."""
        form = await request.form()
        label = str(form.get("label", ""))
        if label == "species" or label.startswith("species:"):
            name = (label[len("species:"):] if label.startswith("species:") else str(form.get("species_name", ""))).strip()
            if not name:
                raise HTTPException(status_code=400, detail="type a species name")
            label = f"species:{name}"
        elif label not in ("not_bird", "bird_unknown", "clear"):
            raise HTTPException(status_code=400, detail="label must be not_bird, bird_unknown, species or clear")
        c = await run_in_threadpool(store.get, capture_id)
        if c is None:
            raise HTTPException(status_code=404, detail="unknown capture")
        if c.status != "done":
            raise HTTPException(status_code=409, detail="capture is not classified yet")
        if visits is not None:
            try:
                # Visits.correct re-resolves the visit, moves publish slots and logs the correction
                await run_in_threadpool(visits.correct, capture_id, label)
            except KeyError:
                raise HTTPException(status_code=404, detail="unknown capture") from None
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e)) from None
        elif label == "not_bird":
            before = await run_in_threadpool(store.mark_not_bird, capture_id)
            # Its species/day loses the photo: re-rank (the next-best takes the slot), sync soon.
            await run_in_threadpool(_forget, [before])
            log.info("capture %d marked not a bird from the web page (model said %s)", capture_id, c.species or "bird")
        elif label == "clear":
            restored = await run_in_threadpool(store.clear_correction, capture_id)
            if publisher is not None:
                try:
                    await run_in_threadpool(publisher.evaluate, restored)
                except Exception:  # the label is restored either way; the next full rank catches up
                    log.exception("publish: evaluate failed for capture %d", capture_id)
            log.info("capture %d back to the model's verdict from the web page", capture_id)
        else:
            raise HTTPException(status_code=503, detail="species corrections need visits (not wired in this process)")
        return RedirectResponse(_next(form), status_code=303)

    @app.post("/captures/delete-non-birds")
    async def captures_delete_non_birds(request: Request):
        """Bulk delete from the non-birds view: only non-bird and error rows among `ids` are deleted."""
        form = await request.form()
        ids = [int(v) for v in form.getlist("ids") if str(v).isdigit()]
        deleted = await run_in_threadpool(store.delete_non_birds, ids)
        await run_in_threadpool(_removed, deleted)
        await run_in_threadpool(_forget, deleted)
        log.info("deleted %d non-bird captures from the web page", len(deleted))
        return RedirectResponse(_next(form), status_code=303)

    return app
