"""Queue between capture and classification, plus a backlog sweep and the visit tick.

Two threads. The `shutter` thread takes each event off the queue and, while the extra camera is on,
gives it its first look: the bird check and, for a bird, the extra camera's frame. The `pipeline`
thread does the slow rest in the same order (find the bird in that frame, the species model, the
store, the visit), sweeps the backlog every `sweep_interval`, and calls `Visits.tick()` every
`tick_interval` (also between backlog rows) so quiet visits close and alert. The split keeps the
shutter from waiting behind the species model: every bird photo of a busy visit gets its frame
while the photo is fresh."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from birdy.classifier import Classifier, Verdict
from birdy.dslr import (
    EXPOSURE_K_DEFAULT, DslrError, adapt_exposure_k, box_in_frame, dslr_rel, frame_brightness, pick_shutter,
    region_crop, search_tiles, species_crop,
)
from birdy.live import LiveConfig
from birdy.motion import CropBox, NormBox, crop_box
from birdy.store import Capture, Store
from birdy.visits import Visits

if TYPE_CHECKING:
    from birdy.dslr import Dslr
    from birdy.notify import TelegramNotifier
    from birdy.publish import Publisher

log = logging.getLogger(__name__)

BACKLOG_PER_SWEEP = 50
TICK_INTERVAL = 5.0     # seconds between visit close/alert checks
FRESH_SECONDS = 10.0   # the DSLR only fires for a Pi photo this recent: never for the backlog or after a restart
# A bird in the extra camera's frame needs at least this detector score (or detector.threshold
# when that is higher). Measured 2026-11-27 on the 31 stored frames: the 11 empty ones score at most
# 0.21 (a leaf, which at 0.2 replaced capture 6077's Pi photo with an empty frame), the 20 with a
# bird at least 0.61 in their best tile; a real bird can score as low as 0.26 in the whole region.
DSLR_BIRD_MIN = 0.4
# Second looks (dslr.second_looks): the extra camera's frame for a photo the bird check turned down.
# At most one every this many seconds, so a minute of wind in the leaves costs 6 shots, not 20.
SECOND_LOOK_GAP = 10.0
# Each second look that finds no bird doubles the wait before the next, up to this; one that finds
# a bird puts it back to SECOND_LOOK_GAP. Noise the zone lets through then costs ~10 shots an hour.
SECOND_LOOK_GAP_MAX = 600.0
# A second look is only worth a shot where the extra camera can see a bird: the part of the Pi
# frame where the motion was every time it found one. Learned from the newest ZONE_BOXES such
# captures, used from ZONE_MIN on (before that every turned-down photo may get a look).
# Measured 2026-12-11 on 159 found birds: motion centres x 0.34-0.77, y 0.63-0.88, boxes up to
# 0.19 x 0.15; the 12 missed Black Redstart photos sat at y 0.77-0.80, and the sun's flare, which
# cost 10 empty frames in 4 minutes, at y 0.55 or in boxes 0.4 x 0.4.
ZONE_BOXES = 200
ZONE_MIN = 20
ZONE_MARGIN = 0.05            # of the frame, around the middle 96 % of the centres
ZONE_SIZE_FACTOR = 1.5        # a box this much larger than a bird's is a change of light
ZONE_REFRESH = 600.0


@dataclass(frozen=True)
class Zone:
    """Where in the Pi frame (fractions) motion has meant a bird in the extra camera's frame."""
    x0: float
    y0: float
    x1: float
    y1: float
    max_w: float
    max_h: float

    def holds(self, box: NormBox) -> bool:
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        return (self.x0 <= cx <= self.x1 and self.y0 <= cy <= self.y1
                and w <= self.max_w and h <= self.max_h)


def feeder_zone(boxes: list[NormBox]) -> Zone | None:
    """The zone from the motion boxes of captures the extra camera found a bird for; None when
    there are too few to tell. The outer 2 % on each side are left out (a bird in flight, a
    second bird), then `ZONE_MARGIN` is added."""
    if len(boxes) < ZONE_MIN:
        return None
    b = np.asarray(boxes, dtype=float)
    cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    (x0, x1), (y0, y1) = np.percentile(cx, [2, 98]), np.percentile(cy, [2, 98])
    return Zone(
        float(x0) - ZONE_MARGIN, float(y0) - ZONE_MARGIN, float(x1) + ZONE_MARGIN, float(y1) + ZONE_MARGIN,
        float(np.percentile(b[:, 2], 98)) * ZONE_SIZE_FACTOR, float(np.percentile(b[:, 3], 98)) * ZONE_SIZE_FACTOR,
    )


@dataclass(frozen=True)
class MotionEvent:
    capture_id: int
    path: Path
    captured_at: datetime
    motion_score: int
    manual: bool = False    # "Take a photo" on the web page: the extra camera fires whatever the verdict
    lux: float | None = None   # the Pi camera's light reading for this still (None = unknown)


@dataclass(frozen=True)
class FirstLook:
    """What the fast stage found for a capture while the extra camera is on. Small on purpose
    (no pixels): during a busy visit several of these wait for the species model."""
    crop: CropBox               # the Pi photo's crop the verdict was made on
    verdict: Verdict
    dslr_rel: Path | None       # the extra camera's frame for this capture, relative to photos/ (None = none taken)
    took: float = 0.0           # seconds the shot took (0 for a frame found on disk)
    second: bool = False        # a second look: the bird check said no, the frame decides
    counted: bool = False       # a second look already counted towards dslr.shots_per_visit when it fired


class Pipeline:
    def __init__(
        self,
        store: Store,
        classifier: Classifier,
        live: LiveConfig,
        notifier: "TelegramNotifier | None" = None,
        publisher: "Publisher | None" = None,
        visits: Visits | None = None,
        dslr: "Dslr | None" = None,
        lores_size: tuple[int, int] = (320, 240),
        maxsize: int = 50,
        sweep_interval: float = 300.0,
        tick_interval: float = TICK_INTERVAL,
    ) -> None:
        self._store = store
        self._classifier = classifier
        self._live = live
        self._dslr = dslr
        # Visits alerts and publishes; `notifier`/`publisher` only feed the default one built here
        # when none is given (model-species majority voting: no bank, no embeddings needed).
        self.visits = visits if visits is not None else Visits(
            store, live, bank=None, species_list=None, notifier=notifier, publisher=publisher
        )
        # The process's pinned lores size (camera keys are restart-only): motion boxes and the
        # ROI are in this frame.
        self._lores_size = lores_size
        self._queue: queue.Queue[MotionEvent] = queue.Queue(maxsize=maxsize)
        # Events past their first look (None = the extra camera was off), waiting for the slow stage.
        self._looked: queue.Queue[tuple[MotionEvent, FirstLook | None]] = queue.Queue()
        # Capture ids one of the two threads is working on, or that wait in `_looked`: a row stays
        # 'pending' until the slow stage stores it, and nothing else may pick it up meanwhile.
        self._claimed: set[int] = set()
        self._claim_lock = threading.Lock()
        # dslr.shots_per_visit: the newest bird photo seen and the shots since the run of bird
        # photos it belongs to began (in memory: a restart starts a new count). Both threads
        # write them: the shutter thread for a shot, the pipeline thread for a second look's find.
        self._last_bird_at: datetime | None = None
        self._visit_shots = 0
        self._visit_lock = threading.Lock()
        # dslr.second_looks: the local day being counted, the shots taken on it, when the last
        # one was tried (monotonic), and whether the day's limit has been logged.
        self._second_day = None
        self._second_count = 0
        self._second_at = float("-inf")
        self._second_logged = False
        # The wait before the next one (doubles after a look that found nothing), and the zone
        # of the Pi frame a photo's motion must be in, with when it was last read from the store.
        self._second_gap = SECOND_LOOK_GAP
        self._zone: Zone | None = None
        self._zone_at = float("-inf")
        self._sweep_interval = sweep_interval
        self._tick_interval = tick_interval
        self._next_tick = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._shutter_thread = threading.Thread(target=self._run_first_looks, name="shutter", daemon=True)

    def start(self) -> None:
        self._shutter_thread.start()
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Captures still waiting for the slow stage stay 'pending'; the next start's sweep
        finishes them, with the frame the extra camera already took (`_first_look`)."""
        self._stop.set()
        end = time.monotonic() + timeout
        for t in (self._shutter_thread, self._thread):
            t.join(max(0.0, end - time.monotonic()))
            if t.is_alive():
                log.warning("%s worker did not stop within %.1fs", t.name, timeout)

    def submit(self, event: MotionEvent) -> bool:
        try:
            self._queue.put_nowait(event)
            return True
        except queue.Full:
            log.warning("pipeline queue full; capture %d left pending", event.capture_id)
            return False

    def queue_depth(self) -> int:
        """Captures waiting for either stage (not the ones being worked on)."""
        return self._queue.qsize() + self._looked.qsize()

    def _claim(self, capture_id: int) -> bool:
        with self._claim_lock:
            if capture_id in self._claimed:
                return False
            self._claimed.add(capture_id)
            return True

    def _release(self, capture_id: int) -> None:
        with self._claim_lock:
            self._claimed.discard(capture_id)

    def process(
        self, capture_id: int, path: Path, captured_at: datetime, motion_box: NormBox | None = None, manual: bool = False,
        lux: float | None = None, first: FirstLook | None = None,
    ) -> None:
        """Classify one pending capture and store the result. `first`: the first look the shutter
        thread already took; without one, and with the extra camera on, it is taken here."""
        cfg = self._live.get()
        dslr_path, dslr_box = None, None
        try:
            # Inside the try: a bad stored box marks the row 'error' instead of retrying it forever.
            if first is None and self._dslr is not None and cfg.dslr.enabled:   # the switch is live
                first = self._first_look(capture_id, path, captured_at, motion_box, cfg, manual, lux)
            if first is None:
                crop = crop_box(motion_box, cfg.motion.roi, self._lores_size)
                pred = self._classifier.classify(path, crop.bbox, threshold=cfg.classifier.threshold, pad=crop.pad)
            else:
                pred, dslr_path, dslr_box = self._name_bird(capture_id, path, first, cfg, captured_at)
        except Exception:
            log.exception("classification failed for %s", path)
            self._fail(capture_id, path)
            return
        try:
            self._store.store_verdict(
                capture_id, is_bird=pred.is_bird, confidence=pred.confidence,
                species=pred.species, species_confidence=pred.species_confidence,
                det_confidence=pred.detector_confidence, det_box=pred.detector_box, embedding=pred.embedding,
                dslr_path=dslr_path, dslr_box=dslr_box, dslr_main=manual and dslr_path is not None,
            )
        except Exception:
            log.exception("storing classification failed for capture %d", capture_id)
            self._fail(capture_id, path)
            return
        # Visits writes the final columns (the visit's label), re-ranks publishing, and alerts
        # when the visit closes (see `tick`). A failure leaves the row for the unlabelled sweep.
        final = None
        try:
            self.visits.photo_classified(self._store.get(capture_id), live=True)
            final = self._store.get(capture_id)
        except Exception:
            log.exception("visit update failed for capture %d", capture_id)
        if final is not None and final.species:
            log.info("capture %d: bird=%s p=%.2f species=%s", capture_id, pred.is_bird, pred.confidence, final.species)
        else:
            log.info("capture %d: bird=%s p=%.2f", capture_id, pred.is_bird, pred.confidence)

    def _fail(self, capture_id: int, path: Path) -> None:
        """The row becomes `error` and a DSLR frame already taken for it is removed."""
        self._drop_dslr_frame(path)
        try:
            self._store.mark_error(capture_id)
        except Exception:
            log.exception("mark_error failed for capture %d; left pending", capture_id)

    def _drop_dslr_frame(self, path: Path) -> None:
        """Remove the DSLR frame taken for this Pi photo when its row will not record it (the
        capture is being marked 'error'): no row would point at the file, so nothing could purge it."""
        if self._dslr is None:
            return
        try:
            (self._store.photos_dir / dslr_rel(path.relative_to(self._store.photos_dir))).unlink(missing_ok=True)
        except (OSError, ValueError):
            log.exception("could not remove the extra-camera frame of %s", path)

    def _first_look(
        self, capture_id: int, path: Path, captured_at: datetime, motion_box: NormBox | None, cfg,
        manual: bool = False, lux: float | None = None,
    ) -> FirstLook:
        """The fast stage: the verdict on the Pi crop and, for a fresh bird, one frame from the
        extra camera. A photo taken by hand (`manual`) fires it whatever the verdict; that frame is
        the capture's main photo even with no bird in it (`process` stores `dslr_main`).
        A photo too old for a shot uses the frame already on disk, if any: one taken before a
        restart, when the service stopped between the shot and the name."""
        clf = self._classifier
        crop = crop_box(motion_box, cfg.motion.roi, self._lores_size)
        v = clf.verdict(clf.load_crop(path, crop.bbox, crop.pad), cfg.classifier.threshold)
        rel = dslr_rel(path.relative_to(self._store.photos_dir))
        age = (datetime.now(timezone.utc) - captured_at).total_seconds()
        if not (v.is_bird or manual):
            return self._second_look(capture_id, rel, age, crop, v, cfg, lux, motion_box, captured_at)
        # Asked for every bird, fresh or not: it also follows where one visit ends and the next begins.
        within_limit = self._visit_allows_shot(captured_at, cfg) if v.is_bird else True
        if age <= FRESH_SECONDS:
            if not (within_limit or manual):
                log.info("capture %d: no extra-camera shot, %d this visit already", capture_id, self._visit_shots)
                return FirstLook(crop, v, None)
            took = self._dslr_shot(capture_id, rel, cfg, lux)
            if took is not None:              # the number to watch: a bird leaves within seconds
                log.info("capture %d: extra camera fired %.1f s after the photo", capture_id, age)
                with self._visit_lock:
                    self._visit_shots += v.is_bird
            return FirstLook(crop, v, rel if took is not None else None, took or 0.0)
        return FirstLook(crop, v, rel if (self._store.photos_dir / rel).is_file() else None)

    def _second_look(
        self, capture_id: int, rel: Path, age: float, crop: CropBox, v: Verdict, cfg, lux,
        motion_box: NormBox | None = None, captured_at: datetime | None = None,
    ) -> FirstLook:
        """A photo the bird check turned down: while fresh, within `dslr.second_looks` and with its
        motion where the extra camera has found birds (`Zone`), the extra camera takes a frame
        anyway and the slow stage looks for the bird in it. Why: 2026-12-11,
        a Black Redstart sat on the feeder for a minute; the Pi photos were dark and soft, the bird
        check said no to all 12 (0.00-0.18), and on the one frame the extra camera took it scored 0.74.
        `dslr.shots_per_visit` holds here too: during a visit (a bird photo no more than
        `visits.gap_seconds` before this one) the look is one of the visit's shots, found or not,
        and is not taken once the visit has its number. Outside a visit it is counted when the
        slow stage finds the bird, which is what starts the visit (`_second_look_done`)."""
        if age > FRESH_SECONDS:               # after a restart: the frame already taken for it, if any
            on_disk = (self._store.photos_dir / rel).is_file()
            return FirstLook(crop, v, rel if on_disk else None, second=on_disk)
        if not self._second_look_allowed(cfg):
            return FirstLook(crop, v, None)
        zone = self._feeder_zone()
        if zone is not None and motion_box is not None and not zone.holds(motion_box):
            log.debug("capture %d: no second look, the motion is not where birds are found", capture_id)
            return FirstLook(crop, v, None)
        in_visit, shots = self._visit_state(captured_at, cfg)
        if in_visit and cfg.dslr.shots_per_visit and shots >= cfg.dslr.shots_per_visit:
            log.info("capture %d: no second look, %d extra-camera shots this visit already", capture_id, shots)
            return FirstLook(crop, v, None)
        self._second_at = time.monotonic()    # a failed try waits too: a camera that is off is not asked every 3 s
        took = self._dslr_shot(capture_id, rel, cfg, lux)
        if took is None:
            return FirstLook(crop, v, None)
        if in_visit:
            with self._visit_lock:
                self._visit_shots += 1
        self._second_count += 1
        log.info("capture %d: bird check %.2f, second look by the extra camera %.1f s after the photo (%d today)",
                 capture_id, v.confidence, age, self._second_count)
        return FirstLook(crop, v, rel, took, second=True, counted=in_visit)

    def _feeder_zone(self) -> Zone | None:
        """The zone, read again from the store every `ZONE_REFRESH` seconds (birds found since
        then move it; a failed read keeps the old one)."""
        if time.monotonic() - self._zone_at >= ZONE_REFRESH:
            self._zone_at = time.monotonic()
            try:
                self._zone = feeder_zone(self._store.dslr_bird_motion_boxes(ZONE_BOXES))
            except Exception:
                log.exception("could not read where the extra camera has found birds")
        return self._zone

    def _second_look_done(self, found: bool, captured_at: datetime | None = None, counted: bool = False) -> None:
        """The slow stage's answer: a miss doubles the wait before the next second look. A find
        is a bird photo like any other for `dslr.shots_per_visit`: it starts or carries on the
        visit, and its shot is counted unless it already was when it fired."""
        self._second_gap = SECOND_LOOK_GAP if found else min(self._second_gap * 2, SECOND_LOOK_GAP_MAX)
        if found and captured_at is not None:
            with self._visit_lock:
                self._bird_photo_at(captured_at, self._live.get().visits.gap_seconds)
                self._visit_shots += not counted

    def _bird_photo_at(self, captured_at: datetime, gap_seconds: float) -> None:
        """A bird photo for the visit count (the lock is held): one more than `gap_seconds`
        after the newest starts a new visit."""
        last = self._last_bird_at
        if last is None or (captured_at - last).total_seconds() > gap_seconds:
            self._visit_shots = 0
        self._last_bird_at = captured_at if last is None else max(last, captured_at)

    def _visit_state(self, captured_at: datetime | None, cfg) -> tuple[bool, int]:
        """For a photo the bird check turned down: whether a visit is going on at its time, and
        the visit's shots so far."""
        with self._visit_lock:
            last = self._last_bird_at
            if captured_at is None or last is None:
                return False, 0
            return (captured_at - last).total_seconds() <= cfg.visits.gap_seconds, self._visit_shots

    def _second_look_allowed(self, cfg) -> bool:
        """`dslr.second_looks` per local day (0 = never; in memory, so a restart starts a new count;
        `dslr.daily_cap` still holds over all shots), and the wait between two: `SECOND_LOOK_GAP`,
        doubled by every look that found no bird."""
        limit = cfg.dslr.second_looks
        if not limit:
            return False
        today = datetime.now().astimezone().date()
        if today != self._second_day:
            self._second_day, self._second_count, self._second_logged = today, 0, False
        if self._second_count >= limit:
            if not self._second_logged:
                self._second_logged = True
                log.info("no more second looks by the extra camera today (%d taken)", self._second_count)
            return False
        return time.monotonic() - self._second_at >= self._second_gap

    def _visit_allows_shot(self, captured_at: datetime, cfg) -> bool:
        """`dslr.shots_per_visit` (0 = no limit): whether this bird photo may still get a frame.
        The shot comes before the photo has a visit, so a visit is counted here the way `Visits`
        forms one: bird photos no more than `visits.gap_seconds` apart."""
        limit = cfg.dslr.shots_per_visit
        with self._visit_lock:
            self._bird_photo_at(captured_at, cfg.visits.gap_seconds)
            return not limit or self._visit_shots < limit

    def _name_bird(self, capture_id: int, path: Path, first: FirstLook, cfg, captured_at: datetime | None = None):
        """The slow stage after a first look: the species from the extra camera's frame when the
        detector finds the bird in it, else from the Pi crop.
        Returns (prediction, DSLR path relative to photos/ or None, bird box in the DSLR frame or None)."""
        clf = self._classifier
        v, rel = first.verdict, first.dslr_rel
        if not v.is_bird and not (first.second and rel is not None):
            if rel is not None:
                log.info("capture %d: extra camera %.2f s (by hand, not a bird)", capture_id, first.took)
            return clf.prediction(v, [], None), (str(rel) if rel is not None else None), None
        species_rgb, box = None, None
        frame = self._read_frame(capture_id, rel) if rel is not None else None
        if frame is None:
            rel = None
        else:
            score, box = self._find_bird(frame, cfg.dslr.region, cfg.detector.threshold)
            if box is not None:
                species_rgb = species_crop(frame, box)
                log.info("capture %d: extra camera %.2f s, bird %.2f", capture_id, first.took, score)
                if not v.is_bird:             # a second look: the frame overrules the Pi photo's "no"
                    v = replace(v, is_bird=True, confidence=max(v.confidence, score))
            else:
                log.info("capture %d: extra camera %.2f s, no bird in frame", capture_id, first.took)
            if first.second:
                self._second_look_done(box is not None, captured_at, first.counted)
            del frame                         # ~45 MB for a 15 MP frame; the crop is a copy
        if not v.is_bird:                     # a second look that found nothing: the frame is kept like any unused one
            return clf.prediction(v, [], None), (str(rel) if rel is not None else None), None
        if species_rgb is None:
            species_rgb = clf.load_crop(path, first.crop.bbox, first.crop.pad)
        top, emb = clf.name(species_rgb)
        return clf.prediction(v, top, emb), (str(rel) if rel is not None else None), box

    def _find_bird(self, frame: np.ndarray, region, threshold: float):
        """The bird in the DSLR frame: (score, box in fractions of the frame), or (0, None).
        The whole region first; when that finds nothing, overlapping tiles of it (a small bird
        vanishes when a large region is squeezed into the detector's 320 px), best tile wins."""
        clf = self._classifier
        bar = max(threshold, DSLR_BIRD_MIN)   # stricter than the Pi crop's: an empty frame must not replace the Pi photo
        det = clf.locate(region_crop(frame, region))
        if det is not None and det.score >= bar:
            return det.score, box_in_frame(det.box, region)
        best, best_box = 0.0, None
        for tile in search_tiles(frame.shape, region):
            det = clf.locate(region_crop(frame, tile))
            if det is not None and det.score >= bar and det.score > best:
                best, best_box = det.score, box_in_frame(det.box, tile)
        return best, best_box

    def _exposure_k(self) -> float:
        """The learned exposure constant (lux x seconds), kept in the meta table across restarts."""
        try:
            return float(self._store.get_meta("dslr_exposure_k") or EXPOSURE_K_DEFAULT)
        except ValueError:
            return EXPOSURE_K_DEFAULT

    def _dslr_shot(self, capture_id: int, rel: Path, cfg, lux: float | None = None) -> float | None:
        """Fire the DSLR into photos/`rel`; the seconds taken, or None when it failed (no file is left).
        With `dslr.auto_shutter` and a light reading, the shutter speed is picked first and the
        frame's brightness then corrects the exposure constant for the next shot."""
        dest = self._store.photos_dir / rel
        shutter, k = None, None
        # getattr: test doubles; a camera known to refuse the setting keeps its own speed (and k is left alone)
        if cfg.dslr.auto_shutter and lux is not None and getattr(self._dslr, "accepts_shutter", True):
            k = self._exposure_k()
            shutter = pick_shutter(lux, k)
        try:
            took = self._dslr.capture(dest, shutter) if shutter else self._dslr.capture(dest)
        except DslrError:
            return None                       # Dslr logged it (once per distinct error)
        # A quarter-size decode: enough to know the file is a picture and how bright it is, and
        # several times quicker than the full 15 MP - the next bird's shot waits on this thread.
        small = self._decode(capture_id, dest, cv2.IMREAD_REDUCED_COLOR_4)
        if small is None:
            return None
        if shutter is not None:
            brightness = frame_brightness(small, cfg.dslr.region)
            new_k = adapt_exposure_k(k, brightness, shutter)
            log.info("capture %d: extra camera at %s for %.0f lux, brightness %.0f (k %.2f -> %.2f)",
                     capture_id, shutter, lux, brightness, k, new_k)
            if new_k != k:
                try:
                    self._store.set_meta("dslr_exposure_k", f"{new_k:.4f}")
                except Exception:
                    log.exception("could not store the exposure constant")
        return took

    def _read_frame(self, capture_id: int, rel: Path) -> np.ndarray | None:
        """The extra camera's frame in full, RGB; an unreadable file is removed and None returned."""
        bgr = self._decode(capture_id, self._store.photos_dir / rel)
        return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _decode(capture_id: int, dest: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
        """The extra camera's frame as BGR; a file that is not a picture is removed (None)."""
        bgr = cv2.imread(str(dest), flags)
        if bgr is None:
            dest.unlink(missing_ok=True)
            log.warning("capture %d: the extra-camera frame could not be decoded; using the Pi photo", capture_id)
        return bgr

    def sweep(self) -> None:
        for c in self._store.pending():
            if self._stop.is_set():
                break
            if not self._claim(c.id):         # past its first look, waiting for this thread: not the sweep's
                continue
            try:
                current = self._store.get(c.id)
                if current is None or current.status != "pending":
                    continue
                self.process(c.id, self._store.photos_dir / c.path, c.captured_at, current.motion_box)
            finally:
                self._release(c.id)
        # Rows classified before species recognition or the detector existed: re-run the
        # classifier so they get a species and a second look at bird/not-bird. Bounded per
        # sweep to keep the Pi responsive, and yields to live events.
        processed = with_species = promoted = renamed = 0
        for c in self._store.classification_backlog(limit=BACKLOG_PER_SWEEP):
            if self._stop.is_set() or self.queue_depth():
                break
            got_species, was_promoted, was_renamed = self._backfill(c)
            self._maybe_tick()          # a long sweep must not hold back visit closes and alerts
            processed += 1
            with_species += got_species
            promoted += was_promoted
            renamed += was_renamed
        if processed:
            remaining = self._store.count_classification_backlog()
            log.info(
                "backfill: %d rows, %d with species, %d promoted, %d renamed, %d remaining",
                processed, with_species, promoted, renamed, remaining,
            )
        # Rows with a verdict but no final label (Visits failed or the process died in between):
        # resolve them now. No model runs; bounded and yields to live events like the backfill.
        resolved = 0
        for c in self._store.unresolved_done(limit=BACKLOG_PER_SWEEP):
            if self._stop.is_set() or self.queue_depth():
                break
            try:
                # live=True: these rows came from the live path; the LATE rule keeps old ones from alerting.
                self.visits.photo_classified(c, live=True)
                resolved += 1
            except Exception:
                log.exception("resolving unlabelled capture %d failed", c.id)
            self._maybe_tick()
        if resolved:
            log.info("resolved %d unlabelled rows", resolved)

    def _backfill(self, c: Capture) -> tuple[bool, bool, bool]:
        """Re-classify an already-classified row; returns (got_species, promoted, renamed)."""
        cfg = self._live.get()
        path = self._store.photos_dir / c.path
        try:
            crop = crop_box(c.motion_box, cfg.motion.roi, self._lores_size)
            # known_bird: a stored bird (final or model verdict) always gets a species run, so a
            # stricter gate can't strip its name.
            known = bool(c.is_bird or c.model_is_bird)
            if c.dslr_box is not None and hasattr(self._classifier, "verdict"):
                pred = self._reclassify_promoted(c, path, crop, cfg, known)
            else:
                pred = self._classifier.classify(
                    path, crop.bbox, threshold=cfg.classifier.threshold, pad=crop.pad, known_bird=known
                )
            # Bird/non-bird: never demote; promote when the new verdict says bird (gate or
            # detector). Visits decides membership from model_is_bird, so the merged verdict is
            # what gets stored. Confidence comes from the new verdict when it says bird, else the
            # old one is kept. det_* always records the latest detector run.
            is_bird = known or pred.is_bird
            confidence = pred.confidence if pred.is_bird else (c.model_confidence or c.confidence or 0.0)
            if c.model_is_bird is None:     # a row from before the verdict/final split: final = model
                species, species_confidence = c.species, c.species_confidence
            else:
                species, species_confidence = c.model_species, c.model_species_confidence
            # Species: a row the species model hasn't seen with the current model (species_checked = 0)
            # takes the new verdict, even "no species" (its old name came from another model); a seen
            # row keeps its label (the crop may have changed with the ROI; rewriting would move publish
            # slots for nothing). A promoted non-bird gets one like a new row.
            write_species = (not c.species_checked) or ((not known) and pred.is_bird)
            if write_species:
                species, species_confidence = pred.species, pred.species_confidence
            # The embedding drives the visit vote: a detector-only pass on a seen row keeps the
            # stored one (None = keep), so it can't move the visit's label.
            embedding = pred.embedding if write_species or not c.has_embedding else None
            self._store.store_verdict(
                c.id, is_bird=is_bird, confidence=confidence, species=species, species_confidence=species_confidence,
                det_confidence=pred.detector_confidence, det_box=pred.detector_box, embedding=embedding,
            )
        except Exception:
            # Unlike live processing, a failure here must not flip a `done` row to `error`.
            log.exception("backfill failed for capture %d; marking checked", c.id)
            try:
                self._store.mark_checked(c.id)
            except Exception:
                log.exception("mark_checked failed for capture %d", c.id)
            return False, False, False
        # Visits writes the final columns and re-ranks publishing for every species change (old and
        # new day; a renamed `auto` row loses its slot). Historical visits never alert.
        try:
            changes = self.visits.photo_classified(c, live=False)     # it re-reads the row itself
        except Exception:
            # The row keeps its previous final columns; the next resolve of its visit heals it.
            log.exception("visit update failed for capture %d", c.id)
            changes = []
        after = self._store.get(c.id)
        got_species = after is not None and bool(after.species)
        promoted = (not c.is_bird) and after is not None and bool(after.is_bird)
        renamed = any(ch.capture_id == c.id and ch.old_species for ch in changes)
        return got_species, promoted, renamed

    def _reclassify_promoted(self, c: Capture, path: Path, crop, cfg, known: bool):
        """A row whose main photo is the DSLR frame: bird/non-bird is re-checked on the Pi crop,
        the species comes from the stored DSLR crop (the Pi crop when that file is unreadable)."""
        clf = self._classifier
        crop_rgb = clf.load_crop(path, crop.bbox, crop.pad)
        v = clf.verdict(crop_rgb, cfg.classifier.threshold)
        if not (v.is_bird or known):
            return clf.prediction(v, [], None)
        bgr = cv2.imread(str(self._store.photos_dir / c.dslr_path))
        # crop first: converting the whole 15 MP frame for a few hundred pixels is wasted work
        img = crop_rgb if bgr is None else cv2.cvtColor(species_crop(bgr, c.dslr_box), cv2.COLOR_BGR2RGB)
        top, emb = clf.name(img)
        return clf.prediction(v, top, emb)

    def _run_first_looks(self) -> None:
        """The shutter thread: every queued event gets its first look (nothing to do while the
        extra camera is off) and moves on to the slow stage, in order."""
        while not self._stop.is_set():
            try:
                ev = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if not self._claim(ev.capture_id):
                log.debug("capture %d is being swept; skipping", ev.capture_id)
                continue
            first = None
            try:
                cfg = self._live.get()
                if self._dslr is not None and cfg.dslr.enabled:
                    current = self._store.get(ev.capture_id)
                    if current is not None and current.status == "pending":
                        first = self._first_look(
                            ev.capture_id, ev.path, ev.captured_at, current.motion_box, cfg, ev.manual, ev.lux
                        )
            except Exception:
                # The slow stage takes it from the start (and marks the row 'error' if it fails there too).
                log.exception("first look at capture %d failed", ev.capture_id)
            self._looked.put((ev, first))

    def _finish(self, ev: MotionEvent, first: FirstLook | None) -> None:
        """The slow stage for one event from the shutter thread."""
        try:
            current = self._store.get(ev.capture_id)
            if current is None or current.status != "pending":
                log.debug("capture %d no longer pending; skipping", ev.capture_id)
                if current is None and first is not None and first.dslr_rel is not None:
                    self._drop_dslr_frame(ev.path)    # deleted while it waited: no row will point at its frame
            else:
                self.process(
                    ev.capture_id, ev.path, ev.captured_at, current.motion_box, manual=ev.manual, lux=ev.lux, first=first
                )
        except Exception:
            log.exception("processing capture %d failed", ev.capture_id)
        finally:
            self._release(ev.capture_id)

    def _run(self) -> None:
        next_sweep = time.monotonic()  # sweep backlog left pending by a restart on the first tick
        while not self._stop.is_set():
            try:
                ev, first = self._looked.get(timeout=0.5)
            except queue.Empty:
                ev = None
            if ev is not None:
                self._finish(ev, first)
            if time.monotonic() >= next_sweep:
                try:
                    self.sweep()
                except Exception:
                    log.exception("sweep failed")
                next_sweep = time.monotonic() + self._sweep_interval
            self._maybe_tick()

    def _maybe_tick(self) -> None:
        """Close quiet visits and alert, at most once per `tick_interval`."""
        if time.monotonic() < self._next_tick:
            return
        try:
            self.visits.tick()
        except Exception:
            log.exception("visit tick failed")
        self._next_tick = time.monotonic() + self._tick_interval
