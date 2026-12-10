"""run_capture is Pi-only at runtime, but its tunable handling is testable with a stubbed camera."""

import dataclasses
import logging
import threading
import time
from contextlib import contextmanager

import cv2
import numpy as np
import pytest

from birdy import capture
from birdy.capture import _build_tunables, run_capture
from birdy.state import RuntimeState
from birdy.store import Store


def test_build_tunables_uses_pinned_lores_size_not_config(config):
    cfg = dataclasses.replace(config, camera=dataclasses.replace(config.camera, lores_size=(640, 480)))
    detector, _gate = _build_tunables(cfg, (160, 120))
    assert detector._mask.shape == (120, 160)


class RecordingState(RuntimeState):
    def __init__(self):
        super().__init__()
        self.scores: list[int] = []

    def update(self, **fields):
        if "motion_score" in fields:
            self.scores.append(fields["motion_score"])
        super().update(**fields)


def _wait(cond, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_run_capture_pins_camera_and_rebuilds_only_when_relevant(live, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="birdy.capture")
    frames = {"n": 0}

    @contextmanager
    def fake_session(cfg):
        assert cfg.camera.lores_size == (320, 240)  # pinned startup camera, even after replace()
        yield object()

    def fake_lores_grey(picam2, lores_size):
        assert lores_size == (320, 240)
        frames["n"] += 1
        # Alternate brightness so the score is non-zero once the background exists.
        return np.full((240, 320), 200 if frames["n"] % 2 else 0, np.uint8)

    stills: list[int] = []
    monkeypatch.setattr(capture, "camera_session", fake_session)
    monkeypatch.setattr(capture, "lores_grey", fake_lores_grey)
    monkeypatch.setattr(capture, "_capture_still", lambda picam2, store, pipeline, score, motion_box=None: stills.append(score))
    monkeypatch.setattr(capture, "FRAME_INTERVAL", 0.02)

    state = RecordingState()
    stop = threading.Event()
    store = pipeline = None  # only ever passed to the stubbed _capture_still
    t = threading.Thread(target=run_capture, args=(live, store, pipeline, state, stop), daemon=True)
    t.start()
    try:
        assert _wait(lambda: frames["n"] >= 3)
        base = live.get()
        # Relevant change (motion) + a camera change that must NOT reach the running session.
        live.replace(
            dataclasses.replace(
                base,
                camera=dataclasses.replace(base.camera, lores_size=(160, 120)),
                motion=dataclasses.replace(base.motion, min_area=10**9),
            )
        )
        assert _wait(lambda: any("v1" in r.message for r in caplog.records))
        n_before = frames["n"]
        assert _wait(lambda: frames["n"] >= n_before + 5)
        # Irrelevant change: only the classifier threshold.
        cur = live.get()
        live.replace(dataclasses.replace(cur, classifier=dataclasses.replace(cur.classifier, threshold=0.99)))
        assert _wait(lambda: any("v2" in r.message for r in caplog.records))
        # site.name is cosmetic: must not rebuild (and re-warm) the detector.
        cur = live.get()
        live.replace(dataclasses.replace(cur, site=dataclasses.replace(cur.site, name="elsewhere")))
        assert _wait(lambda: any("v3" in r.message for r in caplog.records))
    finally:
        stop.set()
        t.join(timeout=2.0)
    assert not t.is_alive()

    messages = [r.message for r in caplog.records]
    assert not any("frame processing failed" in m for m in messages), messages
    assert not any("camera session failed" in m for m in messages), messages
    assert "settings applied (v1) (detector rebuilt)" in messages
    assert "settings applied (v2)" in messages
    assert "settings applied (v3)" in messages
    assert state.state == "capturing"
    assert state.scores and max(state.scores) > 0


class FakeGate:
    """Active only when no site is set, so tests can pause/unpause via lat/lon."""

    def __init__(self, lat, lon, margin_minutes):
        self.lat = lat

    def is_active(self, now):
        return self.lat is None

    def next_change(self, now):
        return None


def test_paused_loop_wakes_promptly_on_settings_change(live, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="birdy.capture")

    @contextmanager
    def fake_session(cfg):
        yield object()

    monkeypatch.setattr(capture, "DaylightGate", FakeGate)
    monkeypatch.setattr(capture, "camera_session", fake_session)
    monkeypatch.setattr(capture, "lores_grey", lambda picam2, lores_size: np.zeros((240, 320), np.uint8))
    monkeypatch.setattr(capture, "FRAME_INTERVAL", 0.02)
    base = live.get()
    live.replace(dataclasses.replace(base, site=dataclasses.replace(base.site, lat=38.72, lon=-9.14)))

    state = RuntimeState()
    stop = threading.Event()
    t = threading.Thread(target=run_capture, args=(live, None, None, state, stop), daemon=True)
    t.start()
    try:
        assert _wait(lambda: state.state == "daylight_paused")
        cur = live.get()
        live.replace(dataclasses.replace(cur, site=dataclasses.replace(cur.site, lat=None, lon=None)))
        assert _wait(lambda: state.state == "capturing", timeout=3.0)  # not GATE_RECHECK (60 s)
        # ...and pausing again inside a session is immediate too.
        cur = live.get()
        live.replace(dataclasses.replace(cur, site=dataclasses.replace(cur.site, lat=38.72, lon=-9.14)))
        assert _wait(lambda: state.state == "daylight_paused", timeout=3.0)
    finally:
        stop.set()
        t.join(timeout=3.0)
    assert not t.is_alive()


def test_camera_switch_overrides_daylight_promptly(live, monkeypatch):
    @contextmanager
    def fake_session(cfg):
        yield object()

    monkeypatch.setattr(capture, "DaylightGate", FakeGate)
    monkeypatch.setattr(capture, "camera_session", fake_session)
    monkeypatch.setattr(capture, "lores_grey", lambda picam2, lores_size: np.zeros((240, 320), np.uint8))
    monkeypatch.setattr(capture, "FRAME_INTERVAL", 0.02)
    base = live.get()
    live.replace(dataclasses.replace(base, site=dataclasses.replace(base.site, lat=38.72, lon=-9.14)))

    state = RuntimeState()
    stop = threading.Event()
    t = threading.Thread(target=run_capture, args=(live, None, None, state, stop), daemon=True)
    t.start()
    try:
        assert _wait(lambda: state.state == "daylight_paused")
        state.set_override("on", None)
        assert _wait(lambda: state.state == "capturing", timeout=3.0)  # not GATE_RECHECK (60 s)
        state.set_override("off", None)
        assert _wait(lambda: state.state == "manual_off", timeout=3.0)
        state.set_override(None)
        assert _wait(lambda: state.state == "daylight_paused", timeout=3.0)
    finally:
        stop.set()
        t.join(timeout=3.0)
    assert not t.is_alive()


class _StillCamera:
    def capture_file(self, path):
        cv2.imwrite(path, np.zeros((60, 80, 3), np.uint8))


class _Sink:
    def __init__(self):
        self.events = []

    def submit(self, ev):
        self.events.append(ev)
        return True


def test_capture_still_stores_motion_box(tmp_path):
    store = Store(tmp_path / "data")
    sink = _Sink()
    capture._capture_still(_StillCamera(), store, sink, 321, (0.25, 0.5, 0.125, 0.0625))
    c = store.get(sink.events[0].capture_id)
    assert c.motion_score == 321
    assert c.motion_box == (0.25, 0.5, 0.125, 0.0625)


def test_manual_capture_request_takes_a_still_on_the_next_frame(live, monkeypatch, tmp_path):
    @contextmanager
    def fake_session(cfg):
        yield _StillCamera()

    monkeypatch.setattr(capture, "camera_session", fake_session)
    monkeypatch.setattr(capture, "lores_grey", lambda picam2, lores_size: np.zeros((240, 320), np.uint8))
    monkeypatch.setattr(capture, "FRAME_INTERVAL", 0.02)
    store = Store(tmp_path / "data")
    sink = _Sink()
    state = RuntimeState()
    state.request_capture()  # pressed before the session: discarded, not taken at session start
    stop = threading.Event()
    t = threading.Thread(target=run_capture, args=(live, store, sink, state, stop), daemon=True)
    t.start()
    try:
        assert _wait(lambda: state.state == "capturing")
        time.sleep(0.1)
        assert sink.events == []  # a still frame never triggers the detector
        state.request_capture()
        assert _wait(lambda: len(sink.events) == 1)
        time.sleep(0.1)
        assert len(sink.events) == 1  # one press, one photo
    finally:
        stop.set()
        t.join(timeout=3.0)
    assert not t.is_alive()
    row = store.get(sink.events[0].capture_id)
    assert row.status == "pending" and row.motion_score == 0 and row.motion_box is None
    assert (store.photos_dir / row.path).exists()


class _LuxCamera(_StillCamera):
    def __init__(self, meta):
        self.meta = meta

    def capture_file(self, path):
        super().capture_file(path)
        return self.meta


@pytest.mark.parametrize("meta, lux", [
    ({"Lux": 812.5, "ExposureTime": 4000}, 812.5),
    ({"ExposureTime": 4000}, None),          # a camera without a lux estimate
    ({"Lux": 0.0}, None),
    (None, None),
])
def test_capture_still_passes_the_light_reading(tmp_path, meta, lux):
    store = Store(tmp_path / "data")
    sink = _Sink()
    capture._capture_still(_LuxCamera(meta), store, sink, 100)
    assert sink.events[0].lux == lux


# --- which camera, and its focus ---

@pytest.mark.parametrize("sensor_id, name", [
    ("imx708_wide_noir", "Camera Module 3"),
    ("imx708", "Camera Module 3"),
    ("imx219", "Camera Module 2"),
    ("imx296", "imx296"),
])
def test_camera_name(sensor_id, name):
    assert capture.camera_name(sensor_id) == name


ROI_169 = ((80, 45), (240, 45), (240, 135), (80, 135))


def test_focus_window_maps_the_watch_area_into_the_sensor_crop():
    assert capture.focus_window(ROI_169, (320, 180), (0, 0, 4608, 2592)) == (1152, 648, 2304, 1296)
    assert capture.focus_window(ROI_169, (320, 180), (16, 0, 4608, 2592))[0] == 1168


class _FocusCamera:
    """The bits of Picamera2 focus_once touches."""

    def __init__(self, af=True, found=True, lens=1.8):
        self.camera_controls = {"AfMode": (0, 2, 0)} if af else {"ExposureTime": (1, 2, 3)}
        self.camera_properties = {"ScalerCropMaximum": (0, 0, 4608, 2592)}
        self.controls: list[dict] = []
        self.found = found
        self.lens = lens
        self.cycles = 0

    def set_controls(self, c):
        self.controls.append(c)

    def autofocus_cycle(self, wait=True):
        self.cycles += 1
        return "job"

    def wait(self, job, timeout=None):
        assert job == "job" and timeout == capture.FOCUS_TIMEOUT
        return self.found

    def capture_metadata(self):
        return {"LensPosition": self.lens}


@pytest.fixture
def fake_libcamera(monkeypatch):
    import sys
    import types

    controls = types.SimpleNamespace(
        AfModeEnum=types.SimpleNamespace(Auto="auto"),
        AfMeteringEnum=types.SimpleNamespace(Windows="windows"),
    )
    mod = types.ModuleType("libcamera")
    mod.controls = controls
    monkeypatch.setitem(sys.modules, "libcamera", mod)
    return controls


def test_focus_once_without_a_focus_motor_does_nothing():
    cam = _FocusCamera(af=False)
    assert capture.focus_once(cam, ROI_169, (320, 180)) is None
    assert cam.controls == [] and cam.cycles == 0


def test_focus_once_focuses_on_the_watch_area(fake_libcamera):
    cam = _FocusCamera()
    assert capture.focus_once(cam, ROI_169, (320, 180)) == 1.8
    assert cam.controls == [{"AfMode": "auto", "AfMetering": "windows", "AfWindows": [(1152, 648, 2304, 1296)]}]
    assert cam.cycles == 1


def test_focus_once_raises_when_no_focus_is_found(fake_libcamera):
    with pytest.raises(RuntimeError, match="autofocus"):
        capture.focus_once(_FocusCamera(found=False), ROI_169, (320, 180))


def test_run_capture_focuses_once_per_session_and_on_request(live, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="birdy.capture")
    focused: list[tuple] = []
    fail = {"on": False}

    def fake_focus_once(picam2, roi, lores_size):
        focused.append((roi, lores_size))
        if fail["on"]:
            raise RuntimeError("autofocus did not find focus")
        return 2.5

    @contextmanager
    def fake_session(cfg):
        yield object()

    builds = {"n": 0}
    real_build = capture._build_tunables

    def counting_build(cfg, lores_size):
        builds["n"] += 1
        return real_build(cfg, lores_size)

    monkeypatch.setattr(capture, "focus_once", fake_focus_once)
    monkeypatch.setattr(capture, "camera_session", fake_session)
    monkeypatch.setattr(capture, "_build_tunables", counting_build)
    monkeypatch.setattr(capture, "lores_grey", lambda picam2, lores_size: np.zeros((240, 320), np.uint8))
    monkeypatch.setattr(capture, "FRAME_INTERVAL", 0.02)
    state = RuntimeState()
    state.request_refocus()   # pressed before the session: the session's own focus covers it
    stop = threading.Event()
    t = threading.Thread(target=run_capture, args=(live, None, None, state, stop), daemon=True)
    t.start()
    try:
        assert _wait(lambda: state.state == "capturing")
        time.sleep(0.1)
        assert len(focused) == 1 and state.camera_focus == "ok"
        assert focused[0] == (live.get().motion.roi, live.get().camera.lores_size)
        n_builds = builds["n"]
        fail["on"] = True
        state.request_refocus()
        assert _wait(lambda: len(focused) == 2)
        assert _wait(lambda: state.camera_focus == "failed")
        assert _wait(lambda: builds["n"] > n_builds)      # the picture changed: a fresh detector
        time.sleep(0.1)
        assert len(focused) == 2 and state.state == "capturing"   # one request, one cycle; capture carries on
    finally:
        stop.set()
        t.join(timeout=3.0)
    assert not t.is_alive()
    messages = [r.message for r in caplog.records]
    assert "camera: focused at 2.5 dioptres" in messages
    assert not any("camera session failed" in m for m in messages)


def test_run_capture_camera_without_focus_motor_is_fixed(live, monkeypatch):
    @contextmanager
    def fake_session(cfg):
        yield object()

    monkeypatch.setattr(capture, "focus_once", lambda picam2, roi, lores_size: None)
    monkeypatch.setattr(capture, "camera_session", fake_session)
    monkeypatch.setattr(capture, "lores_grey", lambda picam2, lores_size: np.zeros((240, 320), np.uint8))
    monkeypatch.setattr(capture, "FRAME_INTERVAL", 0.02)
    state = RuntimeState()
    stop = threading.Event()
    t = threading.Thread(target=run_capture, args=(live, None, None, state, stop), daemon=True)
    t.start()
    try:
        assert _wait(lambda: state.camera_focus == "fixed")
    finally:
        stop.set()
        t.join(timeout=3.0)
    assert not t.is_alive()
