from birdy.state import RuntimeState


def test_refocus_request_is_taken_once():
    state = RuntimeState()
    assert state.take_refocus_request() is False
    state.request_refocus()
    assert state.take_refocus_request() is True
    assert state.take_refocus_request() is False


def test_snapshot_has_the_camera():
    state = RuntimeState()
    assert state.snapshot()["camera"] == {"model": None, "size": None, "focus": None}
    state.update(camera_model="Camera Module 3", camera_size=(4608, 2592), camera_focus="ok")
    assert state.snapshot()["camera"] == {"model": "Camera Module 3", "size": [4608, 2592], "focus": "ok"}
