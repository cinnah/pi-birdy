import dataclasses
import logging

import numpy as np
import pytest

from birdy.classifier import CropLoader, TwoStageClassifier
from birdy.detector import Detection
from birdy.species import SpeciesLabel

BLUE_TIT = SpeciesLabel("Cyanistes caeruleus", "Eurasian Blue Tit")
IMG = np.zeros((100, 100, 3), np.uint8)


class FakeGate:
    def __init__(self, p):
        self.p = p

    def predict(self, img):
        return self.p


class FakeSpecies:
    def __init__(self, p, raise_exc=None):
        self.p = p
        self.raise_exc = raise_exc
        self.calls = 0
        self.candidate_sets: list = []

    def set_candidates(self, ids):
        ids = None if ids is None else sorted(ids)
        self.candidate_sets.append(ids)
        return 0 if ids is None else len(ids)

    def top(self, img, k=5, skip_background=True):
        self.calls += 1
        if self.raise_exc:
            raise self.raise_exc
        return [(BLUE_TIT, self.p), (SpeciesLabel("Parus major", "Great Tit"), self.p / 2)][:k]

    def top_with_embedding(self, img, k=5):
        return self.top(img, k), np.ones(8, np.float32) / np.sqrt(8)


class FakeDetector:
    def __init__(self, score=0.0, raise_exc=None):
        self.score, self.raise_exc = score, raise_exc

    def best_bird(self, img):
        if self.raise_exc:
            raise self.raise_exc
        if self.score <= 0:
            return None
        return Detection("bird", self.score, (0.1, 0.2, 0.3, 0.4))


def two_stage(live, p_bird, p_sp, raise_exc=None, p_det=0.0, det_exc=None):
    return TwoStageClassifier(
        FakeGate(p_bird), FakeSpecies(p_sp, raise_exc), live, lores_size=(320, 240),
        detector=FakeDetector(p_det, det_exc),
    )


def test_bird_with_species(live):
    pred, top = two_stage(live, 0.9, 0.8).classify_image(IMG)
    assert pred.is_bird and pred.confidence == 0.9
    assert pred.species == "Eurasian Blue Tit" and pred.species_confidence == 0.8
    assert top[0][0] == BLUE_TIT


def test_bird_with_unknown_species(live):
    pred, _ = two_stage(live, 0.9, 0.3).classify_image(IMG)
    assert pred.is_bird and pred.species is None and pred.species_confidence is None


def test_species_threshold_follows_live_config(live, config):
    clf = two_stage(live, 0.9, 0.6)
    assert clf.classify_image(IMG)[0].species == "Eurasian Blue Tit"
    live.replace(dataclasses.replace(config, species=dataclasses.replace(config.species, threshold=0.7)))
    assert clf.classify_image(IMG)[0].species is None


def test_gate_threshold_override(live):
    clf = two_stage(live, 0.45, 0.1)
    assert clf.classify_image(IMG)[0].is_bird is False
    assert clf.classify_image(IMG, threshold=0.4)[0].is_bird is True


def test_species_failure_keeps_gate_result(live, caplog):
    clf = two_stage(live, 0.9, 0.0, raise_exc=RuntimeError("boom"))
    with caplog.at_level(logging.ERROR):
        pred, top = clf.classify_image(IMG)
        clf.classify_image(IMG)
    assert pred.is_bird and pred.species is None and top == []
    assert caplog.text.count("species model failed") == 1  # deduplicated


def test_classify_path_uses_crop_loader(live, tmp_path):
    import cv2

    p = tmp_path / "x.jpg"
    cv2.imwrite(str(p), np.full((240, 320, 3), 90, np.uint8))
    pred = two_stage(live, 0.9, 0.8).classify(p, roi_bbox=None)
    assert pred.is_bird and pred.species == "Eurasian Blue Tit"


def test_crop_loader_rgb_and_fallback(tmp_path, caplog):
    import cv2

    from birdy.motion import BBox

    p = tmp_path / "x.png"  # lossless, so the exact channel values survive
    bgr = np.zeros((240, 320, 3), np.uint8)
    bgr[:, :, 0] = 255  # blue in BGR
    cv2.imwrite(str(p), bgr)
    loader = CropLoader((320, 240))
    img = loader.load(p, None)
    assert img[0, 0].tolist() == [0, 0, 255]  # RGB now
    with caplog.at_level(logging.WARNING):
        full = loader.load(p, BBox(1000, 1000, 10, 10))
        loader.load(p, BBox(1000, 1000, 10, 10))
    assert full.shape == (240, 320, 3)
    assert caplog.text.count("empty crop") == 1
    with pytest.raises(ValueError):
        loader.load(tmp_path / "missing.jpg", None)


def test_classify_image_is_serialised_across_threads(live):
    import threading
    import time

    class BusySpecies(FakeSpecies):
        def __init__(self):
            super().__init__(0.8)
            self.busy = False
            self.overlaps = 0

        def top(self, img, k=5, skip_background=True):
            if self.busy:
                self.overlaps += 1
            self.busy = True
            time.sleep(0.001)
            self.busy = False
            return super().top(img, k, skip_background)

    species = BusySpecies()
    clf = TwoStageClassifier(FakeGate(0.9), species, live, lores_size=(320, 240), detector=FakeDetector(0.0))
    threads = [threading.Thread(target=lambda: [clf.classify_image(IMG) for _ in range(50)]) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert species.calls == 200 and species.overlaps == 0


def test_detector_alone_makes_a_bird(live):
    pred, _ = two_stage(live, 0.1, 0.2, p_det=0.6).classify_image(IMG)
    assert pred.is_bird is True and pred.confidence == 0.6
    assert pred.detector_confidence == 0.6 and pred.detector_box == (0.1, 0.2, 0.3, 0.4)


def test_gate_alone_keeps_working(live):
    pred, _ = two_stage(live, 0.9, 0.2, p_det=0.1).classify_image(IMG)
    assert pred.is_bird is True and pred.confidence == 0.9
    assert pred.detector_confidence == 0.1


def test_both_below_is_not_a_bird(live):
    pred, _ = two_stage(live, 0.1, 0.2, p_det=0.15).classify_image(IMG)
    assert pred.is_bird is False and pred.confidence == 0.15
    assert pred.detector_box is not None   # stored even for non-birds (debugging)


def test_no_detection_gives_zero_and_no_box(live):
    pred, _ = two_stage(live, 0.1, 0.2).classify_image(IMG)
    assert pred.detector_confidence == 0.0 and pred.detector_box is None


def test_detector_threshold_follows_live_config(live, config):
    clf = two_stage(live, 0.1, 0.2, p_det=0.25)
    assert clf.classify_image(IMG)[0].is_bird is True
    live.replace(dataclasses.replace(config, detector=dataclasses.replace(config.detector, threshold=0.3)))
    assert clf.classify_image(IMG)[0].is_bird is False


def test_detector_failure_keeps_gate_result(live, caplog):
    clf = two_stage(live, 0.9, 0.0, det_exc=RuntimeError("boom"))
    with caplog.at_level(logging.ERROR):
        pred, _ = clf.classify_image(IMG)
        clf.classify_image(IMG)
    assert pred.is_bird and pred.detector_confidence == 0.0
    assert caplog.text.count("detector failed") == 1


def test_without_detector_behaves_as_before(live):
    clf = TwoStageClassifier(FakeGate(0.9), FakeSpecies(0.8), live, lores_size=(320, 240))
    pred, _ = clf.classify_image(IMG)
    assert pred.is_bird and pred.confidence == 0.9 and pred.detector_confidence == 0.0 and pred.detector_box is None


def test_confident_species_never_rescues(live):
    pred, _ = two_stage(live, 0.2, 0.99, p_det=0.1).classify_image(IMG)
    assert pred.is_bird is False and pred.confidence == 0.2


def test_species_not_run_for_non_birds(live):
    clf = two_stage(live, 0.1, 0.9, p_det=0.1)
    pred, top = clf.classify_image(IMG)
    assert pred.is_bird is False and pred.species is None and pred.species_confidence is None
    assert top == [] and clf.species.calls == 0


def test_species_runs_for_detector_birds(live):
    clf = two_stage(live, 0.1, 0.9, p_det=0.6)
    pred, top = clf.classify_image(IMG)
    assert pred.is_bird and pred.species == "Eurasian Blue Tit" and clf.species.calls == 1


def test_known_bird_gets_a_species_but_keeps_the_fresh_verdict(live):
    clf = two_stage(live, 0.1, 0.9, p_det=0.1)
    pred, top = clf.classify_image(IMG, known_bird=True)
    assert pred.is_bird is False and pred.species == "Eurasian Blue Tit" and pred.species_confidence == 0.9
    assert clf.species.calls == 1 and top[0][0] == BLUE_TIT


class FakeList:
    def __init__(self, ids):
        self.ids, self.version = ids, 1

    def candidates(self, species_cfg):
        return self.ids


def test_candidates_follow_the_list_and_species_config(live, config):
    lst = FakeList(frozenset({11, 22}))
    clf = TwoStageClassifier(FakeGate(0.9), FakeSpecies(0.8), live, lores_size=(320, 240), detector=FakeDetector(0.0), species_list=lst)
    clf.classify_image(IMG)
    assert clf.species.candidate_sets == [[11, 22]]
    clf.classify_image(IMG)
    assert len(clf.species.candidate_sets) == 1          # unchanged -> not recomputed
    lst.ids, lst.version = frozenset({33}), 2
    clf.classify_image(IMG)
    assert clf.species.candidate_sets[-1] == [33]
    live.replace(dataclasses.replace(config, species=dataclasses.replace(config.species, exclude=("x",))))
    clf.classify_image(IMG)
    assert len(clf.species.candidate_sets) == 3          # a [species] change recomputes too
    live.replace(dataclasses.replace(live.get(), motion=dataclasses.replace(config.motion, min_area=99)))
    clf.classify_image(IMG)
    assert len(clf.species.candidate_sets) == 3          # an unrelated change does not


def test_apply_candidates_applies_the_list_now(live):
    lst = FakeList(frozenset({11}))
    clf = TwoStageClassifier(FakeGate(0.1), FakeSpecies(0.8), live, lores_size=(320, 240), detector=FakeDetector(0.0), species_list=lst)
    clf.apply_candidates()
    assert clf.species.candidate_sets == [[11]] and clf.species.calls == 0
    clf.apply_candidates()
    assert len(clf.species.candidate_sets) == 1          # unchanged -> not recomputed


def test_candidates_not_refreshed_for_non_birds(live):
    lst = FakeList(frozenset({11}))
    clf = TwoStageClassifier(FakeGate(0.1), FakeSpecies(0.8), live, lores_size=(320, 240), detector=FakeDetector(0.0), species_list=lst)
    clf.classify_image(IMG)
    assert clf.species.candidate_sets == []


def test_no_list_means_species_untouched(live):
    clf = two_stage(live, 0.9, 0.8)
    clf.classify_image(IMG)
    assert clf.species.candidate_sets == []               # no species_list given: never touched
    assert clf.species_list is None


def test_candidate_refresh_failure_means_no_species(live, caplog):
    class BrokenList(FakeList):
        def candidates(self, species_cfg):
            raise RuntimeError("boom")

    lst = BrokenList(frozenset({11}))
    clf = TwoStageClassifier(FakeGate(0.9), FakeSpecies(0.8), live, lores_size=(320, 240), detector=FakeDetector(0.0), species_list=lst)
    with caplog.at_level(logging.ERROR):
        pred, top = clf.classify_image(IMG)
        clf.classify_image(IMG)
    assert pred.is_bird is True and pred.species is None and top == []
    assert caplog.text.count("species model failed") == 1
    lst.candidates = lambda species_cfg: frozenset({11})   # fixed: retried, since the key was never cached
    pred, _ = clf.classify_image(IMG)
    assert pred.species == "Eurasian Blue Tit" and clf.species.candidate_sets == [[11]]


def test_prediction_carries_the_embedding_for_birds(live):
    pred, _ = two_stage(live, 0.9, 0.8).classify_image(IMG)
    assert pred.embedding is not None and pred.embedding.shape == (8,)
    pred, _ = two_stage(live, 0.1, 0.8, p_det=0.1).classify_image(IMG)
    assert pred.embedding is None


def test_verdict_then_name_equals_classify_image(live):
    clf = two_stage(live, 0.9, 0.8, p_det=0.4)
    v = clf.verdict(IMG)
    assert v.is_bird and v.confidence == 0.9 and v.detector_confidence == 0.4
    assert v.detector_box == (0.1, 0.2, 0.3, 0.4)
    top, emb = clf.name(IMG)
    assert clf.prediction(v, top, emb) == clf.classify_image(IMG)[0]


def test_verdict_does_not_run_the_species_model(live):
    clf = two_stage(live, 0.9, 0.8)
    clf.verdict(IMG)
    assert clf.species.calls == 0


def test_prediction_without_a_name_is_a_bird_with_no_species(live):
    clf = two_stage(live, 0.9, 0.8)
    pred = clf.prediction(clf.verdict(IMG), [], None)
    assert pred.is_bird and pred.species is None and pred.species_confidence is None and pred.embedding is None


def test_locate_returns_the_detectors_best_bird(live):
    assert two_stage(live, 0.0, 0.0, p_det=0.6).locate(IMG).score == 0.6
    assert two_stage(live, 0.0, 0.0, p_det=0.0).locate(IMG) is None
    assert two_stage(live, 0.0, 0.0, det_exc=RuntimeError("x")).locate(IMG) is None


def test_load_crop_returns_rgb(live, tmp_path):
    import cv2
    p = tmp_path / "a.jpg"
    bgr = np.zeros((60, 80, 3), np.uint8)
    bgr[:, :, 0] = 250                                    # blue in BGR
    cv2.imwrite(str(p), bgr)
    rgb = two_stage(live, 0.9, 0.8).load_crop(p, None)
    assert rgb.shape == (60, 80, 3) and rgb[30, 40, 2] > 200 and rgb[30, 40, 0] < 50


def test_the_bird_check_does_not_wait_for_a_species_run(live):
    """The extra camera's shutter waits on `verdict`; a 3.5 s species run must not hold it."""
    import threading

    class HeldSpecies(FakeSpecies):
        started, go = threading.Event(), threading.Event()

        def top(self, img, k=5, skip_background=True):
            self.started.set()
            self.go.wait(5)
            return super().top(img, k, skip_background)

    species = HeldSpecies(0.8)
    clf = TwoStageClassifier(FakeGate(0.9), species, live, lores_size=(320, 240), detector=FakeDetector(0.5))
    naming = threading.Thread(target=clf.name, args=(IMG,))
    naming.start()
    assert species.started.wait(2)
    done = threading.Event()
    checking = threading.Thread(target=lambda: (clf.verdict(IMG), clf.locate(IMG), done.set()))
    checking.start()
    try:
        assert done.wait(1), "verdict/locate waited for the species model"
    finally:
        species.go.set()
        naming.join(5)
        checking.join(5)
