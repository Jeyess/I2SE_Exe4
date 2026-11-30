import time

import numpy as np
import pytest

from src.config import CameraConfig, VisionConfig
from src.vision import LaneDetector
from tests.synthetic import road_frame


@pytest.fixture
def det():
    return LaneDetector(VisionConfig(), CameraConfig())


def test_straight_centered(det):
    est = det.detect(road_frame(det))
    assert est.valid and est.confidence > 0.5
    assert abs(est.cte) < 0.1
    assert abs(est.heading) < 0.1
    assert abs(est.curvature) < 0.5
    assert len(est.polyline) >= 2


@pytest.mark.parametrize("offset,sign", [(0.06, 1), (-0.06, -1)])
def test_offset_lane_gives_signed_cte(det, offset, sign):
    est = det.detect(road_frame(det, offset_m=offset))
    assert est.valid
    # 6 cm offset on a 30 cm lane = 0.4 normalised
    assert sign * est.cte == pytest.approx(0.4, abs=0.12)


@pytest.mark.parametrize("curve,sign", [(0.6, 1), (-0.6, -1)])
def test_curved_lane(det, curve, sign):
    est = det.detect(road_frame(det, curve=curve))
    assert est.valid
    assert sign * est.curvature > 0.4          # true curvature ~ 2 * 0.6 = 1.2 1/m
    assert sign * est.cte > 0.1                # lane bends towards that side at the look-ahead


@pytest.mark.parametrize("brightness", [0.7, 1.3])
def test_brightness_perturbation(brightness):
    base = LaneDetector().detect(road_frame(LaneDetector(), offset_m=0.04))
    d = LaneDetector()
    est = d.detect(road_frame(d, offset_m=0.04, brightness=brightness))
    assert est.valid
    assert est.cte == pytest.approx(base.cte, abs=0.1)


def test_blank_and_missing_frames_fall_back(det):
    good = det.detect(road_frame(det, offset_m=0.05))
    assert good.valid
    for bad in (np.zeros((360, 640, 3), np.uint8), None, np.zeros((0, 0, 3), np.uint8),
                np.full((360, 640, 3), 255, np.uint8), "not an image"):
        est = det.detect(bad)
        assert not est.valid
        assert est.cte == pytest.approx(good.cte)            # last valid estimate is kept
    assert est.confidence < good.confidence                    # ... with decaying confidence
    assert est.frames_since_valid == 5
    assert det.detect(road_frame(det)).valid                   # and it recovers


def test_occluded_frame_does_not_crash(det):
    img = road_frame(det)
    img[200:, 150:500] = 0                                     # big black occluder on the road
    est = det.detect(img)
    assert -1.0 <= est.cte <= 1.0


def test_random_noise_is_not_a_lane(det):
    rng = np.random.default_rng(1)
    est = det.detect(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8))
    assert not est.valid


def test_any_input_resolution(det):
    import cv2
    big = cv2.resize(road_frame(det), (1920, 1080))
    est = det.detect(big)
    assert est.valid and abs(est.cte) < 0.15
    assert est.image_size == (640, 360)


def test_realtime_budget(det):
    img = road_frame(det, curve=0.4)
    det.detect(img)
    t0 = time.perf_counter()
    for _ in range(50):
        det.detect(img)
    ms = (time.perf_counter() - t0) / 50 * 1000
    assert ms < 15.0, f"vision too slow: {ms:.1f} ms/frame"
