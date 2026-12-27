import csv
import os
import re

import cv2
import numpy as np
import pytest

from src.config import RecorderConfig
from src.overlay import render_overlay
from src.recorder import CSV_HEADER, RaceRecorder, run_tag, safe_label
from src.vision import LaneEstimate


def count_frames(path):
    cap = cv2.VideoCapture(path)
    n = 0
    while cap.read()[0]:
        n += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n, fps


def make_frame(i, w=320, h=180):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.putText(img, str(i), (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    return img


@pytest.mark.parametrize("fps,n", [(30.0, 45), (25.0, 30)])
def test_three_files_synchronised(tmp_path, fps, n):
    rec = RaceRecorder(fps, (320, 180), tag="test", cfg=RecorderConfig(root_dir=str(tmp_path)))
    for i in range(n):
        f = make_frame(i)
        rec.write(f, render_overlay(f, None, 50 + i % 10, 40), 50 + i % 10, 40)
    rec.close()
    rec.close()  # idempotent

    assert os.path.isdir(rec.out_dir) and rec.out_dir.startswith(str(tmp_path))
    n_orig, fps_orig = count_frames(rec.original_path)
    n_over, fps_over = count_frames(rec.overlay_path)
    with open(rec.csv_path, newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["time", "frame", "wheel", "speed"] == CSV_HEADER
    assert n_orig == n_over == len(rows) - 1 == n
    assert fps_orig == pytest.approx(fps, abs=0.01) and fps_over == pytest.approx(fps, abs=0.01)
    # one row per frame, timestamps on the source frame-rate grid
    for k, row in enumerate(rows[1:]):
        assert int(row[1]) == k
        assert float(row[0]) == pytest.approx(k / fps, abs=1e-3)
        assert 0 <= float(row[2]) <= 100 and 0 <= float(row[3]) <= 100


def test_recorder_flushes_when_interrupted(tmp_path):
    rec = RaceRecorder(30, (320, 180), cfg=RecorderConfig(root_dir=str(tmp_path)))
    with pytest.raises(KeyboardInterrupt):
        with rec:
            for i in range(10):
                rec.write(make_frame(i), make_frame(i), 50, 0)
            raise KeyboardInterrupt  # e.g. Ctrl+C / kill switch mid-run
    assert count_frames(rec.original_path)[0] == 10
    assert count_frames(rec.overlay_path)[0] == 10
    with open(rec.csv_path) as fh:
        assert len(fh.read().strip().splitlines()) == 11


def test_overlay_does_not_modify_input_and_keeps_size():
    frame = np.full((360, 640, 3), 90, np.uint8)
    original = frame.copy()
    poly = np.array([[320, 350], [330, 300], [350, 250]], np.int32)
    est = LaneEstimate(valid=True, polyline=poly, image_size=(640, 360))
    out = render_overlay(frame, est, 55.0, 60.0)
    assert np.array_equal(frame, original)
    assert out.shape == frame.shape and out is not frame
    # yellow line pixels present along the polyline
    b, g, r = out[300, 330]
    assert g > 200 and r > 200 and b < 80
    # green HUD text present in the top-left corner
    hud = out[5:80, 5:250]
    assert ((hud[..., 1] > 200) & (hud[..., 0] < 80) & (hud[..., 2] < 80)).sum() > 50


def test_overlay_scales_polyline_to_full_resolution():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    poly = np.array([[320, 350], [320, 250]], np.int32)
    est = LaneEstimate(valid=True, polyline=poly, image_size=(640, 360))
    out = render_overlay(frame, est, 50, 50)
    b, g, r = out[900, 960]           # (320, 300) * 3
    assert g > 200 and r > 200 and b < 80


def test_folder_names_are_readable_and_safe(tmp_path):
    assert run_tag("live", "pink-v2", 0x96) == "live_pink-v2_0x96"
    assert run_tag("live", None, 0x95) == "live_0x95"
    assert run_tag("video") == "video"
    assert safe_label(" ../white mat: v3 ") == "white-mat-v3"
    assert safe_label("a" * 60) == "a" * 40
    cfg = RecorderConfig(root_dir=str(tmp_path))
    first = RaceRecorder(25, (320, 180), tag="live_0x96", cfg=cfg)
    second = RaceRecorder(25, (320, 180), tag="live_0x96", cfg=cfg)     # same minute: no overwrite
    first.close(), second.close()
    name = os.path.basename(first.out_dir)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}_live_0x96", name)
    assert second.out_dir == first.out_dir + "_2"
