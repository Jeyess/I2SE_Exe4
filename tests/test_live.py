"""Live-mode safety: dry run, heartbeat watchdog, throttle cap and recording frame rate.

Everything runs against a fake camera and a fake socket; no packet leaves the computer.
"""

import csv
import functools
import glob
import json
import os
import re
import time

import cv2
import pytest

import src.controller as controller
import src.main as app
from src.config import CarConfig, Config, load_config
from src.controller import CarProtocol, RealCarInterface, SimCarInterface

NEUTRAL = (0x80, 0x80)


class FakeSocket:
    def __init__(self):
        self.sent = []

    def sendto(self, data, addr):
        self.sent.append((data[9], data[10]))       # (steering, throttle)

    def close(self):
        pass


@pytest.fixture(scope="module")
def road():
    """One simulator frame with a clearly visible lane (the car wants to drive on it)."""
    car = SimCarInterface("primary")
    car.connect()
    return car.read_frame()[1]


def camera(frame, reported_fps=30.0):
    """Capture that, like the real stream, reports 30 FPS but delivers about 25."""
    class Camera:
        def __init__(self, source):
            pass

        def set(self, *a):
            return True

        def isOpened(self):
            return True

        def get(self, prop):
            return reported_fps

        def read(self):
            time.sleep(0.04)
            return True, frame.copy()

        def release(self):
            pass
    return Camera


def run_live(monkeypatch, tmp_path, road, *flags):
    sock = FakeSocket()
    monkeypatch.setattr(app, "RealCarInterface", functools.partial(
        RealCarInterface, sock=sock, capture_factory=camera(road)))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"recorder": {"root_dir": str(tmp_path / "rec")}}))
    assert app.main(["--mode", "live", "--headless", "--record", "--duration", "1.0",
                     "--config", str(cfg), *flags]) == 0
    out_dir, = glob.glob(str(tmp_path / "rec" / "*"))
    with open(out_dir + "/commands.csv") as fh:
        rows = list(csv.DictReader(fh))
    return sock.sent, rows, out_dir


# ---------------------------------------------------------------------- dry run
def test_dry_run_never_sends_commands(monkeypatch, tmp_path, road):
    banners = []
    render = app.render_overlay
    monkeypatch.setattr(app, "render_overlay",
                        lambda *a, **k: banners.append(k["banner"]) or render(*a, **k))
    sent, rows, _ = run_live(monkeypatch, tmp_path, road, "--dry-run")
    assert max(float(r["speed"]) for r in rows) > 0      # the controller did want to drive
    assert [p for p in sent if p != NEUTRAL] == []       # the guarantee
    assert sent == []                                    # in fact nothing at all is sent
    assert set(banners) == {"DRY RUN"}


def test_without_dry_run_the_same_scene_drives(monkeypatch, tmp_path, road):
    """Control experiment: proves the dry-run test would notice a leaked command."""
    sent, _, _ = run_live(monkeypatch, tmp_path, road)
    assert any(throttle > 0x80 for _, throttle in sent)
    assert sent[-10:] == [NEUTRAL] * 10                  # and every run ends with stop packets


def test_dry_run_opens_no_udp_socket(monkeypatch, road):
    def forbidden(*a, **k):
        raise AssertionError("dry run opened a socket")
    monkeypatch.setattr(controller.socket, "socket", forbidden)
    with RealCarInterface(capture_factory=camera(road), dry_run=True) as car:
        car.send(100.0, 100.0)
        time.sleep(0.15)


def test_banner_is_drawn_without_touching_the_input(road):
    before = road.copy()
    plain = app.render_overlay(road, None, 50, 0)
    marked = app.render_overlay(road, None, 50, 0, banner="DRY RUN")
    assert cv2.absdiff(plain, marked).any() and (road == before).all()


# --------------------------------------------------------------------- watchdog
def test_watchdog_stops_when_commands_go_stale(road):
    cfg, sock = CarConfig(), FakeSocket()
    assert cfg.command_timeout_s == 0.4
    car = RealCarInterface(cfg, sock=sock, capture_factory=camera(road))
    car.connect()
    try:
        car.send(100.0, 100.0)
        moving = (cfg.steering_max, cfg.throttle_max)
        time.sleep(0.2)
        assert sock.sent[-1] == moving                   # still fresh: keeps driving
        time.sleep(0.5)                                  # main loop "frozen" for 0.7 s in total
        n = len(sock.sent)
        time.sleep(0.3)
        assert len(sock.sent) > n                        # the heartbeat is still alive ...
        assert set(sock.sent[n:]) == {NEUTRAL}           # ... and sends only stop + centre
        assert car.watchdog_stops == 1
        car.send(100.0, 100.0)                           # main loop recovers
        assert sock.sent[-1] == moving
    finally:
        car.disconnect()


def test_watchdog_does_not_interrupt_a_running_loop(road):
    sock = FakeSocket()
    car = RealCarInterface(CarConfig(), sock=sock, capture_factory=camera(road))
    car.connect()
    try:
        car.send(50.0, 50.0)
        n = len(sock.sent)
        for _ in range(20):                              # 0.8 s at 25 FPS
            car.send(50.0, 50.0)
            time.sleep(0.04)
        assert all(throttle > 0x80 for _, throttle in sock.sent[n:])
        assert car.watchdog_stops == 0
    finally:
        car.disconnect()


# ----------------------------------------------------------------- throttle cap
@pytest.mark.parametrize("cap", [0x84, 0x8A, 0x8C, 0x9A])
def test_protocol_never_exceeds_throttle_cap(cap):
    p = CarProtocol(CarConfig(throttle_cap=cap))
    assert max(p.speed_to_byte(s) for s in range(101)) == cap
    assert p.speed_to_byte(p.throttle_cap_as_speed()) == cap
    assert p.speed_to_byte(0) == 0x80
    inverted = CarProtocol(CarConfig(throttle_cap=cap, throttle_invert=True))
    assert min(inverted.speed_to_byte(s) for s in range(101)) == 0x100 - cap


def test_max_throttle_flag_limits_live_run(monkeypatch, tmp_path, road):
    sent, rows, _ = run_live(monkeypatch, tmp_path, road, "--max-throttle", "0x8A")
    assert max(throttle for _, throttle in sent) == 0x8A
    # the CSV holds the capped speed, not the one the controller would have liked
    assert max(float(r["speed"]) for r in rows) == pytest.approx(27.3, abs=0.05)


def test_live_recording_folder_reads_date_time_mode_tag_and_cap(monkeypatch, tmp_path, road):
    _, _, out_dir = run_live(monkeypatch, tmp_path, road, "--max-throttle", "0x96", "--tag", "pink v2/new!")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}_live_pink-v2-new_0x96", os.path.basename(out_dir))
    (tmp_path / "dry").mkdir()
    _, _, out_dir = run_live(monkeypatch, tmp_path / "dry", road, "--dry-run")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}_live_dryrun_0x9A", os.path.basename(out_dir))


@pytest.mark.parametrize("argv", [
    ["--mode", "live", "--max-throttle", "0x9B"], ["--mode", "live", "--max-throttle", "0x80"],
    ["--mode", "live", "--max-throttle", "8A"], ["--mode", "live", "--max-throttle", "27"],
    ["--mode", "sim", "--dry-run"], ["--mode", "video", "--max-throttle", "0x8A"]])
def test_unsafe_or_meaningless_flags_are_rejected(argv):
    with pytest.raises(SystemExit) as exc:
        app.main(argv)
    assert exc.value.code == 2


# ------------------------------------------------------------------- frame rate
def test_live_recording_is_25_fps_although_stream_reports_30(monkeypatch, tmp_path, road):
    _, rows, out_dir = run_live(monkeypatch, tmp_path, road, "--dry-run")
    for name in ("original.mp4", "overlay.mp4"):
        cap = cv2.VideoCapture(f"{out_dir}/{name}")
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(25.0, abs=0.01)
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(rows)
        cap.release()
    assert float(rows[10]["time"]) == pytest.approx(10 / 25.0, abs=1e-3)


def test_webcam_keeps_its_reported_fps(road):
    with RealCarInterface(video_source=0, sock=FakeSocket(), capture_factory=camera(road)) as car:
        assert car.fps == 30.0


# ------------------------------------------------------------------ RTSP decoder threads
def opened(monkeypatch, **kwargs):
    """Arguments the default capture is opened with."""
    calls = []
    monkeypatch.setattr(controller.cv2, "VideoCapture", lambda *a: calls.append(a) or camera(None)(a[0]))
    car = RealCarInterface(sock=FakeSocket(), **kwargs)
    car._capture_factory(car.video_source)
    return calls


def test_rtsp_opens_with_the_old_default_or_one_decoder_thread(monkeypatch):
    url = CarConfig().rtsp_url
    one = [(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])]
    assert opened(monkeypatch) == [(url,)]
    assert opened(monkeypatch, cfg=CarConfig(decoder_threads=1)) == one
    assert opened(monkeypatch, video_source=0) == [(0,)]                 # webcam: untouched


def test_decoder_really_runs_with_one_thread(tmp_path, road):
    path = str(tmp_path / "clip.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25.0, road.shape[1::-1])
    for _ in range(5):
        out.write(road)
    out.release()
    cap = controller.open_rtsp(path, 1)
    try:
        assert cap.isOpened() and cap.get(cv2.CAP_PROP_N_THREADS) == 1
        assert cap.read()[1].shape == road.shape
    finally:
        cap.release()


@pytest.mark.parametrize("flags, threads", [([], 0), (["--decoder-threads", "0"], 0), (["--decoder-threads", "1"], 1)])
def test_decoder_threads_flag(monkeypatch, flags, threads):
    seen = []

    class NoCar(RealCarInterface):
        def connect(self):
            seen.append(self.cfg.decoder_threads)
            raise ConnectionError("no car in this test")

    monkeypatch.setattr(app, "RealCarInterface", NoCar)
    assert app.main(["--mode", "live", "--dry-run", *flags]) == 2
    assert seen == [threads]


def test_decoder_threads_is_live_only():
    with pytest.raises(SystemExit):
        app.main(["--mode", "sim", "--decoder-threads", "1"])
    with pytest.raises(SystemExit):
        app.main(["--mode", "live", "--decoder-threads", "-1"])


@pytest.mark.parametrize("name, entry, leaving", [("exp_delay.json", 68.0, 68.0), ("exp_fast.json", 73.0, 73.0),
                                                  ("exp_exit73.json", 68.0, 73.0), ("exp_cw.json", 68.0, 73.0)])
def test_experiment_configs(name, entry, leaving):
    cfg = load_config(os.path.join(os.path.dirname(app.__file__), "..", name))
    assert cfg.car.decoder_threads == 1 and cfg.planner.response_delay_s < 0.44
    assert (cfg.controller.mat_entry_speed, cfg.controller.transition_speed) == (entry, leaving)
    assert cfg.planner.keep_dashes_s == (3.0 if name == "exp_cw.json" else 0.0)


def test_default_video_and_planned_delay_belong_together():
    """0.44 s was measured with OpenCV's default decoder; with one thread the car answers after 0.20 s and the
    pink runs driven with that mix went badly (pink-ccw2 and pink-cw2, 2026-12-28)."""
    cfg = Config()
    assert (cfg.car.decoder_threads, cfg.planner.response_delay_s) == (0, 0.44)
