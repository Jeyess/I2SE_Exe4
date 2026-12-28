"""Browser launcher (src/launcher.py): command building, validation and its HTTP API.

No test starts src/main.py: the runs here use a small stand-in script, so nothing talks to the car.
"""

import json
import os
import re
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from sim.tracks import TRACK_LAYOUTS
from src import launcher as L
from src.config import load_config
from src.main import build_parser

ROOT = Path(__file__).resolve().parent.parent
VIDEO = "starter/video/20260629103348.mp4"


def parsed(args):
    """main.py's own parser on the built arguments: every control maps to a real flag."""
    return build_parser().parse_args(args)


# -- command building -----------------------------------------------------------

def test_live_defaults_build_the_verified_race_command():
    args = L.build_args({"mode": "live", "max_throttle": "0x95", "line_color": "black", "duration": "60",
                         "record": True})
    assert args == ["--mode", "live", "--max-throttle", "0x95", "--line-color", "black", "--duration", "60",
                    "--record"]
    a = parsed(args)
    assert (a.mode, a.max_throttle, a.line_color, a.duration, a.record) == ("live", 0x95, "black", 60.0, True)


def test_live_options_dry_run_tag_and_no_window():
    args = L.build_args({"mode": "live", "max_throttle": "149", "dry_run": True, "headless": True,
                         "tag": "pink-v2", "record": True})
    a = parsed(args)
    assert a.max_throttle == 0x95 and a.dry_run and a.headless and a.tag == "pink-v2" and a.record
    assert "--line-color" not in args                       # auto is main.py's own default


@pytest.mark.parametrize("config,keep_dashes_s", [("exp_cw.json", 3.0), ("exp_exit73.json", 0.0)])
def test_live_config_is_passed_on_and_is_the_right_one_for_its_direction(config, keep_dashes_s):
    a = parsed(L.build_args({"mode": "live", "max_throttle": "0x95", "line_color": "black", "config": config}))
    assert (a.config, a.max_throttle, a.line_color) == (config, 0x95, "black")
    cfg = load_config(ROOT / a.config)
    assert cfg.planner.keep_dashes_s == keep_dashes_s                 # the clockwise fix: clockwise only
    assert (cfg.car.decoder_threads, cfg.planner.response_delay_s) == (1, 0.20)


@pytest.mark.parametrize("opts", [
    {"mode": "live"}, {"mode": "live", "config": ""},                 # Default
    {"mode": "sim", "config": "exp_cw.json"},                         # live only
    {"mode": "video", "video": VIDEO, "config": "exp_cw.json"},
])
def test_no_config_by_default_or_outside_live_mode(opts):
    assert "--config" not in L.build_args(opts)


def test_the_page_offers_exactly_the_allowed_configs_and_names_the_choice_before_a_race():
    select = L.PAGE.split('<select id="config"')[1].split("</select>")[0]
    assert re.findall(r'<option value="([^"]*)">', select) == ["", *L.CONFIGS]        # Default first
    assert "White mat, clockwise (exp_cw.json)" in select
    assert "White mat, counter-clockwise (exp_exit73.json)" in select
    ask = L.PAGE.split("Start a LIVE race?")[1].split("return;")[0]
    assert '$("config").selectedOptions[0].textContent' in ask
    assert r'\n\nConfig: ' in ask and r'\\n' not in ask                 # line breaks, not a visible "\\n"


def test_simulator_command_with_track_manual_and_duration():
    args = L.build_args({"mode": "sim", "track": "unseen", "manual": True, "duration": "45.5",
                         "max_throttle": "0x95", "dry_run": True, "show_overlay": True})
    a = parsed(args)
    assert (a.mode, a.track, a.manual, a.duration) == ("sim", "unseen", True, 45.5)
    # live-only and video-only options are left out: main.py refuses --max-throttle / --dry-run outside live
    assert a.max_throttle is None and not a.dry_run and not a.show_overlay


def test_manual_driving_keeps_its_window():
    a = parsed(L.build_args({"mode": "sim", "manual": True, "headless": True}))
    assert a.manual and not a.headless                       # the keys are read in the simulator's window
    assert parsed(L.build_args({"mode": "sim", "headless": True})).headless


def test_the_live_view_folder_and_files_are_the_ones_main_py_writes():
    from src import stream
    assert (L.STREAM_ENV, L.STREAM_FRAME, L.STREAM_INFO) == (stream.ENV, stream.FRAME, stream.INFO)


def test_video_replay_command():
    args = L.build_args({"mode": "video", "video": VIDEO, "show_overlay": True, "record": True, "headless": True})
    a = parsed(args)
    assert (a.mode, a.input, a.show_overlay, a.record, a.duration) == ("video", VIDEO, True, True, None)
    assert not a.headless                                     # --headless is for sim / live
    full = L.build_args({"mode": "video", "video": str(ROOT / VIDEO)})
    assert full[full.index("--input") + 1] == VIDEO           # a path inside the repo is shown relative to it


def test_the_tracks_offered_are_the_simulators():
    assert set(L.TRACKS) == set(TRACK_LAYOUTS)
    assert set(L.LINE_COLORS) == set(build_parser()._option_string_actions["--line-color"].choices)


def test_the_full_command_runs_main_py_unbuffered_with_this_python():
    launcher = L.Launcher()
    argv = launcher.command({"mode": "sim"})
    assert argv[:3] == [sys.executable, "-u", "src/main.py"]
    assert "src/main.py --mode sim --track primary" in launcher.preview({"mode": "sim"})


# -- validation -------------------------------------------------------------------

@pytest.mark.parametrize("throttle", ["zz", "0xGG", "0x70", "0xFF", "0x83", "0x9B", "-1", "1.5"])
def test_bad_throttle_is_refused(throttle):
    with pytest.raises(ValueError, match="max throttle"):
        L.build_args({"mode": "live", "max_throttle": throttle})


@pytest.mark.parametrize("text,value", [("0x84", 0x84), ("0x9a", 0x9A), (" 0x93 ", 0x93), ("150", 150)])
def test_good_throttle_in_the_cars_range(text, value):
    assert L.parse_throttle(text) == value


@pytest.mark.parametrize("duration", ["-5", "0", "abc", "nan", "inf", "99999"])
def test_bad_duration_is_refused(duration):
    with pytest.raises(ValueError, match="duration"):
        L.build_args({"mode": "sim", "duration": duration})


@pytest.mark.parametrize("opts,message", [
    ({"mode": "race"}, "mode"),
    ({"mode": "sim", "track": "monza"}, "track"),
    ({"mode": "sim", "line_color": "pink"}, "line color"),
    ({"mode": "video"}, "video"),
    ({"mode": "video", "video": "no/such/file.mp4"}, "not found"),
    ({"mode": "live", "config": "exp_fast.json"}, "config"),          # exists, but not offered
    ({"mode": "live", "config": "../exp_cw.json"}, "config"),
    ({"mode": "sim", "tag": "bad tag!"}, "tag"),
    ({"mode": "sim", "tag": "x" * 41}, "tag"),
])
def test_bad_options_are_refused(opts, message):
    with pytest.raises(ValueError, match=message):
        L.build_args(opts)


# -- HTTP API (with a stand-in for main.py) -------------------------------------------

STAND_IN = """
import json, os, signal, sys, time
{ignore}
view = os.environ.get("AMAZING_RACE_STREAM_DIR")         # the Live View folder, as main.py gets it
print("stand-in started", sys.argv[1:], flush=True)
try:
    for i in range(600):
        print("frame", i, flush=True)
        if view:                                          # as src/stream.py: whole files, renamed into place
            for name, data in (("frame.jpg", b"\\xff\\xd8 frame %d \\xff\\xd9" % i),
                               ("stream.json", json.dumps({{"seq": i, "fps": 20.0, "detection": 97}}).encode())):
                with open(os.path.join(view, name + ".tmp"), "wb") as f:
                    f.write(data)
                os.replace(os.path.join(view, name + ".tmp"), os.path.join(view, name))
        time.sleep(0.05)
except KeyboardInterrupt:
    print("stopped cleanly", flush=True)
    sys.exit(0)
"""


@pytest.fixture
def server(tmp_path):
    def make(ignore_interrupt=False, stop_timeout_s=3.0):
        script = tmp_path / "stand_in.py"
        ignore = "signal.signal(signal.SIGINT, signal.SIG_IGN)" if ignore_interrupt else ""
        script.write_text(textwrap.dedent(STAND_IN.format(ignore=ignore)))
        recordings = tmp_path / "recordings"
        (recordings / "2026-12-23_19-19_live_pink-v2_0x95").mkdir(parents=True)
        (recordings / "2026-12-23_19-19_live_pink-v2_0x95" / "commands.csv").write_text("time,frame,wheel,speed\n")
        opened = []
        launcher = L.Launcher(script=str(script), recordings=recordings, opener=opened.append,
                              stop_timeout_s=stop_timeout_s)
        srv = L.make_server(launcher, port=0)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        made.append((srv, launcher))
        return f"http://127.0.0.1:{srv.server_address[1]}", launcher, opened
    made = []
    yield make
    for srv, launcher in made:
        launcher.runner.shutdown()
        srv.shutdown()
        srv.server_close()


def call(base, path, body=None, token=None, headers=None):
    h = dict(headers or {})
    if token:
        h["X-Launcher-Token"] = token
    data = None
    if body is not None:
        data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
    req = urllib.request.Request(base + path, data=data, headers=h, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def api(base, path, body=None, token=None, **kw):
    code, raw = call(base, path, body, token, **kw)
    return code, json.loads(raw)


def wait_for(base, token, test, seconds=10.0):
    lines, since, end = [], 0, time.time() + seconds
    while time.time() < end:
        _, s = api(base, f"/api/status?since={since}", token=token)
        lines += s["lines"]
        since = s["next"]
        if test(s, lines):
            return s, lines
        time.sleep(0.05)
    raise AssertionError(f"timed out; last status {s}, lines {lines[-5:]}")


def test_page_carries_the_token_and_the_api_needs_it(server):
    base, launcher, _ = server()
    code, page = call(base, "/")
    assert code == 200 and launcher.token.encode() in page and b"EMERGENCY STOP" in page
    assert api(base, "/api/status")[0] == 403                                  # no token
    assert api(base, "/api/status", token="wrong")[0] == 403
    assert api(base, "/api/start", {"mode": "sim"}, token="wrong")[0] == 403   # nothing started
    assert launcher.runner.state == "idle"
    assert call(base, "/", headers={"Host": "evil.example:80"})[0] == 403      # DNS rebinding


def test_preview_endpoint(server):
    base, launcher, _ = server()
    code, d = api(base, "/api/preview", {"mode": "live", "max_throttle": "0x95"}, token=launcher.token)
    assert code == 200 and d["command"].endswith("--mode live --max-throttle 0x95")
    code, d = api(base, "/api/preview", {"mode": "live", "max_throttle": "0xZZ"}, token=launcher.token)
    assert code == 400 and "max throttle" in d["error"]
    code, d = api(base, "/api/preview", {"mode": "sim", "duration": "-3"}, token=launcher.token)
    assert code == 400 and "duration" in d["error"]


def test_start_streams_output_refuses_a_second_run_and_stops_cleanly(server):
    base, launcher, _ = server()
    t = launcher.token
    code, d = api(base, "/api/start", {"mode": "sim", "track": "unseen", "duration": "30"}, token=t)
    assert code == 200 and "--track unseen" in d["command"]
    s, lines = wait_for(base, t, lambda s, lines: any(l.startswith("frame 3") for l in lines))
    assert s["state"] == "running" and s["pid"]
    assert any("'--mode', 'sim', '--track', 'unseen'" in l for l in lines)   # the arguments reached the script
    assert api(base, "/api/start", {"mode": "sim"}, token=t)[0] == 409         # one run at a time
    code, d = api(base, "/api/stop", {}, token=t)
    assert code == 200 and d["ok"]
    s, lines = wait_for(base, t, lambda s, lines: s["state"] == "idle")
    assert s["exit_code"] == 0
    joined = "\n".join(lines)
    assert "stopped cleanly" in joined and "terminating" not in joined          # interrupted like Ctrl+C
    assert api(base, "/api/stop", {}, token=t)[1]["ok"] is False                # nothing left to stop


def test_a_run_that_ignores_the_interrupt_is_terminated(server):
    base, launcher, _ = server(ignore_interrupt=True, stop_timeout_s=0.5)
    t = launcher.token
    assert api(base, "/api/start", {"mode": "sim"}, token=t)[0] == 200
    wait_for(base, t, lambda s, lines: any(l.startswith("frame 2") for l in lines))
    started = time.time()
    api(base, "/api/stop", {}, token=t)
    s, lines = wait_for(base, t, lambda s, lines: s["state"] == "idle")
    assert time.time() - started < 5.0
    assert any("terminating" in l for l in lines) and s["exit_code"] != 0


def test_recordings_list_and_open_folder(server):
    base, launcher, opened = server()
    t = launcher.token
    code, d = api(base, "/api/recordings", token=t)
    assert code == 200 and d["exists"]
    assert [r["name"] for r in d["runs"]] == ["2026-12-23_19-19_live_pink-v2_0x95"]
    assert d["runs"][0]["files"] == ["commands.csv"]
    assert api(base, "/api/open", {"name": "2026-12-23_19-19_live_pink-v2_0x95"}, token=t)[0] == 200
    assert api(base, "/api/open", {"name": ""}, token=t)[0] == 200
    assert opened == [launcher.recordings / "2026-12-23_19-19_live_pink-v2_0x95", launcher.recordings]
    for bad in ("../", "..", "../src", "/etc", "missing-run"):
        assert api(base, "/api/open", {"name": bad}, token=t)[0] == 400
    assert len(opened) == 2


def test_videos_list_offers_the_starter_video(server):
    base, launcher, _ = server()
    launcher.root = ROOT
    code, d = api(base, "/api/videos", token=launcher.token)
    assert code == 200 and VIDEO in d["videos"]


def test_no_recordings_folder_is_fine(tmp_path):
    launcher = L.Launcher(recordings=tmp_path / "none")
    assert launcher.list_recordings() == []
    with pytest.raises(ValueError):
        launcher.open_recording("")


def test_server_moves_on_when_the_port_is_busy():
    first = L.make_server(L.Launcher(), port=0)
    try:
        busy = first.server_address[1]
        second = L.make_server(L.Launcher(), port=busy)
        try:
            assert second.server_address[1] != busy
        finally:
            second.server_close()
    finally:
        first.server_close()


@pytest.mark.skipif(os.name == "nt", reason="shell scripts")
def test_one_click_scripts_are_executable_and_start_the_launcher():
    for name in ("launch_mac.command", "launch_linux.sh"):
        path = ROOT / name
        assert os.access(path, os.X_OK), name
        assert "src/launcher.py" in path.read_text()
    assert "src\\launcher.py" in (ROOT / "launch_windows.bat").read_text()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_launcher_started_with_ctrl_c_ignored_still_lets_runs_be_interrupted():
    import signal
    before = signal.signal(signal.SIGINT, signal.SIG_IGN)      # as from a background job or nohup
    try:
        L.Launcher()
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, before)


def test_logo_is_served_from_disk_as_png(server):
    base, launcher, _ = server()
    code, body = call(base, "/logo.png")                      # no token: the page loads it with <img>
    assert code == 200 and body.startswith(b"\x89PNG\r\n\x1a\n")
    req = urllib.request.Request(base + "/logo.png")
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.headers["Content-Type"] == "image/png"
    code, page = call(base, "/")
    assert b'<link rel="icon" type="image/png" href="/logo.png">' in page and b'<img src="/logo.png"' in page


def test_a_missing_logo_is_a_404_and_the_page_keeps_its_own_icon(server, tmp_path):
    base, launcher, _ = server()
    launcher.logo = tmp_path / "no-logo.png"
    assert call(base, "/logo.png")[0] == 404
    code, page = call(base, "/")
    assert code == 200 and b'id="logofallback"' in page


def test_live_view_streams_the_runs_frames_to_the_page(server):
    base, launcher, _ = server()
    t = launcher.token
    assert call(base, "/api/frame", token=t)[0] == 404                         # nothing yet
    assert api(base, "/api/start", {"mode": "sim"}, token=t)[0] == 200
    s, _ = wait_for(base, t, lambda s, lines: s["view"]["has_frame"] and s["view"].get("seq", 0) >= 3)
    assert s["view"]["live"] and s["view"]["mode"] == "sim" and s["view"]["fps"] == 20.0
    assert s["view"]["detection"] == 97
    # the pictures take the token in the query (an <img> sends no headers), and need it
    assert call(base, "/api/frame")[0] == 403 and call(base, "/api/stream?token=wrong")[0] == 403
    code, body = call(base, "/api/frame?token=" + t)
    assert code == 200 and body.startswith(b"\xff\xd8 frame ")
    req = urllib.request.Request(base + "/api/stream?token=" + t)
    with urllib.request.urlopen(req, timeout=10) as r:                        # MJPEG: one part after another
        assert r.headers["Content-Type"] == "multipart/x-mixed-replace; boundary=frame"
        chunk = b""
        while chunk.count(b"--frame") < 2:
            chunk += r.read1(4096)
    assert b"Content-Type: image/jpeg" in chunk and b"\xff\xd8 frame " in chunk
    api(base, "/api/stop", {}, token=t)
    s, _ = wait_for(base, t, lambda s, lines: s["state"] == "idle")
    assert s["view"]["has_frame"] and not s["view"]["live"]                    # the last frame stays for the page
    assert api(base, "/api/start", {"mode": "video", "video": VIDEO}, token=t)[0] == 200
    s = api(base, "/api/status", token=t)[1]
    assert s["view"]["mode"] == "video"                                         # a new run starts without the old frame
    api(base, "/api/stop", {}, token=t)


def test_the_page_defaults_to_the_live_view_and_keeps_the_console():
    page = L.PAGE
    assert 'id="tabview" class="on"' in page and 'id="tablog"' in page and 'id="console"' in page
    assert 'id="clear"' in page and "EMERGENCY STOP" in page
    assert 'id="window">' in page and 'id="overlay">' in page                  # separate windows: off by default
    assert 'if (e.key === "Escape") emergencyStop();' in page                   # Esc on the page always stops
