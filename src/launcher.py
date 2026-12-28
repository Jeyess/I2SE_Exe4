"""Local browser launcher: run the project without typing terminal commands.

    python src/launcher.py              # opens http://127.0.0.1:8765 in the default browser
    python src/launcher.py --no-browser --port 9000

Standard library only.  The page builds a ``src/main.py`` command from its controls, shows it,
runs it (one run at a time) and streams its output.  EMERGENCY STOP sends the same interrupt as
Ctrl+C, so ``main.py`` stops the car, disconnects and flushes its recordings; only if it has not
exited after ``stop_timeout_s`` is it terminated.  The server listens on 127.0.0.1 only and every
API call needs the page's per-session token, so other web pages cannot start a run.

Live View: each run gets ``AMAZING_RACE_STREAM_DIR`` (a folder of the launcher's own); ``main.py``
then keeps the latest overlay frame there (``src/stream.py``), and ``/api/stream`` sends it on to
the page as MJPEG (``/api/frame``: the latest frame once).
"""

from __future__ import annotations

import argparse
import atexit
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CarConfig  # noqa: E402

DEFAULT_PORT = 8765
MODES = ("live", "sim", "video")
TRACKS = ("primary", "unseen")                    # sim.tracks.TRACK_LAYOUTS (checked by the tests)
LINE_COLORS = ("auto", "black", "white")          # main.py --line-color
CONFIGS = ("exp_cw.json", "exp_exit73.json")      # main.py --config: the only files the page may pass (live mode)
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")
TAG_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
MAX_DURATION_S = 3600.0
IS_WINDOWS = os.name == "nt"
STREAM_ENV, STREAM_FRAME, STREAM_INFO = "AMAZING_RACE_STREAM_DIR", "frame.jpg", "stream.json"   # as src/stream.py

# Windows has no SIGINT for another process.  CTRL_BREAK_EVENT is the clean interrupt there, but
# by default it ends Python at once, skipping main.py's cleanup (stop packet, recordings).  So on
# Windows the same main.py runs under this one-line bootstrap that turns the break into Ctrl+C.
WINDOWS_BOOT = ("import runpy, signal, sys; signal.signal(signal.SIGBREAK, signal.default_int_handler); "
                "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')")


def parse_throttle(text) -> int:
    """Throttle byte as hex (0x95) or decimal (149), in the car's forward range (as main.py checks)."""
    c = CarConfig()
    try:
        value = int(str(text).strip(), 0)
    except ValueError:
        raise ValueError(f"max throttle {text!r} is not a number such as 0x95") from None
    if not c.throttle_min_moving <= value <= c.throttle_max:
        raise ValueError(f"max throttle {text!r} must be from 0x{c.throttle_min_moving:02X} "
                         f"to 0x{c.throttle_max:02X}")
    return value


def parse_duration(text) -> Optional[str]:
    """Seconds as main.py's --duration takes them, or None for main.py's default."""
    if text is None or str(text).strip() == "":
        return None
    try:
        value = float(str(text).strip())
    except ValueError:
        raise ValueError(f"duration {text!r} is not a number of seconds") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("duration must be more than 0 seconds")
    if value > MAX_DURATION_S:
        raise ValueError(f"duration must be at most {MAX_DURATION_S:.0f} seconds")
    return f"{value:g}"


def build_args(opts: Dict, root: Path = ROOT) -> List[str]:
    """``src/main.py`` arguments for the page's options; ValueError with a readable message if invalid.

    Options: mode (live | sim | video), track, video, max_throttle, config, line_color, duration, tag,
    record, dry_run, headless, manual, show_overlay.  Options that do not apply to the mode are
    ignored, so the command always parses (main.py rejects --max-throttle outside live mode).
    """
    mode = opts.get("mode", "sim")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    args = ["--mode", mode]
    if mode == "sim":
        track = opts.get("track") or "primary"
        if track not in TRACKS:
            raise ValueError(f"unknown track {track!r} (choose {' or '.join(TRACKS)})")
        args += ["--track", track]
        if opts.get("manual"):
            args.append("--manual")
    if mode == "video":
        video = str(opts.get("video") or "").strip()
        if not video:
            raise ValueError("choose a video file to replay")
        path = Path(video) if Path(video).is_absolute() else root / video
        if not path.is_file():
            raise ValueError(f"video file not found: {video}")
        try:
            video = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            video = str(path.resolve())
        args += ["--input", video]
        if opts.get("show_overlay"):
            args.append("--show-overlay")
    if mode == "live":
        throttle = opts.get("max_throttle")
        if throttle not in (None, ""):
            args += ["--max-throttle", f"0x{parse_throttle(throttle):02X}"]
        config = opts.get("config") or ""
        if config and config not in CONFIGS:
            raise ValueError(f"unknown config {config!r} (choose {' or '.join(CONFIGS)})")
        if config:                                           # none: the defaults of src/config.py
            args += ["--config", config]
        if opts.get("dry_run"):
            args.append("--dry-run")
    line = opts.get("line_color") or "auto"
    if line not in LINE_COLORS:
        raise ValueError(f"unknown line color {line!r}")
    if line != "auto":                                       # auto is main.py's default
        args += ["--line-color", line]
    duration = parse_duration(opts.get("duration"))
    if duration is not None:
        args += ["--duration", duration]
    if opts.get("headless") and mode in ("sim", "live") and not (mode == "sim" and opts.get("manual")):
        args.append("--headless")                            # (manual driving reads the keys in its window)
    if opts.get("record"):
        args.append("--record")
    tag = str(opts.get("tag") or "").strip()
    if tag:
        if not TAG_PATTERN.match(tag):
            raise ValueError("tag: up to 40 letters, digits, '.', '_' or '-' (e.g. pink-v2)")
        args += ["--tag", tag]
    return args


def show_command(argv: List[str], root: Path = ROOT) -> str:
    """The command as one line to read or paste, with the interpreter relative to the repo if inside it."""
    shown = list(argv)
    try:
        shown[0] = Path(shown[0]).relative_to(root).as_posix()
    except ValueError:
        pass
    if IS_WINDOWS:
        return subprocess.list2cmdline(shown)
    import shlex
    return " ".join(shlex.quote(a) for a in shown)


def default_opener(path: Path) -> None:
    """Show a folder in the system's file manager."""
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    elif IS_WINDOWS:
        subprocess.Popen(["explorer", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class Runner:
    """One ``main.py`` process at a time, its output kept for the page."""

    def __init__(self, cwd: Path = ROOT, stop_timeout_s: float = 3.0, max_lines: int = 5000):
        self.cwd, self.stop_timeout_s, self.max_lines = cwd, stop_timeout_s, max_lines
        self._lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.state = "idle"                       # idle | running | stopping
        self.command = ""
        self.exit_code: Optional[int] = None
        self.started: Optional[float] = None
        self._lines: List[str] = []
        self._first = 0                           # number of the oldest line still kept

    def start(self, argv: List[str], shown: str = "", env: Optional[Dict[str, str]] = None) -> None:
        with self._lock:
            if self.proc is not None:
                raise RuntimeError("a run is already in progress: stop it first")
            spawn = list(argv)
            kw = dict(cwd=str(self.cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                      text=True, encoding="utf-8", errors="replace", bufsize=1,
                      env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **(env or {})))
            if IS_WINDOWS:
                spawn = spawn[:2] + ["-c", WINDOWS_BOOT] + spawn[2:]      # python -u -c BOOT src/main.py ...
                kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            self.command = shown or " ".join(argv)
            self._add(f"$ {self.command}")
            self.proc = subprocess.Popen(spawn, **kw)
            self.state, self.exit_code, self.started = "running", None, time.time()
            threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _add(self, line: str) -> None:
        self._lines.append(line)
        if len(self._lines) > self.max_lines:
            drop = len(self._lines) - self.max_lines
            del self._lines[:drop]
            self._first += drop

    def _read(self, proc: subprocess.Popen) -> None:
        for line in iter(proc.stdout.readline, ""):
            with self._lock:
                self._add(line.rstrip("\r\n"))
        code = proc.wait()
        with self._lock:
            self._add(f"[launcher] main.py exited with code {code}")
            self.proc, self.state, self.exit_code = None, "idle", code

    def stop(self) -> bool:
        """Interrupt the run like Ctrl+C; terminate it if it is still there after stop_timeout_s."""
        with self._lock:
            proc = self.proc
            if proc is None:
                return False
            if self.state != "stopping":
                self.state = "stopping"
                self._add("[launcher] EMERGENCY STOP: interrupt sent")
                try:
                    proc.send_signal(signal.CTRL_BREAK_EVENT if IS_WINDOWS else signal.SIGINT)
                except OSError:
                    pass
                threading.Thread(target=self._escalate, args=(proc,), daemon=True).start()
        return True

    def _escalate(self, proc: subprocess.Popen) -> None:
        try:
            proc.wait(self.stop_timeout_s)
            return
        except subprocess.TimeoutExpired:
            pass
        with self._lock:
            self._add(f"[launcher] still running after {self.stop_timeout_s:g} s: terminating")
        proc.terminate()
        try:
            proc.wait(3.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    def wait(self, timeout: float) -> bool:
        """True once no run is left (for shutdown and tests)."""
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if self.proc is None:
                    return True
            time.sleep(0.05)
        return False

    def shutdown(self) -> None:
        if self.stop():
            self.wait(self.stop_timeout_s + 4.0)

    def status(self, since: int = 0) -> Dict:
        with self._lock:
            start = max(since - self._first, 0)
            return {"state": self.state, "command": self.command, "exit_code": self.exit_code,
                    "pid": self.proc.pid if self.proc else None, "started": self.started,
                    "lines": self._lines[start:], "next": self._first + len(self._lines)}


def allow_interrupts() -> None:
    """A run must get Ctrl+C as KeyboardInterrupt so main.py stops the car and flushes its recordings.

    Started with SIGINT ignored (from a background job, nohup or some desktop launchers), the
    launcher would pass that on to main.py, and EMERGENCY STOP would always end in terminate().
    A handler, unlike "ignore", is not inherited by the child.  (Signals can be set from the main
    thread only.)"""
    if (not IS_WINDOWS and threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGINT) is signal.SIG_IGN):
        signal.signal(signal.SIGINT, signal.default_int_handler)


class Launcher:
    """What the page talks to: command building, the runner, recordings and videos."""

    def __init__(self, root: Path = ROOT, python: str = sys.executable, script: str = "src/main.py",
                 recordings: Optional[Path] = None, opener: Callable[[Path], None] = default_opener,
                 stop_timeout_s: float = 3.0):
        self.root, self.python, self.script = Path(root), python, script
        self.recordings = Path(recordings) if recordings else self.root / "recordings"
        self.logo = self.root / "assets" / "logo.png"          # header picture and favicon (/logo.png)
        self.opener = opener
        self.runner = Runner(self.root, stop_timeout_s)
        self.token = secrets.token_urlsafe(16)
        self._view = tempfile.TemporaryDirectory(prefix="amazing-race-view-")   # removed with the launcher
        self.stream_dir = Path(self._view.name)
        self.run_info: Dict = {}
        self.closing = False
        allow_interrupts()


    def command(self, opts: Dict) -> List[str]:
        return [self.python, "-u", self.script] + build_args(opts, self.root)

    def preview(self, opts: Dict) -> str:
        return show_command(self.command(opts), self.root)

    def start(self, opts: Dict) -> str:
        argv = self.command(opts)
        shown = show_command(argv, self.root)
        if self.runner.state != "idle":
            raise RuntimeError("a run is already in progress: stop it first")
        for name in (STREAM_FRAME, STREAM_INFO):            # no frame of the last run passes for this one's
            try:
                (self.stream_dir / name).unlink()
            except OSError:
                pass
        self.runner.start(argv, shown, env={STREAM_ENV: str(self.stream_dir)})
        self.run_info = {"mode": opts.get("mode", "sim"), "dry_run": bool(opts.get("dry_run"))
                         and opts.get("mode") == "live"}
        return shown

    def frame(self) -> Optional[bytes]:
        try:
            return (self.stream_dir / STREAM_FRAME).read_bytes()
        except OSError:
            return None

    def view(self) -> Dict:
        """What the Live View shows: the run, whether frames are coming, and the run's own numbers."""
        out = dict(self.run_info, has_frame=False, live=False)
        try:
            age = time.time() - (self.stream_dir / STREAM_FRAME).stat().st_mtime
            out.update(has_frame=True, live=self.runner.state != "idle" and age < 2.0)
            info = json.loads((self.stream_dir / STREAM_INFO).read_text("utf-8"))
            out.update({k: info.get(k) for k in ("seq", "fps", "detection")})
        except (OSError, ValueError):
            pass
        return out

    def list_recordings(self, limit: int = 30) -> List[Dict]:
        if not self.recordings.is_dir():
            return []
        runs = []
        for d in self.recordings.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            files = [f for f in d.iterdir() if f.is_file() and not f.name.startswith(".")]
            mtime = max([d.stat().st_mtime] + [f.stat().st_mtime for f in files])
            runs.append({"name": d.name, "modified": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
                         "mtime": mtime, "files": sorted(f.name for f in files),
                         "size_mb": round(sum(f.stat().st_size for f in files) / 1e6, 1)})
        runs.sort(key=lambda r: r["mtime"], reverse=True)
        return runs[:limit]

    def list_videos(self, limit: int = 60) -> List[str]:
        found = []
        starter = self.root / "starter" / "video"
        if starter.is_dir():
            found += sorted(p for p in starter.rglob("*") if p.suffix.lower() in VIDEO_EXTENSIONS)
        if self.recordings.is_dir():
            found += sorted(self.recordings.glob("*/original.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for p in found[:limit]:
            try:
                out.append(p.resolve().relative_to(self.root.resolve()).as_posix())
            except ValueError:
                out.append(str(p))
        return out

    def open_recording(self, name: str = "") -> Path:
        """Open recordings/ or one run folder in it (a plain folder name, nothing outside recordings/)."""
        if name and (name != Path(name).name or name in (".", "..")):
            raise ValueError("not a recording folder name")
        path = self.recordings / name if name else self.recordings
        if not path.is_dir():
            raise ValueError(f"no such folder: {path.name}")
        self.opener(path)
        return path


class Handler(BaseHTTPRequestHandler):
    launcher: Launcher                       # set on the server's handler class

    def log_message(self, *args) -> None:    # keep the terminal for main.py's own output
        pass

    # -- helpers ------------------------------------------------------------
    def _send(self, code: int, body: bytes, kind: str, cache: str = "no-store") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data: Dict) -> None:
        self._send(code, json.dumps(data).encode("utf-8"), "application/json")

    def _host_ok(self) -> bool:
        """Only our own address (blocks DNS rebinding); the port is whatever we bound."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost")

    def _api_ok(self, token: str = "") -> bool:
        """Token from the header; ``token`` from the query for the pictures (an <img> sends no headers)."""
        if not self._host_ok():
            self._json(403, {"error": "forbidden host"})
            return False
        if not secrets.compare_digest(self.headers.get("X-Launcher-Token", "") or token, self.launcher.token):
            self._json(403, {"error": "missing or wrong launcher token: reload the page"})
            return False
        return True

    def _body(self) -> Dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 64 * 1024:
            raise ValueError("request too large")
        data = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    # -- routes -------------------------------------------------------------
    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            if not self._host_ok():
                return self._json(403, {"error": "forbidden host"})
            page = PAGE.replace("__TOKEN__", json.dumps(self.launcher.token))
            return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
        if url.path == "/logo.png":                        # from disk, so it works offline; no token (an <img>)
            if not self._host_ok():
                return self._json(403, {"error": "forbidden host"})
            try:
                logo = self.launcher.logo.read_bytes()
            except OSError:
                return self._json(404, {"error": "no logo"})   # the page falls back to its built-in icon
            return self._send(200, logo, "image/png", cache="max-age=3600")
        if not url.path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        query = parse_qs(url.query)
        if not self._api_ok(query.get("token", [""])[0] if url.path in ("/api/stream", "/api/frame") else ""):
            return
        L = self.launcher
        if url.path == "/api/status":
            try:
                since = int(query.get("since", ["0"])[0])
            except ValueError:
                since = 0
            return self._json(200, dict(L.runner.status(since), view=L.view()))
        if url.path == "/api/frame":
            frame = L.frame()
            if frame is None:
                return self._json(404, {"error": "no frame yet"})
            return self._send(200, frame, "image/jpeg")
        if url.path == "/api/stream":
            return self._stream()
        if url.path == "/api/recordings":
            return self._json(200, {"folder": str(L.recordings), "exists": L.recordings.is_dir(),
                                    "runs": L.list_recordings()})
        if url.path == "/api/videos":
            return self._json(200, {"videos": L.list_videos()})
        return self._json(404, {"error": "not found"})

    def _stream(self, idle_s: float = 3.0) -> None:
        """MJPEG: every new frame as it comes; ends once no run is left and no frame came for ``idle_s``."""
        L, path = self.launcher, self.launcher.stream_dir / STREAM_FRAME
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        seen, quiet_since = None, time.monotonic()
        try:
            while not L.closing:
                try:
                    stamp = path.stat().st_mtime_ns
                except OSError:
                    stamp = None
                if stamp is not None and stamp != seen:
                    frame = L.frame()
                    if frame:
                        seen, quiet_since = stamp, time.monotonic()
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                        self.wfile.flush()
                elif L.runner.state == "idle" and time.monotonic() - quiet_since > idle_s:
                    break
                time.sleep(0.02)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass                                             # the page went away or switched off the view

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if not self._api_ok():
            return
        L = self.launcher
        try:
            body = self._body()
            if url.path == "/api/preview":
                return self._json(200, {"ok": True, "command": L.preview(body)})
            if url.path == "/api/start":
                return self._json(200, {"ok": True, "command": L.start(body)})
            if url.path == "/api/stop":
                return self._json(200, {"ok": L.runner.stop(), "state": L.runner.state})
            if url.path == "/api/open":
                return self._json(200, {"ok": True, "path": str(L.open_recording(str(body.get("name") or "")))})
        except RuntimeError as exc:
            return self._json(409, {"ok": False, "error": str(exc)})
        except (ValueError, json.JSONDecodeError) as exc:
            return self._json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:                 # noqa: BLE001 - answer, never leave the page hanging
            return self._json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return self._json(404, {"error": "not found"})


def make_server(launcher: Launcher, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """Bind 127.0.0.1 on ``port``, the next free one of the 20 after it, or any free port."""
    handler = type("LauncherHandler", (Handler,), {"launcher": launcher})
    tries = [port + i for i in range(20)] + [0] if port else [0]
    for p in tries:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", p), handler)
            server.daemon_threads = True
            return server
        except OSError:
            continue
    raise OSError("no free port on 127.0.0.1")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Browser launcher for src/main.py (local only)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="first port to try (default 8765)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = ap.parse_args(argv)
    launcher = Launcher()
    server = make_server(launcher, args.port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    atexit.register(launcher.runner.shutdown)            # never leave a car-driving process behind

    def quit_on_signal(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, quit_on_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, quit_on_signal)
    print(f"Amazing Race launcher: {url}  (Ctrl+C here to quit; a running race is stopped first)", flush=True)
    if not args.no_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nlauncher: stopping", flush=True)
    finally:
        launcher.closing = True                          # ends the Live View streams
        launcher.runner.shutdown()
        server.server_close()
    return 0


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Amazing Race Control Panel</title>
<link rel="icon" type="image/png" href="/logo.png">
<style>
  :root { --ink:#0f172a; --body:#334155; --muted:#64748b; --line:#e2e8f0; --field:#cbd5e1; --bg:#f1f5f9; --card:#fff;
          --accent:#2563eb; --accent-dark:#1d4ed8; --accent-soft:#eff6ff; --green:#059669; --green-soft:#ecfdf5;
          --amber:#b45309; --amber-soft:#fffbeb; --red:#dc2626; --red-dark:#b91c1c;
          --radius:12px; --control-h:42px; --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,"Liberation Mono",monospace; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
         color:var(--ink); background:var(--bg); -webkit-font-smoothing:antialiased; }
  svg.i { width:18px; height:18px; flex:none; fill:none; stroke:currentColor; stroke-width:2; stroke-linecap:round; stroke-linejoin:round; }

  /* header */
  header { display:flex; align-items:center; gap:14px; padding:16px 28px; background:var(--card); border-bottom:1px solid var(--line); }
  .logo { flex:none; width:44px; height:44px; display:grid; place-items:center; color:#fff; }
  .logo img { width:100%; height:100%; object-fit:contain; transform:scale(1.3);   /* the shield fills 73 % of the PNG */
              filter:drop-shadow(0 2px 4px rgba(15,23,42,.25)); }
  .logo.fallback { border-radius:12px; background:linear-gradient(135deg,#3b82f6,#1d4ed8); box-shadow:0 4px 12px rgba(37,99,235,.3); }
  .logo svg.i { width:24px; height:24px; }
  header h1 { margin:0; font-size:19px; font-weight:800; letter-spacing:-.015em; line-height:1.2; }
  header .sub { display:flex; align-items:center; gap:8px; color:var(--muted); font-size:13.5px; }
  .pill { margin-left:auto; display:inline-flex; align-items:center; gap:9px; padding:8px 16px; border-radius:999px;
          font-weight:700; font-size:14px; background:#f1f5f9; color:#475569; border:1px solid var(--line);
          font-variant-numeric:tabular-nums; white-space:nowrap; }
  .pill .dot { width:9px; height:9px; border-radius:50%; background:#94a3b8; }
  .pill.running { background:var(--green-soft); color:var(--green); border-color:#a7f3d0; }
  .pill.running .dot { background:var(--green); animation:pulse 1.2s infinite; }
  .pill.stopping { background:var(--amber-soft); color:var(--amber); border-color:#fde68a; }
  .pill.stopping .dot { background:#f59e0b; animation:pulse .6s infinite; }
  @keyframes pulse { 50% { opacity:.25; } }

  /* layout */
  main { display:grid; grid-template-columns:minmax(360px,460px) 1fr; gap:22px; padding:22px 28px 32px; max-width:1500px; margin:0 auto; }
  @media (max-width:960px) { main { grid-template-columns:1fr; } header { flex-wrap:wrap; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:16px; padding:22px; box-shadow:0 1px 2px rgba(15,23,42,.04); }
  .card-title { display:flex; align-items:center; gap:10px; margin-bottom:14px; }
  .card-title h2 { margin:0; font-size:13px; font-weight:800; text-transform:uppercase; letter-spacing:.06em; color:var(--body); }
  .card-title .meta { color:var(--muted); font-size:13px; }
  .card-title .sp { flex:1; }
  .right { display:flex; flex-direction:column; gap:22px; min-width:0; }

  /* mode tabs */
  .tabs { display:grid; grid-template-columns:repeat(3,1fr); gap:4px; padding:4px; margin-bottom:20px;
          background:#f1f5f9; border:1px solid var(--line); border-radius:14px; }
  .tabs button { display:flex; flex-direction:column; align-items:center; gap:4px; border:0; background:transparent;
                 padding:10px 6px 9px; border-radius:10px; font:inherit; font-size:14px; font-weight:700; color:var(--muted);
                 cursor:pointer; transition:background .15s, color .15s, box-shadow .15s; }
  .tabs button svg.i { width:22px; height:22px; }
  .tabs button:hover { color:var(--ink); background:rgba(255,255,255,.6); }
  .tabs button.on { background:var(--card); color:var(--accent); box-shadow:0 1px 3px rgba(15,23,42,.12), inset 0 -2px 0 var(--accent); }
  .tabs button:focus-visible { outline:3px solid #bfdbfe; outline-offset:1px; }

  /* fields */
  .field { margin-bottom:16px; }
  .field > label, .label { display:block; font-weight:700; font-size:13.5px; margin-bottom:6px; color:var(--ink); }
  .hint { color:var(--muted); font-size:12.5px; margin-top:5px; }
  .row { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  .control { display:block; width:100%; height:var(--control-h); padding:0 12px; font:inherit; font-size:15px; color:var(--ink);
             background-color:#fff; border:1px solid var(--field); border-radius:10px; transition:border-color .15s, box-shadow .15s; }
  .control::placeholder { color:#94a3b8; }
  .control:hover { border-color:#94a3b8; }
  .control:focus { outline:none; border-color:var(--accent); box-shadow:0 0 0 3px rgba(37,99,235,.18); }
  select.control { -webkit-appearance:none; -moz-appearance:none; appearance:none; padding-right:38px; cursor:pointer;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 20 20'%3E%3Cpath d='M5 7.5l5 5 5-5' fill='none' stroke='%2364748b' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E");
    background-repeat:no-repeat; background-position:right 12px center; background-size:16px; }
  .stack > * + * { margin-top:8px; }

  /* toggle switches */
  .toggles { display:flex; flex-direction:column; gap:4px; margin:4px 0 18px; }
  .switch { display:flex; align-items:center; gap:12px; padding:8px 10px; margin:0 -10px; border-radius:10px; cursor:pointer; }
  .switch:hover { background:#f8fafc; }
  .switch input { position:absolute; opacity:0; width:1px; height:1px; }
  .switch .track { position:relative; flex:none; width:40px; height:24px; border-radius:999px; background:#cbd5e1; transition:background .18s; }
  .switch .track::after { content:""; position:absolute; top:3px; left:3px; width:18px; height:18px; border-radius:50%; background:#fff;
                          box-shadow:0 1px 3px rgba(15,23,42,.3); transition:transform .18s; }
  .switch input:checked + .track { background:var(--accent); }
  .switch input:checked + .track::after { transform:translateX(16px); }
  .switch input:focus-visible + .track { box-shadow:0 0 0 3px rgba(37,99,235,.3); }
  .switch .text { display:flex; flex-direction:column; line-height:1.3; }
  .switch .text b { font-size:14.5px; font-weight:700; }
  .switch .text small { color:var(--muted); font-size:12.5px; }

  /* actions */
  .formerror { display:flex; gap:8px; align-items:flex-start; padding:10px 12px; margin-bottom:12px; border-radius:10px;
               background:#fef2f2; border:1px solid #fecaca; color:var(--red-dark); font-size:13.5px; font-weight:600; }
  .actions { display:grid; grid-template-columns:1fr 1.15fr; gap:10px; }
  .btn { display:inline-flex; align-items:center; justify-content:center; gap:8px; height:50px; padding:0 16px; border:0;
         border-radius:var(--radius); font:inherit; font-size:15px; font-weight:800; cursor:pointer; white-space:nowrap;
         transition:background .15s, box-shadow .15s, transform .05s; }
  .btn:active:not(:disabled) { transform:translateY(1px); }
  .btn:disabled { opacity:.45; cursor:not-allowed; }
  .btn:focus-visible { outline:3px solid #bfdbfe; outline-offset:2px; }
  .start { background:var(--accent); color:#fff; box-shadow:0 4px 12px rgba(37,99,235,.28); }
  .start:not(:disabled):hover { background:var(--accent-dark); }
  .start.live { background:#0f172a; box-shadow:0 4px 12px rgba(15,23,42,.25); }
  .start.live:not(:disabled):hover { background:#1e293b; }
  .stop { background:var(--red); color:#fff; letter-spacing:.02em; box-shadow:0 4px 14px rgba(220,38,38,.35); }
  .stop:not(:disabled):hover { background:var(--red-dark); }
  .stop:disabled { background:#fca5a5; box-shadow:none; opacity:1; }
  .btn svg.i { width:16px; height:16px; }

  /* CLI disclosure */
  details.cli { margin-top:14px; border:1px solid var(--line); border-radius:var(--radius); background:#f8fafc; }
  details.cli summary { display:flex; align-items:center; gap:8px; padding:10px 14px; cursor:pointer; list-style:none;
                        font-size:13.5px; font-weight:700; color:var(--body); user-select:none; }
  details.cli summary::-webkit-details-marker { display:none; }
  details.cli summary .chev { margin-left:auto; transition:transform .18s; color:var(--muted); }
  details.cli[open] summary .chev { transform:rotate(180deg); }
  details.cli summary:hover { color:var(--ink); }
  details.cli summary:focus-visible { outline:3px solid #bfdbfe; border-radius:var(--radius); }
  .preview { margin:0 14px 14px; padding:10px 12px; border-radius:10px; background:#fff; border:1px solid var(--line);
             font:13px/1.55 var(--mono); color:var(--ink); word-break:normal; overflow-wrap:anywhere; min-height:42px; }
  .preview.bad { color:var(--red-dark); background:#fef2f2; border-color:#fecaca; font-family:inherit; }
  .note { display:flex; gap:10px; margin-top:14px; padding:11px 13px; border-radius:var(--radius); font-size:13px; line-height:1.45;
          background:var(--amber-soft); border:1px solid #fde68a; color:#78350f; }
  .note svg.i { color:#d97706; margin-top:1px; }
  kbd { font:12px var(--mono); padding:1px 5px; border:1px solid #e5d5a0; border-bottom-width:2px; border-radius:5px; background:#fff; }

  /* live view / console card */
  .viewtabs { display:inline-flex; gap:2px; padding:3px; background:#f1f5f9; border:1px solid var(--line); border-radius:10px; }
  .viewtabs button { display:inline-flex; align-items:center; gap:6px; border:0; background:transparent; padding:5px 12px;
                     border-radius:7px; font:inherit; font-size:13px; font-weight:700; color:var(--muted); cursor:pointer; }
  .viewtabs button:hover { color:var(--ink); }
  .viewtabs button.on { background:#fff; color:var(--ink); box-shadow:0 1px 2px rgba(15,23,42,.14); }
  .viewtabs button:focus-visible { outline:3px solid #bfdbfe; outline-offset:1px; }
  .viewtabs svg.i { width:15px; height:15px; }
  .viewtabs .alert { width:7px; height:7px; border-radius:50%; background:var(--red); }
  .badge { display:inline-flex; align-items:center; gap:7px; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700;
           background:#f1f5f9; color:#475569; border:1px solid var(--line); font-variant-numeric:tabular-nums; white-space:nowrap; }
  .badge .dot { width:7px; height:7px; border-radius:50%; background:#94a3b8; }
  .badge.live { background:#fef2f2; color:#b91c1c; border-color:#fecaca; } .badge.live .dot { background:#dc2626; }
  .badge.dry { background:var(--amber-soft); color:var(--amber); border-color:#fde68a; } .badge.dry .dot { background:#f59e0b; }
  .badge.sim { background:var(--accent-soft); color:var(--accent-dark); border-color:#bfdbfe; } .badge.sim .dot { background:var(--accent); }
  .badge.video { background:#f5f3ff; color:#6d28d9; border-color:#ddd6fe; } .badge.video .dot { background:#7c3aed; }
  .badge.on .dot { animation:pulse 1.2s infinite; }
  .view { position:relative; aspect-ratio:16/9; border-radius:var(--radius); overflow:hidden;
          background:radial-gradient(120% 90% at 50% 0%, #1e293b 0%, #0f172a 70%); }
  .view img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; background:#0f172a; }
  .view img.last { opacity:.5; }
  .ph { position:absolute; inset:0; display:flex; flex-direction:column; justify-content:center; gap:12px; padding:24px 36px; color:#e2e8f0; }
  .ph .cam { width:34px; height:34px; color:#64748b; }
  .ph h3 { margin:0; font-size:18px; font-weight:800; color:#f8fafc; letter-spacing:-.01em; }
  .ph p { margin:0; color:#94a3b8; font-size:13px; font-weight:700; text-transform:uppercase; letter-spacing:.06em; }
  .steps { list-style:none; margin:4px 0 0; padding:0; display:flex; flex-direction:column; gap:11px; }
  .steps li { display:flex; align-items:flex-start; gap:12px; }
  .steps .n { flex:none; width:26px; height:26px; border-radius:50%; display:grid; place-items:center; font-weight:800; font-size:13px;
              background:rgba(59,130,246,.16); color:#93c5fd; border:1px solid rgba(147,197,253,.35); }
  .steps b { display:block; font-size:14.5px; color:#f1f5f9; }
  .steps span { color:#94a3b8; font-size:13px; }
  .corner { position:absolute; left:12px; top:12px; padding:4px 10px; border-radius:8px; background:rgba(15,23,42,.78);
            color:#e2e8f0; font-size:12.5px; font-weight:700; }
  .exitnote { position:absolute; left:12px; right:12px; bottom:12px; display:flex; align-items:center; gap:10px; padding:8px 8px 8px 14px;
              border-radius:10px; background:rgba(127,29,29,.92); color:#fee2e2; font-size:13.5px; font-weight:600; }
  .exitnote .ghost { margin-left:auto; }
  .console { aspect-ratio:16/9; overflow:auto; margin:0; padding:14px 16px; border-radius:var(--radius); background:#0f172a; color:#e2e8f0;
             font:12.5px/1.6 var(--mono); white-space:pre-wrap; word-break:normal; overflow-wrap:anywhere; }
  .console:empty::before { content:"No output yet. Start a run to see main.py's output here."; color:#64748b; }
  .console .sys { color:#93c5fd; font-weight:700; }
  .console .err { color:#fca5a5; }
  .ghost { display:inline-flex; align-items:center; gap:6px; height:32px; padding:0 12px; border:1px solid var(--field); background:#fff;
           border-radius:9px; font:inherit; font-size:13px; font-weight:700; color:var(--body); cursor:pointer; }
  .ghost:hover:not(:disabled) { border-color:#94a3b8; color:var(--ink); background:#f8fafc; }
  .ghost:disabled { opacity:.5; cursor:not-allowed; }
  .ghost svg.i { width:15px; height:15px; }

  /* recordings */
  .recs { display:flex; flex-direction:column; }
  .rec { display:grid; grid-template-columns:1fr auto; align-items:center; gap:12px; padding:11px 10px; margin:0 -10px;
         border-radius:10px; border-top:1px solid var(--line); transition:background .12s; }
  .rec:first-child { border-top:0; }
  .rec:hover { background:#f8fafc; }
  .rec .name { font:600 13.5px/1.35 var(--mono); color:var(--ink); overflow-wrap:anywhere; }
  .rec .info { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin-top:4px; color:var(--muted); font-size:12.5px; }
  .tag { display:inline-flex; align-items:center; padding:1px 8px; border-radius:999px; font-size:11.5px; font-weight:700; letter-spacing:.02em; }
  .tag.live { background:#fee2e2; color:#b91c1c; } .tag.dry { background:#fef3c7; color:#92400e; }
  .tag.sim { background:#dbeafe; color:#1d4ed8; } .tag.video { background:#ede9fe; color:#6d28d9; }
  .tag.cap, .tag.label { background:#f1f5f9; color:#475569; }
  .empty { padding:18px; text-align:center; color:var(--muted); font-size:14px; border:1.5px dashed var(--line); border-radius:var(--radius); }
  [hidden] { display:none !important; }
</style>
</head>
<body>
<header>
  <div class="logo" aria-hidden="true"><img src="/logo.png" alt=""
       onerror="this.parentNode.classList.add('fallback'); document.getElementById('logofallback').hidden = false; this.remove()"><svg class="i" id="logofallback" viewBox="0 0 24 24" hidden><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="2.5"/><path d="M12 14.5V21M9.6 11.3 3.3 9.6M14.4 11.3l6.3-1.7"/></svg></div>
  <div>
    <h1>The Amazing Race</h1>
    <div class="sub">Autonomous RC Car Control Panel</div>
  </div>
  <div id="pill" class="pill" role="status" aria-live="polite"><span class="dot"></span><span id="pilltext">Idle</span></div>
</header>
<main>
  <section class="card">
    <div class="tabs" id="modes" role="tablist">
      <button data-mode="live" role="tab"><svg class="i" viewBox="0 0 24 24"><path d="M2 8.8a15 15 0 0 1 20 0M5.2 12.3a10 10 0 0 1 13.6 0M8.5 15.7a5 5 0 0 1 7 0"/><circle cx="12" cy="19.2" r="1.1" fill="currentColor" stroke="none"/></svg>Live Race</button>
      <button data-mode="sim" role="tab"><svg class="i" viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/></svg>Simulator</button>
      <button data-mode="video" role="tab"><svg class="i" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="2.5"/><path d="M10 9.3v5.4l4.6-2.7z" fill="currentColor"/></svg>Video Replay</button>
    </div>

    <div class="field" data-for="sim">
      <label for="track">Track</label>
      <select id="track" class="control"><option value="primary">Primary track</option><option value="unseen">Unseen track (generalization test)</option></select>
    </div>
    <div class="field stack" data-for="video">
      <label for="video">Video file</label>
      <select id="videopick" class="control"><option value="">Pick a recorded video&hellip;</option></select>
      <input type="text" id="video" class="control" placeholder="or type a path, e.g. starter/video/clip.mp4">
    </div>
    <div class="field stack" data-for="live">
      <label for="throttle">Speed</label>
      <select id="throttle" class="control">
        <option value="0x95">Race &mdash; 77% (Recommended, 0x95)</option>
        <option value="0x93">Safe / Slow &mdash; 68% (0x93)</option>
        <option value="0x96">Fast &mdash; 82% (0x96)</option>
        <option value="custom">Custom hex&hellip;</option>
      </select>
      <input type="text" id="throttlecustom" class="control" placeholder="Throttle byte from 0x84 to 0x9A, e.g. 0x94" hidden>
    </div>
    <div class="field" data-for="live">
      <label for="config">Config</label>
      <select id="config" class="control">
        <option value="">Default</option>
        <option value="exp_cw.json">White mat, clockwise (exp_cw.json)</option>
        <option value="exp_exit73.json">White mat, counter-clockwise (exp_exit73.json)</option>
      </select>
    </div>
    <div class="row">
      <div class="field">
        <label for="line">Line color</label>
        <select id="line" class="control"><option value="auto">Auto-detect</option><option value="black">Black (mats)</option><option value="white">White (asphalt)</option></select>
      </div>
      <div class="field">
        <label for="duration">Duration (s)</label>
        <input type="number" id="duration" class="control" min="1" step="1" placeholder="60">
      </div>
    </div>
    <div class="field">
      <label for="tag">Run name <span style="color:var(--muted);font-weight:600">(optional)</span></label>
      <input type="text" id="tag" class="control" placeholder="e.g. pink-v2" maxlength="40">
      <div class="hint">Added to the recording's folder name.</div>
    </div>

    <div class="toggles">
      <label class="switch"><input type="checkbox" id="record"><span class="track"></span>
        <span class="text"><b>Record</b><small>Save the camera video, the overlay video and a CSV log</small></span></label>
      <label class="switch" data-for="live"><input type="checkbox" id="dryrun"><span class="track"></span>
        <span class="text"><b>Dry run</b><small>Camera and vision only &mdash; the car never moves</small></span></label>
      <label class="switch" data-for="live sim"><input type="checkbox" id="window"><span class="track"></span>
        <span class="text"><b>Also open a video window</b><small id="windowhint">The camera is shown on this page; a window also takes Esc / Q / Space</small></span></label>
      <label class="switch" data-for="sim"><input type="checkbox" id="manual"><span class="track"></span>
        <span class="text"><b>Manual keyboard driving</b><small>Steer yourself with WASD or the arrow keys</small></span></label>
      <label class="switch" data-for="video"><input type="checkbox" id="overlay"><span class="track"></span>
        <span class="text"><b>Also open the overlay window</b><small>The replay already plays on this page</small></span></label>
    </div>

    <div class="formerror" id="formerror" hidden><svg class="i" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7.5v5M12 16.2v.3"/></svg><span id="formerrortext"></span></div>
    <div class="actions">
      <button class="btn start" id="start"><svg class="i" viewBox="0 0 24 24"><path d="M7 4.5v15l12.5-7.5z" fill="currentColor" stroke="none"/></svg><span id="startlabel">Start</span></button>
      <button class="btn stop" id="stop" disabled><svg class="i" viewBox="0 0 24 24"><rect x="5.5" y="5.5" width="13" height="13" rx="2" fill="currentColor" stroke="none"/></svg>EMERGENCY STOP</button>
    </div>
    <details class="cli" id="cli">
      <summary><svg class="i" viewBox="0 0 24 24"><path d="M4.5 17l5.5-5-5.5-5M12.5 18.5h7"/></svg>Show CLI command
        <svg class="i chev" viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg></summary>
      <div id="preview" class="preview"></div>
    </details>
    <div class="note" data-for="live"><svg class="i" viewBox="0 0 24 24"><path d="M12 3.5 2.5 20h19z"/><path d="M12 10v4.5M12 17.3v.2"/></svg>
      <div>Live Race drives the real car over its Wi-Fi. Keep <b>EMERGENCY STOP</b> within reach &mdash; or press <kbd>Esc</kbd> on this page,
      or <kbd>Esc</kbd> / <kbd>Q</kbd> / <kbd>Space</kbd> in the video window if one is open.</div></div>
  </section>

  <section class="right">
    <div class="card">
      <div class="card-title">
        <div class="viewtabs" role="tablist" aria-label="Live View or Console">
          <button id="tabview" class="on" role="tab" aria-selected="true"><svg class="i" viewBox="0 0 24 24"><rect x="2.5" y="6" width="13.5" height="12" rx="2"/><path d="M16 10.5l5.5-3v9l-5.5-3z"/></svg>Live View</button>
          <button id="tablog" role="tab" aria-selected="false"><svg class="i" viewBox="0 0 24 24"><path d="M4.5 17l5.5-5-5.5-5M12.5 18.5h7"/></svg>Console<span class="alert" id="logalert" hidden></span></button>
        </div>
        <span class="badge" id="badge" role="status"><span class="dot"></span><span id="badgetext">Idle</span></span>
        <span class="sp"></span><span class="meta" id="runmeta"></span>
        <button class="ghost" id="clear" hidden><svg class="i" viewBox="0 0 24 24"><path d="M4 7h16M9.5 7V4.5h5V7M6.5 7l1 12.5h9l1-12.5"/></svg>Clear</button>
      </div>
      <div class="view" id="view">
        <img id="viewimg" alt="The car's camera with the vision and planner overlay" hidden>
        <div class="ph" id="ph">
          <svg class="i cam" viewBox="0 0 24 24"><rect x="2.5" y="6" width="13.5" height="12" rx="2"/><path d="M16 10.5l5.5-3v9l-5.5-3z"/></svg>
          <h3 id="phtitle"></h3><p id="phsub">Quick start</p><ol class="steps" id="quicksteps"></ol>
        </div>
        <div class="corner" id="corner" hidden></div>
        <div class="exitnote" id="exitnote" hidden><span id="exittext"></span><button class="ghost" id="showlog">Open Console</button></div>
      </div>
      <pre class="console" id="console" hidden></pre>
    </div>
    <div class="card">
      <div class="card-title"><h2>Recordings</h2><span class="meta" id="recmeta"></span><span class="sp"></span>
        <button class="ghost" id="openroot"><svg class="i" viewBox="0 0 24 24"><path d="M3 7.5A2 2 0 0 1 5 5.5h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>Open recordings folder</button></div>
      <div id="recs" class="empty">Loading&hellip;</div>
    </div>
  </section>
</main>
<script>
const TOKEN = __TOKEN__;
const $ = id => document.getElementById(id);
const FOLDER = '<svg class="i" viewBox="0 0 24 24"><path d="M3 7.5A2 2 0 0 1 5 5.5h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/></svg>';
const DEFAULTS = {          // the camera is shown on the page: a separate window is opt-in
  live:  {line:"black", duration:"60", record:true,  throttle:"0x95", config:"", dryrun:false, window:false},
  sim:   {line:"auto",  duration:"60", record:false, manual:false, window:false},
  video: {line:"auto",  duration:"",   record:false, overlay:false},
};
const WAITING = {live: "Connecting to the car's camera\u2026", sim: "Starting the simulator\u2026", video: "Opening the video\u2026"};
const IDLE_TITLE = {live: "Press Start Live Race to view the car's camera", sim: "Press Run Simulator to watch the car's camera",
                    video: "Press Play Video to replay it here"};
const BADGE = {live: ["Live", "live"], dry: ["Dry run", "dry"], sim: ["Simulator", "sim"], video: ["Replay", "video"]};
const QUICK = {
  live: ["Get ready for a live race", [
    ["Connect to the car's Wi-Fi", "Join the car's network on this computer."],
    ["Place the car on the mat", "Point it along the lane, wheels inside the lines."],
    ["Click Start Live Race", "Try a Dry run first to check the camera and the lane line."]]],
  sim: ["Try the simulator", [
    ["Pick a track", "Primary, or Unseen to test on a layout the car has never seen."],
    ["Choose how to drive", "Autonomous by default, or switch on Manual keyboard driving."],
    ["Click Run Simulator", "The car's camera with the overlay appears here."]]],
  video: ["Replay a recorded drive", [
    ["Pick a video", "A starter clip, or the camera video of an earlier run."],
    ["Choose how long", "Leave Duration empty to play the whole video."],
    ["Click Play Video", "It plays here with the detected lane line and the wheel / speed."]]],
};
let mode = "live", next = 0, state = "idle", lastState = "", startedAt = null, runTotal = null, previewOk = false;
let tab = "view", view = {}, streaming = false, exitCode = null;

async function api(path, body) {
  const opt = {headers: {"X-Launcher-Token": TOKEN}};
  if (body !== undefined) { opt.method = "POST"; opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(path, opt);
  let data = {}; try { data = await r.json(); } catch (e) {}
  if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
  return data;
}

function options() {
  const t = $("throttle").value;
  return {mode, track: $("track").value, video: $("video").value,
          max_throttle: t === "custom" ? $("throttlecustom").value : t,
          config: $("config").value, line_color: $("line").value, duration: $("duration").value, tag: $("tag").value,
          record: $("record").checked, dry_run: $("dryrun").checked, headless: !$("window").checked,
          manual: $("manual").checked, show_overlay: $("overlay").checked};
}

function startLabel() {
  if (mode === "live") return $("dryrun").checked ? "Start Dry Run" : "Start Live Race";
  return mode === "sim" ? "Run Simulator" : "Play Video";
}

function setMode(m) {
  mode = m;
  document.querySelectorAll("#modes button").forEach(b => {
    b.classList.toggle("on", b.dataset.mode === m); b.setAttribute("aria-selected", b.dataset.mode === m);
  });
  document.querySelectorAll("[data-for]").forEach(el => el.hidden = !el.dataset.for.split(" ").includes(m));
  const d = DEFAULTS[m];
  $("line").value = d.line; $("duration").value = d.duration; $("record").checked = d.record;
  if ("throttle" in d) { $("throttle").value = d.throttle; $("throttlecustom").hidden = true; }
  if ("config" in d) $("config").value = d.config;
  if ("dryrun" in d) $("dryrun").checked = d.dryrun;
  windowBefore = null;                            // each mode starts from its own defaults
  if ("window" in d) $("window").checked = d.window;
  if ("manual" in d) $("manual").checked = d.manual;
  manualNeedsWindow();
  if ("overlay" in d) $("overlay").checked = d.overlay;
  $("duration").placeholder = m === "video" ? "Whole video" : "60";
  const [, steps] = QUICK[m];
  $("quicksteps").replaceChildren(...steps.map(([head, text], i) => {
    const li = document.createElement("li");
    li.innerHTML = '<span class="n"></span><div><b></b><span></span></div>';
    li.querySelector(".n").textContent = i + 1; li.querySelector("b").textContent = head;
    li.querySelector("div span").textContent = text;
    return li;
  }));
  preview();
}

let previewTimer = null;
function preview() {
  render();
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    try {
      const d = await api("/api/preview", options());
      $("preview").textContent = d.command; $("preview").classList.remove("bad"); previewOk = true;
      $("formerror").hidden = true;
    } catch (e) {
      $("preview").textContent = e.message; $("preview").classList.add("bad"); previewOk = false;
      $("formerrortext").textContent = e.message.charAt(0).toUpperCase() + e.message.slice(1); $("formerror").hidden = false;
    }
    render();
  }, 120);
}

function clock(s) {
  s = Math.max(0, Math.floor(s));
  return s < 600 ? s + "s" : Math.floor(s / 60) + "m " + String(s % 60).padStart(2, "0") + "s";
}

function render() {
  $("pill").className = "pill " + state;
  let text = {idle: "Idle", running: "Running", stopping: "Stopping\u2026"}[state] || state;
  if (state === "running" && startedAt) {
    text += " \u00b7 " + clock(Date.now() / 1000 - startedAt) + (runTotal ? " / " + clock(runTotal) : "");
  }
  $("pilltext").textContent = text;
  $("startlabel").textContent = startLabel();
  $("start").classList.toggle("live", mode === "live" && !$("dryrun").checked);
  $("start").disabled = state !== "idle" || !previewOk;
  $("stop").disabled = state === "idle";
  renderView();
}

// manual driving reads the keys in the simulator's own window: that window stays on
let windowBefore = null;
function manualNeedsWindow() {
  const manual = mode === "sim" && $("manual").checked;
  if (manual && windowBefore === null) { windowBefore = $("window").checked; $("window").checked = true; }
  if (!manual && windowBefore !== null) { $("window").checked = windowBefore; windowBefore = null; }
  $("window").disabled = manual;
  $("windowhint").textContent = manual ? "Needed for manual driving: the window reads the keys"
    : "The camera is shown on this page; a window also takes Esc / Q / Space";
}

function showTab(t) {
  tab = t;
  for (const [id, name] of [["tabview", "view"], ["tablog", "log"]]) {
    $(id).classList.toggle("on", t === name); $(id).setAttribute("aria-selected", t === name);
  }
  $("view").hidden = t !== "view"; $("console").hidden = t !== "log"; $("clear").hidden = t !== "log";
  if (t === "log") { $("logalert").hidden = true; $("console").scrollTop = $("console").scrollHeight; }
}

function pictureUrl(kind) {
  return "/api/" + kind + "?token=" + encodeURIComponent(TOKEN) + "&n=" + Date.now();
}

function renderView() {
  const running = state !== "idle", run = view.mode || mode;
  const [label, kind] = !running ? ["Idle", ""] : BADGE[run === "live" && view.dry_run ? "dry" : run];
  let text = state === "stopping" ? "Stopping\u2026" : label;
  if (running && view.live && view.fps) text += " \u00b7 " + Math.round(view.fps) + " fps";
  if (running && view.live && view.detection != null) text += " \u00b7 lane " + view.detection + "%";
  $("badge").className = "badge " + kind + (running && view.live ? " on" : "");
  $("badgetext").textContent = text;
  const img = $("viewimg"), has = !!view.has_frame;
  if (running && has && !streaming) { img.src = pictureUrl("stream"); streaming = true; img.classList.remove("last"); }
  img.hidden = !has;
  $("ph").hidden = has;
  $("phtitle").textContent = running ? WAITING[run] : IDLE_TITLE[mode];
  $("phsub").hidden = $("quicksteps").hidden = running;
  $("corner").hidden = running || !has;
  $("corner").textContent = "Last frame \u00b7 " + ({live: "live run", sim: "simulator", video: "replay"}[run] || "run");
  $("exitnote").hidden = running || !exitCode;
  $("exittext").textContent = "main.py exited with code " + exitCode + ".";
}

function addLines(lines) {
  if (!lines.length) return;
  const box = $("console");
  const atBottom = box.hidden || box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  for (const line of lines) {
    const div = document.createElement("div");
    if (line.startsWith("[launcher]") || line.startsWith("$ ")) div.className = "sys";
    else if (/Traceback|Error|error:|WARNING/.test(line)) { div.className = "err"; if (tab !== "log") $("logalert").hidden = false; }
    div.textContent = line;
    box.appendChild(div);
  }
  while (box.childNodes.length > 3000) box.removeChild(box.firstChild);
  render();
  if (atBottom) box.scrollTop = box.scrollHeight;
}

async function poll() {
  try {
    const s = await api("/api/status?since=" + next);
    next = s.next; state = s.state; startedAt = s.state === "idle" ? null : s.started; view = s.view || {};
    exitCode = s.state === "idle" ? s.exit_code : null;
    if (state === "idle" && streaming) {          // the run is over: keep its last frame, still
      streaming = false;
      if (view.has_frame) { $("viewimg").src = pictureUrl("frame"); $("viewimg").classList.add("last"); }
    }
    if (exitCode && tab !== "log") $("logalert").hidden = false;
    addLines(s.lines);
    $("runmeta").textContent = s.state !== "idle" ? "pid " + s.pid
      : (s.exit_code !== null ? "last run exited with code " + s.exit_code : "");
    if (lastState && lastState !== "idle" && state === "idle") { runTotal = null; loadRecordings(); }
    lastState = state; render();
  } catch (e) { $("runmeta").textContent = "launcher not reachable: " + e.message; }
  setTimeout(poll, state === "idle" ? 1000 : 300);
}

async function start() {
  const o = options();
  if (o.mode === "live" && !o.dry_run &&
      !confirm("Start a LIVE race? The real car will drive (max throttle " + (o.max_throttle || "default") + ").\n\nConfig: " +
               $("config").selectedOptions[0].textContent)) return;
  try {
    await api("/api/start", o);
    state = "running"; startedAt = Date.now() / 1000; exitCode = null; streaming = false;
    view = {mode: o.mode, dry_run: o.mode === "live" && o.dry_run};     // until the next status: no old frame
    runTotal = o.duration ? Number(o.duration) : (o.mode === "video" ? null : 60);
    render();
  } catch (e) { alert("Could not start: " + e.message); }
}

async function emergencyStop() {
  if (state === "idle") return;
  try { await api("/api/stop", {}); state = "stopping"; render(); }
  catch (e) { alert("Stop failed: " + e.message); }
}

function runTags(name) {
  const tags = [], low = name.toLowerCase();
  if (/(^|_)live_dryrun(_|$)/.test(low)) tags.push(["Dry run", "dry"]);
  else if (/(^|_)live(_|$)/.test(low)) tags.push(["Live", "live"]);
  const sim = low.match(/(^|_)sim_([a-z0-9-]+)/);
  if (sim) tags.push(["Sim", "sim"], [sim[2], "label"]);
  if (/(^|_)video(_|$)/.test(low)) tags.push(["Video", "video"]);
  const cap = name.match(/_(0x[0-9a-fA-F]{2})(_\d+)?$/);
  if (cap) tags.push([cap[1], "cap"]);
  return tags;
}

async function loadRecordings() {
  try {
    const d = await api("/api/recordings");
    $("recmeta").textContent = d.exists ? d.runs.length + " recent" : "";
    $("openroot").disabled = !d.exists;
    const box = $("recs");
    if (!d.runs.length) {
      box.className = "empty";
      box.textContent = d.exists ? "No runs recorded yet." : "Recorded runs will appear here.";
      return;
    }
    box.className = "recs";
    box.replaceChildren(...d.runs.map(r => {
      const row = document.createElement("div"); row.className = "rec";
      const left = document.createElement("div");
      const name = document.createElement("div"); name.className = "name"; name.textContent = r.name;
      const info = document.createElement("div"); info.className = "info";
      for (const [text, kind] of runTags(r.name)) {
        const t = document.createElement("span"); t.className = "tag " + kind; t.textContent = text; info.appendChild(t);
      }
      const meta = document.createElement("span");
      meta.textContent = r.modified + " \u00b7 " + r.files.length + " files \u00b7 " + r.size_mb + " MB";
      info.appendChild(meta);
      left.append(name, info);
      const b = document.createElement("button"); b.className = "ghost"; b.innerHTML = FOLDER + "Open Folder";
      b.onclick = () => api("/api/open", {name: r.name}).catch(e => alert(e.message));
      row.append(left, b);
      return row;
    }));
  } catch (e) { $("recs").className = "empty"; $("recs").textContent = "Could not list recordings: " + e.message; }
}

async function loadVideos() {
  try {
    const d = await api("/api/videos");
    for (const v of d.videos) { const o = document.createElement("option"); o.value = o.textContent = v; $("videopick").appendChild(o); }
    if (!$("video").value && d.videos.length) { $("video").value = d.videos[0]; $("videopick").value = d.videos[0]; }
  } catch (e) {}
}

document.querySelectorAll("#modes button").forEach(b => b.onclick = () => setMode(b.dataset.mode));
$("throttle").onchange = () => { $("throttlecustom").hidden = $("throttle").value !== "custom"; preview(); };
$("videopick").onchange = () => { if ($("videopick").value) { $("video").value = $("videopick").value; preview(); } };
document.querySelectorAll("input, select").forEach(el => { el.addEventListener("input", preview); el.addEventListener("change", preview); });
$("start").onclick = start;
$("stop").onclick = emergencyStop;
$("clear").onclick = () => { $("console").replaceChildren(); render(); };
$("tabview").onclick = () => showTab("view");
$("tablog").onclick = () => showTab("log");
$("showlog").onclick = () => showTab("log");
$("manual").addEventListener("change", manualNeedsWindow);
$("openroot").onclick = () => api("/api/open", {name: ""}).catch(e => alert(e.message));
document.addEventListener("keydown", e => { if (e.key === "Escape") emergencyStop(); });
setMode("live"); showTab("view"); loadVideos().then(preview); loadRecordings(); poll();
setInterval(render, 1000);
setInterval(loadRecordings, 15000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
