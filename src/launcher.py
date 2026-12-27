"""Local browser launcher: run the project without typing terminal commands.

    python src/launcher.py              # opens http://127.0.0.1:8765 in the default browser
    python src/launcher.py --no-browser --port 9000

Standard library only.  The page builds a ``src/main.py`` command from its controls, shows it,
runs it (one run at a time) and streams its output.  EMERGENCY STOP sends the same interrupt as
Ctrl+C, so ``main.py`` stops the car, disconnects and flushes its recordings; only if it has not
exited after ``stop_timeout_s`` is it terminated.  The server listens on 127.0.0.1 only and every
API call needs the page's per-session token, so other web pages cannot start a run.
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
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")
TAG_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
MAX_DURATION_S = 3600.0
IS_WINDOWS = os.name == "nt"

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

    Options: mode (live | sim | video), track, video, max_throttle, line_color, duration, tag,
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
    if opts.get("headless") and mode in ("sim", "live"):
        args.append("--headless")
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

    def start(self, argv: List[str], shown: str = "") -> None:
        with self._lock:
            if self.proc is not None:
                raise RuntimeError("a run is already in progress: stop it first")
            spawn = list(argv)
            kw = dict(cwd=str(self.cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                      text=True, encoding="utf-8", errors="replace", bufsize=1,
                      env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"))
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
        self.opener = opener
        self.runner = Runner(self.root, stop_timeout_s)
        self.token = secrets.token_urlsafe(16)
        allow_interrupts()


    def command(self, opts: Dict) -> List[str]:
        return [self.python, "-u", self.script] + build_args(opts, self.root)

    def preview(self, opts: Dict) -> str:
        return show_command(self.command(opts), self.root)

    def start(self, opts: Dict) -> str:
        argv = self.command(opts)
        shown = show_command(argv, self.root)
        self.runner.start(argv, shown)
        return shown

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
    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data: Dict) -> None:
        self._send(code, json.dumps(data).encode("utf-8"), "application/json")

    def _host_ok(self) -> bool:
        """Only our own address (blocks DNS rebinding); the port is whatever we bound."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ("127.0.0.1", "localhost")

    def _api_ok(self) -> bool:
        if not self._host_ok():
            self._json(403, {"error": "forbidden host"})
            return False
        if not secrets.compare_digest(self.headers.get("X-Launcher-Token", ""), self.launcher.token):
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
        if not url.path.startswith("/api/"):
            return self._json(404, {"error": "not found"})
        if not self._api_ok():
            return
        L = self.launcher
        if url.path == "/api/status":
            try:
                since = int(parse_qs(url.query).get("since", ["0"])[0])
            except ValueError:
                since = 0
            return self._json(200, L.runner.status(since))
        if url.path == "/api/recordings":
            return self._json(200, {"folder": str(L.recordings), "exists": L.recordings.is_dir(),
                                    "runs": L.list_recordings()})
        if url.path == "/api/videos":
            return self._json(200, {"videos": L.list_videos()})
        return self._json(404, {"error": "not found"})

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
        launcher.runner.shutdown()
        server.server_close()
    return 0


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Amazing Race Launcher</title>
<style>
  :root { --ink:#111827; --muted:#6b7280; --line:#e5e7eb; --bg:#f6f7f9; --card:#fff; --accent:#2563eb;
          --green:#059669; --amber:#d97706; --red:#dc2626; }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; color:var(--ink); background:var(--bg); }
  header { display:flex; align-items:center; gap:16px; padding:18px 28px; background:var(--card); border-bottom:1px solid var(--line); }
  header h1 { margin:0; font-size:20px; font-weight:800; letter-spacing:-.01em; }
  header .sub { color:var(--muted); font-size:13px; }
  .pill { margin-left:auto; display:inline-flex; align-items:center; gap:8px; padding:6px 14px; border-radius:999px;
          font-weight:700; font-size:14px; background:#f3f4f6; color:#374151; }
  .pill .dot { width:10px; height:10px; border-radius:50%; background:#9ca3af; }
  .pill.running { background:#ecfdf5; color:var(--green); } .pill.running .dot { background:var(--green); animation:pulse 1.2s infinite; }
  .pill.stopping { background:#fffbeb; color:var(--amber); } .pill.stopping .dot { background:var(--amber); }
  @keyframes pulse { 50% { opacity:.3; } }
  main { display:grid; grid-template-columns: minmax(340px, 440px) 1fr; gap:20px; padding:20px 28px; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px; }
  .card h2 { margin:0 0 14px; font-size:15px; font-weight:800; text-transform:uppercase; letter-spacing:.04em; color:#374151; }
  .modes { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; background:#f3f4f6; padding:5px; border-radius:12px; margin-bottom:18px; }
  .modes button { border:0; background:transparent; padding:10px 6px; border-radius:9px; font:inherit; font-weight:700; color:#4b5563; cursor:pointer; }
  .modes button.on { background:var(--card); color:var(--ink); box-shadow:0 1px 3px rgba(0,0,0,.12); }
  .field { margin-bottom:14px; }
  .field > label { display:block; font-weight:700; font-size:13px; margin-bottom:6px; }
  .field .hint { color:var(--muted); font-size:12px; margin-top:4px; }
  input[type=text], input[type=number], select { width:100%; padding:9px 11px; border:1px solid #d1d5db; border-radius:9px; font:inherit; background:#fff; }
  input:focus, select:focus { outline:2px solid #bfdbfe; border-color:var(--accent); }
  .row { display:flex; gap:10px; } .row > * { flex:1; }
  .checks label { display:flex; align-items:center; gap:8px; font-weight:600; margin:6px 0; cursor:pointer; }
  .preview { font:13px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; background:#f8fafc; border:1px solid var(--line);
             border-radius:9px; padding:10px 12px; word-break:normal; overflow-wrap:anywhere; min-height:44px; }
  .preview.bad { color:var(--red); background:#fef2f2; border-color:#fecaca; font-family:inherit; }
  .actions { display:flex; gap:10px; margin-top:16px; }
  .btn { border:0; border-radius:11px; padding:13px 16px; font:inherit; font-weight:800; cursor:pointer; }
  .btn:disabled { opacity:.45; cursor:not-allowed; }
  .start { flex:1; background:var(--accent); color:#fff; }
  .stop { flex:1.3; background:var(--red); color:#fff; font-size:16px; letter-spacing:.03em; box-shadow:0 4px 14px rgba(220,38,38,.35); }
  .stop:not(:disabled):hover { background:#b91c1c; }
  .warn { margin-top:12px; padding:10px 12px; border-radius:9px; background:#fffbeb; border:1px solid #fde68a; font-size:13px; }
  .right { display:flex; flex-direction:column; gap:20px; min-width:0; }
  .console { height:360px; overflow:auto; margin:0; padding:12px 14px; border-radius:10px; background:#f8fafc; border:1px solid var(--line);
             font:12.5px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; white-space:pre-wrap; word-break:break-word; }
  .console .sys { color:var(--accent); font-weight:700; }
  .bar { display:flex; align-items:center; gap:10px; margin-bottom:10px; } .bar h2 { margin:0; }
  .bar .meta { color:var(--muted); font-size:13px; } .bar .sp { flex:1; }
  .small { border:1px solid #d1d5db; background:#fff; border-radius:8px; padding:6px 11px; font:inherit; font-size:13px; font-weight:700; cursor:pointer; }
  table { width:100%; border-collapse:collapse; font-size:13.5px; }
  td { padding:8px 6px; border-top:1px solid var(--line); vertical-align:middle; }
  td.name { font-weight:700; word-break:break-all; } td.dim { color:var(--muted); white-space:nowrap; }
  .empty { color:var(--muted); font-size:14px; }
  [hidden] { display:none !important; }
</style>
</head>
<body>
<header>
  <div><h1>The Amazing Race &mdash; Launcher</h1><div class="sub">Builds and runs <code>src/main.py</code> on this computer</div></div>
  <div id="pill" class="pill"><span class="dot"></span><span id="pilltext">Idle</span></div>
</header>
<main>
  <section class="card">
    <div class="modes" id="modes">
      <button data-mode="live">Live Race</button>
      <button data-mode="sim">Simulator</button>
      <button data-mode="video">Video Replay</button>
    </div>

    <div class="field" data-for="sim">
      <label for="track">Track</label>
      <select id="track"><option value="primary">primary</option><option value="unseen">unseen (generalization)</option></select>
    </div>
    <div class="field" data-for="video">
      <label for="video">Video file</label>
      <input type="text" id="video" placeholder="starter/video/....mp4 or a full path">
      <select id="videopick" style="margin-top:6px"><option value="">Pick a local video&hellip;</option></select>
    </div>
    <div class="field" data-for="live">
      <label for="throttle">Max throttle (<code>--max-throttle</code>)</label>
      <select id="throttle">
        <option value="0x95">0x95 (Verified Race &mdash; 77%)</option>
        <option value="0x93">0x93 (Slow / Safe &mdash; 68%)</option>
        <option value="0x96">0x96 (Fast &mdash; 82%)</option>
        <option value="custom">Custom&hellip;</option>
      </select>
      <input type="text" id="throttlecustom" placeholder="e.g. 0x94 (0x84 to 0x9A)" style="margin-top:6px" hidden>
    </div>
    <div class="row">
      <div class="field">
        <label for="line">Line color</label>
        <select id="line"><option value="auto">auto (detect)</option><option value="black">black (mats)</option><option value="white">white (asphalt)</option></select>
      </div>
      <div class="field">
        <label for="duration">Duration (s)</label>
        <input type="number" id="duration" min="1" step="1" placeholder="whole video">
      </div>
    </div>
    <div class="field">
      <label for="tag">Tag (optional, names the recording folder)</label>
      <input type="text" id="tag" placeholder="e.g. pink-v2" maxlength="40">
    </div>
    <div class="field checks">
      <label><input type="checkbox" id="record"> Record (original video, overlay video, CSV)</label>
      <label data-for="live"><input type="checkbox" id="dryrun"> Dry run (video and vision only, no commands to the car)</label>
      <label data-for="live sim"><input type="checkbox" id="window" checked> Show the video window</label>
      <label data-for="sim"><input type="checkbox" id="manual"> Manual keyboard driving (WASD / arrows)</label>
      <label data-for="video"><input type="checkbox" id="overlay" checked> Show the overlay window</label>
    </div>

    <div class="field">
      <label>Command preview</label>
      <div id="preview" class="preview"></div>
    </div>
    <div class="actions">
      <button class="btn start" id="start">&#9654; Start</button>
      <button class="btn stop" id="stop" disabled>&#9632; EMERGENCY STOP</button>
    </div>
    <div class="warn" data-for="live" id="livewarn">Live Race drives the real car over its WiFi. Put it on the mat and keep the
      stop button (or <b>Esc</b> on this page, or ESC / q / SPACE in the video window) ready.</div>
  </section>

  <section class="right">
    <div class="card">
      <div class="bar"><h2>Console</h2><span class="meta" id="runmeta"></span><span class="sp"></span>
        <button class="small" id="clear">Clear</button></div>
      <pre class="console" id="console"></pre>
    </div>
    <div class="card">
      <div class="bar"><h2>Recordings</h2><span class="meta" id="recmeta"></span><span class="sp"></span>
        <button class="small" id="openroot">Open recordings folder</button></div>
      <div id="recs" class="empty">Loading&hellip;</div>
    </div>
  </section>
</main>
<script>
const TOKEN = __TOKEN__;
const $ = id => document.getElementById(id);
const DEFAULTS = {
  live:  {line:"black", duration:"60", record:true,  throttle:"0x95", dryrun:false, window:true},
  sim:   {line:"auto",  duration:"60", record:false, manual:false, window:true},
  video: {line:"auto",  duration:"",   record:false, overlay:true},
};
let mode = "live", next = 0, state = "idle", lastState = "";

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
          line_color: $("line").value, duration: $("duration").value, tag: $("tag").value,
          record: $("record").checked, dry_run: $("dryrun").checked, headless: !$("window").checked,
          manual: $("manual").checked, show_overlay: $("overlay").checked};
}

function setMode(m) {
  mode = m;
  document.querySelectorAll("#modes button").forEach(b => b.classList.toggle("on", b.dataset.mode === m));
  document.querySelectorAll("[data-for]").forEach(el => el.hidden = !el.dataset.for.split(" ").includes(m));
  const d = DEFAULTS[m];
  $("line").value = d.line; $("duration").value = d.duration; $("record").checked = d.record;
  if ("throttle" in d) { $("throttle").value = d.throttle; $("throttlecustom").hidden = true; }
  if ("dryrun" in d) $("dryrun").checked = d.dryrun;
  if ("window" in d) $("window").checked = d.window;
  if ("manual" in d) $("manual").checked = d.manual;
  if ("overlay" in d) $("overlay").checked = d.overlay;
  $("duration").placeholder = m === "video" ? "whole video" : "60";
  preview();
}

let previewTimer = null, previewOk = false;
function preview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    try {
      const d = await api("/api/preview", options());
      $("preview").textContent = d.command; $("preview").classList.remove("bad"); previewOk = true;
    } catch (e) {
      $("preview").textContent = e.message; $("preview").classList.add("bad"); previewOk = false;
    }
    render();
  }, 120);
}

function render() {
  const pill = $("pill");
  pill.className = "pill " + state;
  $("pilltext").textContent = {idle:"Idle", running:"Running", stopping:"Stopping"}[state] || state;
  $("start").disabled = state !== "idle" || !previewOk;
  $("stop").disabled = state === "idle";
}

function addLines(lines) {
  const box = $("console");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  for (const line of lines) {
    const div = document.createElement("div");
    if (line.startsWith("[launcher]") || line.startsWith("$ ")) div.className = "sys";
    div.textContent = line;
    box.appendChild(div);
  }
  while (box.childNodes.length > 3000) box.removeChild(box.firstChild);
  if (atBottom) box.scrollTop = box.scrollHeight;
}

async function poll() {
  try {
    const s = await api("/api/status?since=" + next);
    next = s.next; state = s.state; addLines(s.lines);
    $("runmeta").textContent = s.state !== "idle" ? "pid " + s.pid
      : (s.exit_code !== null ? "last run exited with code " + s.exit_code : "");
    if (lastState && lastState !== "idle" && state === "idle") loadRecordings();
    lastState = state; render();
  } catch (e) { $("runmeta").textContent = "launcher not reachable: " + e.message; }
  setTimeout(poll, state === "idle" ? 1000 : 300);
}

async function start() {
  const o = options();
  if (o.mode === "live" && !o.dry_run &&
      !confirm("Start a LIVE race? The real car will drive (max throttle " + (o.max_throttle || "default") + ").")) return;
  try { await api("/api/start", o); state = "running"; render(); }
  catch (e) { alert("Could not start: " + e.message); }
}

async function emergencyStop() {
  if (state === "idle") return;
  try { await api("/api/stop", {}); state = "stopping"; render(); }
  catch (e) { alert("Stop failed: " + e.message); }
}

async function loadRecordings() {
  try {
    const d = await api("/api/recordings");
    $("recmeta").textContent = d.exists ? d.runs.length + " recent" : "no recordings folder yet";
    $("openroot").disabled = !d.exists;
    const box = $("recs");
    if (!d.runs.length) { box.className = "empty"; box.textContent = d.exists ? "No runs recorded yet." : "Runs appear here after a recorded run."; return; }
    box.className = "";
    const table = document.createElement("table");
    for (const r of d.runs) {
      const tr = table.insertRow();
      const name = tr.insertCell(); name.className = "name"; name.textContent = r.name;
      const when = tr.insertCell(); when.className = "dim"; when.textContent = r.modified;
      const size = tr.insertCell(); size.className = "dim"; size.textContent = r.files.length + " files, " + r.size_mb + " MB";
      const act = tr.insertCell(); const b = document.createElement("button"); b.className = "small"; b.textContent = "Open Folder";
      b.onclick = () => api("/api/open", {name: r.name}).catch(e => alert(e.message)); act.appendChild(b);
    }
    box.replaceChildren(table);
  } catch (e) { $("recs").textContent = "Could not list recordings: " + e.message; }
}

async function loadVideos() {
  try {
    const d = await api("/api/videos");
    for (const v of d.videos) { const o = document.createElement("option"); o.value = o.textContent = v; $("videopick").appendChild(o); }
    if (!$("video").value && d.videos.length) $("video").value = d.videos[0];
  } catch (e) {}
}

document.querySelectorAll("#modes button").forEach(b => b.onclick = () => setMode(b.dataset.mode));
$("throttle").onchange = () => { $("throttlecustom").hidden = $("throttle").value !== "custom"; preview(); };
$("videopick").onchange = () => { if ($("videopick").value) { $("video").value = $("videopick").value; preview(); } };
document.querySelectorAll("input, select").forEach(el => { el.addEventListener("input", preview); el.addEventListener("change", preview); });
$("start").onclick = start;
$("stop").onclick = emergencyStop;
$("clear").onclick = () => $("console").replaceChildren();
$("openroot").onclick = () => api("/api/open", {name: ""}).catch(e => alert(e.message));
document.addEventListener("keydown", e => { if (e.key === "Escape") emergencyStop(); });
setMode("live"); loadVideos().then(preview); loadRecordings(); poll();
setInterval(loadRecordings, 15000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    sys.exit(main())
