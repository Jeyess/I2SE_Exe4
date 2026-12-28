"""The Amazing Race -- command-line entry point.

    # 1) Simulator race (autonomous), 60 s, recorded
    python src/main.py --mode sim --track primary --duration 60 --record

    # 2) Real FPV video overlay (Hardware Gate 1)
    python src/main.py --mode video --input starter/video/20260629103348.mp4 --record --show-overlay

    # 3) Live physical RC car (WiFi RTSP + UDP), or a local webcam with --camera 0
    python src/main.py --mode live --dry-run --record                # never drives the car
    python src/main.py --mode live --max-throttle 0x8E --record      # gentle first laps

Kill switch (any mode): ESC, q or SPACE -> speed 0, wheel 50, disconnect, flush recordings.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.config import CarConfig, Config, load_config  # noqa: E402
from src.controller import (STOP_SPEED, STOP_WHEEL, AutonomousController,  # noqa: E402
                            RealCarInterface, SimCarInterface)
from src.overlay import render_overlay  # noqa: E402
from src.recorder import RaceRecorder, run_tag, safe_label  # noqa: E402
from src.stream import FrameStream, Pacer  # noqa: E402
from src.vision import LaneDetector  # noqa: E402

KILL_KEYS = (27, ord("q"), ord(" "))


class Pipeline:
    """vision -> control -> overlay for one frame, with timing statistics."""

    def __init__(self, cfg: Config, banner: str = ""):
        self.cfg = cfg
        self.banner = banner
        self.detector = LaneDetector(cfg.vision, cfg.camera)
        self.controller = AutonomousController(cfg.controller, cfg.vehicle, cfg.planner)
        self.proc_times: List[float] = []
        self.valid_frames = 0
        self.frames = 0

    def process(self, frame: Optional[np.ndarray], dt: float, extra_lines=(), minimap=None,
                override=None):
        t0 = time.perf_counter()
        est = self.detector.detect(frame)
        wheel, speed = self.controller.update(est, dt)
        if override is not None:          # manual keyboard mode in the simulator
            wheel, speed = override
        overlay = None
        if frame is not None:
            overlay = render_overlay(frame, est, wheel, speed, self.cfg.overlay,
                                     extra_lines=extra_lines, minimap=minimap, banner=self.banner)
        self.proc_times.append(time.perf_counter() - t0)
        self.frames += 1
        self.valid_frames += int(est.valid)
        return est, wheel, speed, overlay

    def summary(self) -> str:
        if not self.proc_times:
            return "no frames processed"
        ms = 1000.0 * np.asarray(self.proc_times)
        return (f"frames={self.frames}  detection={100.0 * self.valid_frames / self.frames:.1f}%  "
                f"processing mean={ms.mean():.1f} ms  p95={np.percentile(ms, 95):.1f} ms  "
                f"(~{1000.0 / max(ms.mean(), 1e-6):.0f} FPS)")


# =============================================================================
# Mode: simulator
# =============================================================================
def run_sim(args, cfg: Config) -> int:
    car = SimCarInterface(args.track, cfg, track_image=args.track_image)
    sim = car.sim
    dt = 1.0 / car.fps
    pipe = Pipeline(cfg)
    duration = args.duration if args.duration else cfg.sim.race_duration_s
    show = not args.headless
    screen = clock = pygame = None
    if show:
        import pygame  # noqa: F811
        pygame.init()
        scale = args.scale
        screen = pygame.display.set_mode((int(cfg.camera.width * scale), int(cfg.camera.height * scale)))
        pygame.display.set_caption(f"Amazing Race FPV sim - {args.track} - "
                                   f"{'MANUAL' if args.manual else 'AUTONOMOUS'} (ESC/q/SPACE = stop)")
        clock = pygame.time.Clock()

    recorder = None
    stream = FrameStream.from_env("sim")                 # the web launcher's Live View
    pace = Pacer(car.fps) if stream and not show else None   # (the window paces itself)
    car.connect()
    try:
        if args.record:
            recorder = RaceRecorder(car.fps, (cfg.camera.width, cfg.camera.height), tag=run_tag(f"sim_{safe_label(args.track)}", args.tag),
                                    cfg=cfg.recorder)
        n_frames = int(round(duration * car.fps))
        for i in range(n_frames):
            if args.max_frames and i >= args.max_frames:
                break
            ok, frame = car.read_frame()
            override = None
            if show:
                quit_now = False
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key in
                                                  (pygame.K_ESCAPE, pygame.K_q, pygame.K_SPACE)):
                        quit_now = True
                if quit_now:
                    print("Kill switch -> stopping.")
                    break
                if args.manual:
                    keys = pygame.key.get_pressed()
                    lr = int(keys[pygame.K_d] or keys[pygame.K_RIGHT]) - int(keys[pygame.K_a] or keys[pygame.K_LEFT])
                    override = (50.0 + 45.0 * lr, 50.0 if (keys[pygame.K_w] or keys[pygame.K_UP]) else 0.0)
            st = sim.stats
            left = max(0.0, duration - st.elapsed)
            lines = [f"Lap {st.laps} | clean {st.clean_laps} | off-track {st.offtrack_events}",
                     f"Time left {left:4.1f}s" + (f" | best {st.best_lap:.1f}s" if st.best_lap else "")]
            if pipe.proc_times:
                lines.append(f"{1000 * pipe.proc_times[-1]:.1f} ms/frame")
            est, wheel, speed, overlay = pipe.process(frame, dt, lines, sim.minimap(), override)
            car.send(wheel, speed)
            if recorder:
                recorder.write(frame, overlay, wheel, speed)
            if stream:
                stream.offer(overlay, est.valid)
            if pace:
                pace.wait()
            if show:
                disp = overlay
                if args.scale != 1.0:
                    disp = cv2.resize(overlay, screen.get_size(), interpolation=cv2.INTER_LINEAR)
                surf = pygame.image.frombuffer(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB).tobytes(),
                                               (disp.shape[1], disp.shape[0]), "RGB")
                screen.blit(surf, (0, 0))
                pygame.display.flip()
                clock.tick(car.fps)
    except KeyboardInterrupt:
        print("Interrupted -> stopping.")
    finally:
        car.stop()
        car.disconnect()
        if recorder:
            recorder.close()
        if stream:
            stream.close()
        if show:
            pygame.quit()

    st = sim.stats
    print(f"[sim:{args.track}] simulated {st.elapsed:.1f}s  laps={st.laps}  clean_laps={st.clean_laps}  "
          f"off_track_events={st.offtrack_events}  lap_times={[round(t, 2) for t in st.lap_times]}  "
          f"mean|lateral|={100 * st.mean_abs_lateral:.1f} cm")
    print(f"[sim:{args.track}] {pipe.summary()}")
    if recorder:
        print(f"[sim:{args.track}] recorded {recorder.frames} frames -> {recorder.out_dir}")
    return 0


# =============================================================================
# Mode: recorded FPV video
# =============================================================================
def run_video(args, cfg: Config) -> int:
    if not args.input:
        print("--mode video needs --input <video file>")
        return 2
    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        print(f"Could not open video: {args.input}")
        return 2
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[video] {args.input}: {w}x{h} @ {fps:.2f} FPS, {total} frames")
    dt = 1.0 / fps
    cfg.controller.full_lock_curvature = cfg.car.full_lock_curvature      # real footage
    pipe = Pipeline(cfg)
    recorder = RaceRecorder(fps, (w, h), tag=run_tag("video", args.tag), cfg=cfg.recorder) if args.record else None
    limit = args.max_frames or (int(args.duration * fps) if args.duration else 0)
    stream = FrameStream.from_env("video")               # the web launcher's Live View: at the video's pace
    pace = Pacer(fps) if stream else None
    t_start = time.perf_counter()
    n = 0
    try:
        while True:
            if limit and n >= limit:
                break
            ok, frame = cap.read()
            if not ok:
                break
            est, wheel, speed, overlay = pipe.process(frame, dt, [f"Frame {n}"])
            if recorder:
                recorder.write(frame, overlay, wheel, speed)
            if stream:
                stream.offer(overlay, est.valid)
                pace.wait()
            n += 1
            if args.show_overlay:
                cv2.imshow("Amazing Race - FPV overlay (ESC/q/SPACE = stop)",
                           cv2.resize(overlay, (960, int(960 * h / w))))
                if (cv2.waitKey(1) & 0xFF) in KILL_KEYS:
                    print("Kill switch -> stopping.")
                    break
    except KeyboardInterrupt:
        print("Interrupted -> stopping.")
    finally:
        cap.release()
        if recorder:
            recorder.close()
        if stream:
            stream.close()
        if args.show_overlay:
            cv2.destroyAllWindows()
    wall = time.perf_counter() - t_start
    print(f"[video] {pipe.summary()}")
    print(f"[video] end-to-end incl. decode+record: {n / max(wall, 1e-6):.1f} FPS "
          f"(source {fps:.1f} FPS) -> {'REAL-TIME OK' if n / max(wall, 1e-6) >= fps else 'slower than real-time'}")
    if recorder:
        print(f"[video] recorded {recorder.frames} frames -> {recorder.out_dir}")
    return 0


# =============================================================================
# Mode: live physical car
# =============================================================================
def run_live(args, cfg: Config) -> int:
    source = args.camera if args.camera is not None else None
    if args.max_throttle is not None:
        cfg.car.throttle_cap = args.max_throttle
    if args.decoder_threads is not None:
        cfg.car.decoder_threads = args.decoder_threads
    car = RealCarInterface(cfg.car, video_source=source, dry_run=args.dry_run)
    cfg.controller.full_lock_curvature = cfg.car.full_lock_curvature
    cfg.controller.speed_cap = min(cfg.controller.speed_cap, car.protocol.throttle_cap_as_speed())
    try:
        car.connect()
    except ConnectionError as exc:
        print(exc)
        return 2
    pipe = Pipeline(cfg, banner="DRY RUN" if args.dry_run else "")
    duration = args.duration if args.duration else cfg.sim.race_duration_s
    recorder = None
    rec_start = rec_end = 0.0
    show = not args.headless
    stream = FrameStream.from_env("live")                # the web launcher's Live View
    t0 = time.monotonic()
    last = t0
    no_frame_since: Optional[float] = None
    print(f"[live] connected to {car.video_source!r} @ {car.fps:.1f} FPS -- racing for {duration:.0f}s. "
          f"ESC/q/SPACE = emergency stop.")
    if source is None:
        print(f"[live] video decoder threads: {cfg.car.decoder_threads or 'OpenCV default'}, "
              f"planned response delay {cfg.planner.response_delay_s:.2f} s")
    if args.dry_run:
        print("[live] DRY RUN: no UDP packets are sent. Wheel/Speed are only what the car WOULD get.")
    else:
        c, to_byte = cfg.controller, car.protocol.speed_to_byte
        top = min(c.max_speed, c.speed_cap)
        print(f"[live] MOTOR ENABLED: top speed {top:.0f}% (0x{to_byte(top):02X}), "
              f"corner entry {min(c.mat_corner_speed, top):.0f}% (0x{to_byte(min(c.mat_corner_speed, top)):02X}) on the mat, "
              f"push at full lock {min(c.scrub_speed, c.speed_cap):.0f}% "
              f"(0x{to_byte(min(c.scrub_speed, c.speed_cap)):02X}).")
        if c.reverse_recovery:
            print(f"[live] Three-point turns ON: backwards at 0x{to_byte(-c.reverse_speed):02X} for at most "
                  f"{c.reverse_max_s:.1f} s, {c.recover_tries} per corner "
                  f'(off: {{"controller": {{"reverse_recovery": false}}}} in --config).')
        if c.speed_cap < c.min_rolling_speed - 0.2:
            print(f"[live] WARNING: --max-throttle is below 0x{to_byte(c.min_rolling_speed):02X}; "
                  f"the car may stall in corners.")
    try:
        while time.monotonic() - t0 < duration:
            ok, frame = car.read_frame(timeout=0.5)
            now = time.monotonic()
            if not ok:
                car.send(STOP_WHEEL, STOP_SPEED)          # stream dropped > 0.5 s -> stop
                pipe.controller.reset()
                no_frame_since = no_frame_since or now
                print("[live] no video for 0.5 s -> car stopped, waiting for stream...")
                if now - no_frame_since > 5.0:
                    print("[live] stream lost for 5 s -> aborting run.")
                    break
                continue
            no_frame_since = None
            if recorder is None and args.record:
                h, w = frame.shape[:2]
                recorder = RaceRecorder(car.fps, (w, h), tag=run_tag("live_dryrun" if args.dry_run else "live", args.tag,
                                                    min(cfg.car.throttle_cap, cfg.car.throttle_max)),
                                        cfg=cfg.recorder)
                rec_start = now
            dt = min(max(now - last, 1e-3), 0.2)
            last = now
            lines = [f"Time left {max(0.0, duration - (now - t0)):4.1f}s"]
            est, wheel, speed, overlay = pipe.process(frame, dt, lines)
            car.send(wheel, speed)
            if recorder:
                recorder.write(frame, overlay, wheel, speed)
                rec_end = now
            if stream:
                stream.offer(overlay, est.valid)
            if show:
                h, w = overlay.shape[:2]
                cv2.imshow("Amazing Race - LIVE (ESC/q/SPACE = emergency stop)",
                           cv2.resize(overlay, (960, int(960 * h / w))))
                if (cv2.waitKey(1) & 0xFF) in KILL_KEYS:
                    print("Kill switch -> stopping.")
                    break
    except KeyboardInterrupt:
        print("Interrupted -> stopping.")
    finally:
        car.stop()            # speed 0, wheel 50, repeated (UDP)
        car.disconnect()
        if recorder:
            recorder.close()
        if stream:
            stream.close()
        if show:
            cv2.destroyAllWindows()
    print(f"[live] {pipe.summary()}")
    if car.watchdog_stops:
        print(f"[live] WARNING: the main loop froze; the watchdog stopped the car {car.watchdog_stops}x.")
    if recorder:
        print(f"[live] recorded {recorder.frames} frames -> {recorder.out_dir}")
        print(f"[live] video length {recorder.frames / recorder.fps:.1f} s at {recorder.fps:.0f} FPS, "
              f"real time {rec_end - rec_start:.1f} s")
    return 0


def throttle_byte(text: str) -> int:
    """Throttle byte as hex (0x8A) or decimal (138), checked against the car's forward range."""
    c = CarConfig()
    try:
        value = int(text, 0)
    except ValueError:
        value = -1
    if not c.throttle_min_moving <= value <= c.throttle_max:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a throttle byte from 0x{c.throttle_min_moving:02X} to 0x{c.throttle_max:02X}")
    return value


def thread_count(text: str) -> int:
    """Whole number of decoder threads, 0 or more."""
    if not text.isdigit():
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of threads (0 or more)")
    return int(text)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="The Amazing Race - autonomous mini RC car")
    ap.add_argument("--mode", choices=["sim", "video", "live"], default="sim")
    ap.add_argument("--track", default="primary", help="sim track: primary | unseen")
    ap.add_argument("--track-image", default=None, help="optional custom top-down mat image (sim)")
    ap.add_argument("--duration", type=float, default=None, help="seconds (default: 60 for sim/live, whole video)")
    ap.add_argument("--record", action="store_true", help="save original.mp4, overlay.mp4, commands.csv")
    ap.add_argument("--input", default=None, help="video file for --mode video")
    ap.add_argument("--show-overlay", action="store_true", help="show the overlay window (video mode)")
    ap.add_argument("--headless", action="store_true", help="no window (sim/live)")
    ap.add_argument("--manual", action="store_true", help="drive the simulator with WASD/arrow keys")
    ap.add_argument("--camera", type=int, default=None, help="live mode: local webcam index instead of RTSP")
    ap.add_argument("--dry-run", action="store_true",
                    help="live mode: video, vision, overlay and recording, but no command is ever sent to the car")
    ap.add_argument("--line-color", choices=["auto", "white", "black"], default=None,
                    help="centre dashes: white on asphalt, black on a white mat, or auto (default)")
    ap.add_argument("--max-throttle", type=throttle_byte, default=None, metavar="BYTE",
                    help="live mode: highest throttle byte ever sent, e.g. 0x8E (gentle); it only lowers the speed, "
                         "the normal top speed is ControllerConfig.max_speed")
    ap.add_argument("--decoder-threads", type=thread_count, default=None, metavar="N",
                    help="live mode: threads of the RTSP video decoder; 0 (default) = OpenCV's own, "
                         "1 = lowest delay, together with a shorter planner.response_delay_s (see exp_*.json)")
    ap.add_argument("--tag", default=None, metavar="LABEL",
                    help="--record: added to the folder name, e.g. --tag pink-v2 -> "
                         "recordings/2026-12-23_12-39_live_pink-v2_0x96")
    ap.add_argument("--config", default=None, help="optional JSON file overriding src/config.py values")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (quick tests)")
    ap.add_argument("--scale", type=float, default=1.5, help="sim window scale factor")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.mode != "live" and (args.dry_run or args.max_throttle is not None or args.decoder_threads is not None):
        ap.error("--dry-run, --max-throttle and --decoder-threads only apply to --mode live")
    cfg = load_config(args.config)
    if args.line_color:
        cfg.vision.line_color = args.line_color
    if args.mode == "sim":
        return run_sim(args, cfg)
    if args.mode == "video":
        return run_video(args, cfg)
    return run_live(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
