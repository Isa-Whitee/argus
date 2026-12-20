"""the `argus` command. every subcommand lives here, run `argus -h` to see them all."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from argus import __version__
from argus.capture.devices import (PERMISSION_HELP, camera_authorization, list_cameras,
                                   request_camera_access)
from argus.capture.sources import SourceError, resolve_source
from argus.capture.threaded import ThreadedCapture
from argus.config import load_config
from argus.core.metrics import LatencyStats


def _add_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source", "-s", help='"iphone", "facetime", a camera index, or a video file path')
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--fps", type=int)
    p.add_argument("--every-frame", action="store_true",
                   help="never drop frames (offline analysis of video files)")
    p.add_argument("--fast", action="store_true",
                   help="video files: decode as fast as possible instead of real time")
    p.add_argument("--loop", action="store_true", help="video files: loop forever")


def _open_capture(args, cfg) -> ThreadedCapture:
    c = cfg.capture
    source = resolve_source(
        args.source if args.source is not None else c.source,
        width=args.width or c.width, height=args.height or c.height, fps=args.fps or c.fps,
        realtime=c.realtime_playback and not args.fast, loop=c.loop_video or args.loop,
    )
    if source.is_live and camera_authorization() not in ("authorized", "unknown"):
        print("Requesting camera access — check for a macOS permission dialog.\n")
    return ThreadedCapture(source, drop_frames=c.drop_frames and not args.every_frame)


def _add_live_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--ask-claude", action="store_true",
                   help="add Claude as a smarter, slower layer (online, uses API credits)")
    p.add_argument("--claude-every", type=float, default=10.0, help="min seconds between looks (default 10)")
    p.add_argument("--claude-max-calls", type=int, default=40, help="looks per session before it stops (default 40)")
    p.add_argument("--claude-max-usd", type=float, default=0.50, help="dollar cap per session (default 0.50)")
    p.add_argument("--no-detect", action="store_true", help="plain video, no object detection")
    p.add_argument("--no-open-vocab", action="store_true",
                   help="fast detector only (skip the 4,585-class model)")
    p.add_argument("--no-pose", action="store_true", help="skip skeletons / posture / gestures")
    p.add_argument("--no-signals", action="store_true", help="skip OCR, traffic lights and environment panel")
    p.add_argument("--no-make", action="store_true", help="skip car make recognition (saves ~600 MB of memory)")
    p.add_argument("--no-log", action="store_true", help="don't record this session to data/argus.db")
    p.add_argument("--show-all", action="store_true",
                   help="start in ALL mode: draw every guess, not just sure, relevant labels (A toggles)")
    _add_detect_args(p)


def _add_detect_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", help="YOLO model name, e.g. yolo11n or yolo11s")
    p.add_argument("--backend", choices=["mps", "coreml", "cpu"])
    p.add_argument("--conf", type=float, help="confidence threshold 0..1")


def _make_detector(args, cfg):
    d = cfg.detection
    from argus.perception.yolo import YoloDetector
    backend = args.backend or d.backend
    print(f"Loading {args.model or d.model} on {backend}...")
    return YoloDetector(model=args.model or d.model, backend=backend,
                        conf=args.conf if args.conf is not None else d.confidence,
                        iou=d.iou, imgsz=d.imgsz)


def cmd_sysinfo(_args, _cfg) -> int:
    from argus.system.sysinfo import assessment, collect
    info = collect()
    width = max(map(len, info))
    print(f"ARGUS {__version__} — system report\n")
    for k, v in info.items():
        print(f"  {k:<{width}}  {v}")
    notes = assessment(info)
    if notes:
        print("\nNotes:")
        for n in notes:
            print(f"  • {n}")
    return 0


def cmd_cameras(_args, _cfg) -> int:
    status = camera_authorization()
    print(f"Camera permission: {status}")
    cams = list_cameras()
    if not cams:
        print("No cameras found.")
    for c in cams:
        print(f"  [{c.index}] {c.name:<24} {c.kind:<11} {c.unique_id}")
    if status in ("not-determined", "denied"):
        print("\n" + PERMISSION_HELP)
    print("Tip: `argus probe` shows what each index actually sees.")
    return 0


def cmd_allow_camera(_args, _cfg) -> int:
    print("Asking macOS for camera access. Click Allow in the dialog (waiting up to 60 s)...")
    status = request_camera_access()
    print(f"Camera permission: {status}")
    if status != "authorized":
        print("\n" + PERMISSION_HELP)
        return 1
    return 0


def cmd_probe(_args, cfg) -> int:
    import cv2
    import numpy as np
    from argus.capture.sources import CameraSource

    tiles = []
    for cam in list_cameras():
        src = CameraSource(cam.index, name=cam.name, width=1280, height=720)
        try:
            src.open()
            img = src.read()
            w, h = src.resolution
        except SourceError as e:
            print(e)
            img = None
        finally:
            src.close()
        if img is None:
            img, w, h = np.zeros((360, 640, 3), np.uint8), 0, 0
        tile = cv2.resize(img, (640, 360))
        cv2.putText(tile, f"[{cam.index}] {cam.name}  {w}x{h}", (12, 28),
                    cv2.FONT_HERSHEY_PLAIN, 1.4, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
        print(f"  [{cam.index}] {cam.name}: {'OK ' + f'{w}x{h}' if w else 'no image'}")
    if not tiles:
        print("No cameras found.")
        return 1
    cv2.imshow("ARGUS // PROBE  (any key to close)", np.hstack(tiles))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return 0


def _build_pipeline(args, cfg):
    """builds detector + tracker + whatever optional layers are on. None if detection is off."""
    pipeline = None
    if cfg.detection.enabled and not args.no_detect:
        from argus.pipeline import Pipeline
        detector = _make_detector(args, cfg)
        open_vocab = None
        if cfg.detection.open_vocab and not args.no_open_vocab:
            from argus.perception.open_vocab import AsyncOpenVocab, OpenVocabDetector
            print(f"Loading open-vocabulary model {cfg.detection.open_vocab_model} on the GPU...")
            open_vocab = AsyncOpenVocab(OpenVocabDetector(cfg.detection.open_vocab_model))
        scene_worker = None
        if cfg.detection.open_vocab and not args.no_open_vocab:
            from argus.core.worker import LatestFrameWorker
            from argus.perception.apple_scene import AppleSceneClassifier
            clf = AppleSceneClassifier()
            scene_worker = LatestFrameWorker(lambda f: clf.classify(f.image), name="scene",
                                             min_interval_s=0.5)
        album_worker = pet_worker = claude = None
        from argus.core.worker import LatestFrameWorker
        from argus.recognition.albums import AlbumRecognizer
        from argus.recognition.pets import PetGallery, make_pet_identifier
        albums = AlbumRecognizer()
        if args.ask_claude:
            claude = _make_claude(args, albums)
        if len(albums) or claude is not None:   # claude can add covers as it goes
            print(f"Album recognition: {len(albums)} enrolled cover(s)")
            album_worker = LatestFrameWorker(lambda f: albums.recognize(f.image), name="albums",
                                             min_interval_s=0.25)
        pets = PetGallery.load()
        if len(pets):
            print(f"Pet recognition: {', '.join(pets.names)}")
            pet_worker = LatestFrameWorker(make_pet_identifier(pets), name="pets", min_interval_s=0.25)
        plugins = []
        if not args.no_pose:
            from argus.perception.pose import PoseEstimator
            from argus.plugins.pose import PosePlugin
            print("Loading pose model yolo11n-pose on the Neural Engine...")
            plugins.append(PosePlugin(PoseEstimator()))
        if not args.no_signals:
            from argus.plugins.signals import EnvironmentPlugin, SignalsPlugin
            plugins += [SignalsPlugin(), EnvironmentPlugin()]
        if not args.no_make:
            try:
                import open_clip  # noqa: F401
            except ImportError:
                print("Car make recognition off (pip install open_clip_torch to enable)")
            else:
                from argus.plugins.vehicle_make import VehicleMakePlugin
                print("Loading car make model (CLIP ViT-B/16) on the GPU...")
                plugins.append(VehicleMakePlugin())
        if not args.no_log:
            from argus.storage.sessions import SessionLogger
            plugins.append(SessionLogger(source=str(args.source if args.source is not None else cfg.capture.source)))
        pipeline = Pipeline(detector, display_conf=detector.conf, open_vocab=open_vocab,
                            scene_worker=scene_worker, album_worker=album_worker, pet_worker=pet_worker,
                            claude=claude, plugins=plugins)
    return pipeline


def _attach_capture(pipeline, cap) -> None:
    for plugin in getattr(pipeline, "plugins", ()):
        if getattr(plugin, "name", "") == "log":
            plugin.fps_fn = lambda: cap.capture_rate.rate
            print(f"Logging session #{plugin.session_id} to {plugin.path.name}  (argus report  afterwards)")


def _stop_pipeline(pipeline) -> None:
    if pipeline is None:
        return
    for w in (pipeline.open_vocab, pipeline.scene_worker, pipeline.album_worker, pipeline.pet_worker,
              *getattr(pipeline, "workers", ())):
        if w is not None:
            w.stop()
    if pipeline.claude is not None:
        print(f"Claude: {pipeline.claude.calls} look(s), about ${pipeline.claude.spent_usd:.3f} of API credit.")


def cmd_run(args, cfg) -> int:
    from argus.ui.preview import run_preview
    pipeline = _build_pipeline(args, cfg)
    cap = _open_capture(args, cfg)
    try:
        cap.start()
    except SourceError as e:
        print(f"error: {e}")
        if camera_authorization() != "authorized":
            print("\n" + PERMISSION_HELP)
        return 1
    _attach_capture(pipeline, cap)
    w, h = cap.source.resolution
    print(f"Streaming {cap.source.name} at {w}x{h} @ {cap.source.nominal_fps:.0f} fps.")
    print("Keys: q/Esc quit · f fullscreen · d detection on/off · t telemetry · space pause · s snapshot"
          + (" · c ask Claude now" if pipeline is not None and pipeline.claude is not None else ""))
    try:
        stats = run_preview(cap, title=cfg.display.window_title,
                            fullscreen=args.fullscreen or cfg.display.fullscreen,
                            show_telemetry=cfg.display.show_telemetry,
                            snapshot_dir=cfg.storage.snapshot_dir, pipeline=pipeline)
    finally:
        cap.stop()
        _stop_pipeline(pipeline)
    print("Session: " + ", ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in stats.items()))
    return 0


def cmd_hud(args, cfg) -> int:
    from argus.ui.hud import run_hud
    pipeline = _build_pipeline(args, cfg)
    cap = _open_capture(args, cfg)
    try:
        cap.start()
    except SourceError as e:
        print(f"error: {e}")
        if camera_authorization() != "authorized":
            print("\n" + PERMISSION_HELP)
        return 1
    _attach_capture(pipeline, cap)
    print("Keys: Q/Esc quit · F fullscreen · D detection · O overlay · T panels · A focus/all · SPACE pause · S snapshot · R record · C ask Claude")
    try:
        stats = run_hud(cap, pipeline, snapshot_dir=cfg.storage.snapshot_dir,
                        fullscreen=args.fullscreen or cfg.display.fullscreen, focus=not args.show_all)
    finally:
        cap.stop()
        _stop_pipeline(pipeline)
    print("Session: " + ", ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items()))
    return 0


def cmd_sessions(args, cfg) -> int:
    from datetime import datetime
    from argus.storage.report import list_sessions
    from argus.storage.sessions import connect
    rows = list_sessions(connect())
    if not rows:
        print("No sessions logged yet.")
        return 0
    print(f"{'#':>4}  {'started':16}  {'length':>7}  {'frames':>7}  {'objects':>7}  {'events':>6}  source")
    for r in rows:
        length = f"{(r['ended'] - r['started']) / 60:5.1f}m" if r["ended"] else "  open"
        print(f"{r['id']:>4}  {datetime.fromtimestamp(r['started']):%Y-%m-%d %H:%M}  {length:>7}  "
              f"{r['frames']:>7}  {r['objects']:>7}  {r['events']:>6}  {r['source']}")
    return 0


def cmd_report(args, cfg) -> int:
    import subprocess
    from argus.storage.report import write_report
    try:
        path = write_report(args.session, Path(cfg.storage.snapshot_dir) / "reports")
    except ValueError as e:
        print(e)
        return 1
    print(f"Wrote {path}")
    if not args.no_open:
        subprocess.run(["open", str(path)])
    return 0


def cmd_export(args, cfg) -> int:
    from argus.storage.report import export_csv, latest_session
    from argus.storage.sessions import connect
    db = connect()
    sid = args.session or latest_session(db)
    if sid is None:
        print("No sessions logged yet.")
        return 1
    for p in export_csv(db, sid, Path(args.out)):
        print(f"Wrote {p}")
    return 0


def cmd_bench_pipeline(args, cfg) -> int:
    """runs the whole pipeline headless and shows where the time goes."""
    import psutil
    from argus.core.metrics import LatencyStats, RateMeter
    args.no_log, args.ask_claude = True, False
    pipeline = _build_pipeline(args, cfg)
    if pipeline is None:
        print("Detection is off; nothing to benchmark.")
        return 1
    cap = _open_capture(args, cfg)
    cap.start()
    loop, rate = LatencyStats(), RateMeter()
    psutil.cpu_percent(None)
    t_end = time.perf_counter() + args.seconds
    n = 0
    try:
        while time.perf_counter() < t_end:
            f = cap.read(timeout=3.0)
            if f is None:
                break
            t0 = time.perf_counter()
            pipeline.process(f)
            loop.add(time.perf_counter() - t0)
            rate.tick()
            n += 1
    finally:
        cpu = psutil.cpu_percent(None)
        cap.stop()
    pt = pipeline.times
    rows = [("main loop (all of process())", f"{loop.p50_ms:6.1f}", f"{loop.p95_ms:6.1f}", f"{rate.rate:5.1f} FPS"),
            ("  detector (YOLO11n)", f"{pt.detect.p50_ms:6.1f}", f"{pt.detect.p95_ms:6.1f}", pipeline.detector.backend),
            ("  tracking + fusion + plugins", f"{pt.track.p50_ms:6.1f}", f"{pt.track.p95_ms:6.1f}", ""),
            ("  per-object analysis", f"{pt.analyze.p50_ms:6.1f}", f"{pt.analyze.p95_ms:6.1f}", "")]
    for name, st in pipeline.plugin_times.items():
        rows.append((f"    plugin: {name} (main thread)", f"{st.p50_ms:6.1f}", f"{st.p95_ms:6.1f}", ""))
    workers = [("open-vocab YOLOE (GPU)", pipeline.open_vocab), ("scene classifier", pipeline.scene_worker)]
    workers += [(f"{pl.name} worker", getattr(pl, "worker", None)) for pl in pipeline.plugins]
    for name, w in workers:
        if w is not None:
            rows.append((f"background: {name}", f"{w.times.p50_ms:6.1f}", f"{w.times.p95_ms:6.1f}", f"{w.rate.rate:5.1f} Hz"))
    print(f"\n{n} frames from {cap.source.name} in {args.seconds:.0f} s · CPU {cpu:.0f}% of the whole machine ({psutil.cpu_count()} cores)\n")
    print(f"| {'stage':38} | {'p50 ms':>7} | {'p95 ms':>7} | {'rate':>10} |")
    print(f"|{'-' * 40}|{'-' * 9}|{'-' * 9}|{'-' * 12}|")
    for r in rows:
        print(f"| {r[0]:38} | {r[1]:>7} | {r[2]:>7} | {r[3]:>10} |")
    _stop_pipeline(pipeline)
    return 0


CLAUDE_SETUP = """Claude layer needs an API key (one-time setup):
  1. On claude.ai: Settings > Billing > claim your plan's API credits (links it to a Console account).
  2. In the Console (platform.claude.com) > API keys > create a key.
  3. Run  argus set-key  and paste the key when asked (stored in your Mac's Keychain).
     Never paste the key into chat or into the code."""

KEYCHAIN = ["-a", "argus", "-s", "argus-anthropic-api-key"]


def _keychain_key() -> str | None:
    import subprocess
    r = subprocess.run(["security", "find-generic-password", *KEYCHAIN, "-w"], capture_output=True, text=True)
    return r.stdout.strip() or None if r.returncode == 0 else None


def cmd_set_key(args, cfg) -> int:
    import subprocess
    import anthropic
    print("Paste your API key when asked (it won't show as you paste), press Return, then paste it again.")
    # `security` reads the key straight from the terminal so it never touches argus or a file
    if subprocess.run(["security", "add-generic-password", *KEYCHAIN, "-U", "-w"]).returncode != 0:
        print("Not saved.")
        return 1
    try:
        models = anthropic.Anthropic(api_key=_keychain_key()).models.list(limit=1)
        print(f"Saved to Keychain. Key works (API reachable, e.g. {models.data[0].id}).")
        print("Credits are checked on the first look:  argus run -s iphone --ask-claude")
        return 0
    except anthropic.AuthenticationError:
        print("Saved, but the API rejected this key. Copy it again from the Console and re-run  argus set-key")
    except anthropic.APIError as e:
        print(f"Saved, but couldn't reach the API to check it: {e}")
    return 1


def _make_claude(args, albums):
    import anthropic
    from argus.recognition.claude_vision import ClaudeVision
    try:
        key = _keychain_key()
        client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
    except anthropic.AnthropicError:
        print(CLAUDE_SETUP)
        return None
    cv = ClaudeVision(client, recognizer=albums, every_s=args.claude_every,
                      max_calls=args.claude_max_calls, max_usd=args.claude_max_usd)
    print(f"Claude layer ON ({cv.model}): looks when the scene changes, at most every {cv.every_s:.0f} s; "
          f"stops after {cv.max_calls} looks or ${cv.max_usd:.2f}. Press c to look now.")
    return cv


def cmd_bench(args, cfg) -> int:
    """capture only, no window. just to see how fast the camera/decoder is."""
    cap = _open_capture(args, cfg)
    try:
        cap.start()
    except SourceError as e:
        print(f"error: {e}")
        return 1
    lat = LatencyStats(window=100_000)
    n, t0 = 0, time.perf_counter()
    try:
        while time.perf_counter() - t0 < args.seconds:
            f = cap.read(timeout=3.0)
            if f is None:
                break
            lat.add(time.perf_counter() - f.t_capture)
            n += 1
    finally:
        cap.stop()
    dt = time.perf_counter() - t0
    w, h = cap.source.resolution
    print(f"source     {cap.source.name}  {w}x{h}")
    print(f"frames     {n} in {dt:.2f} s  ->  {n / dt:.1f} FPS delivered")
    print(f"capture    {cap.capture_rate.rate:.1f} FPS (smoothed)")
    print(f"handoff    p50 {lat.p50_ms:.2f} ms   p95 {lat.p95_ms:.2f} ms  (capture thread -> main thread)")
    print(f"dropped    {cap.dropped}")
    return 0 if n else 1


def cmd_bench_detect(args, cfg) -> int:
    import cv2
    import numpy as np
    from argus.perception.yolo import YoloDetector

    if args.source:
        src = resolve_source(args.source, realtime=False)
        src.open()
        frames = []
        while len(frames) < 60 and (img := src.read()) is not None:
            frames.append(img)
        src.close()
    else:
        from ultralytics.utils import ASSETS
        frames = [cv2.imread(str(ASSETS / "bus.jpg"))]
    if not frames:
        print("No frames to test.")
        return 1
    h, w = frames[0].shape[:2]
    print(f"{len(frames)} frame(s) at {w}x{h}, {args.runs} timed runs per backend\n")
    print(f"{'backend':<8} {'p50 ms':>8} {'p95 ms':>8} {'max FPS':>8}  objects")
    for backend in args.backends.split(","):
        try:
            det = YoloDetector(model=args.model or cfg.detection.model, backend=backend,
                               conf=cfg.detection.confidence, imgsz=cfg.detection.imgsz)
        except Exception as e:  # e.g. coreml not exported yet
            print(f"{backend:<8} unavailable: {e}")
            continue
        times, found = [], []
        for i in range(args.runs):
            dets = det.detect(frames[i % len(frames)])
            times.append(det.last_ms)
            found = dets
        t = np.array(times)
        names = ", ".join(sorted({d.label for d in found})) or "-"
        print(f"{backend:<8} {np.median(t):8.1f} {np.percentile(t, 95):8.1f} {1000 / np.median(t):8.0f}  "
              f"{len(found)} ({names})")
    return 0


def cmd_calibrate(args, cfg) -> int:
    """works out focal length from something of known height at a known distance."""
    import numpy as np
    from argus.analysis.distance import (EDGE_MARGIN_FRAC, Calibration, focal_from_measurement,
                                         save_calibration)

    detector = _make_detector(args, cfg)
    cap = _open_capture(args, cfg)
    try:
        cap.start()
    except SourceError as e:
        print(f"error: {e}")
        return 1
    def say(text):   # spoken because you're standing across the room
        import subprocess
        print(text)
        subprocess.Popen(["say", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    say(f"Stand {args.distance:g} meters from the camera, fully in view, head to feet. "
        f"Measuring starts in {args.delay:.0f} seconds.")
    end_wait = time.perf_counter() + args.delay
    spoken = None
    while (left := end_wait - time.perf_counter()) > 0:
        cap.read(timeout=3.0)               # keep draining so the newest frame is fresh
        n = int(left) + 1
        if n <= 3 and n != spoken:
            say(str(n))
            spoken = n
    say("Measuring. Stand still.")
    import cv2
    from pathlib import Path
    from argus.ui.overlay import draw_detections

    heights, t0, width = [], time.perf_counter(), None
    seen = cut_top = cut_bottom = frames = 0
    snapshot = None
    try:
        while time.perf_counter() - t0 < args.seconds:
            f = cap.read(timeout=3.0)
            if f is None:
                break
            frames += 1
            width = f.width
            dets = [d for d in detector.detect(f.image) if d.label == args.label]
            if dets:
                seen += 1
                big = max(dets, key=lambda d: d.area)
                margin = EDGE_MARGIN_FRAC * f.height
                if big.y1 <= margin:
                    cut_top += 1
                elif big.y2 >= f.height - margin:
                    cut_bottom += 1
                else:
                    heights.append(big.height)
            if snapshot is None and frames >= 10:
                snapshot = f.image.copy()
                draw_detections(snapshot, dets)
    finally:
        cap.stop()
    say("Done. You can come back.")
    if snapshot is not None:
        out = Path(cfg.storage.snapshot_dir)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "calibration_check.jpg"), snapshot)
        print(f"Saved a frame to {out / 'calibration_check.jpg'} so you can check the framing.")
    print(f"{frames} frames: '{args.label}' seen in {seen}; head cut off in {cut_top}, "
          f"feet cut off in {cut_bottom}; fully visible in {len(heights)}.")
    if len(heights) < 10:
        if cut_top or cut_bottom:
            print("Not fully in frame. Tilt the phone, move it back, or raise/lower it so head AND feet show.")
        elif seen == 0:
            print(f"No '{args.label}' detected at all. Is the phone pointing at the {args.distance:g} m spot?")
        return 1
    h = float(np.median(heights))
    spread = float(np.percentile(heights, 90) - np.percentile(heights, 10)) / h * 100
    cal = Calibration(focal_from_measurement(h, args.distance, args.object_height), width, calibrated=True)
    print(f"{len(heights)} samples: median box height {h:.1f} px (10–90% spread {spread:.1f}%)")
    print(f"focal length {cal.focal_px:.0f} px at {width} px wide  ->  horizontal FOV {cal.hfov_deg:.1f} deg")
    if not 40 <= cal.hfov_deg <= 110:
        print("That field of view is implausible for a phone camera; check the distance and height. Not saved.")
        return 1
    save_calibration(cal, note=f"{args.label} {args.object_height} m tall at {args.distance} m, {len(heights)} samples")
    print("Saved to config/calibration.toml")
    return 0


def cmd_enroll_album(args, cfg) -> int:
    import cv2
    import numpy as np
    from argus.perception.apple_text import recognize_text
    from argus.recognition.albums import cover_quality, enroll_album, find_cover_quad
    from argus.recognition.gallery import load_album_index

    cap = _open_capture(args, cfg)
    try:
        cap.start()
    except SourceError as e:
        print(f"error: {e}")
        return 1
    title = "ARGUS // ENROLL ALBUM"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    print("Hold a cover flat inside the square, filling most of it. SPACE = capture, Q = finish.")
    added = 0
    try:
        while True:
            f = cap.read(timeout=3.0)
            if f is None:
                break
            H, W = f.height, f.width
            side = int(H * 0.8)
            gx, gy = (W - side) // 2, (H - side) // 2
            view = f.image.copy()
            cv2.rectangle(view, (gx, gy), (gx + side, gy + side), (235, 235, 235), 2, cv2.LINE_AA)
            cv2.putText(view, f"HOLD COVER IN SQUARE  ·  SPACE CAPTURE  ·  Q DONE  ·  {added} ADDED",
                        (gx, max(gy - 14, 24)), cv2.FONT_HERSHEY_PLAIN, 1.6, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.imshow(title, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key != ord(" "):
                continue
            region = f.image[gy:gy + side, gx:gx + side].copy()
            quad = find_cover_quad(region)
            if quad is not None:   # straighten it out
                M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [799, 0], [799, 799], [0, 799]]))
                cover = cv2.warpPerspective(region, M, (800, 800))
                print("  found the cover's edges and straightened it")
            else:
                cover = region
                print("  couldn't find clear edges; using the whole square")
            q = cover_quality(cover)
            if q < 150:
                print(f"  only {q} features: this cover is very plain and may be hard to recognize. "
                      "Try again closer / better lit, or accept anyway.")
            texts = [t for t, _, _ in recognize_text(cover)][:6]
            if texts:
                print("  text on cover: " + " | ".join(texts))
            sugg = texts[0] if texts else ""
            t_in = input(f"  Album title [{sugg}] (blank = accept, '-' = skip): ").strip()
            if t_in == "-":
                continue
            album = t_in or sugg
            sugg_a = texts[1] if len(texts) > 1 else ""
            artist = input(f"  Artist [{sugg_a}]: ").strip() or sugg_a
            if not album:
                print("  no title; skipped")
                continue
            e = enroll_album(cover, album, artist)
            added += 1
            print(f"  saved: {e['title']} — {e['artist']}  ({len(load_album_index())} albums total)")
    finally:
        cap.stop()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    print(f"Added {added} album(s).")
    return 0


def cmd_enroll_pet(args, cfg) -> int:
    """keep only that pet in view, samples get grabbed automatically."""
    import cv2
    from argus.recognition.featureprint import crop
    from argus.recognition.pets import PETS_DIR, PetGallery, calibrate, enroll_sample

    detector = _make_detector(args, cfg)
    cap = _open_capture(args, cfg)
    try:
        cap.start()
    except SourceError as e:
        print(f"error: {e}")
        return 1
    title = f"ARGUS // ENROLL {args.name.upper()}"
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    print(f"Show {args.name} to the camera with no other {args.species} in view. "
          f"Move around for different angles. Capturing {args.samples} samples; Q to stop.")
    got, last = 0, 0.0
    try:
        while got < args.samples:
            f = cap.read(timeout=3.0)
            if f is None:
                break
            pets = [d for d in detector.detect(f.image) if d.label == args.species and d.confidence >= 0.5]
            view = f.image.copy()
            msg = f"{args.name.upper()}: {got}/{args.samples}"
            if len(pets) == 1:
                d = pets[0]
                cv2.rectangle(view, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (170, 220, 255), 2)
                c = crop(f.image, (d.x1, d.y1, d.x2, d.y2))
                sharp = cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                if time.perf_counter() - last > 0.4 and sharp > 40 and min(c.shape[:2]) >= 64:
                    if enroll_sample(args.name, c):
                        got, last = got + 1, time.perf_counter()
                elif sharp <= 40:
                    msg += "  (blurry — hold still)"
            elif len(pets) > 1:
                msg += f"  ONLY ONE {args.species.upper()} IN VIEW PLEASE"
            else:
                msg += f"  NO {args.species.upper()} IN VIEW"
            cv2.putText(view, msg, (30, 50), cv2.FONT_HERSHEY_PLAIN, 2.2, (235, 235, 235), 2, cv2.LINE_AA)
            cv2.imshow(title, view)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        cap.stop()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    print(f"Captured {got} samples of {args.name}.")
    g = PetGallery.load()
    rep = calibrate(g)
    (PETS_DIR / "threshold.txt").write_text(f"{rep['threshold']:.3f}")
    print(f"Pets enrolled: {', '.join(f'{n} ({len(g.embeddings[n])})' for n in g.names)}")
    print(f"Self-similarity (10th pct) {rep['intra_p10'] or 0:.3f}, "
          f"similarity to other pets (90th pct) {rep['inter_p90'] if rep['inter_p90'] is not None else float('nan'):.3f}"
          f" -> threshold {rep['threshold']:.3f}")
    if not rep["separable"]:
        print("Warning: your pets look very similar to the model. Enroll more varied samples "
              "(different angles, lighting) to improve separation.")
    return 0 if got else 1


def cmd_gallery(args, _cfg) -> int:
    from argus.recognition.gallery import load_album_index, save_album_index
    from argus.recognition.pets import PetGallery
    albums = load_album_index()
    if args.remove:
        keep = [a for a in albums if a["id"] != args.remove]
        if len(keep) == len(albums):
            print(f"No album with id {args.remove!r}")
            return 1
        save_album_index(keep)
        print(f"Removed {args.remove}")
        return 0
    print(f"Albums ({len(albums)}):")
    for a in albums:
        print(f"  {a['id']:<40} {a['title']} — {a.get('artist', '')}")
    g = PetGallery.load()
    print(f"Pets ({len(g)}), threshold {g.threshold:.3f}:")
    for n in g.names:
        print(f"  {n:<20} {len(g.embeddings[n])} samples")
    return 0


def cmd_export_coreml(args, _cfg) -> int:
    from argus.perception.yolo import export_coreml
    print(f"Exported: {export_coreml(args.model)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="argus", description="Argus real-time vision HUD")
    parser.add_argument("--version", action="version", version=f"argus {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sysinfo", help="hardware capability report")
    sub.add_parser("cameras", help="list cameras and permission status")
    sub.add_parser("allow-camera", help="ask macOS for camera access and wait for the answer")
    sub.add_parser("probe", help="show what every camera index sees")
    for name, helptext in (("run", "live feed with telemetry (OpenCV window)"),
                           ("hud", "full aerospace HUD (PySide6 desktop app)")):
        p_live = sub.add_parser(name, help=helptext)
        _add_source_args(p_live)
        _add_live_args(p_live)
    p_bench = sub.add_parser("bench", help="headless capture benchmark")
    _add_source_args(p_bench)
    p_bench.add_argument("--seconds", type=float, default=10.0)

    p_bd = sub.add_parser("bench-detect", help="compare detector speed across backends")
    p_bd.add_argument("--source", "-s", help="video file or camera (default: sample image)")
    p_bd.add_argument("--model")
    p_bd.add_argument("--backends", default="mps,coreml,cpu")
    p_bd.add_argument("--runs", type=int, default=100)
    p_cal = sub.add_parser("calibrate", help="measure focal length for distance estimates")
    _add_source_args(p_cal)
    _add_detect_args(p_cal)
    p_cal.add_argument("--label", default="person", help="object class to measure (default person)")
    p_cal.add_argument("--object-height", type=float, required=True, help="its real height in meters")
    p_cal.add_argument("--distance", type=float, required=True, help="its distance from the camera in meters")
    p_cal.add_argument("--seconds", type=float, default=5.0)
    p_cal.add_argument("--delay", type=float, default=20.0, help="seconds to walk into position")
    p_ea = sub.add_parser("enroll-album", help="register your vinyl/album covers")
    _add_source_args(p_ea)
    p_ep = sub.add_parser("enroll-pet", help="register a pet so Argus knows it by name")
    _add_source_args(p_ep)
    _add_detect_args(p_ep)
    p_ep.add_argument("--name", required=True)
    p_ep.add_argument("--species", default="cat", choices=["cat", "dog"])
    p_ep.add_argument("--samples", type=int, default=20)
    p_bp = sub.add_parser("bench-pipeline", help="time every stage of the full pipeline, headless")
    _add_source_args(p_bp)
    _add_live_args(p_bp)
    p_bp.add_argument("--seconds", type=float, default=20.0)
    sub.add_parser("sessions", help="list logged sessions")
    p_rep = sub.add_parser("report", help="HTML dashboard for a logged session (default: latest)")
    p_rep.add_argument("--session", type=int)
    p_rep.add_argument("--no-open", action="store_true", help="just write the file")
    p_exp = sub.add_parser("export", help="CSV export of a logged session (default: latest)")
    p_exp.add_argument("--session", type=int)
    p_exp.add_argument("--out", default="captures/exports")
    sub.add_parser("set-key", help="save your Anthropic API key in the macOS Keychain (for --ask-claude)")
    p_g = sub.add_parser("gallery", help="list enrolled albums and pets")
    p_g.add_argument("--remove", help="album id to remove")
    p_ex = sub.add_parser("export-coreml", help="convert YOLO weights for the Neural Engine")
    p_ex.add_argument("--model", default="yolo11n")

    args = parser.parse_args(argv)
    cfg = load_config()
    handlers = {"sysinfo": cmd_sysinfo, "cameras": cmd_cameras, "allow-camera": cmd_allow_camera, "probe": cmd_probe,
                "run": cmd_run, "hud": cmd_hud, "bench": cmd_bench, "bench-detect": cmd_bench_detect,
                "export-coreml": cmd_export_coreml, "calibrate": cmd_calibrate,
                "enroll-album": cmd_enroll_album, "enroll-pet": cmd_enroll_pet, "gallery": cmd_gallery,
                "set-key": cmd_set_key, "sessions": cmd_sessions, "report": cmd_report,
                "export": cmd_export,
                "bench-pipeline": cmd_bench_pipeline}
    try:
        return handlers[args.cmd](args, cfg)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
