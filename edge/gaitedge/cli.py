"""Command line for the headless device.

    python -m gaitedge bench   --clip walk.mp4 [--accuracy]
    python -m gaitedge run                       # the service: watch, record, process, upload
    python -m gaitedge run --view-only           # stored walks/people + cloud, camera off
    python -m gaitedge record  --seconds 30      # one manual recording
    python -m gaitedge process walk.mp4          # analyse a file now, print the result
    python -m gaitedge status                    # queue, disk, last benchmark
    python -m gaitedge doctor                    # check the install end to end
    python -m gaitedge checkerboard --out b.png  # a board to print for lens-calibrate
    python -m gaitedge lens-calibrate [--video F] # measure a wide lens's distortion
    python -m gaitedge cloud-check               # test Firebase and Cloudinary access

Floor marks are set in the live view, at http://127.0.0.1:8080/calibrate.

Every command takes ``--config /etc/gaitedge/edge.yaml``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import settings as settings_module

DEFAULT_CONFIG = Path("/etc/gaitedge/edge.yaml")


def _settings(args):
    path = args.config
    if path is None and DEFAULT_CONFIG.exists():
        path = DEFAULT_CONFIG
    return settings_module.load(path)


# --------------------------------------------------------------------------
def cmd_bench(args) -> int:
    from . import bench

    s = _settings(args)
    models = tuple(args.models.split(",")) if args.models else settings_module.MODEL_VARIANTS
    report = bench.run(s, Path(args.clip), frames=args.frames, models=models,
                       accuracy=args.accuracy)
    path = bench.save(report, s)
    print(f"\nsaved {path}")
    return 0


def cmd_process(args) -> int:
    from .processor import analyse_file

    s = _settings(args)
    out = Path(args.out) if args.out else Path(args.video).with_suffix("")
    result = analyse_file(s, Path(args.video), out, make_overlay=not args.no_overlay)
    print(json.dumps(result["summary"], indent=2))
    print(f"\nwritten to {out}")
    return 0


def cmd_run(args) -> int:
    from .agent import Agent

    agent = Agent(_settings(args), view_only=args.view_only)
    return agent.run(max_clips=args.max_clips)


def cmd_record(args) -> int:
    from .agent import record_once

    job = record_once(_settings(args), seconds=args.seconds)
    if job is None:
        print("nothing recorded")
        return 1
    print(f"recorded {job.id} ({job.data['duration_s']:.1f} s); queued for processing")
    return 0


def cmd_status(args) -> int:
    from . import bench, geometry
    from .spool import Spool

    s = _settings(args)
    spool = Spool(s.root / "spool")
    print(json.dumps({
        "device": s.describe(),
        "queue": spool.counts(),
        "disk_used_gb": round(spool.disk_used_gb(), 2),
        "last_benchmark": (bench.load_latest(s) or {}).get("recommendation"),
        "calibration": geometry.describe(s),
    }, indent=2))
    return 0


def cmd_checkerboard(args) -> int:
    from .lens_session import checkerboard_png

    checkerboard_png(args.out)
    print(f"wrote {args.out}: print on A4 at 100% (no 'fit to page'), glue flat to card")
    return 0


def cmd_lens_calibrate(args) -> int:
    """Measure the lens from a checkerboard: live from the camera, or from a video."""
    import time

    from gaitscreen.calibration.lens import GOOD_RMS_PX

    from . import geometry
    from .camera import CameraError, open_source
    from .lens_session import LensSession

    s = _settings(args)
    pattern = tuple(int(v) for v in args.pattern.lower().split("x"))
    if args.video:
        import cv2

        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"cannot open {args.video}")
            return 1

        def frames():
            while True:
                ok, image = cap.read()
                if not ok:
                    return
                yield image
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    else:
        try:
            source = open_source(s)
        except CameraError as exc:
            print(f"{exc}\nIs the service using the camera? Stop it first "
                  "(sudo systemctl stop gaitedge), or use the live view's /calibrate page "
                  "instead, which works while the service runs.")
            return 1
        width, height = source.width, source.height

        def frames():
            try:
                for image, _ in source.frames():
                    yield image
            finally:
                source.close()
        print("Hold the checkerboard up to the camera and move it slowly through the "
              "whole picture: corners, edges, near and far, tilted. Ctrl+C when told it "
              f"has enough (or after {args.seconds:.0f} s).")

    session = LensSession(width, height, pattern)
    started, last_report = time.monotonic(), ""
    try:
        for image in frames():
            session.offer(image)
            if args.video:
                time.sleep(0.03)            # let the detector keep up with a file
            status = session.status()
            report = f"{status['views']} views, {status['coverage']:.0%} covered. {status['hint']}"
            if report != last_report:
                print(report, flush=True)
                last_report = report
            if not args.video and time.monotonic() - started > args.seconds:
                break
            if status["views"] >= 30:
                break
    except KeyboardInterrupt:
        pass
    try:
        model, problems, (before, after) = session.finish()
    except Exception as exc:  # noqa: BLE001
        print(f"not calibrated: {exc}")
        return 1
    print(f"lens: {model.describe()}")
    print(f"straight lines bowed {before:.1f} px before correction, {after:.2f} px after")
    for problem in problems:
        print(f"! {problem}")
    if model.error_px > 2 * GOOD_RMS_PX and not args.force:
        print("not saved: the fit is too loose to improve anything (use --force to keep it)")
        return 1
    path = model.save(args.out or geometry.lens_path(s))
    print(f"saved {path}; used for every walk from now on. Re-mark the floor only if "
          "you have not yet: existing marks are corrected automatically.")
    return 0


def cmd_cloud_check(args) -> int:
    """Prove the cloud settings work: write and read this device's status."""
    from datetime import datetime, timezone

    from .cloud import CloudSync

    s = _settings(args)
    if not s["cloud.enabled"]:
        print("cloud.enabled is false in the settings file; nothing to check")
        return 1
    try:
        cloud = CloudSync(s)
        cloud.firestore.set(f"{cloud.device_path}/checks/last", {
            "at": datetime.now(timezone.utc), "by": "gaitedge cloud-check"})
        back = cloud.firestore.get(f"{cloud.device_path}/checks/last")
        if not back:
            raise RuntimeError("wrote a test record but could not read it back")
        print(f"[ok ] Firebase project {cloud.firestore.project_id}: "
              f"wrote and read devices/{cloud.device_id}")
        commands = cloud.pending_commands()
        print(f"[ok ] dashboard commands readable ({len(commands)} pending)")
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] Firebase: {exc}")
        return 1
    if s["cloud.upload_video"]:
        try:
            cloud.cloudinary.ping()
            print(f"[ok ] Cloudinary account {s['cloud.cloudinary.cloud_name']} reachable")
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] Cloudinary: {exc}")
            return 1
    return 0


def cmd_doctor(args) -> int:
    from .doctor import run_checks

    return 0 if run_checks(_settings(args)) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gaitedge", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None,
                        help=f"settings file (default {DEFAULT_CONFIG} if present)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("bench", help="measure whether this device can analyse walks")
    p.add_argument("--clip", required=True, help="a recorded walk to measure with")
    p.add_argument("--frames", type=int, default=300, help="frames to time per model")
    p.add_argument("--models", default=None, help="comma-separated subset, e.g. full,lite")
    p.add_argument("--accuracy", action="store_true",
                   help="also analyse the whole clip with each model and compare")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("run", help="run the device service")
    run_mode = p.add_mutually_exclusive_group()
    run_mode.add_argument("--max-clips", type=int, default=None,
                          help="stop after N clips (testing)")
    run_mode.add_argument("--view-only", action="store_true",
                          help="maintenance mode: serve stored walks/people and "
                               "sync the cloud without opening the camera; "
                               "nothing new is recorded")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("record", help="record one walk now")
    p.add_argument("--seconds", type=float, default=30.0)
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("process", help="analyse a video file now")
    p.add_argument("video")
    p.add_argument("--out", default=None, help="output folder")
    p.add_argument("--no-overlay", action="store_true")
    p.set_defaults(func=cmd_process)

    p = sub.add_parser("status", help="queue, disk and last benchmark")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("doctor", help="check the install end to end")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("checkerboard", help="write a printable checkerboard for lens-calibrate")
    p.add_argument("--out", default="checkerboard.png")
    p.set_defaults(func=cmd_checkerboard)

    p = sub.add_parser("lens-calibrate", help="measure the lens's distortion (wide cameras)")
    p.add_argument("--video", default=None,
                   help="a recording of the board instead of the live camera")
    p.add_argument("--seconds", type=float, default=120.0, help="live: give up after this")
    p.add_argument("--pattern", default="9x6",
                   help="inner corners, columns x rows (9x6 for the printed board)")
    p.add_argument("--out", default=None, help="where to save (default: storage/lens.json)")
    p.add_argument("--force", action="store_true", help="save even a poor fit")
    p.set_defaults(func=cmd_lens_calibrate)

    p = sub.add_parser("cloud-check", help="test the Firebase and Cloudinary settings")
    p.set_defaults(func=cmd_cloud_check)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
