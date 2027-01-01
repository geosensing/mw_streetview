# /// script
# requires-python = ">=3.11"
# dependencies = ["ultralytics==8.4.215"]
# ///
"""Screen follow-up Street View images with pinned YOLO11s (conf=0.15, imgsz=640)."""

import argparse
import csv
import gzip
import hashlib
import json
import sqlite3
import time
from pathlib import Path

from ultralytics import YOLO

WEIGHTS_SHA = "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
DEFAULT_WEIGHTS = Path(
    "/Users/soodoku/Documents/GitHub/geosensing/streetsight/"
    "data/cities/google_images/person_detector/yolo11s.pt"
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path("overtime/work/followup"),
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if digest(args.weights) != WEIGHTS_SHA:
        raise ValueError(f"Unexpected YOLO11s weights at {args.weights}")
    model = YOLO(str(args.weights))
    if model.names[0] != "person":
        raise ValueError("Expected COCO class 0 to be person")

    acq_db = sqlite3.connect(
        f"file:{args.folder / 'acquisition.sqlite'}?mode=ro", uri=True
    )
    rows = acq_db.execute(
        "SELECT location_id, city, start_id, sha256 FROM calls "
        "WHERE status = 'ready' ORDER BY city, start_id"
    ).fetchall()
    acq_db.close()
    if args.limit is not None:
        rows = rows[: args.limit]

    det_db = sqlite3.connect(args.folder / "detections.sqlite")
    det_db.execute(
        "CREATE TABLE IF NOT EXISTS detections "
        "(location_id TEXT PRIMARY KEY, sha256 TEXT, n_person INTEGER, boxes TEXT)"
    )
    cached = dict(det_db.execute("SELECT location_id, sha256 FROM detections"))
    pending = []
    for loc, city, start_id, sha in rows:
        if cached.get(loc) == sha:
            continue
        if loc in cached:
            raise ValueError(f"Cached image hash differs for {loc}")
        pending.append((loc, city, start_id, sha))

    print(
        f"Total ready={len(rows)} cached={len(rows) - len(pending)} "
        f"pending={len(pending)}"
    )
    t0 = time.monotonic()
    images_dir = args.folder / "images"
    for i in range(0, len(pending), args.batch_size):
        chunk = pending[i : i + args.batch_size]
        paths = []
        for loc, _, _, sha in chunk:
            p = images_dir / f"{loc}.jpg"
            if digest(p) != sha:
                raise ValueError(f"Image hash mismatch for {loc}")
            paths.append(str(p))
        results = model.predict(
            paths,
            classes=[0],
            conf=0.15,
            iou=0.7,
            imgsz=640,
            device="cpu",
            verbose=False,
        )
        with det_db:
            for (loc, _, _, sha), res in zip(chunk, results, strict=True):
                boxes = [
                    {"xyxy": xy, "score": score}
                    for xy, score in zip(
                        res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), strict=True
                    )
                ]
                det_db.execute(
                    "INSERT INTO detections VALUES (?,?,?,?)",
                    (loc, sha, len(boxes), json.dumps(boxes)),
                )
        done = min(i + args.batch_size, len(pending))
        if done % 512 == 0 or done == len(pending):
            elapsed = time.monotonic() - t0
            print(f"detected: {done}/{len(pending)} ({elapsed:.1f}s)", flush=True)

    counts = dict(det_db.execute("SELECT location_id, n_person FROM detections"))
    det_db.close()
    if args.limit is None:
        out_path = args.folder / "detector.csv.gz"
        with gzip.open(out_path, "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["location_id", "city", "start_id", "sha256", "n_person"])
            for loc, city, start_id, sha in rows:
                writer.writerow([loc, city, start_id, sha, counts[loc]])
        pos = sum(counts[r[0]] > 0 for r in rows)
        print(
            f"Saved {out_path}: {len(rows)} screened, "
            f"{pos} positive ({100 * pos / len(rows):.1f}%)"
        )


if __name__ == "__main__":
    main()
