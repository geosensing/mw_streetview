"""Score detector-positive follow-up images with muse-spark-1.3 (1x1 protocol)."""

import argparse
import base64
import hashlib
import io
import json
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

MUSECLIENT_SRC = Path("/Users/soodoku/Documents/GitHub/gojiplus/museclient/src")
if MUSECLIENT_SRC.exists() and str(MUSECLIENT_SRC) not in sys.path:
    sys.path.insert(0, str(MUSECLIENT_SRC))

from museclient import Client  # noqa: E402

BASELINE_PROMPT_SHA = "4ea37ff9343e096e6fba71022c32036c8b3bc28db20e6556556e122737038f4a"


def encode_1x1_jpeg(path: Path) -> str:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_protocol(protocol_dir: Path) -> tuple[str, dict]:
    prompt_raw = (protocol_dir / "prompt.txt").read_text().strip()
    prompt_text = prompt_raw.format(cols=1, rows=1, n=1)
    sha = hashlib.sha256(prompt_text.encode()).hexdigest()
    if sha != BASELINE_PROMPT_SHA:
        raise ValueError(
            f"Prompt SHA mismatch: got {sha}, expected {BASELINE_PROMPT_SHA}"
        )
    schema = json.loads((protocol_dir / "response_schema.json").read_text())
    return prompt_text, schema


def load_done(out_path: Path) -> dict[str, dict]:
    done = {}
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                rec = json.loads(line)
                done[rec["location_id"]] = rec
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("overtime/work/followup"))
    parser.add_argument("--protocol", type=Path, default=Path("paper/protocol"))
    parser.add_argument("--model", default="muse-spark-1.3")
    parser.add_argument("--cap-usd", type=float, default=15.0)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    prompt_text, schema = load_protocol(args.protocol)
    folder = args.folder.resolve()

    det_db = sqlite3.connect(f"file:{folder / 'detections.sqlite'}?mode=ro", uri=True)
    det_db.execute(
        "ATTACH DATABASE ? AS acq",
        (f"file:{folder / 'acquisition.sqlite'}?mode=ro",),
    )
    missing = det_db.execute(
        "SELECT count(*) FROM acq.calls c LEFT JOIN detections d "
        "ON c.location_id = d.location_id AND c.sha256 = d.sha256 "
        "WHERE c.status = 'ready' AND d.location_id IS NULL"
    ).fetchone()[0]
    if missing:
        raise ValueError(f"{missing} ready images still need detection")
    records = det_db.execute(
        "SELECT d.location_id, c.city, c.start_id, d.sha256, d.n_person "
        "FROM detections d JOIN acq.calls c "
        "ON c.location_id = d.location_id AND c.sha256 = d.sha256 "
        "WHERE c.status = 'ready' AND d.n_person >= 1 "
        "ORDER BY c.city, c.start_id"
    ).fetchall()
    det_db.close()

    if args.limit is not None:
        records = records[: args.limit]
    if not records:
        raise ValueError("No detector-positive images available")

    out_path = folder / "muse_counts.jsonl"
    done = load_done(out_path)
    pending = []
    for rec in records:
        loc, _, _, sha, _ = rec
        cached = done.get(loc)
        if cached is not None:
            if (
                cached.get("model") != args.model
                or cached.get("sha256") != sha
                or cached.get("prompt_sha256") != BASELINE_PROMPT_SHA
            ):
                raise ValueError(
                    f"Cached Muse record for {loc} does not match requested "
                    f"model/image/prompt; use a fresh output directory."
                )
            continue
        pending.append(rec)
    print(
        f"Model={args.model} total_pos={len(records)} "
        f"already_done={len(records) - len(pending)} pending={len(pending)} "
        f"cap=${args.cap_usd:.2f}",
        flush=True,
    )
    if not pending:
        return

    workdir = folder / f"muse_cache_{args.model}"
    client = Client(model=args.model, cap_usd=args.cap_usd, workdir=str(workdir))
    images_dir = folder / "images"

    def score_one(rec):
        loc, city, start_id, sha, n_person = rec
        img_path = images_dir / f"{loc}.jpg"
        b64 = encode_1x1_jpeg(img_path)
        answer = client.complete(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
            schema=schema,
            max_completion_tokens=4000,
            reasoning_effort="low",
        )
        items = answer["items"]
        if len(items) != 1 or items[0]["slot"] != 1:
            raise ValueError(f"Unexpected items for {loc}: {items}")
        item = items[0]
        return {
            "location_id": loc,
            "city": city,
            "start_id": int(start_id),
            "sha256": sha,
            "n_person": int(n_person),
            "model": args.model,
            "prompt_sha256": BASELINE_PROMPT_SHA,
            "women_count": int(item["women_count"]),
            "men_count": int(item["men_count"]),
            "women_twowheeler": int(item["women_twowheeler"]),
            "men_twowheeler": int(item["men_twowheeler"]),
            "unclear_count": int(item["unclear_count"]),
        }

    t0 = time.monotonic()
    saved = 0
    failed = 0
    with out_path.open("a") as stream, ThreadPoolExecutor(
        max_workers=args.workers
    ) as pool:
        futures = {pool.submit(score_one, rec): rec[0] for rec in pending}
        from concurrent.futures import as_completed

        for fut in as_completed(futures):
            loc = futures[fut]
            try:
                row = fut.result()
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                saved += 1
            except Exception as exc:
                failed += 1
                print(f"FAILED {loc}: {exc}", flush=True)
            total = saved + failed
            if total % 100 == 0 or total == len(pending):
                elapsed = time.monotonic() - t0
                spend = client.spend()["reported_usd"]
                print(
                    f"progress: {total}/{len(pending)} saved={saved} "
                    f"failed={failed} spend=${spend:.4f} ({elapsed:.1f}s)",
                    flush=True,
                )

    final_spend = client.spend()["reported_usd"]
    print(
        f"Done: saved={saved} failed={failed} total_spend=${final_spend:.4f}",
        flush=True,
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
