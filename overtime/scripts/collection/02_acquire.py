"""Download follow-up heading=0 Street View images for refreshed/new_coverage starts."""

import hashlib
import io
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import click
import pandas as pd
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

IMAGE_URL = "https://maps.googleapis.com/maps/api/streetview"


def load_api_key(env_file: Path | None) -> str:
    if os.getenv("GOOGLE_STREETVIEW_API_KEY"):
        return os.environ["GOOGLE_STREETVIEW_API_KEY"]
    candidates = [env_file] if env_file else [Path(".env"), Path("../streetsight/.env")]
    for path in candidates:
        if path and path.is_file():
            for line in path.read_text().splitlines():
                stripped = line.strip()
                if stripped.startswith("GOOGLE_STREETVIEW_API_KEY="):
                    value = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                    if value:
                        return value
    raise click.ClickException(
        "GOOGLE_STREETVIEW_API_KEY not found in environment or .env"
    )


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path)
    db.execute(
        """CREATE TABLE IF NOT EXISTS calls (
            location_id TEXT PRIMARY KEY,
            city TEXT,
            start_id INTEGER,
            pano_id TEXT,
            heading INTEGER,
            pitch INTEGER,
            fov INTEGER,
            refresh_state TEXT,
            new_month TEXT,
            issued_utc TEXT,
            status TEXT,
            http_status INTEGER,
            sha256 TEXT,
            bytes INTEGER,
            error TEXT
        )"""
    )
    db.commit()
    return db


@click.command()
@click.option(
    "--lookup",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    default=Path("overtime/work/revisit/lookup.csv.gz"),
    show_default=True,
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("overtime/work/followup"),
    show_default=True,
)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@click.option("--include-dhaka-new/--no-include-dhaka-new", default=True)
@click.option("--workers", type=int, default=16, show_default=True)
@click.option("--max-calls", type=int, default=9000, show_default=True)
@click.option("--limit", type=int, default=None, help="Optional cap for pilot runs.")
def main(lookup, output, env_file, include_dhaka_new, workers, max_calls, limit):
    df = pd.read_csv(lookup, keep_default_na=False)
    keep = df.refresh_state.eq("refreshed")
    if include_dhaka_new:
        keep = keep | (df.city.eq("dhaka") & df.refresh_state.eq("new_coverage"))
    roster = df.loc[keep].copy()
    roster["location_id"] = [
        f"{row.city}_{int(row.start_id):04d}" for row in roster.itertuples(index=False)
    ]
    roster = roster.sort_values(["city", "start_id"]).reset_index(drop=True)
    if limit is not None:
        roster = roster.iloc[:limit].copy()

    db = init_db(output / "acquisition.sqlite")
    done = {
        r[0]
        for r in db.execute(
            "SELECT location_id FROM calls WHERE status IN ('ready', 'unavailable')"
        )
    }
    pending = roster[~roster.location_id.isin(done)].copy()
    already_issued = db.execute("SELECT count(*) FROM calls").fetchone()[0]
    if already_issued + len(pending) > max_calls:
        raise click.ClickException(
            f"Refusing to exceed --max-calls={max_calls} "
            f"(already={already_issued}, pending={len(pending)})"
        )
    click.echo(
        f"Roster={len(roster)} already_done={len(done)} pending={len(pending)} "
        f"(cap={max_calls})"
    )
    if pending.empty:
        return

    key = load_api_key(env_file)
    images_dir = output / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def fetch_one(row):
        if not hasattr(local, "http"):
            local.http = requests.Session()
            retry = Retry(
                total=3,
                backoff_factor=0.5,
                status_forcelist=[429, 500, 502, 503, 504],
            )
            local.http.mount("https://", HTTPAdapter(max_retries=retry))
        params = {
            "pano": row.new_pano_id,
            "heading": 0,
            "pitch": 0,
            "fov": 90,
            "size": "640x640",
            "return_error_code": "true",
            "key": key,
        }
        issued = datetime.now(UTC).isoformat()
        try:
            resp = local.http.get(IMAGE_URL, params=params, timeout=30)
        except requests.RequestException as exc:
            return (row, issued, "error", None, None, None, type(exc).__name__)
        if resp.status_code == 404:
            return (row, issued, "unavailable", 404, None, None, "HTTP 404")
        if resp.status_code != 200:
            return (
                row,
                issued,
                "error",
                resp.status_code,
                None,
                None,
                f"HTTP {resp.status_code}",
            )
        ctype = resp.headers.get("Content-Type", "")
        if "image" not in ctype:
            return (row, issued, "error", 200, None, None, f"content-type:{ctype}")
        data = resp.content
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
        except Exception as exc:
            return (row, issued, "error", 200, None, None, f"corrupt:{exc}")
        digest = hashlib.sha256(data).hexdigest()
        target = images_dir / f"{row.location_id}.jpg"
        tmp = images_dir / f".{row.location_id}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, target)
        return (row, issued, "ready", 200, digest, len(data), None)

    t0 = time.monotonic()
    completed = 0
    ready = 0
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (
            row,
            issued,
            status,
            http_status,
            digest,
            nbytes,
            err,
        ) in pool.map(fetch_one, pending.itertuples(index=False)):
            db.execute(
                """INSERT OR REPLACE INTO calls VALUES
                (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    row.location_id,
                    row.city,
                    int(row.start_id),
                    row.new_pano_id,
                    0,
                    0,
                    90,
                    row.refresh_state,
                    row.new_month,
                    issued,
                    status,
                    http_status,
                    digest,
                    nbytes,
                    err,
                ),
            )
            completed += 1
            if status == "ready":
                ready += 1
            elif status == "error":
                errors += 1
            if completed % 100 == 0 or completed == len(pending):
                db.commit()
            if completed % 500 == 0 or completed == len(pending):
                elapsed = time.monotonic() - t0
                click.echo(
                    f"progress: {completed}/{len(pending)} ready={ready} "
                    f"errors={errors} ({elapsed:.1f}s)"
                )
    db.commit()

    summary = pd.read_sql_query(
        "SELECT city, status, count(*) AS n FROM calls GROUP BY city, status "
        "ORDER BY city, status",
        db,
    )
    click.echo("\nAcquisition summary:")
    click.echo(summary.to_string(index=False))


if __name__ == "__main__":
    main()
