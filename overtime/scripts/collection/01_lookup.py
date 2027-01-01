"""Check current Google Street View metadata for all 9,000 streetsense starts."""

import json
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import click
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

METADATA_URL = "https://maps.googleapis.com/maps/api/streetview/metadata"
NO_ERROR_STATUSES = {"OK", "ZERO_RESULTS", "NOT_FOUND"}
LOOKUP_COLUMNS = [
    "city",
    "start_id",
    "new_status",
    "new_pano_id",
    "new_month",
    "new_lat",
    "new_lon",
    "snap_distance_m",
    "lookup_utc",
]


@contextmanager
def atomic_path(target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    os.close(fd)
    tmp = Path(raw)
    try:
        yield tmp
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(dlambda / 2) ** 2
    return 2 * 6_371_000 * asin(sqrt(a))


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


def classify_refresh(row) -> str:
    if row.new_status == "UNKNOWN_ERROR":
        return "lookup_error"
    if row.new_status != "OK":
        return "no_panorama"
    old_pano = row.archive_pano_id or ""
    if not old_pano:
        return "new_coverage"
    if row.new_pano_id == old_pano:
        return "unchanged_pano"
    old_month = row.archive_month or ""
    new_month = row.new_month or ""
    if len(old_month) >= 7 and len(new_month) >= 7 and new_month > old_month:
        return "refreshed"
    return "different_pano_not_newer"


@click.command()
@click.option(
    "--streetsense",
    type=click.Path(path_type=Path, exists=True, file_okay=False),
    default=Path("../streetsense"),
    show_default=True,
)
@click.option(
    "--output",
    type=click.Path(path_type=Path),
    default=Path("overtime/work/revisit"),
    show_default=True,
)
@click.option("--env-file", type=click.Path(path_type=Path), default=None)
@click.option("--workers", type=int, default=24, show_default=True)
@click.option("--city", "cities", multiple=True, help="Restrict to specific cities.")
def main(streetsense, output, env_file, workers, cities):
    starts_path = streetsense / "outputs" / "revisit" / "starts.jsonl"
    if not starts_path.is_file():
        raise click.ClickException(f"Missing baseline starts file: {starts_path}")

    starts = pd.DataFrame(json.loads(line) for line in starts_path.open())
    if cities:
        starts = starts[starts.city.isin(cities)].copy()
        if starts.empty:
            raise click.ClickException(f"No matching rows for cities: {cities}")

    key = load_api_key(env_file)
    output.mkdir(parents=True, exist_ok=True)
    local = threading.local()

    def request_once(row):
        if not hasattr(local, "http"):
            local.http = requests.Session()
            retry = Retry(
                total=3,
                backoff_factor=0.5,
                status_forcelist=[429, 500, 502, 503, 504],
            )
            local.http.mount("https://", HTTPAdapter(max_retries=retry))
        try:
            reply = local.http.get(
                METADATA_URL,
                params={"key": key, "location": f"{row.start_lat},{row.start_long}"},
                timeout=15,
            )
            reply.raise_for_status()
            data = reply.json()
        except (requests.RequestException, ValueError) as exc:
            raise click.ClickException(type(exc).__name__) from None
        status = data.get("status")
        if status == "UNKNOWN_ERROR":
            return None
        if status not in NO_ERROR_STATUSES or (
            status == "OK" and not data.get("pano_id")
        ):
            raise click.ClickException(
                f"Invalid metadata response ({status}): {data.get('error_message', '')}"
            )
        loc = data.get("location") or {}
        lat = loc.get("lat")
        lon = loc.get("lng")
        snap = (
            round(haversine_m(row.start_lat, row.start_long, lat, lon), 2)
            if lat is not None and lon is not None
            else ""
        )
        return (
            row.city,
            row.start_id,
            status,
            data.get("pano_id", ""),
            data.get("date", ""),
            "" if lat is None else lat,
            "" if lon is None else lon,
            snap,
            datetime.now(UTC).isoformat(),
        )

    def lookup(row):
        for attempt in range(4):
            result = request_once(row)
            if result is not None:
                return result
            time.sleep(2**attempt)
        return (
            row.city,
            row.start_id,
            "UNKNOWN_ERROR",
            "",
            "",
            "",
            "",
            "",
            datetime.now(UTC).isoformat(),
        )

    parts = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for city_name, group in starts.groupby("city", sort=True):
            checkpoint = output / f"{city_name}-lookup.csv"
            if checkpoint.exists():
                cached = pd.read_csv(checkpoint, keep_default_na=False)
                if cached.start_id.astype(int).tolist() != group.start_id.tolist():
                    raise click.ClickException(f"Unexpected checkpoint {checkpoint}")
                click.echo(f"{city_name}: loaded {len(cached)} cached lookups")
                parts.append(cached)
                continue
            t0 = time.monotonic()
            rows = list(pool.map(lookup, group.itertuples(index=False)))
            df_city = pd.DataFrame(rows, columns=LOOKUP_COLUMNS)
            with atomic_path(checkpoint) as tmp:
                df_city.to_csv(tmp, index=False)
            elapsed = time.monotonic() - t0
            click.echo(f"{city_name}: queried {len(df_city)} starts in {elapsed:.1f}s")
            parts.append(df_city)

    looked_up = pd.concat(parts, ignore_index=True)
    looked_up["start_id"] = looked_up["start_id"].astype(int)
    merged = starts.merge(
        looked_up, on=["city", "start_id"], how="left", validate="one_to_one"
    )
    for col in ("archive_pano_id", "archive_month", "new_pano_id", "new_month"):
        merged[col] = merged[col].fillna("").astype(str)
    merged["refresh_state"] = [
        classify_refresh(row) for row in merged.itertuples(index=False)
    ]

    with atomic_path(output / "lookup.csv.gz") as tmp:
        merged.to_csv(tmp, index=False, compression={"method": "gzip", "mtime": 0})

    summary = pd.crosstab(merged.city, merged.refresh_state)
    summary["total"] = summary.sum(axis=1)
    with atomic_path(output / "refresh_summary.csv") as tmp:
        summary.to_csv(tmp)

    click.echo("\nRefresh summary by city:")
    click.echo(summary.to_string())


if __name__ == "__main__":
    main()
