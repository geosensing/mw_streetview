"""Export frozen public overtime ledgers from streetsense baseline and 2026 followup."""

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

MUSE_COLS = [
    "women_count",
    "men_count",
    "women_twowheeler",
    "men_twowheeler",
    "unclear_count",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--streetsense",
        type=Path,
        default=Path("/Users/soodoku/Documents/GitHub/geosensing/streetsense"),
    )
    parser.add_argument("--work", type=Path, default=Path("overtime/work"))
    parser.add_argument("--out", type=Path, default=Path("overtime/data"))
    args = parser.parse_args()

    lookup = pd.read_csv(args.work / "revisit/lookup.csv.gz", keep_default_na=False)
    assert len(lookup) == 9000
    assert not lookup.duplicated(["city", "start_id"]).any()

    # Anonymize raw pano IDs into integer keys, mirroring scripts/export_records.py
    all_panos = pd.concat([lookup.archive_pano_id, lookup.new_pano_id])
    codes, uniques = pd.factorize(all_panos.mask(all_panos.eq("")))
    n = len(lookup)
    loc_out = lookup[
        [
            "city",
            "start_id",
            "segment_id",
            "road_type",
            "start_lat",
            "start_long",
            "archive_month",
            "new_month",
            "snap_distance_m",
            "refresh_state",
        ]
    ].copy()
    loc_out["archive_pano_key"] = pd.array(codes[:n] + 1, dtype="Int64")
    loc_out.loc[codes[:n] == -1, "archive_pano_key"] = pd.NA
    loc_out["new_pano_key"] = pd.array(codes[n:] + 1, dtype="Int64")
    loc_out.loc[codes[n:] == -1, "new_pano_key"] = pd.NA

    args.out.mkdir(parents=True, exist_ok=True)
    loc_out.to_csv(
        args.out / "locations.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    # Baseline wave from streetsense/outputs/muse/street_presence.jsonl
    base = pd.read_json(
        args.streetsense / "outputs/muse/street_presence.jsonl", lines=True
    )
    base = base.merge(
        lookup[["city", "start_id", "road_type", "refresh_state"]],
        on=["city", "start_id"],
        how="left",
        validate="one_to_one",
    )
    base["wave"] = "baseline"
    base["capture_month"] = base["capture_month"].fillna("").astype(str)
    base["capture_year"] = base["capture_month"].str[:4]
    base["heading"] = 0
    for col in MUSE_COLS:
        base[col] = base[col].astype("Int64")
    base["n_person"] = base["n_person"].astype("Int64")

    # Follow-up wave from acquisition.sqlite + detector.csv.gz + muse_counts.jsonl
    acq_db = sqlite3.connect(
        f"file:{args.work / 'followup/acquisition.sqlite'}?mode=ro", uri=True
    )
    acq = pd.read_sql_query(
        "SELECT location_id, city, start_id, heading, refresh_state, new_month "
        "FROM calls WHERE status = 'ready'",
        acq_db,
    )
    acq_db.close()

    det = pd.read_csv(args.work / "followup/detector.csv.gz")
    muse_rows = [
        json.loads(line)
        for line in (args.work / "followup/muse_counts.jsonl").open()
        if line.strip()
    ]
    muse = pd.DataFrame(muse_rows).drop_duplicates(subset=["location_id"], keep="last")
    assert muse["model"].nunique() == 1, "Mixed models in follow-up Muse ledger"
    assert (
        muse["prompt_sha256"].nunique() == 1
    ), "Mixed prompt hashes in follow-up Muse ledger"

    fup = acq.merge(
        det[["location_id", "sha256", "n_person"]],
        on="location_id",
        how="left",
        validate="one_to_one",
    )
    assert fup["n_person"].notna().all(), "Missing detector counts in follow-up"
    pos_ids = set(fup.loc[fup.n_person.ge(1), "location_id"])
    missing_muse = pos_ids - set(muse.location_id)
    assert not missing_muse, f"Missing {len(missing_muse)} follow-up Muse counts"

    fup = fup.merge(
        muse[["location_id", "sha256", *MUSE_COLS]],
        on="location_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_muse"),
    )
    scored = fup["sha256_muse"].notna()
    assert (
        fup.loc[scored, "sha256"].eq(fup.loc[scored, "sha256_muse"]).all()
    ), "Image hash mismatch between detector and Muse counts"
    fup = fup.merge(
        lookup[["city", "start_id", "road_type"]],
        on=["city", "start_id"],
        how="left",
        validate="one_to_one",
    )
    fup["wave"] = "followup"
    fup["capture_month"] = fup["new_month"].fillna("").astype(str)
    fup["capture_year"] = fup["capture_month"].str[:4]
    for col in MUSE_COLS:
        fup[col] = fup[col].astype("Int64")
    fup["n_person"] = fup["n_person"].astype("Int64")

    cols = [
        "city",
        "start_id",
        "wave",
        "refresh_state",
        "road_type",
        "heading",
        "capture_month",
        "capture_year",
        "n_person",
        *MUSE_COLS,
    ]
    images = pd.concat([base[cols], fup[cols]], ignore_index=True).sort_values(
        ["city", "start_id", "wave"]
    )
    images.to_csv(
        args.out / "images.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        f"Exported {len(loc_out)} locations and {len(images)} image rows "
        f"(baseline={len(base)}, followup={len(fup)}) to {args.out}"
    )


if __name__ == "__main__":
    main()
