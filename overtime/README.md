# Over-Time Panel (2017–2026)

Longitudinal companion analysis to the 98-city Google Street View study.
Revisits the 9,000 major-road start coordinates (`trunk`, `primary`, `secondary`, `tertiary`) sampled in late 2017 by [`geosensing/streetsense`](https://github.com/geosensing/streetsense) across Bangkok, Dhaka, Jakarta, Lagos (1,000 each), and Wayne County, MI (5,000) at matching camera heading (`0°`).

## Reproduce offline

```sh
make overtime
```

[`overtime/scripts/analyze.py`](scripts/analyze.py) reads the frozen public ledgers ([`overtime/data/locations.csv.gz`](data/locations.csv.gz) and [`overtime/data/images.csv.gz`](data/images.csv.gz)) and regenerates `overtime/tabs/` and `overtime/figs/overtime_change.pdf`.

## Collection provenance

- **Baseline (2013–2017):** Coordinates, 2017 metadata, and YOLO11s + Muse (`muse-spark-1.3-contributor`) counts come from `geosensing/streetsense` (`outputs/revisit/starts.jsonl` and `outputs/muse/street_presence.jsonl`, commit `f0d287d`; archive photos on Harvard Dataverse, `doi:10.7910/DVN/L3HN0K`).
- **Follow-up (December 2026):**
  1. `scripts/collection/01_lookup.py` — Metadata-only lookup for all 9,000 starts (0 errors; 7,762 refreshed, 642 new coverage in Dhaka).
  2. `scripts/collection/02_acquire.py` — Downloaded 8,404 `640×640` `heading = 0°` images (7,762 refreshed + 642 Dhaka new coverage).
  3. `scripts/collection/03_detect.py` — Screened all 8,404 images with pinned YOLO11s (`conf = 0.15`, `imgsz = 640`; 2,384 positive).
  4. `scripts/collection/04_muse.py` — Scored all 2,384 detector-positive views with `muse-spark-1.3` using the identical `1×1` prompt (`prompt_sha256 = 4ea37ff9...`) and schema.
  5. `scripts/collection/05_export.py` — Exported the anonymized public ledgers into `overtime/data/`.
