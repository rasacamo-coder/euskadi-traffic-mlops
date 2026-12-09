"""CLI entrypoint for ingesting Open Data Euskadi traffic incidences."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date

from traffic_mlops.ingestion.loader import TrafficDataLoader

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Open Data Euskadi traffic incidences.")
    parser.add_argument("--date", type=str, default=None, help="Single date YYYY-MM-DD to ingest.")
    parser.add_argument("--days", type=int, default=14, help="Number of past days to backfill.")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=15,
        help="Max API pages per day (20 items/page).",
    )
    args = parser.parse_args()

    loader = TrafficDataLoader()
    if args.date:
        target = date.fromisoformat(args.date)
        result = loader.ingest_date(target, max_pages=args.max_pages)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        results = loader.backfill_last_n_days(days=args.days, max_pages_per_day=args.max_pages)
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
