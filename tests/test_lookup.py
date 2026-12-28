"""Offline pilot regression. Requires the collection imports."""

import importlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import pandas as pd
from click.testing import CliRunner

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "collection"))
lookup = importlib.import_module("07_review_candidates")


class PilotTests(TestCase):
    def test_failed_pilot_lookup_survives_resume(self):
        def reply(url, params, timeout):
            latitude = int(params["location"].split(",")[0])
            data = {216: {"status": "UNKNOWN_ERROR"}, 998: {"status": "ZERO_RESULTS"}}
            response = Mock()
            response.json.return_value = data.get(
                latitude, {"status": "OK", "pano_id": f"p{latitude}"}
            )
            return response

        with TemporaryDirectory() as folder:
            root = Path(folder)
            pd.DataFrame(
                {
                    "location_id": [f"id{n}" for n in range(1000)],
                    "sampling_unit": "unit",
                    "city": "Town",
                    "lat": range(1000),
                    "lon": 0,
                }
            ).to_csv(root / "locations.csv", index=False)
            (root / "city_summary.csv").write_text("sampling_unit,region\nunit,R\n")
            args = ["--source", folder, "--output", folder, "--all-locations"]
            with (
                patch.object(lookup, "StreetViewClient"),
                patch.object(lookup.time, "sleep"),
                patch.object(lookup.requests.Session, "get", side_effect=reply) as get,
            ):
                for _ in range(2):
                    result = CliRunner().invoke(
                        lookup.main, args, catch_exceptions=False
                    )
                    self.assertEqual(result.exit_code, 0, result.output)
                    ledger = pd.read_csv(root / "location_ledger.csv", index_col="lat")
                    self.assertLessEqual(ledger.at[216, "rank_in_city"], 100)
                    self.assertEqual(ledger.at[216, "coverage_state"], "lookup_error")
                    self.assertEqual(ledger.at[998, "coverage_state"], "no_panorama")
                    self.assertEqual(get.call_count, 1003)

                ids = root / "unit-ids.csv"
                pd.read_csv(ids).drop(columns="lookup_status").to_csv(ids, index=False)
                result = CliRunner().invoke(lookup.main, args)
                self.assertIn("lacks row statuses", result.output)
                self.assertEqual(get.call_count, 1003)
