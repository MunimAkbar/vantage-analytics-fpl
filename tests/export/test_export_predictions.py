"""Tests for src/export/export_predictions.py.

Run: python -m unittest discover -s tests -t .
"""

import os
import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd

from src.export import export_predictions as ep


def write_inputs(d: Path, deadline: str, next_gw: int = 18, xcol: str = "xPts", model: str = "v1"):
    pd.DataFrame({"gameweek_id": [17, 18], "deadline_time": ["2026-12-26T11:00:00Z", deadline],
                  "is_next": [False, True]}).to_csv(d / "gameweeks.csv", index=False)
    pd.DataFrame({"team_id": [1, 2], "short_name": ["ARS", "AVL"]}).to_csv(d / "teams.csv", index=False)
    pd.DataFrame({"id": [10, 20, 30], "web_name": ["A", "B", "C"], "team_name": ["Arsenal"] * 3,
                  "position": ["MID", "FWD", "DEF"], "now_cost": [8.0, 9.5, 5.0],
                  xcol: [4.0, 6.123, 2.0], "p_start": [0.9, 1.0, 0.5], "next_gameweek_id": [next_gw] * 3,
                  "next_opponent_team": [2, 2, None], "next_fixture_difficulty": [3, 3, None],
                  "fixture_run_difficulty": [2.8, 2.8, 3.0]}).to_csv(d / f"predictions_{model}.csv", index=False)


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.out = self.d / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def test_contract_columns_and_order(self):
        write_inputs(self.d, "2099-01-01T00:00:00Z")
        [path] = ep.export(["v1"], out_dir=self.out, processed_dir=self.d)
        df = pd.read_csv(path)
        self.assertEqual(list(df.columns), ep.CONTRACT)
        self.assertEqual(df["web_name"].tolist(), ["B", "A", "C"])   # sorted by xPts
        self.assertEqual(df.loc[0, "xPts"], 6.12)
        self.assertEqual(df.loc[0, "next_opponent"], "AVL")
        self.assertEqual(path.name, "gw18_v1.csv")

    def test_v2_column_name(self):
        write_inputs(self.d, "2099-01-01T00:00:00Z", xcol="xPts_v2", model="v2")
        self.assertEqual(len(ep.export(["v2"], out_dir=self.out, processed_dir=self.d)), 1)

    def test_skips_predictions_for_another_gameweek(self):
        write_inputs(self.d, "2099-01-01T00:00:00Z", next_gw=3)
        self.assertEqual(ep.export(["v1"], out_dir=self.out, processed_dir=self.d), [])

    def test_skips_predictions_written_after_deadline(self):
        write_inputs(self.d, "2000-01-01T00:00:00Z")
        self.assertEqual(ep.export(["v1"], out_dir=self.out, processed_dir=self.d), [])

    def test_never_overwrites_without_force(self):
        write_inputs(self.d, "2099-01-01T00:00:00Z")
        [path] = ep.export(["v1"], out_dir=self.out, processed_dir=self.d)
        path.write_text("keep me")
        self.assertEqual(ep.export(["v1"], out_dir=self.out, processed_dir=self.d), [])
        self.assertEqual(path.read_text(), "keep me")
        self.assertEqual(len(ep.export(["v1"], force=True, out_dir=self.out, processed_dir=self.d)), 1)

    def test_generated_time_is_the_predictions_file_time(self):
        write_inputs(self.d, "2099-01-01T00:00:00Z")
        then = time.time() - 3600
        os.utime(self.d / "predictions_v1.csv", (then, then))
        [path] = ep.export(["v1"], out_dir=self.out, processed_dir=self.d)
        stamp = pd.to_datetime(pd.read_csv(path)["generated_at_utc"].iloc[0])
        self.assertLess(abs(stamp.timestamp() - then), 2)


if __name__ == "__main__":
    unittest.main()
