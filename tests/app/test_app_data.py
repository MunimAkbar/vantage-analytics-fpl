"""Tests for app/data.py, against the committed records and exports.

Run: python -m unittest discover -s tests -t .
"""

import unittest

import pandas as pd

from app import data


class AppDataTest(unittest.TestCase):
    def test_head_to_head_totals(self):
        h = data.head_to_head()
        self.assertEqual(h.ai_total.iloc[-1], h.ai_points.sum())
        self.assertTrue((h.winner[h.margin_ai_minus_human > 0] == "AI").all())

    def test_latest_lock_has_one_captain(self):
        lock = data.load_lock(max(data.lock_files()))
        self.assertEqual(len(lock), 15)
        self.assertEqual(int(lock.is_captain.sum()), 1)
        self.assertEqual(int((lock.squad_role == "starting").sum()), 11)

    def test_prediction_record_has_no_duplicate_rows(self):
        rec = data.prediction_record()
        self.assertFalse(rec.duplicated(["gameweek", "team"]).any())

    def test_gw17_played_team_is_the_simulator_xi(self):
        played = data.account_team(17)
        lock = data.load_lock(17)
        self.assertEqual(data.formation(played), "3-4-3")
        self.assertEqual(data.formation(lock), "5-3-2")
        self.assertFalse(data.same_team(played, lock))
        self.assertEqual(played[played.is_captain].web_name.item(), "Calvert-Lewin")
        self.assertIn("Monte Carlo", data.decision_note(17))
        self.assertIsNone(data.decision_note(1))

    def test_v1_exports_found(self):
        self.assertTrue(data.prediction_files("v1"))

    def test_check_squad(self):
        ok = pd.DataFrame({"position": ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3,
                           "team_name": [f"T{i % 6}" for i in range(15)]})
        self.assertEqual(data.check_squad(ok), [])
        bad = ok.assign(team_name="Arsenal")
        self.assertTrue(any("at most 3" in p for p in data.check_squad(bad)))
        self.assertTrue(data.check_squad(ok.head(14)))


if __name__ == "__main__":
    unittest.main()
