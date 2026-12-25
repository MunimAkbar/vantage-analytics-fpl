"""Tests for the played-team part of src/evaluation/shadow_review.py.

Run: python -m unittest discover -s tests -t .
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.evaluation import shadow_review as sr


def fake_picks():
    picks = [{"element": i, "position": i, "multiplier": 1,
              "is_captain": i == 9, "is_vice_captain": i == 10} for i in range(1, 16)]
    return {"picks": picks, "active_chip": None,
            "entry_history": {"points": 55, "event_transfers_cost": 4}}


class AccountTeamTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        players = pd.DataFrame({"id": range(1, 16), "web_name": [f"P{i}" for i in range(1, 16)],
                                "team_name": "Club", "position": "MID"})
        players.to_csv(Path(self.tmp.name) / "players.csv", index=False)
        self.patch = mock.patch.object(sr, "DATA_PROCESSED_DIR", Path(self.tmp.name))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_picks_become_a_team(self):
        lock = pd.DataFrame({"player_id": [1, 9], "predicted_xPts": [3.0, 6.0]})
        team = sr.account_team_from_picks(fake_picks(), 17, lock)
        self.assertEqual((team["squad_role"] == "starting").sum(), 11)
        self.assertEqual(team.loc[team["is_captain"], "player_id"].item(), 9)
        self.assertEqual(team.loc[team["player_id"] == 13, "bench_order"].item(), 2)
        self.assertEqual(team["hits"].iloc[0], 1)
        self.assertEqual(team.loc[team["player_id"] == 9, "predicted_xPts"].item(), 6.0)
        self.assertTrue(pd.isna(team.loc[team["player_id"] == 2, "predicted_xPts"].item()))

    def test_same_team_compares_xi_and_captain(self):
        a = sr.account_team_from_picks(fake_picks(), 17, None)
        b = a.copy()
        self.assertTrue(sr.same_team(a, b))
        b.loc[b["player_id"] == 9, "is_captain"] = False
        b.loc[b["player_id"] == 10, "is_captain"] = True
        self.assertFalse(sr.same_team(a, b))
        c = a.copy()
        c.loc[c["player_id"] == 1, "squad_role"], c.loc[c["player_id"] == 12, "squad_role"] = "bench", "starting"
        self.assertFalse(sr.same_team(a, c))


if __name__ == "__main__":
    unittest.main()
