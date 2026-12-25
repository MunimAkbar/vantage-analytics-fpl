"""Tests for src/simulation/simulate_gameweek.py.

Run: python -m unittest discover -s tests -t .
"""

import unittest

import numpy as np
import pandas as pd

from src.simulation.simulate_gameweek import (
    NOT_PLAYED, PLAYED_60, SUB, Settings, Simulation, _draw_categorical,
    apply_playing_calibration, fit_playing_calibration, fit_team_ratings,
    simulate, squad_points, team_matches,
)


def flat_bonus_table(p_zero=1.0):
    t = np.zeros((4, 2, 3, 3, 2, 3, 4))
    t[..., 0] = p_zero
    t[..., 3] = 1 - p_zero
    return t


def inputs_frame(rows):
    base = dict(p60=1.0, psub=0.0, xg90=0.0, xa90=0.0, f60=1.0, fsub=0.3,
                dc60=0.0, dcsub=0.0, yellow=0.0, saves90=0.0, goal_factor=1.0, assist_factor=1.0)
    return pd.DataFrame([{**base, **r} for r in rows])


class ScoringTest(unittest.TestCase):
    def test_clean_sheet_when_opponent_cannot_score(self):
        inputs = inputs_frame([
            {"id": 1, "team": 1, "position": "DEF"},
            {"id": 2, "team": 1, "position": "MID"},
            {"id": 3, "team": 2, "position": "FWD"},
        ])
        lambdas = pd.DataFrame({"id": [10], "team_h": [1], "team_a": [2], "lambda_h": [0.0], "lambda_a": [0.0]})
        sim = simulate(inputs, lambdas, flat_bonus_table(), 0.9, 0.03, Settings(), n_sims=200)
        np.testing.assert_array_equal(sim.points[:, 0], 6)  # 2 minutes + 4 clean sheet
        np.testing.assert_array_equal(sim.points[:, 1], 3)  # 2 + 1
        np.testing.assert_array_equal(sim.points[:, 2], 2)  # forwards get no clean sheet

    def test_player_who_does_not_play_scores_zero(self):
        inputs = inputs_frame([{"id": 1, "team": 1, "position": "FWD", "p60": 0.0, "xg90": 5.0},
                               {"id": 2, "team": 2, "position": "DEF"}])
        lambdas = pd.DataFrame({"id": [10], "team_h": [1], "team_a": [2], "lambda_h": [3.0], "lambda_a": [0.0]})
        sim = simulate(inputs, lambdas, flat_bonus_table(0.0), 0.9, 0.03, Settings(), n_sims=300)
        self.assertTrue((sim.points[:, 0] == 0).all())
        self.assertTrue((sim.state[:, 0] == NOT_PLAYED).all())

    def test_goals_follow_lambda_and_clean_sheets_match_goals(self):
        inputs = inputs_frame([{"id": 1, "team": 1, "position": "FWD", "xg90": 0.5},
                               {"id": 2, "team": 2, "position": "GK"}])
        lambdas = pd.DataFrame({"id": [10], "team_h": [1], "team_a": [2], "lambda_h": [1.5], "lambda_a": [0.2]})
        sim = simulate(inputs, lambdas, flat_bonus_table(), 0.9, 0.0, Settings(), n_sims=20000, seed=3)
        home_goals = sim.goals[10][0]
        self.assertAlmostEqual(home_goals.mean(), 1.5, delta=0.05)
        # The only home player takes every goal: 4 points each, plus 2 for minutes.
        np.testing.assert_array_equal(sim.points[:, 0], 2 + 4 * home_goals)
        # Away keeper: clean sheet exactly when home team does not score.
        gk_cs = sim.points[:, 1] >= 6
        np.testing.assert_array_equal(gk_cs, home_goals == 0)

    def test_teams_with_no_fixture_score_zero(self):
        inputs = inputs_frame([{"id": 1, "team": 3, "position": "MID"}])
        lambdas = pd.DataFrame({"id": [10], "team_h": [1], "team_a": [2], "lambda_h": [1.0], "lambda_a": [1.0]})
        sim = simulate(inputs, lambdas, flat_bonus_table(), 0.9, 0.03, Settings(), n_sims=50)
        self.assertTrue((sim.points == 0).all())


class AllocationTest(unittest.TestCase):
    def test_draws_add_up_and_zero_weight_gets_nothing(self):
        rng = np.random.default_rng(0)
        w = np.tile([0.0, 1.0, 3.0], (1000, 1))
        n = rng.integers(0, 5, 1000)
        c = _draw_categorical(w, n, rng)
        np.testing.assert_array_equal(c.sum(1), n)
        self.assertEqual(c[:, 0].sum(), 0)
        self.assertAlmostEqual(c[:, 2].sum() / n.sum(), 0.75, delta=0.03)


def fake_sim(positions, points, states):
    ids = np.arange(1, len(positions) + 1)
    return Simulation(ids, np.array(positions), np.array([points], dtype=float),
                      np.array([states], dtype=np.int8), pd.DataFrame(), {})


class SquadTest(unittest.TestCase):
    # ids 1-15: GK, 3 DEF, 4 MID, 3 FWD start (3-4-3); bench GK 12, then 13 DEF, 14 MID, 15 FWD
    POS = ["GK", "DEF", "DEF", "DEF", "MID", "MID", "MID", "MID", "FWD", "FWD", "FWD", "GK", "DEF", "MID", "FWD"]
    XI, BENCH = list(range(1, 12)), [12, 13, 14, 15]

    def run_case(self, points, states, captain=9, vice=8):
        return squad_points(fake_sim(self.POS, points, states), self.XI, self.BENCH, captain, vice)[0]

    def test_all_play_captain_doubled(self):
        pts = [2] * 11 + [9, 9, 9, 9]
        self.assertEqual(self.run_case(pts, [PLAYED_60] * 15), 22 + 2)

    def test_first_bench_player_comes_on(self):
        pts = [2] * 11 + [0, 5, 7, 9]
        st = [PLAYED_60] * 15
        pts[5], st[5] = 0, NOT_PLAYED   # a midfielder misses out
        self.assertEqual(self.run_case(pts, st), 20 + 5 + 2)  # bench DEF (5) is first in order

    def test_formation_keeps_three_defenders(self):
        pts = [2] * 11 + [0, 5, 7, 9]
        st = [PLAYED_60] * 15
        pts[1], st[1] = 0, NOT_PLAYED   # a defender misses out with only 3 starting
        st[12] = NOT_PLAYED; pts[12] = 0  # bench defender didn't play either
        # MID and FWD can't replace him (would leave 2 DEF), so no sub.
        self.assertEqual(self.run_case(pts, st), 20 + 2)

    def test_goalkeeper_only_replaced_by_goalkeeper(self):
        pts = [0] + [2] * 10 + [3, 5, 7, 9]
        st = [NOT_PLAYED] + [PLAYED_60] * 14
        self.assertEqual(self.run_case(pts, st), 20 + 3 + 2)

    def test_vice_captain_doubles_when_captain_misses(self):
        pts = [2] * 11 + [0, 0, 0, 0]
        st = [PLAYED_60] * 11 + [NOT_PLAYED] * 4
        pts[8], st[8] = 0, NOT_PLAYED   # captain (id 9) doesn't play
        pts[7] = 6                      # vice (id 8)
        self.assertEqual(self.run_case(pts, st), 18 + 6 + 6)

    def test_sub_appearance_counts_as_played(self):
        pts = [2] * 11 + [0, 5, 7, 9]
        st = [PLAYED_60] * 15
        pts[5], st[5] = 1, SUB
        self.assertEqual(self.run_case(pts, st), 21 + 2)


class TeamStrengthTest(unittest.TestCase):
    def test_team_matches_and_ratings(self):
        fixtures = pd.DataFrame({"id": [1], "gameweek_id": [1], "team_h": [1], "team_a": [2],
                                 "team_h_score": [2], "team_a_score": [0]})
        history = pd.DataFrame({"gameweek_id": [1, 1, 1], "opponent_team": [2, 2, 1],
                                "was_home": [True, True, False], "expected_goals": [1.0, 0.5, 0.25]})
        m = team_matches(history, fixtures)
        self.assertEqual(m.loc[0, "xg_h"], 1.5)
        self.assertEqual(m.loc[0, "xg_a"], 0.25)
        r = fit_team_ratings(m, [1, 2], prior_matches=0.0)
        self.assertAlmostEqual(r.attack[1], 1.5)
        self.assertAlmostEqual(r.defence[1], 0.25)
        self.assertAlmostEqual(r.goal_scale, 2 / 1.75)

    def test_last_season_prior(self):
        empty = pd.DataFrame(columns=["xg_h", "xg_a", "team_h", "team_a", "team_h_score", "team_a_score"])
        priors = ({1: (1.5, 0.5), 2: (0.5, 1.5)}, 1.2)
        # First gameweek: ratings come from last season only, regressed halfway.
        r = fit_team_ratings(empty, [1, 2], 20.0, priors, prior_regression=0.5)
        self.assertAlmostEqual(r.attack[1], 1.2 * 1.25)
        self.assertAlmostEqual(r.defence[2], 1.2 * 1.25)
        self.assertAlmostEqual(r.league_xg, 1.2)
        # With matches, the prior counts as 20 matches against this season's.
        fixtures = pd.DataFrame({"id": [1], "gameweek_id": [1], "team_h": [1], "team_a": [2],
                                 "team_h_score": [0], "team_a_score": [0]})
        history = pd.DataFrame({"gameweek_id": [1, 1], "opponent_team": [2, 1],
                                "was_home": [True, False], "expected_goals": [1.0, 1.0]})
        r = fit_team_ratings(team_matches(history, fixtures), [1, 2], 20.0, priors, prior_regression=1.0)
        self.assertAlmostEqual(r.attack[1], (1.0 + 20 * 1.0 * 1.5) / 21)


class PlayingCalibrationTest(unittest.TestCase):
    def samples(self):
        rng = np.random.default_rng(0)
        n = 4000
        raw = rng.choice([0.0, 0.5, 1.0], n)
        real = np.select([raw == 0, raw == 0.5], [0.1, 0.6], 0.9)   # true rates
        played = rng.random(n) < real
        avail = np.where(rng.random(n) < 0.1, 0.5, 1.0)
        return pd.DataFrame({"raw60": raw, "rawany": raw, "avail": avail,
                             "minutes": np.where(played, 90, 0)})

    def test_maps_raw_shares_to_real_rates(self):
        cal = fit_playing_calibration(self.samples())
        p60, pany = apply_playing_calibration(cal, [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(pany, [0.1, 0.6, 0.9], atol=0.04)
        self.assertTrue((pany >= p60).all())

    def test_ruled_out_players_stay_at_zero(self):
        cal = fit_playing_calibration(self.samples())
        p60, pany = apply_playing_calibration(cal, [1.0], [1.0], [0.0])
        self.assertEqual(pany[0], 0.0)

    def test_too_few_samples_gives_no_calibration(self):
        self.assertIsNone(fit_playing_calibration(self.samples().head(100)))


if __name__ == "__main__":
    unittest.main()
