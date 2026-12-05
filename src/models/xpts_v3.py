"""
xpts_v3.py

V3 (experimental, runs beside V1): V1's formula plus next-fixture
adjustments. V1 itself is unchanged and still drives the real account.

What V3 changes relative to V1:
  1. Goal, assist and bonus points are scaled by an attack multiplier for
     this week's opponent (next_fixture_difficulty). V1 ignores the opponent
     for attacking returns.
  2. Clean-sheet odds use this week's fixture difficulty instead of the
     average of the next five.

The attack multiplier is fitted at run time from player_history.csv
(finished matches only, so nothing after the deadline is used): for every
60+ minute appearance, the player's xG+xA per 90 relative to their own
season average, regressed on that match's fixture difficulty. On the
2026-27 data up to GW13 this gave roughly +14% at FDR 2, -11% at FDR 4
and -36% at FDR 5.

Usage:
    python -m src.models.xpts_v3
    python -m src.models.xpts_v3 --position MID --top 15
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from configs.fpl_scoring import ASSIST_POINTS, CLEAN_SHEET_POINTS, GOAL_POINTS
from src.cleaning.utils import DATA_PROCESSED_DIR
from src.models.xpts_v1 import (
    bonus_points_proxy,
    clean_sheet_probability,
    expected_match_involvement,
    load_features,
    minutes_points,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MIN_MINUTES = 60          # only count proper appearances when fitting
MIN_PLAYER_XGI90 = 0.1    # skip players with almost no attacking output
MIN_FIT_ROWS = 300        # below this, don't trust the fit; use no adjustment
MULTIPLIER_BOUNDS = (0.6, 1.4)


def fit_attack_multiplier(history: pd.DataFrame, fixtures: pd.DataFrame) -> tuple[float, float] | None:
    """Returns (intercept, slope) so that multiplier = intercept + slope * fdr,
    or None if there isn't enough data to fit it."""
    h = history[history["minutes"] >= MIN_MINUTES].copy()

    as_home = fixtures[["gameweek_id", "team_a", "team_h_difficulty"]].rename(
        columns={"team_a": "opponent_team", "team_h_difficulty": "fdr"})
    as_home["was_home"] = True
    as_away = fixtures[["gameweek_id", "team_h", "team_a_difficulty"]].rename(
        columns={"team_h": "opponent_team", "team_a_difficulty": "fdr"})
    as_away["was_home"] = False
    h = h.merge(pd.concat([as_home, as_away]), on=["gameweek_id", "opponent_team", "was_home"], how="inner")

    h["xgi90"] = (h["expected_goals"] + h["expected_assists"]) * 90 / h["minutes"]
    player_mean = h.groupby("player_id")["xgi90"].transform("mean")
    h = h[player_mean > MIN_PLAYER_XGI90]
    if len(h) < MIN_FIT_ROWS:
        return None

    relative = h["xgi90"] / player_mean[h.index]
    slope, intercept = np.polyfit(h["fdr"], relative, 1)
    logger.info("Attack multiplier fitted on %d appearances: %.3f + %.3f * FDR", len(h), intercept, slope)
    return float(intercept), float(slope)


def attack_multiplier(fdr: float, coef: tuple[float, float] | None) -> float:
    if coef is None or pd.isna(fdr):
        return 1.0
    intercept, slope = coef
    low, high = MULTIPLIER_BOUNDS
    return max(low, min(high, intercept + slope * fdr))


def compute_xpts_v3(row: pd.Series, coef: tuple[float, float] | None) -> pd.Series:
    position = row["position"]
    p_start = row["p_start"]
    mult = attack_multiplier(row.get("next_fixture_difficulty"), coef)

    min_pts = minutes_points(row)
    xg_match, xa_match = expected_match_involvement(row)
    xg_match, xa_match = xg_match * mult, xa_match * mult

    goal_pts = p_start * xg_match * GOAL_POINTS.get(position, 0)
    assist_pts = p_start * xa_match * ASSIST_POINTS

    cs_fdr = row.get("next_fixture_difficulty")
    if pd.isna(cs_fdr):
        cs_fdr = row.get("fixture_run_difficulty")
    cs_pts = p_start * clean_sheet_probability(cs_fdr) * CLEAN_SHEET_POINTS.get(position, 0)

    bonus_pts = p_start * bonus_points_proxy(xg_match, xa_match)

    xpts = min_pts + goal_pts + assist_pts + cs_pts + bonus_pts
    return pd.Series({
        "attack_multiplier": round(mult, 3),
        "minutes_pts": round(min_pts, 2),
        "goal_pts": round(goal_pts, 2),
        "assist_pts": round(assist_pts, 2),
        "clean_sheet_pts": round(cs_pts, 2),
        "bonus_pts": round(bonus_pts, 2),
        "xPts": round(xpts, 2),
    })


def run(position: str | None = None, top: int = 20) -> pd.DataFrame:
    features = load_features()
    history = pd.read_csv(DATA_PROCESSED_DIR / "player_history.csv")
    fixtures = pd.read_csv(DATA_PROCESSED_DIR / "fixtures.csv")

    coef = fit_attack_multiplier(history, fixtures)
    if coef is None:
        logger.warning("Not enough history to fit the attack multiplier; V3 equals V1 this week.")

    breakdown = features.apply(compute_xpts_v3, axis=1, coef=coef)
    predictions = pd.concat([features, breakdown], axis=1).sort_values("xPts", ascending=False)

    out_path = DATA_PROCESSED_DIR / "predictions_v3.csv"
    predictions.to_csv(out_path, index=False)
    logger.info("Saved %d predictions to %s", len(predictions), out_path)

    display_cols = [
        "web_name", "team_name", "position", "now_cost", "p_start",
        "next_fixture_difficulty", "attack_multiplier", "xPts",
    ]
    view = predictions if not position else predictions[predictions["position"] == position.upper()]
    print(view[display_cols].head(top).to_string(index=False))
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the experimental V3 xPts model (V1 + fixture adjustment).")
    parser.add_argument("--position", choices=["GK", "DEF", "MID", "FWD"], default=None)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    run(position=args.position, top=args.top)


if __name__ == "__main__":
    main()
