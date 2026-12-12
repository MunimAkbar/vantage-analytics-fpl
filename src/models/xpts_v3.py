"""
xpts_v3.py

V3 (experimental, runs beside V1). V1 is unchanged.

Differences from V1:
  1. Playing time counts missed matches. V1 averages only the matches a
     player appeared in, so one 90-minute game in 14 looked like a certain
     starter (Saliba, GW15). V3 uses each player's last ROLE_WINDOW matches,
     zeros included, with recent ones weighted more.
  2. Small samples are pulled towards the position's average. xG and xA per
     90 are blended with PRIOR_90S matches of league-average output.
  3. Goal, assist and bonus points are scaled for this week's opponent. The
     multiplier is fitted at run time on finished matches only.
  4. Clean-sheet odds use this week's fixture, not a five-game average.

The settings below were chosen on GW4-10 and tested on GW11-14; rerun with
    python -m src.evaluation.backtest_v3
The first V3 (GW14 and GW15 shadow picks) had only changes 3 and 4.

Usage:
    python -m src.models.xpts_v3
    python -m src.models.xpts_v3 --position MID --top 15
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from configs.fpl_scoring import (
    ASSIST_POINTS,
    CLEAN_SHEET_POINTS,
    GOAL_POINTS,
    MINUTES_POINTS_60_PLUS,
    MINUTES_POINTS_UNDER_60,
)
from src.cleaning.utils import DATA_PROCESSED_DIR
from src.models.xpts_v1 import (
    clean_sheet_probability,
    load_features,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MIN_MINUTES = 60          # only count proper appearances when fitting
MIN_PLAYER_XGI90 = 0.1    # skip players with almost no attacking output
MIN_FIT_ROWS = 300        # below this, don't trust the fit; use no adjustment
MULTIPLIER_BOUNDS = (0.6, 1.4)

ROLE_WINDOW = 8           # matches used for playing time, missed ones included
ROLE_DECAY = 0.65         # each older match counts this much of the next one
RATE_WINDOW = 8           # appearances used for xG and xA per 90
PRIOR_90S = 3.0           # league-average 90s mixed into each player's rates
UNAVAILABLE = ["i", "s", "u", "n"]  # injured, suspended, gone, ineligible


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


def playing_time(history: pd.DataFrame) -> pd.DataFrame:
    """Recency-weighted share of recent matches with 60+ minutes and 1-59
    minutes, plus the expected fraction of 90 minutes. Missed matches count."""
    recent = history.sort_values(["player_id", "gameweek_id"]).groupby("player_id").tail(ROLE_WINDOW).copy()
    weight = ROLE_DECAY ** recent.groupby("player_id").cumcount(ascending=False)
    minutes = recent["minutes"]
    parts = pd.DataFrame({
        "player_id": recent["player_id"],
        "share_60": (minutes >= 60) * weight,
        "share_sub": ((minutes > 0) & (minutes < 60)) * weight,
        "minutes_share": minutes / 90 * weight,
        "weight": weight,
    })
    total = parts.groupby("player_id").sum()
    return total[["share_60", "share_sub", "minutes_share"]].div(total["weight"], axis=0)


def shrunk_rates(history: pd.DataFrame, positions: pd.Series) -> pd.DataFrame:
    """xG and xA per 90 over recent appearances, pulled towards the average
    for the player's position. positions maps player id -> position."""
    cols = ["expected_goals", "expected_assists"]
    played = history[history["minutes"] > 0].sort_values(["player_id", "gameweek_id"]).copy()
    played["position"] = played["player_id"].map(positions)

    league = played.groupby("position")[cols + ["minutes"]].sum()
    league = league[cols].div(league["minutes"] / 90, axis=0)
    recent = played.groupby("player_id").tail(RATE_WINDOW).groupby("player_id")[cols + ["minutes"]].sum()
    recent = recent.reindex(positions.index).fillna(0)

    nineties = recent["minutes"] / 90
    return pd.DataFrame({
        c: (recent[c] + PRIOR_90S * positions.map(league[c])) / (nineties + PRIOR_90S) for c in cols
    })


def predict(features: pd.DataFrame, players: pd.DataFrame, history: pd.DataFrame,
            coef: tuple[float, float] | None) -> pd.DataFrame:
    """Adds V3's point breakdown to features. history must only hold matches
    before the gameweek being predicted."""
    out = features.reset_index(drop=True).copy()
    position = out["position"]

    time = playing_time(history).reindex(out["id"]).fillna(0).reset_index(drop=True)
    rates = shrunk_rates(history, out.set_index("id")["position"]).reset_index(drop=True)
    info = players.set_index("id").reindex(out["id"]).reset_index(drop=True)
    available = (info["chance_of_playing_next_round"].fillna(100) / 100).where(
        ~info["status"].isin(UNAVAILABLE), 0.0)

    fdr = out["next_fixture_difficulty"]
    mult = fdr.map(lambda d: attack_multiplier(d, coef), na_action=None)
    xg = rates["expected_goals"] * time["minutes_share"] * mult
    xa = rates["expected_assists"] * time["minutes_share"] * mult
    clean_sheet = fdr.fillna(out["fixture_run_difficulty"]).map(clean_sheet_probability, na_action=None)

    parts = pd.DataFrame({
        "minutes_pts": MINUTES_POINTS_60_PLUS * time["share_60"] + MINUTES_POINTS_UNDER_60 * time["share_sub"],
        "goal_pts": xg * position.map(GOAL_POINTS),
        "assist_pts": xa * ASSIST_POINTS,
        "clean_sheet_pts": time["share_60"] * clean_sheet * position.map(CLEAN_SHEET_POINTS),
        "bonus_pts": ((xg + xa) * 1.2).clip(upper=3.0),
    }).mul(available, axis=0)

    out["p_start"] = (available * time["share_60"]).round(3)
    out["attack_multiplier"] = mult.round(3)
    for c in parts:
        out[c] = parts[c].round(2)
    out["xPts"] = parts.sum(axis=1).round(2)
    return out


def run(position: str | None = None, top: int = 20) -> pd.DataFrame:
    features = load_features()
    history = pd.read_csv(DATA_PROCESSED_DIR / "player_history.csv")
    fixtures = pd.read_csv(DATA_PROCESSED_DIR / "fixtures.csv")

    coef = fit_attack_multiplier(history, fixtures)
    if coef is None:
        logger.warning("Not enough history to fit the attack multiplier; no opponent adjustment this week.")

    players = pd.read_csv(DATA_PROCESSED_DIR / "players.csv")
    predictions = predict(features, players, history, coef).sort_values("xPts", ascending=False)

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
    parser = argparse.ArgumentParser(description="Run the experimental V3 xPts model (playing time, small samples, opponent).")
    parser.add_argument("--position", choices=["GK", "DEF", "MID", "FWD"], default=None)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    run(position=args.position, top=args.top)


if __name__ == "__main__":
    main()
