"""
backtest_v3.py

Tests V3 against V1 on this season's past gameweeks. Each gameweek is
predicted from matches played before it, plus the injury news and prices in
the last FPL snapshot saved before its deadline (data/raw/bootstrap).
Gameweeks without such a snapshot are skipped. Writes nothing.

V3's settings were chosen on GW4-10, so judge it on GW11 onwards. Fixture
difficulty comes from today's fixtures.csv, which FPL may have revised.

Usage:
    python -m src.evaluation.backtest_v3
    python -m src.evaluation.backtest_v3 --from-gameweek 4
"""

from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from src.cleaning.utils import DATA_PROCESSED_DIR
from src.features import build_features as bf
from src.models import xpts_v1, xpts_v3
from src.optimization.lineup_selector import select_starting_xi
from src.optimization.transfer_selector import select_squad_with_transfers

SNAPSHOT_DIR = DATA_PROCESSED_DIR.parent / "raw" / "bootstrap"
POSITIONS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
MODELS = ["v1", "v3_first", "v3"]


def load_snapshot(gameweek: int, deadlines: pd.Series, team_names: pd.Series) -> pd.DataFrame | None:
    """Players as FPL listed them in the last snapshot between the previous
    deadline and this one."""
    latest = None
    for path in sorted(SNAPSHOT_DIR.glob("bootstrap_static_*.json")):
        saved = pd.to_datetime(path.stem.split("_")[-1], format="%Y%m%dT%H%M%SZ", utc=True)
        if deadlines[gameweek - 1] < saved < deadlines[gameweek]:
            latest = path
    if latest is None:
        return None
    df = pd.DataFrame(json.loads(latest.read_text(encoding="utf-8"))["elements"])
    df = df[df["element_type"].isin(POSITIONS)].copy()
    df["position"] = df["element_type"].map(POSITIONS)
    df["team_name"] = df["team"].map(team_names)
    df["now_cost"] = df["now_cost"] / 10
    chance = ["chance_of_playing_this_round", "chance_of_playing_next_round"]
    df[chance] = df[chance].apply(pd.to_numeric, errors="coerce")
    return df[["id", "web_name", "team", "team_name", "position", "now_cost", "status", *chance]].reset_index(drop=True)


def features_as_of(players, teams, history, fixtures) -> pd.DataFrame:
    """build_features.build_features(), on data cut off before a gameweek."""
    form = bf.rolling_form_features(history)
    df = players.merge(form, left_on="id", right_on="player_id", how="left").drop(columns="player_id")
    df["p_start"] = bf.start_probability(players, form).values
    df = df.merge(bf.next_fixture_difficulty(players, teams, fixtures).drop(columns="team"), on="id", how="left")
    df = df.merge(bf.next_n_fixtures_difficulty(players, fixtures), on="id", how="left")
    form_cols = [c for c in form.columns if c != "player_id"]
    df[form_cols] = df[form_cols].fillna(0)
    return df


def first_v3(row: pd.Series, coef) -> float:
    """The original V3 (GW14-15 shadow picks): V1 plus opponent only."""
    mult = xpts_v3.attack_multiplier(row["next_fixture_difficulty"], coef)
    adjusted = row.copy()
    adjusted["xG_per90_last_n"] *= mult
    adjusted["xA_per90_last_n"] *= mult
    adjusted["fixture_run_difficulty"] = row["next_fixture_difficulty"]
    return xpts_v1.compute_xpts(adjusted)["xPts"]


def best_team_points(df: pd.DataFrame, model: str) -> float:
    """Actual points (XI + captain) of the best £100m squad by one model."""
    pool = df.drop(columns="xPts", errors="ignore").rename(columns={model: "xPts"}).reset_index(drop=True)
    pool["name"] = pool["id"].astype(str)
    squad, _, _ = select_squad_with_transfers(pool, set(), 15, budget=100.0, max_hits=None)
    xi, _ = select_starting_xi(squad)
    return float(xi["actual"].sum() + xi.loc[xi["xPts"].idxmax(), "actual"])


def run(from_gameweek: int = 11) -> tuple[pd.DataFrame, pd.DataFrame]:
    history, fixtures, teams, gameweeks = (
        pd.read_csv(DATA_PROCESSED_DIR / f"{n}.csv") for n in ["player_history", "fixtures", "teams", "gameweeks"])
    deadlines = pd.to_datetime(gameweeks.set_index("gameweek_id")["deadline_time"], utc=True)
    done = set(fixtures["gameweek_id"]) - set(fixtures.loc[~fixtures["finished_provisional"].astype(bool), "gameweek_id"])

    scores, team_points = [], {}
    for gw in sorted(int(g) for g in done if g >= max(from_gameweek, 2)):
        players = load_snapshot(gw, deadlines, teams.set_index("team_id")["name"])
        if players is None:
            print(f"GW{gw}: no snapshot saved before its deadline, skipped")
            continue
        past = history[history["gameweek_id"] < gw]
        as_of = fixtures.assign(finished=fixtures["gameweek_id"] < gw)
        coef = xpts_v3.fit_attack_multiplier(past, as_of)
        df = features_as_of(players, teams, past, as_of)
        df["v1"] = df.apply(xpts_v1.compute_xpts, axis=1)["xPts"]
        df["v3_first"] = df.apply(first_v3, axis=1, coef=coef)
        df["v3"] = xpts_v3.predict(df, players, past, coef)["xPts"]
        actual = history[history["gameweek_id"] == gw].groupby("player_id")["total_points"].sum()
        df["actual"] = df["id"].map(actual)
        df = df.dropna(subset=["actual"])

        for m in MODELS:
            error = df[m] - df["actual"]
            scores.append({"gameweek": gw, "model": m, "MAE": error.abs().mean(),
                           "RMSE": (error ** 2).mean() ** 0.5,
                           "rank_corr": df[m].corr(df["actual"], method="spearman"),
                           "top30_actual": df.nlargest(30, m)["actual"].mean()})
        team_points[f"GW{gw}"] = {m: best_team_points(df, m) for m in MODELS}

    if not scores:
        raise SystemExit("No gameweek could be tested.")
    summary = pd.DataFrame(scores).groupby("model")[["MAE", "RMSE", "rank_corr", "top30_actual"]].mean().loc[MODELS]
    points = pd.DataFrame(team_points)
    points["total"] = points.sum(axis=1)
    print(f"\nPrediction quality, average over {len(team_points)} gameweeks (lower MAE/RMSE, higher rank_corr/top30 is better)")
    print(summary.round(3).to_string())
    print("\nActual points of each model's best new £100m team (XI + captain)")
    print(points.astype(int).to_string())
    return summary, points


def main() -> None:
    logging.getLogger().setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Test V3 against V1 on past gameweeks.")
    parser.add_argument("--from-gameweek", type=int, default=11)
    args = parser.parse_args()
    run(args.from_gameweek)


if __name__ == "__main__":
    main()
