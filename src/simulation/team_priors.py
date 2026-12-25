"""
team_priors.py

Last season's team strength, used as a starting point for this season's
team ratings in the simulator. Early in a season each team has played only
a few matches (on GW4-10, ratings from this season alone correlated 0.17 with
real team xG), so the ratings start from last season's attack and defence
and move towards this season's numbers as matches are played.

Promoted teams have no last season in the Premier League; they start from the
average of the teams that were relegated, the usual rule of thumb.

Source: vaastav/Fantasy-Premier-League merged_gw.csv for the previous
season. It is stored in data/raw/team_priors/, NOT data/raw/historical/,
because clean_historical_data.py reads every file there and V2's training
seasons must not change.

Usage:
    python -m src.simulation.team_priors --fetch 2025-26
    python -m src.simulation.team_priors --show 2025-26
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.cleaning.utils import DATA_PROCESSED_DIR

PRIORS_DIR = DATA_PROCESSED_DIR.parent / "raw" / "team_priors"
SOURCE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{season}/gws/merged_gw.csv"


def season_path(season: str) -> Path:
    return PRIORS_DIR / f"{season}_merged_gw.csv"


def fetch(season: str) -> Path:
    """Downloads a season's merged_gw.csv. Refuses to overwrite."""
    import requests
    path = season_path(season)
    if path.exists():
        raise SystemExit(f"{path} already exists; not overwriting.")
    r = requests.get(SOURCE.format(season=season), timeout=60)
    r.raise_for_status()
    PRIORS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return path


def team_match_rows(merged: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match from a vaastav merged_gw file: team, opponent,
    home flag, xG (summed over that team's players) and goals."""
    m = merged.copy()
    m["was_home"] = m["was_home"].astype(str).str.lower().isin(["true", "1"])
    side = m.groupby(["fixture", "team"]).agg(
        gw=("GW", "first"), home=("was_home", "first"), xg=("expected_goals", "sum"),
        h=("team_h_score", "first"), a=("team_a_score", "first")).reset_index()
    side["goals"] = side["h"].where(side["home"], side["a"])
    opp = side[["fixture", "team"]].rename(columns={"team": "opp"})
    rows = side.merge(opp, on="fixture")
    rows = rows[rows["team"] != rows["opp"]]
    return rows[["fixture", "gw", "team", "opp", "home", "xg", "goals"]].reset_index(drop=True)


def season_strength(rows: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Each team's xG for and against per match relative to the league average
    (1.0 = average), and the league average xG per team per match."""
    league = rows["xg"].mean()
    att = rows.groupby("team")["xg"].mean() / league
    dfn = rows.groupby("opp")["xg"].mean() / league
    return pd.DataFrame({"attack": att, "defence": dfn}), float(league)


def priors_for(season: str, current_teams: pd.Series) -> tuple[dict, float] | None:
    """{team id: (attack, defence)} relative to the league for this season's
    teams, from `season`'s file, plus last season's league xG per team match.
    current_teams maps team id -> name. None if the file is missing."""
    path = season_path(season)
    if not path.exists():
        return None
    strength, league = season_strength(team_match_rows(pd.read_csv(path)))
    relegated = strength.index.difference(current_teams.values)
    promoted = strength.loc[relegated].mean() if len(relegated) else pd.Series({"attack": 1.0, "defence": 1.0})
    out = {}
    for tid, name in current_teams.items():
        row = strength.loc[name] if name in strength.index else promoted
        out[tid] = (float(row["attack"]), float(row["defence"]))
    return out, league


def current_season() -> str:
    """Season of the gameweeks in gameweeks.csv, e.g. '2026-27', from GW1's deadline."""
    gws = pd.read_csv(DATA_PROCESSED_DIR / "gameweeks.csv")
    first = pd.to_datetime(gws.loc[gws["gameweek_id"].idxmin(), "deadline_time"])
    return f"{first.year}-{str(first.year + 1)[2:]}"


def load_for_current_season() -> tuple[dict, float] | None:
    """Priors for this season's teams from last season's file, or None (with a
    message) if that file has not been fetched."""
    last = previous_season(current_season())
    teams = pd.read_csv(DATA_PROCESSED_DIR / "teams.csv").set_index("team_id")["name"]
    res = priors_for(last, teams)
    if res is None:
        print(f"No {last} team data: team ratings start from the league average. "
              f"Run: python -m src.simulation.team_priors --fetch {last}")
    return res


def previous_season(season: str) -> str:
    """'2026-27' -> '2025-26'."""
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[2:]}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Last-season team strength priors.")
    parser.add_argument("--fetch", metavar="SEASON")
    parser.add_argument("--show", metavar="SEASON")
    args = parser.parse_args()
    if args.fetch:
        print(f"Saved {fetch(args.fetch)}")
    if args.show:
        teams = pd.read_csv(DATA_PROCESSED_DIR / "teams.csv").set_index("team_id")["name"]
        res = priors_for(args.show, teams)
        if res is None:
            raise SystemExit(f"No file for {args.show}. Run --fetch {args.show} first.")
        priors, league = res
        df = pd.DataFrame(priors, index=["attack", "defence"]).T.rename(index=teams)
        print(f"{args.show}: league xG per team per match {league:.2f} (1.00 = average; defence: lower is better)")
        print(df.sort_values("attack", ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()
