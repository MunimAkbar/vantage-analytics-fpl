"""
shadow_review.py

Scores a shadow pick (data/records/gw{N}_shadow_pick_{version}.csv, made by
shadow_pick.py before the deadline) against the real results, and puts it
next to V1's locked decision for the same gameweek.

Both teams are scored by the same rules as gameweek_review.py: the starting
XI's points with the captain doubled, finished fixtures only, minus hits.
Like gameweek_review, it does not model automatic substitutions or the
vice-captain taking over, so totals can differ a little from the app.

Usage:
    python -m src.evaluation.shadow_review --gameweek 14
    python -m src.evaluation.shadow_review --gameweek 14 --v1-hits 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from configs.fpl_constraints import TRANSFER_HIT_COST
from src.cleaning.utils import DATA_PROCESSED_DIR
from src.evaluation.gameweek_review import (
    DECISIONS_DIR,
    build_review,
    load_actual_results,
    team_fixture_status,
)

RECORDS_DIR = DATA_PROCESSED_DIR.parent / "records"


def score(review: pd.DataFrame, hits: int) -> dict:
    starting = review[review["squad_role"] == "starting"]
    finished = starting[starting["fixture_finished"]]
    predicted = finished["predicted_xPts"].sum() + finished.loc[finished["is_captain"], "predicted_xPts"].sum()
    actual = finished["points_toward_team_total"].sum()
    captain = starting.loc[starting["is_captain"], "web_name"]
    return {
        "predicted": round(float(predicted), 2),
        "actual": int(actual),
        "hits": hits,
        "net": int(actual - TRANSFER_HIT_COST * hits),
        "captain": captain.iloc[0] if not captain.empty else "-",
        "starters_finished": len(finished),
        "starters_total": len(starting),
    }


def run(gameweek: int, version: str = "v3", v1_hits: int = 0,
        shadow_path: Path | None = None, write: bool = True) -> pd.DataFrame:
    shadow_path = shadow_path or RECORDS_DIR / f"gw{gameweek}_shadow_pick_{version}.csv"
    if not shadow_path.exists():
        raise SystemExit(f"{shadow_path} not found. Shadow picks must be made before the deadline with shadow_pick.py.")
    shadow = pd.read_csv(shadow_path)
    shadow_hits = int(shadow["hits"].iloc[0]) if "hits" in shadow.columns else 0

    actual = load_actual_results(gameweek)
    status = team_fixture_status(gameweek)

    rows = []
    shadow_review = build_review(shadow, actual, status)
    rows.append({"team": f"{version.upper()} shadow", **score(shadow_review, shadow_hits)})

    v1_path = DECISIONS_DIR / f"gw{gameweek}_decision_v1.csv"
    v1_review = None
    if v1_path.exists():
        v1_review = build_review(pd.read_csv(v1_path), actual, status)
        rows.append({"team": "V1 lock", **score(v1_review, v1_hits)})

    summary = pd.DataFrame(rows)

    print(f"\n{'='*72}")
    print(f"GAMEWEEK {gameweek}: {version.upper()} SHADOW PICK vs V1 LOCK")
    print(f"{'='*72}")
    pending = summary[summary["starters_finished"] < summary["starters_total"]]
    if not pending.empty:
        print("WARNING: some starters haven't played yet; totals are partial.\n")
    print(f"  {'Team':<14}{'Captain':<16}{'Predicted':>10}{'Actual':>8}{'Hits':>6}{'Net':>6}")
    for r in summary.itertuples():
        print(f"  {r.team:<14}{r.captain:<16}{r.predicted:>10.2f}{r.actual:>8}{-TRANSFER_HIT_COST * r.hits:>6g}{r.net:>6}")
    if len(summary) == 2:
        diff = summary["net"].iloc[0] - summary["net"].iloc[1]
        print(f"\n  {version.upper()} vs V1: {diff:+d} points")

    print(f"\n{'-'*72}\n  {version.upper()} STARTING XI: predicted vs actual\n{'-'*72}")
    xi = shadow_review[(shadow_review["squad_role"] == "starting") & shadow_review["fixture_finished"]]
    for r in xi.sort_values("actual_points_scored", ascending=False).itertuples():
        tag = " (C)" if r.is_captain else (" (VC)" if r.is_vice_captain else "")
        new = "  [transferred in]" if getattr(r, "transferred_in", False) else ""
        print(f"  {r.web_name:<18}{tag:<5} predicted={r.predicted_xPts:>5.2f}  actual={r.actual_points_scored:>3.0f}{new}")

    if v1_review is not None:
        only_shadow = set(shadow_review.loc[shadow_review["squad_role"] == "starting", "player_id"]) - \
            set(v1_review.loc[v1_review["squad_role"] == "starting", "player_id"])
        only_v1 = set(v1_review.loc[v1_review["squad_role"] == "starting", "player_id"]) - \
            set(shadow_review.loc[shadow_review["squad_role"] == "starting", "player_id"])
        if only_shadow or only_v1:
            print(f"\n  Starters that differ:")
            for pid in only_shadow:
                r = shadow_review[shadow_review["player_id"] == pid].iloc[0]
                print(f"    {version.upper() + ' only:':<9} {r.web_name:<16} {r.actual_points_scored:>3.0f} pts")
            for pid in only_v1:
                r = v1_review[v1_review["player_id"] == pid].iloc[0]
                print(f"    {'V1 only:':<9} {r.web_name:<16} {r.actual_points_scored:>3.0f} pts")
    print(f"{'='*72}\n")

    if write:
        shadow_review.to_csv(DECISIONS_DIR / f"gw{gameweek}_shadow_review_{version}.csv", index=False)
        summary.insert(0, "gameweek", gameweek)
        summary.to_csv(DECISIONS_DIR / f"gw{gameweek}_shadow_summary_{version}.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a shadow pick against the results and V1's lock.")
    parser.add_argument("--gameweek", type=int, required=True)
    parser.add_argument("--version", default="v3", choices=["v2", "v3"])
    parser.add_argument("--v1-hits", type=int, default=0, help="Paid transfers V1's plan took that week.")
    args = parser.parse_args()
    run(args.gameweek, args.version, args.v1_hits)


if __name__ == "__main__":
    main()
