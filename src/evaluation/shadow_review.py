"""
shadow_review.py

Scores up to three teams for one gameweek against the real results:
  - the shadow pick (data/records/gw{N}_shadow_pick_{version}.csv, made by
    shadow_pick.py before the deadline), if there is one;
  - V1's locked decision, if there is one;
  - the team the real account actually played ("Account (played)"), e.g.
    GW17, when the account played the Monte Carlo simulator's XI.

The account's team is read from data/records/gw{N}_account_team.csv. The
first time, pass --account-entry with the AI account's FPL entry id: after
the deadline FPL publishes every team's picks, so the XI, bench order,
captain, vice-captain and transfer hits are fetched from
entry/{id}/event/{N}/picks/ and saved once to that file (never overwritten).
The entry id is not saved anywhere.

All teams are scored by the same rules as gameweek_review.py: the starting
XI's points with the captain doubled, finished fixtures only, minus hits.
Like gameweek_review, it does not model automatic substitutions or the
vice-captain taking over, so totals can differ a little from the app; with
--account-entry the FPL app's own total is printed next to it.

Usage:
    python -m src.evaluation.shadow_review --gameweek 14
    python -m src.evaluation.shadow_review --gameweek 14 --v1-hits 1
    python -m src.evaluation.shadow_review --gameweek 17 --account-entry 1234567
    python -m src.evaluation.shadow_review --gameweek 17 --no-write
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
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
API = "https://fantasy.premierleague.com/api"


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


def fetch_picks(entry: int, gameweek: int) -> dict:
    import requests
    r = requests.get(f"{API}/entry/{entry}/event/{gameweek}/picks/", timeout=20,
                     headers={"User-Agent": "vantage-analytics shadow_review"})
    time.sleep(0.5)
    if not r.ok:
        raise SystemExit(f"FPL returned {r.status_code} for those picks. Picks are only public after the deadline.")
    return r.json()


def account_team_from_picks(picks: dict, gameweek: int, v1_lock: pd.DataFrame | None) -> pd.DataFrame:
    """The account's 15 players in decision-file columns. predicted_xPts is V1's
    pre-deadline prediction from the lock where the player is in it (NaN
    otherwise: today's predictions_v1.csv is not the pre-deadline one)."""
    players = pd.read_csv(DATA_PROCESSED_DIR / "players.csv").set_index("id")
    pred = v1_lock.set_index("player_id")["predicted_xPts"] if v1_lock is not None else pd.Series(dtype=float)
    hits = picks["entry_history"]["event_transfers_cost"] // TRANSFER_HIT_COST
    recorded = datetime.now(timezone.utc).isoformat()
    rows = []
    for p in sorted(picks["picks"], key=lambda x: x["position"]):
        pid = p["element"]
        info = players.loc[pid]
        rows.append({
            "gameweek": gameweek, "source": "FPL picks (account as played)", "recorded_at_utc": recorded,
            "player_id": pid, "web_name": info["web_name"], "team_name": info["team_name"],
            "position": info["position"], "predicted_xPts": pred.get(pid, float("nan")),
            "squad_role": "starting" if p["position"] <= 11 else "bench",
            "bench_order": p["position"] - 11 if p["position"] > 11 else 0,
            "is_captain": bool(p["is_captain"]), "is_vice_captain": bool(p["is_vice_captain"]),
            "active_chip": picks.get("active_chip") or "", "hits": int(hits),
        })
    return pd.DataFrame(rows)


def load_account_team(gameweek: int, entry: int | None, v1_lock: pd.DataFrame | None,
                      write: bool) -> tuple[pd.DataFrame | None, dict | None]:
    """(account team, FPL's own figures for that gameweek or None)."""
    path = RECORDS_DIR / f"gw{gameweek}_account_team.csv"
    picks = fetch_picks(entry, gameweek) if entry else None
    if path.exists():
        team = pd.read_csv(path)
    elif picks is not None:
        team = account_team_from_picks(picks, gameweek, v1_lock)
        if write:
            team.to_csv(path, index=False)
            print(f"Saved the account's GW{gameweek} team to {path} (a record of what was played, not a lock).")
    else:
        return None, None
    return team, (picks["entry_history"] if picks is not None else None)


def same_team(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same XI and captain (bench order is not compared)."""
    xi = lambda d: set(d.loc[d["squad_role"] == "starting", "player_id"])
    cap = lambda d: set(d.loc[d["is_captain"].astype(bool), "player_id"])
    return xi(a) == xi(b) and cap(a) == cap(b)


def run(gameweek: int, version: str = "v3", v1_hits: int = 0, shadow_path: Path | None = None,
        write: bool = True, account_entry: int | None = None) -> pd.DataFrame:
    shadow_label = f"{version.upper()} shadow"
    shadow_path = shadow_path or RECORDS_DIR / f"gw{gameweek}_shadow_pick_{version}.csv"
    v1_path = DECISIONS_DIR / f"gw{gameweek}_decision_v1.csv"
    shadow = pd.read_csv(shadow_path) if shadow_path.exists() else None
    v1_lock = pd.read_csv(v1_path) if v1_path.exists() else None
    account, app = load_account_team(gameweek, account_entry, v1_lock, write)
    if shadow is None and v1_lock is None and account is None:
        raise SystemExit(f"Nothing to score for GW{gameweek}: no shadow pick, no V1 lock and no account record.")

    actual = load_actual_results(gameweek)
    status = team_fixture_status(gameweek)

    teams = {}   # label -> (review, hits)
    if shadow is not None:
        hits = int(shadow["hits"].iloc[0]) if "hits" in shadow.columns else 0
        teams[shadow_label] = (build_review(shadow, actual, status), hits)
    if v1_lock is not None:
        teams["V1 lock"] = (build_review(v1_lock, actual, status), v1_hits)
    matches = []
    if account is not None:
        matches = [label for label, d in [(shadow_label, shadow), ("V1 lock", v1_lock)]
                   if d is not None and same_team(account, d)]
        hits = int(account["hits"].iloc[0]) if "hits" in account.columns else 0
        teams["Account (played)"] = (build_review(account, actual, status), hits)

    summary = pd.DataFrame([{"team": label, **score(review, hits)} for label, (review, hits) in teams.items()])

    print(f"\n{'='*72}")
    print(f"GAMEWEEK {gameweek}: " + " vs ".join(summary["team"]))
    print(f"{'='*72}")
    if (summary["starters_finished"] < summary["starters_total"]).any():
        print("WARNING: some starters haven't played yet; totals are partial.\n")
    print(f"  {'Team':<18}{'Captain':<16}{'Predicted':>10}{'Actual':>8}{'Hits':>6}{'Net':>6}")
    for r in summary.itertuples():
        print(f"  {r.team:<18}{r.captain:<16}{r.predicted:>10.2f}{r.actual:>8}{-TRANSFER_HIT_COST * r.hits:>6g}{r.net:>6}")
    if account is not None:
        if matches:
            print(f"\n  The account played the same XI and captain as: {', '.join(matches)}.")
        if account["predicted_xPts"].isna().any():
            print("  Account players outside the V1 lock have no pre-deadline prediction; 'Predicted' leaves them out.")
        if app is not None:
            chip = str(account["active_chip"].iloc[0]) if "active_chip" in account.columns else ""
            chip = f", chip {chip}" if chip not in ("", "nan") else ""
            print(f"  FPL app total: {app['points']} before hits, {app['points'] - app['event_transfers_cost']} after"
                  f" (includes automatic substitutions{chip}).")
    nets = summary.set_index("team")["net"]
    if shadow_label in nets and "V1 lock" in nets:
        print(f"\n  {version.upper()} vs V1: {nets[shadow_label] - nets['V1 lock']:+d} points")
    if "Account (played)" in nets and "V1 lock" in nets:
        print(f"  Account vs V1: {nets['Account (played)'] - nets['V1 lock']:+d} points")

    for label, (review, _) in teams.items():
        if label == "V1 lock" and len(teams) > 1:
            continue
        print(f"\n{'-'*72}\n  {label.upper()} STARTING XI: predicted vs actual\n{'-'*72}")
        xi = review[(review["squad_role"] == "starting") & review["fixture_finished"]]
        for r in xi.sort_values("actual_points_scored", ascending=False).itertuples():
            tag = " (C)" if r.is_captain else (" (VC)" if r.is_vice_captain else "")
            new = "  [transferred in]" if getattr(r, "transferred_in", False) is True else ""
            pred = f"{r.predicted_xPts:>5.2f}" if pd.notna(r.predicted_xPts) else "    -"
            print(f"  {r.web_name:<18}{tag:<5} predicted={pred}  actual={r.actual_points_scored:>3.0f}{new}")

    if "V1 lock" in teams and len(teams) > 1:
        v1_review = teams["V1 lock"][0]
        v1_xi = set(v1_review.loc[v1_review["squad_role"] == "starting", "player_id"])
        for label, (review, _) in teams.items():
            xi = set(review.loc[review["squad_role"] == "starting", "player_id"])
            if label == "V1 lock" or xi == v1_xi:
                continue
            print(f"\n  Starters that differ, {label} vs V1 lock:")
            for pid in xi - v1_xi:
                r = review[review["player_id"] == pid].iloc[0]
                print(f"    {label + ' only:':<24} {r.web_name:<16} {r.actual_points_scored:>3.0f} pts")
            for pid in v1_xi - xi:
                r = v1_review[v1_review["player_id"] == pid].iloc[0]
                print(f"    {'V1 only:':<24} {r.web_name:<16} {r.actual_points_scored:>3.0f} pts")
    print(f"{'='*72}\n")

    if write:
        if shadow is not None:
            teams[shadow_label][0].to_csv(DECISIONS_DIR / f"gw{gameweek}_shadow_review_{version}.csv", index=False)
        if account is not None:
            teams["Account (played)"][0].to_csv(DECISIONS_DIR / f"gw{gameweek}_account_review.csv", index=False)
        summary.insert(0, "gameweek", gameweek)
        summary.to_csv(DECISIONS_DIR / f"gw{gameweek}_shadow_summary_{version}.csv", index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the shadow pick, V1's lock and the team the account played.")
    parser.add_argument("--gameweek", type=int, required=True)
    parser.add_argument("--version", default="v3", choices=["v2", "v3"])
    parser.add_argument("--v1-hits", type=int, default=0, help="Paid transfers V1's plan took that week.")
    parser.add_argument("--account-entry", type=int, default=None,
                        help="AI account's FPL entry id, to record and score the team it played (not saved)")
    parser.add_argument("--no-write", action="store_true", help="print only; write no files")
    args = parser.parse_args()
    run(args.gameweek, args.version, args.v1_hits, write=not args.no_write, account_entry=args.account_entry)


if __name__ == "__main__":
    main()
