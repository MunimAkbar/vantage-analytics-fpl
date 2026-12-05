"""
shadow_pick.py

Records what a shadow model (V3 by default) would have done this gameweek,
before the deadline, so it can be compared fairly with V1 afterwards.
The real account still follows V1; this file never touches V1's locks.

Each week the shadow starts from the real synced squad, so it measures one
week's decisions (transfers, XI, captain), not a separate season-long team.
Run it right after the first sync of the routine, before making V1's
transfers in the app.

Output: data/records/gw{N}_shadow_pick_{version}.csv. Like a lock, it is
written once, before the deadline, and never overwritten.

Usage:
    python -m src.evaluation.shadow_pick --gameweek 15 --free-transfers 1
    python -m src.evaluation.shadow_pick --gameweek 15 --free-transfers 1 --version v2
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.cleaning.utils import DATA_PROCESSED_DIR
from src.evaluation.lock_squad import check_gameweek_and_deadline
from src.evaluation.suggest_transfers import (
    LIVE_NAME_COLUMN,
    SNAPSHOT_PATH,
    load_live_predictions,
    plan_text,
)
from src.optimization.lineup_selector import select_starting_xi
from src.optimization.transfer_selector import select_squad_with_transfers

RECORDS_DIR = DATA_PROCESSED_DIR.parent / "records"


def make_shadow_pick(gameweek: int, version: str, free_transfers: int, out_dir: Path = RECORDS_DIR) -> Path:
    out_path = out_dir / f"gw{gameweek}_shadow_pick_{version}.csv"
    if out_path.exists():
        raise SystemExit(f"{out_path.name} already exists. Shadow picks are never overwritten.")
    if not SNAPSHOT_PATH.exists():
        raise SystemExit("No synced squad found. Run sync_squad first.")

    snap = pd.read_csv(SNAPSHOT_PATH)
    old_names = set(snap[LIVE_NAME_COLUMN])
    budget = float(snap["budget_total"].iloc[0]) if pd.notna(snap["budget_total"].iloc[0]) else 100.0

    pred_path = DATA_PROCESSED_DIR / f"predictions_{version}.csv"
    age_hours = (datetime.now(timezone.utc).timestamp() - pred_path.stat().st_mtime) / 3600
    if age_hours > 24:
        print(f"WARNING: predictions_{version}.csv is {age_hours:.0f}h old. Rerun the model first.")

    predictions = load_live_predictions(version)
    squad, transfers_made, hits = select_squad_with_transfers(
        predictions, old_names, free_transfers, name_col="name", budget=budget,
    )
    starting_xi, _ = select_starting_xi(squad)
    ranked = starting_xi.sort_values("xPts", ascending=False)
    captain, vice = ranked.iloc[0]["name"], ranked.iloc[1]["name"]
    starters = set(starting_xi["name"])

    made_at = datetime.now(timezone.utc).isoformat()
    rows = pd.DataFrame({
        "gameweek": gameweek,
        "model_version": version,
        "made_at_utc": made_at,
        "player_id": squad["id"],
        "web_name": squad["name"],
        "team_name": squad["team_name"],
        "position": squad["position"],
        "now_cost": squad["now_cost"],
        "predicted_xPts": squad["xPts"],
        "squad_role": ["starting" if n in starters else "bench" for n in squad["name"]],
        "is_captain": squad["name"] == captain,
        "is_vice_captain": squad["name"] == vice,
        "transferred_in": ~squad["name"].isin(old_names),
        "hits": hits,
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_path, index=False)

    predicted = starting_xi["xPts"].sum() + ranked.iloc[0]["xPts"]
    print(f"\nSHADOW PICK GW{gameweek} ({version.upper()})")
    print(f"  Transfers: {plan_text(old_names, squad)}  ({transfers_made} made, {hits} hit{'s' if hits != 1 else ''})")
    print(f"  Captain {captain}, VC {vice}")
    print(f"  Predicted: {predicted:.2f} (XI + captain){f', before -{4 * hits}' if hits else ''}")
    print(f"  Saved {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a shadow model's pick before the deadline.")
    parser.add_argument("--gameweek", type=int, required=True)
    parser.add_argument("--free-transfers", type=int, required=True)
    parser.add_argument("--version", default="v3", choices=["v2", "v3"])
    args = parser.parse_args()

    check_gameweek_and_deadline(args.gameweek, skip_checks=False)
    make_shadow_pick(args.gameweek, args.version, args.free_transfers)


if __name__ == "__main__":
    main()
