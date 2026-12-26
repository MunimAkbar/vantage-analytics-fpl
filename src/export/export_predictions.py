"""
export_predictions.py

Writes the prediction contract: one CSV per model per gameweek, the only
thing the public app reads, so models can change without touching the UI.

    exports/predictions/gw{N}_{model}.csv

Columns (fixed, in this order):
    player_id, web_name, team_name, position, now_cost, xPts, p_start,
    next_opponent, next_fdr, fixture_run_difficulty, model_version, gameweek,
    generated_at_utc

generated_at_utc is when the model's predictions file was written, not when
it was exported. exports/ sits outside data/ on purpose: data/raw and
data/processed are never committed, these small files are.

A model is skipped, with the reason printed, when:
  - its predictions are for a different gameweek (e.g. V2 not rerun), or
  - its predictions file was written after the gameweek's deadline: like a
    lock made late, that is not a valid pre-deadline prediction.
Existing exports are never overwritten unless --force is given.

Usage:
    python -m src.export.export_predictions
    python -m src.export.export_predictions --gameweek 18 --models v1 v3
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.cleaning.utils import DATA_PROCESSED_DIR

EXPORT_DIR = DATA_PROCESSED_DIR.parent.parent / "exports" / "predictions"
CONTRACT = ["player_id", "web_name", "team_name", "position", "now_cost", "xPts", "p_start",
            "next_opponent", "next_fdr", "fixture_run_difficulty", "model_version", "gameweek",
            "generated_at_utc"]
XPTS_COLUMN = {"v2": "xPts_v2"}   # every other model uses "xPts"
RERUN = {"v1": "python -m src.models.xpts_v1", "v2": "python -m src.models.xpts_v2 --predict",
         "v3": "python -m src.models.xpts_v3"}


def next_gameweek(gameweeks: pd.DataFrame) -> int:
    nxt = gameweeks[gameweeks["is_next"] == True]  # noqa: E712
    if nxt.empty:
        raise SystemExit("No upcoming gameweek in gameweeks.csv. Pass --gameweek or refresh the data.")
    return int(nxt["gameweek_id"].iloc[0])


def build_export(preds: pd.DataFrame, model: str, gameweek: int, generated_at: datetime,
                 team_short: pd.Series) -> pd.DataFrame:
    """The contract table for one model. Raises ValueError if the predictions
    are not for `gameweek`."""
    xcol = XPTS_COLUMN.get(model, "xPts")
    if xcol not in preds.columns:
        raise ValueError(f"no {xcol} column")
    gws = preds["next_gameweek_id"].dropna().astype(int)
    if gws.empty or gws.mode().iloc[0] != gameweek:
        found = gws.mode().iloc[0] if not gws.empty else "none"
        raise ValueError(f"predictions are for GW{found}, not GW{gameweek}")
    out = pd.DataFrame({
        "player_id": preds["id"].astype(int),
        "web_name": preds["web_name"],
        "team_name": preds["team_name"],
        "position": preds["position"],
        "now_cost": preds["now_cost"],
        "xPts": preds[xcol].round(2),
        "p_start": preds["p_start"].round(3),
        "next_opponent": preds["next_opponent_team"].map(team_short),
        "next_fdr": preds["next_fixture_difficulty"].astype("Int64"),
        "fixture_run_difficulty": preds["fixture_run_difficulty"].round(2),
        "model_version": model,
        "gameweek": gameweek,
        "generated_at_utc": generated_at.isoformat(timespec="seconds"),
    })
    # Players whose team has no fixture this gameweek keep a blank opponent.
    return out.sort_values("xPts", ascending=False)[CONTRACT].reset_index(drop=True)


def export(models: list[str], gameweek: int | None = None, force: bool = False,
           out_dir: Path = EXPORT_DIR, processed_dir: Path = DATA_PROCESSED_DIR) -> list[Path]:
    gameweeks = pd.read_csv(processed_dir / "gameweeks.csv")
    gw = gameweek or next_gameweek(gameweeks)
    deadline = pd.to_datetime(gameweeks.set_index("gameweek_id").loc[gw, "deadline_time"], utc=True)
    team_short = pd.read_csv(processed_dir / "teams.csv").set_index("team_id")["short_name"]

    written = []
    for model in models:
        path = processed_dir / f"predictions_{model}.csv"
        target = out_dir / f"gw{gw}_{model}.csv"
        if not path.exists():
            print(f"  {model}: skipped, {path.name} not found. Run: {RERUN.get(model, '')}")
            continue
        generated = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        if generated > deadline:
            print(f"  {model}: skipped, predictions written {generated:%d %b %H:%M} UTC, "
                  f"after the GW{gw} deadline ({deadline:%d %b %H:%M} UTC).")
            continue
        try:
            table = build_export(pd.read_csv(path), model, gw, generated, team_short)
        except ValueError as e:
            print(f"  {model}: skipped, {e}. Run: {RERUN.get(model, '')}")
            continue
        if target.exists() and not force:
            print(f"  {model}: {target.name} already exists; not overwriting (use --force).")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(target, index=False)
        top = ", ".join(f"{r.web_name} {r.xPts:.2f}" for r in table.head(3).itertuples())
        print(f"  {model}: wrote {len(table)} players to {target} (top: {top})")
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model predictions in the app's contract format.")
    parser.add_argument("--gameweek", type=int, default=None, help="default: the next gameweek")
    parser.add_argument("--models", nargs="+", default=["v1", "v2", "v3"])
    parser.add_argument("--force", action="store_true", help="overwrite existing exports")
    args = parser.parse_args()
    print("Prediction contract export")
    export(args.models, args.gameweek, args.force)


if __name__ == "__main__":
    main()
