"""
data.py: everything the public app reads, in one place.

The app reads ONLY committed, derived files:
  exports/predictions/gw{N}_{model}.csv   the prediction contract
  data/records/                           locks, reviews, shadow picks, human_vs_ai.csv
It never reads data/raw or data/processed (not committed) and never calls the
FPL API, so it can't leak a visitor's traffic to FPL or show unsaved numbers.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "exports" / "predictions"
RECORDS = ROOT / "data" / "records"


def _gameweeks(folder: Path, pattern: str) -> dict[int, Path]:
    rx = re.compile(pattern)
    out = {}
    for p in folder.glob("*.csv"):
        m = rx.fullmatch(p.name)
        if m:
            out[int(m.group(1))] = p
    return dict(sorted(out.items()))


def prediction_files(model: str, folder: Path = EXPORTS) -> dict[int, Path]:
    return _gameweeks(folder, rf"gw(\d+)_{re.escape(model)}\.csv")


def latest_predictions(model: str = "v1", folder: Path = EXPORTS) -> pd.DataFrame | None:
    files = prediction_files(model, folder)
    if not files:
        return None
    return pd.read_csv(files[max(files)])


def lock_files(folder: Path = RECORDS) -> dict[int, Path]:
    return _gameweeks(folder, r"gw(\d+)_decision_v1\.csv")


def load_lock(gameweek: int, folder: Path = RECORDS) -> pd.DataFrame:
    return pd.read_csv(folder / f"gw{gameweek}_decision_v1.csv")


def account_team(gameweek: int, folder: Path = RECORDS) -> pd.DataFrame | None:
    """The team the AI account actually played, once shadow_review has saved it."""
    p = folder / f"gw{gameweek}_account_team.csv"
    return pd.read_csv(p) if p.exists() else None


def decision_note(gameweek: int, folder: Path = RECORDS) -> str | None:
    """A plain-English note on how a week's decision was made (decision_notes.csv)."""
    p = folder / "decision_notes.csv"
    if not p.exists():
        return None
    notes = pd.read_csv(p).set_index("gameweek")["note"]
    return notes.get(gameweek)


def formation(team: pd.DataFrame) -> str:
    xi = team[team.squad_role == "starting"]["position"].value_counts()
    return "-".join(str(int(xi.get(p, 0))) for p in ("DEF", "MID", "FWD"))


def same_team(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Same XI and captain (bench order not compared). Same rule as shadow_review."""
    xi = lambda d: set(d.loc[d["squad_role"] == "starting", "player_id"])
    cap = lambda d: set(d.loc[d["is_captain"].astype(bool), "player_id"])
    return xi(a) == xi(b) and cap(a) == cap(b)


def head_to_head(folder: Path = RECORDS) -> pd.DataFrame:
    """human_vs_ai.csv with running totals."""
    df = pd.read_csv(folder / "human_vs_ai.csv").sort_values("gameweek").reset_index(drop=True)
    df["ai_total"] = df["ai_points"].cumsum()
    df["human_total"] = df["human_points"].cumsum()
    df["winner"] = df["margin_ai_minus_human"].map(lambda m: "AI" if m > 0 else ("Human" if m < 0 else "Draw"))
    return df


def prediction_record(folder: Path = RECORDS) -> pd.DataFrame:
    """Predicted vs actual per gameweek and team, from the saved reviews."""
    rows = []
    for gw, p in _gameweeks(folder, r"gw(\d+)_summary_v1\.csv").items():
        r = pd.read_csv(p).iloc[0]
        rows.append({"gameweek": gw, "team": "V1 lock", "predicted": r["total_predicted"],
                     "actual": r["total_actual"]})
    for gw, p in _gameweeks(folder, r"gw(\d+)_shadow_summary_v3\.csv").items():
        for r in pd.read_csv(p).itertuples():
            if gw in {x["gameweek"] for x in rows if x["team"] == r.team}:
                continue
            rows.append({"gameweek": gw, "team": r.team, "predicted": r.predicted, "actual": r.actual})
    df = pd.DataFrame(rows, columns=["gameweek", "team", "predicted", "actual"])
    df["error"] = df["actual"] - df["predicted"]
    return df.sort_values(["gameweek", "team"]).reset_index(drop=True)


def check_squad(squad: pd.DataFrame) -> list[str]:
    """FPL squad rules a visitor's 15 must meet before the optimizer runs."""
    problems = []
    if len(squad) != 15:
        problems.append(f"Pick exactly 15 players (you have {len(squad)}).")
    need = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
    have = squad["position"].value_counts().to_dict()
    for pos, n in need.items():
        if have.get(pos, 0) != n:
            problems.append(f"{pos}: need {n}, you have {have.get(pos, 0)}.")
    clubs = squad["team_name"].value_counts()
    for club, n in clubs[clubs > 3].items():
        problems.append(f"{club}: at most 3 players, you have {n}.")
    return problems
