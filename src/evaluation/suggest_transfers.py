"""
suggest_transfers.py

Live weekly transfer advisor. Compares the squad you currently OWN against
this week's fresh predictions and suggests the best transfer(s) under real
FPL rules (free transfers, -4 per extra, capped at 2 paid hits).

"The squad you currently own" is whichever is NEWER of:
  - the latest locked decision (gw{N}_decision_{version}.csv), or
  - your synced real-account squad (current_squad.csv, made by sync_squad.py)

Advisory only: it never touches locked decision files.

Usage:
    python -m src.evaluation.suggest_transfers --version v1 --free-transfers 3
    python -m src.evaluation.suggest_transfers --version v1 --free-transfers 3 --budget 100.4   # override
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from configs.fpl_constraints import SQUAD_BUDGET, TRANSFER_HIT_COST
from src.cleaning.utils import DATA_PROCESSED_DIR
from src.optimization.lineup_selector import select_starting_xi
from src.optimization.transfer_selector import select_squad_with_transfers

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DECISIONS_DIR = DATA_PROCESSED_DIR / "decisions"
SNAPSHOT_PATH = DECISIONS_DIR / "current_squad.csv"
LIVE_NAME_COLUMN = "web_name"
SCORE_COLUMN_BY_VERSION = {"v1": "xPts", "v2": "xPts_v2", "v3": "xPts"}
CLOSE_CALL_MARGIN = 0.5  # xPts; alternatives closer than this are flagged


def find_latest_locked_squad(version: str) -> tuple[int, set[str]]:
    files = sorted(DECISIONS_DIR.glob(f"gw*_decision_{version}.csv"))
    if not files:
        raise FileNotFoundError(f"No locked decisions found for {version} in {DECISIONS_DIR}.")

    def gw_num(path):
        return int(path.stem.split("_")[0].replace("gw", ""))

    latest = max(files, key=gw_num)
    gw = gw_num(latest)
    decision = pd.read_csv(latest)
    return gw, set(decision[LIVE_NAME_COLUMN])


def snapshot_money(snap: pd.DataFrame) -> tuple[float, dict[str, float] | None]:
    """Returns (budget, sell_prices) from a synced squad. Syncs made before
    sell prices were stored return None, which means market prices."""
    budget = SQUAD_BUDGET
    if "budget_total" in snap.columns and pd.notna(snap["budget_total"].iloc[0]):
        budget = float(snap["budget_total"].iloc[0])
    if "sell_price" not in snap.columns:
        return budget, None
    return budget, dict(zip(snap[LIVE_NAME_COLUMN], snap["sell_price"].astype(float)))


def load_current_squad(version: str) -> tuple[int, set[str], float, dict[str, float] | None, str]:
    """Returns (latest_locked_gameweek, squad_names, total_budget, sell_prices, source_description).

    Uses the synced account squad only if it is newer than the latest lock,
    so a stale sync can never silently override a more recent locked decision.
    A version with no locks yet (e.g. a shadow model) uses the synced squad.
    If the lock is newer but holds the same 15 players, the sync's budget still
    applies; otherwise the budget is unknown and a flat 100.0 is assumed.
    """
    try:
        gw, locked_names = find_latest_locked_squad(version)
    except FileNotFoundError:
        if not SNAPSHOT_PATH.exists():
            raise
        snap = pd.read_csv(SNAPSHOT_PATH)
        budget, sell_prices = snapshot_money(snap)
        snap_ts = pd.to_datetime(snap["synced_at_utc"].iloc[0], utc=True)
        source = f"your synced account squad (synced {snap_ts:%Y-%m-%d %H:%M} UTC; no {version} locks yet)"
        return 0, set(snap[LIVE_NAME_COLUMN]), budget, sell_prices, source

    locked_path = DECISIONS_DIR / f"gw{gw}_decision_{version}.csv"
    locked_ts = pd.to_datetime(pd.read_csv(locked_path)["decision_timestamp_utc"].iloc[0], utc=True)

    if SNAPSHOT_PATH.exists():
        snap = pd.read_csv(SNAPSHOT_PATH)
        snap_ts = pd.to_datetime(snap["synced_at_utc"].iloc[0], utc=True)
        budget, sell_prices = snapshot_money(snap)
        if snap_ts > locked_ts:
            source = f"your synced account squad (synced {snap_ts:%Y-%m-%d %H:%M} UTC)"
            return gw, set(snap[LIVE_NAME_COLUMN]), budget, sell_prices, source
        if set(snap[LIVE_NAME_COLUMN]) == locked_names:
            return gw, locked_names, budget, sell_prices, f"the locked GW{gw} decision (budget from your last sync)"

    logger.warning("Budget unknown, assuming £%.1fm. Run sync_squad --bank first.", SQUAD_BUDGET)
    return gw, locked_names, SQUAD_BUDGET, None, f"the locked GW{gw} decision"


def next_gameweek_from_calendar() -> int | None:
    """The real upcoming gameweek (is_next in gameweeks.csv), or None if it can't be read."""
    path = DATA_PROCESSED_DIR / "gameweeks.csv"
    if not path.exists():
        return None
    gws = pd.read_csv(path)
    nxt = gws[gws["is_next"] == True]  # noqa: E712
    if nxt.empty:
        return None
    return int(nxt["gameweek_id"].iloc[0])


def load_live_predictions(version: str) -> pd.DataFrame:
    path = DATA_PROCESSED_DIR / f"predictions_{version}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run this week's prediction step first.")
    df = pd.read_csv(path)
    score_col = SCORE_COLUMN_BY_VERSION[version]
    return df.rename(columns={score_col: "xPts", LIVE_NAME_COLUMN: "name"})


def squad_objective(squad: pd.DataFrame, hits: int) -> float:
    """What the transfer ILP maximises: all 15 players' xPts minus hit costs."""
    return float(squad["xPts"].sum()) - TRANSFER_HIT_COST * hits


def playing_value(squad: pd.DataFrame) -> float | None:
    """Best starting XI's xPts plus the captain's again. Bench players only
    count if they would start, which is closer to what a transfer is worth."""
    if len(squad) != 15:
        return None
    starting_xi, _ = select_starting_xi(squad)
    return float(starting_xi["xPts"].sum() + starting_xi["xPts"].max())


def plan_text(old_names: set[str], squad: pd.DataFrame) -> str:
    outs = sorted(old_names - set(squad["name"]))
    ins = sorted(set(squad["name"]) - old_names)
    return f"sell {', '.join(outs)}; buy {', '.join(ins)}" if outs else "no transfer"


def print_decision_check(predictions, old_names, free_transfers, budget, best_squad, best_hits, sell_prices=None) -> None:
    """Display only: shows how close the suggestion was to the alternatives,
    and whether any hit pays off for the starting XI. It never changes the
    suggestion itself."""
    def solve(**kwargs):
        return select_squad_with_transfers(
            predictions, old_names, free_transfers, name_col="name", budget=budget,
            sell_prices=sell_prices, **kwargs
        )

    old_squad = predictions[predictions["name"].isin(old_names)]
    best_obj = squad_objective(best_squad, best_hits)
    players_out = sorted(old_names - set(best_squad["name"]))

    print(f"\n{'-'*70}")
    print("HOW CLOSE WAS IT?  (all 15 players' xPts, hits included)")
    print(f"  Suggested plan: {best_obj - squad_objective(old_squad, 0):+.2f} vs no transfers")
    for out_name in players_out:
        try:
            alt_squad, _, alt_hits = solve(force_keep={out_name})
        except RuntimeError:
            continue
        gap = best_obj - squad_objective(alt_squad, alt_hits)
        if gap < 0:
            flag = "   <- BETTER than the suggestion"
        elif gap < CLOSE_CALL_MARGIN:
            flag = "   <- CLOSE CALL"
        else:
            flag = ""
        print(f"  If you keep {out_name}: {plan_text(old_names, alt_squad)}  ({gap:.2f} worse){flag}")

    v_old = playing_value(old_squad)
    v_best = playing_value(best_squad)
    if v_old is not None and v_best is not None:
        print("\nSTARTING XI + CAPTAIN  (bench players only count if they would start)")
        print(f"  Now: {v_old:.2f}  ->  after the suggested plan: {v_best - TRANSFER_HIT_COST * best_hits:.2f}"
              f"{f'  (after the -{TRANSFER_HIT_COST * best_hits:g} hit)' if best_hits else ''}")

        if best_hits:
            free_squad, free_made, _ = solve(max_hits=0)
            v_free = playing_value(free_squad)
            if v_free is not None:
                print(f"  Free transfers only ({plan_text(old_names, free_squad)}): {v_free:.2f}")
                if v_best - TRANSFER_HIT_COST * best_hits <= v_free:
                    print("  WARNING: the hit does not pay off for the starting XI. Bench cover would play anyway,")
                    print("    so the free-transfer-only plan is at least as good this week.")


def print_playing_time_warnings(predictions: pd.DataFrame, players_in: set[str]) -> None:
    """Display only: flags suggested signings who have missed most recent
    matches. V1 ignores missed matches, so it can rate them as sure starters."""
    path = DATA_PROCESSED_DIR / "player_history.csv"
    if not path.exists():
        return
    history = pd.read_csv(path).sort_values("gameweek_id")
    for row in predictions[predictions["name"].isin(players_in)].itertuples():
        recent = history[history["player_id"] == row.id].tail(5)
        started = int((recent["minutes"] >= 60).sum())
        if started < 3:
            print(f"  WARNING: {row.name} played 60+ minutes in only {started} of the last {len(recent)} matches.")


def suggest(version: str, free_transfers: int, current_gameweek: int | None, budget_override: float | None) -> None:
    if current_gameweek is None:
        current_gameweek, old_squad_names, budget, sell_prices, source = load_current_squad(version)
    else:
        path = DECISIONS_DIR / f"gw{current_gameweek}_decision_{version}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found.")
        old_squad_names = set(pd.read_csv(path)[LIVE_NAME_COLUMN])
        budget, sell_prices = SQUAD_BUDGET, None
        source = f"the locked GW{current_gameweek} decision"

    if budget_override is not None:
        budget = budget_override

    predictions = load_live_predictions(version)

    new_squad, transfers_made, hits_taken = select_squad_with_transfers(
        predictions, old_squad_names, free_transfers, name_col="name", budget=budget,
        sell_prices=sell_prices,
    )

    new_names = set(new_squad["name"])
    players_out = old_squad_names - new_names
    players_in = new_names - old_squad_names

    print(f"\n{'='*70}")
    print(f"TRANSFER SUGGESTION ({version.upper()})")
    print(f"{'='*70}")
    print(f"Starting from: {source}")
    print(f"Total budget assumed: £{budget:.1f}m  |  Free transfers: {free_transfers}")
    if sell_prices:
        cost = sum(sell_prices.get(r.name, r.now_cost) for r in new_squad.itertuples(index=False))
        print(f"Money left in the bank after this plan: £{max(budget - cost, 0):.1f}m")
    print(f"Suggested transfers: {transfers_made}  |  Hits: {hits_taken}"
          f"  ({'-' + str(hits_taken * 4) + ' points' if hits_taken else 'no cost'})")

    if not players_out:
        print("\nNo beneficial transfer found — current squad is already optimal.")
    else:
        print(f"\n{'OUT':<20}{'IN':<20}")
        print(f"{'-'*40}")
        for position in ["GK", "DEF", "MID", "FWD"]:
            outs_this_pos = sorted(
                n for n in players_out
                if not predictions[predictions["name"] == n].empty
                and predictions[predictions["name"] == n]["position"].values[0] == position
            )
            ins_this_pos = sorted(
                n for n in players_in
                if not new_squad[new_squad["name"] == n].empty
                and new_squad[new_squad["name"] == n]["position"].values[0] == position
            )
            for o, i in zip(outs_this_pos, ins_this_pos):
                out_xpts = predictions[predictions["name"] == o]["xPts"].values[0]
                in_xpts = new_squad[new_squad["name"] == i]["xPts"].values[0]
                print(f"{o:<20}{i:<20}  ({out_xpts:.2f} -> {in_xpts:.2f})")

        print_playing_time_warnings(predictions, players_in)
        print_decision_check(predictions, old_squad_names, free_transfers, budget, new_squad, hits_taken, sell_prices)

    print(f"{'='*70}\n")

    target_gw = next_gameweek_from_calendar()
    if target_gw is None:
        target_gw = current_gameweek + 1
        logger.warning("No is_next gameweek in gameweeks.csv; naming the file GW%d (last lock + 1).", target_gw)
    out_path = DECISIONS_DIR / f"gw{target_gw}_transfer_suggestion_{version}.csv"
    new_squad.to_csv(out_path, index=False)
    logger.info("Saved suggested squad to %s (review only — nothing locked).", out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Suggest transfers based on the squad you currently own.")
    parser.add_argument("--version", default="v1", choices=list(SCORE_COLUMN_BY_VERSION.keys()))
    parser.add_argument("--free-transfers", type=int, required=True)
    parser.add_argument("--current-gameweek", type=int, default=None)
    parser.add_argument("--budget", type=float, default=None,
                         help="Total budget (squad sell value + in the bank). Overrides the synced value.")
    args = parser.parse_args()
    suggest(args.version, args.free_transfers, args.current_gameweek, args.budget)


if __name__ == "__main__":
    main()