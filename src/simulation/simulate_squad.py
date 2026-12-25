"""
simulate_squad.py

Display-only Monte Carlo view of your squad for the next gameweek. It does
not change V1, the suggestion or any lock, and writes nothing.

Team used:
  - the gameweek's V1 lock, if there is one (its XI, captain and vice);
  - otherwise the synced squad (decisions/current_squad.csv) with the XI and
    captain lock_squad would pick from V1's predictions.

It prints:
  - each player's simulated points: average, 80% range, chance of playing,
    chance of 6+ and 10+ points;
  - the team's total: average and 80% range, after automatic substitutions;
  - captain options: the team total with each candidate as captain, and how
    often he blanks (2 points or fewer);
  - bench orders: the team average for every order of the 3 outfield
    substitutes (the lock does not set one).

Backtest (python -m src.simulation.backtest_simulation): on GW11-16 the
averages were as accurate as V3's and far better than V1's, but the 80%
ranges held ~79% of real scores (target 80%) once playing chances were
calibrated (25 Dec); before that, 76%.

Usage:
    python -m src.simulation.simulate_squad
    python -m src.simulation.simulate_squad --sims 20000
"""

from __future__ import annotations

import argparse
import itertools
import logging

import numpy as np
import pandas as pd

from src.cleaning.utils import DATA_PROCESSED_DIR
from src.evaluation.backtest_v3 import load_snapshot
from src.evaluation.suggest_transfers import DECISIONS_DIR, SNAPSHOT_PATH
from src.optimization.lineup_selector import assign_captaincy, select_starting_xi
from src.simulation import team_priors
from src.simulation.simulate_gameweek import NOT_PLAYED, Settings, run_gameweek, squad_points

BLANK = 2   # a captain "blanks" at 2 points or fewer


def next_gameweek() -> int:
    gws = pd.read_csv(DATA_PROCESSED_DIR / "gameweeks.csv")
    nxt = gws[gws["is_next"] == True]  # noqa: E712
    if nxt.empty:
        raise SystemExit("No upcoming gameweek in gameweeks.csv. Refresh the data.")
    return int(nxt["gameweek_id"].iloc[0])


def load_team(gameweek: int, preds: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Squad with columns id, web_name, team_name, position, xPts, role
    ('starting'/'bench'), is_captain, is_vice_captain."""
    lock = DECISIONS_DIR / f"gw{gameweek}_decision_v1.csv"
    if lock.exists():
        d = pd.read_csv(lock).rename(columns={"player_id": "id", "predicted_xPts": "xPts", "squad_role": "role"})
        source = f"your GW{gameweek} V1 lock"
        if SNAPSHOT_PATH.exists():
            synced = set(pd.read_csv(SNAPSHOT_PATH)["id"])
            if synced != set(d["id"]):
                print("⚠ The synced squad differs from the lock. Showing the lock.")
        return d[["id", "web_name", "team_name", "position", "xPts", "role", "is_captain", "is_vice_captain"]], source

    if not SNAPSHOT_PATH.exists():
        raise SystemExit("No lock and no synced squad. Run sync_squad first.")
    snap = pd.read_csv(SNAPSHOT_PATH)
    squad = snap[["id", "web_name", "team_name", "position"]].merge(preds[["id", "xPts"]], on="id", how="left")
    if squad["xPts"].isna().any():
        raise SystemExit("Some squad players have no V1 prediction. Rebuild features and run xpts_v1.")
    xi, _ = select_starting_xi(squad)
    captain, vice = assign_captaincy(xi)
    squad["role"] = np.where(squad["id"].isin(xi["id"]), "starting", "bench")
    squad["is_captain"] = squad["web_name"] == captain
    squad["is_vice_captain"] = squad["web_name"] == vice
    return squad, "the synced squad with V1's XI and captain (not locked)"


def bench_in_default_order(team: pd.DataFrame) -> list[int]:
    """Bench goalkeeper first, then outfield players by V1 xPts."""
    bench = team[team["role"] == "bench"]
    gk = bench[bench["position"] == "GK"]["id"].tolist()
    outfield = bench[bench["position"] != "GK"].sort_values("xPts", ascending=False)["id"].tolist()
    return gk + outfield


def fmt_range(x: np.ndarray) -> str:
    return f"{np.percentile(x, 10):.0f}-{np.percentile(x, 90):.0f}"


def run(gameweek: int | None, n_sims: int, seed: int) -> None:
    gw = gameweek or next_gameweek()
    players = pd.read_csv(DATA_PROCESSED_DIR / "players.csv")
    features = pd.read_csv(DATA_PROCESSED_DIR / "features.csv")
    history = pd.read_csv(DATA_PROCESSED_DIR / "player_history.csv").drop_duplicates(
        ["player_id", "gameweek_id", "kickoff_time"])
    fixtures = pd.read_csv(DATA_PROCESSED_DIR / "fixtures.csv")
    teams = pd.read_csv(DATA_PROCESSED_DIR / "teams.csv").set_index("team_id")["short_name"]
    preds = pd.read_csv(DATA_PROCESSED_DIR / "predictions_v1.csv")

    latest = int(history["gameweek_id"].max())
    if latest < gw - 1:
        print(f"⚠ Player history stops at GW{latest}, but GW{gw - 1} is the last gameweek. "
              "Fetch with --player-history and rebuild first.")

    team, source = load_team(gw, preds)
    past = history[history["gameweek_id"] < gw]
    # Saved FPL snapshots from before recent deadlines, for the playing-chance calibration.
    deadlines = pd.to_datetime(pd.read_csv(DATA_PROCESSED_DIR / "gameweeks.csv")
                               .set_index("gameweek_id")["deadline_time"], utc=True)
    team_names = pd.read_csv(DATA_PROCESSED_DIR / "teams.csv").set_index("team_id")["name"]
    window = range(max(2, gw - Settings().calibration_window), gw)
    snapshots = {g: s for g in window if (s := load_snapshot(g, deadlines, team_names)) is not None}
    if len(snapshots) < len(window):
        print(f"Playing chances calibrated on {len(snapshots)} of the last {len(window)} gameweeks "
              "(no snapshot saved before the others).")
    sim = run_gameweek(players, features, past, fixtures, gw, n_sims=n_sims, seed=seed, snapshots=snapshots,
                       team_priors=team_priors.load_for_current_season())

    starters = team[team["role"] == "starting"]["id"].tolist()
    bench = bench_in_default_order(team)
    captain = int(team.loc[team["is_captain"], "id"].iloc[0])
    vice = int(team.loc[team["is_vice_captain"], "id"].iloc[0])
    name = team.set_index("id")["web_name"]

    opp = {}
    for fx in sim.lambdas.itertuples():
        opp[fx.team_h] = f"{teams[fx.team_a]} (H)"
        opp[fx.team_a] = f"{teams[fx.team_h]} (A)"
    club = players.set_index("id")["team"]

    print(f"\nMONTE CARLO VIEW, GW{gw}: {n_sims:,} simulated gameweeks")
    print(f"Team: {source}. Display only: nothing is saved or changed.\n")

    rows = []
    for _, p in team.iterrows():
        c = sim.column(int(p["id"]))
        pts, st = sim.points[:, c], sim.state[:, c]
        role = ("C" if p["is_captain"] else "VC" if p["is_vice_captain"] else "") if p["role"] == "starting" else "bench"
        rows.append({"player": p["web_name"], "pos": p["position"], "vs": opp.get(club.get(p["id"]), "no match"),
                     "role": role, "V1 xPts": p["xPts"], "sim avg": pts.mean(), "80% range": fmt_range(pts),
                     "plays": (st > NOT_PLAYED).mean(), "6+": (pts >= 6).mean(), "10+": (pts >= 10).mean(),
                     "_order": (p["role"] != "starting", ["GK", "DEF", "MID", "FWD"].index(p["position"]))})
    table = pd.DataFrame(rows).sort_values("_order", kind="stable").drop(columns="_order")
    pct = lambda v: f"{v:.0%}"
    print(table.to_string(index=False, formatters={"V1 xPts": "{:.2f}".format, "sim avg": "{:.2f}".format,
                                                    "plays": pct, "6+": pct, "10+": pct}))

    total = squad_points(sim, starters, bench, captain, vice)
    print(f"\nTEAM TOTAL (XI + captain, automatic subs, before hits)")
    print(f"  average {total.mean():.1f} | 80% range {fmt_range(total)} | median {np.median(total):.0f}")
    print("  In the backtest, 79% of real scores fell inside this kind of 80% range.")

    # Captain options: the 5 starters with the highest simulated average, plus the current captain.
    avg = {pid: sim.points[:, sim.column(pid)].mean() for pid in starters}
    options = sorted(set(sorted(starters, key=avg.get, reverse=True)[:5]) | {captain}, key=avg.get, reverse=True)
    base = total.mean()
    print("\nCAPTAIN OPTIONS (vice-captain stays the same unless he is the captain)")
    cap_rows = []
    for pid in options:
        v = vice if pid != vice else captain
        t = squad_points(sim, starters, bench, pid, v)
        own = sim.points[:, sim.column(pid)]
        cap_rows.append({"captain": name[pid] + (" (current)" if pid == captain else ""),
                         "team avg": t.mean(), "vs current": t.mean() - base,
                         "his 80% range": fmt_range(own), "blank (<=2)": (own <= BLANK).mean(),
                         "10+": (own >= 10).mean()})
    print(pd.DataFrame(cap_rows).to_string(index=False, formatters={
        "team avg": "{:.1f}".format, "vs current": "{:+.2f}".format,
        "blank (<=2)": pct, "10+": pct}))
    both = ((sim.points[:, sim.column(captain)] <= BLANK) & (sim.points[:, sim.column(vice)] <= BLANK)).mean()
    print(f"  Captain {name[captain]} and vice {name[vice]} both blank in {both:.0%} of simulations.")

    # Starting XI check: the best XI and captain by simulated average.
    by_sim = team.assign(xPts=[sim.points[:, sim.column(int(i))].mean() for i in team["id"]])
    sim_xi, sim_bench = select_starting_xi(by_sim)
    sim_cap, sim_vice = (int(by_sim.set_index("web_name").loc[n, "id"]) for n in assign_captaincy(sim_xi))
    sim_bench_ids = (sim_bench[sim_bench["position"] == "GK"]["id"].tolist()
                     + sim_bench[sim_bench["position"] != "GK"]["id"].tolist())
    t_sim = squad_points(sim, sim_xi["id"].tolist(), sim_bench_ids, sim_cap, sim_vice)
    shape = lambda ids: "-".join(str(sum(team.set_index("id").loc[i, "position"] == p for i in ids))
                                 for p in ["DEF", "MID", "FWD"])
    print("\nSTARTING XI CHECK (best XI and captain by simulated average)")
    if set(sim_xi["id"]) == set(starters) and sim_cap == captain:
        print("  The simulation agrees with this XI and captain.")
    else:
        ins = [name[i] for i in sim_xi["id"] if i not in starters]
        outs = [name[i] for i in starters if i not in set(sim_xi["id"])]
        print(f"  This XI ({shape(starters)}): average {base:.1f}")
        print(f"  Simulation's XI ({shape(sim_xi['id'])}): average {t_sim.mean():.1f} ({t_sim.mean() - base:+.1f})"
              + (f", start {', '.join(ins)} instead of {', '.join(outs)}" if ins else "")
              + (f", captain {name[sim_cap]}" if sim_cap != captain else ""))
        print("  The simulation uses V3's playing time and rates, so this is a second opinion, not V1's choice.")

    gk, outfield = bench[:1] if team.set_index("id").loc[bench[0], "position"] == "GK" else [], \
        [b for b in bench if team.set_index("id").loc[b, "position"] != "GK"]
    print("\nBENCH ORDER (outfield substitutes, first to last)")
    order_rows = []
    for perm in itertools.permutations(outfield):
        t = squad_points(sim, starters, gk + list(perm), captain, vice)
        order_rows.append({"order": ", ".join(name[p] for p in perm), "team avg": t.mean(),
                           "default": "<- by V1 xPts" if list(perm) == outfield else ""})
    orders = pd.DataFrame(order_rows).sort_values("team avg", ascending=False)
    orders["vs best"] = orders["team avg"] - orders["team avg"].max()
    print(orders[["order", "team avg", "vs best", "default"]].to_string(
        index=False, formatters={"team avg": "{:.2f}".format, "vs best": "{:+.2f}".format}))
    print("  Differences under about 0.1 are within simulation noise.")


def main() -> None:
    logging.getLogger().setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Monte Carlo view of your squad (display only).")
    parser.add_argument("--gameweek", type=int, default=None, help="default: the next gameweek")
    parser.add_argument("--sims", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.gameweek, args.sims, args.seed)


if __name__ == "__main__":
    main()
