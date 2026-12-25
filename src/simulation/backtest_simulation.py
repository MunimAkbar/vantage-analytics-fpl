"""
backtest_simulation.py

Tests the Monte Carlo simulator on this season's finished gameweeks. Each
gameweek is simulated from matches played before it plus the last FPL
snapshot saved before its deadline (same inputs as backtest_v3.py), then
compared with what happened. Writes nothing.

What it checks:
  - Players: is the average right (MAE, bias, against V1 and V3), and are the
    ranges right? If the 80% range is honest, about 80% of real scores fall
    inside it, and the PIT values are spread evenly over 0-1. The ranked
    probability score (RPS, lower is better) is compared with a simple
    baseline: each player's own last 8 scores, missed matches as 0.
  - Teams: predicted vs real goals and clean-sheet rates.
  - Squads (optional, --entry): the real FPL teams' XI, bench order and
    captain each week, scored with automatic substitutions. Entry ids are
    read from the command line only and are not saved anywhere.

Settings were chosen on GW4-10 (--grid), so judge the simulator on GW11+.

Usage:
    python -m src.simulation.backtest_simulation
    python -m src.simulation.backtest_simulation --from-gameweek 4 --to-gameweek 10 --grid
    python -m src.simulation.backtest_simulation --entry 123 --entry 456
"""

from __future__ import annotations

import argparse
import itertools
import logging
import time

import numpy as np
import pandas as pd

from src.cleaning.utils import DATA_PROCESSED_DIR
from src.evaluation.backtest_v3 import features_as_of, load_snapshot
from src.models import xpts_v1, xpts_v3
from src.simulation import team_priors
from src.simulation.simulate_gameweek import NOT_PLAYED, Settings, run_gameweek, squad_points, team_matches

API = "https://fantasy.premierleague.com/api"
RPS_RANGE = range(-3, 31)
THRESHOLDS = [1, 4, 7, 10]
BASELINE_WINDOW = 8


def load_data():
    history, fixtures, teams, gameweeks = (
        pd.read_csv(DATA_PROCESSED_DIR / f"{n}.csv") for n in ["player_history", "fixtures", "teams", "gameweeks"])
    history = history.drop_duplicates(["player_id", "gameweek_id", "kickoff_time"])
    deadlines = pd.to_datetime(gameweeks.set_index("gameweek_id")["deadline_time"], utc=True)
    unfinished = set(fixtures.loc[~fixtures["finished_provisional"].astype(bool), "gameweek_id"])
    done = sorted(int(g) for g in set(fixtures["gameweek_id"]) - unfinished)
    return history, fixtures, teams, deadlines, done


_SNAPSHOTS: dict = {}
TEAM_PRIORS = team_priors.load_for_current_season()


def snapshots_before(gw, deadlines, teams) -> dict:
    """FPL snapshots saved before each earlier gameweek's deadline (cached)."""
    for g in range(2, gw):
        if g not in _SNAPSHOTS:
            _SNAPSHOTS[g] = load_snapshot(g, deadlines, teams.set_index("team_id")["name"])
    return {g: _SNAPSHOTS[g] for g in range(2, gw) if _SNAPSHOTS[g] is not None}


def prepare(gw, history, fixtures, teams, deadlines):
    """Inputs exactly as they were before gw's deadline, or None if no
    snapshot was saved in time."""
    players = load_snapshot(gw, deadlines, teams.set_index("team_id")["name"])
    if players is None:
        return None
    past = history[history["gameweek_id"] < gw]
    as_of = fixtures.assign(finished=fixtures["gameweek_id"] < gw)
    features = features_as_of(players, teams, past, as_of)
    return players, past, as_of, features


def player_scores(sim, actual: pd.Series, baseline: np.ndarray) -> dict:
    """Distribution scores for players with a known result."""
    pts = sim.points
    y = actual.to_numpy()
    rng = np.random.default_rng(1)
    below = (pts < y).mean(0)
    at_or_below = (pts <= y).mean(0)
    pit = below + rng.random(len(y)) * (at_or_below - below)

    def rps(cdf_at):  # cdf_at(k) -> P(points <= k) per player
        return sum((cdf_at(k) - (y <= k)) ** 2 for k in RPS_RANGE) / len(RPS_RANGE)

    out = {
        "players": len(y),
        "pred_mean": pts.mean(0).mean(), "real_mean": y.mean(),
        "MAE_sim": np.abs(pts.mean(0) - y).mean(),
        "in_80pct_range": ((pit >= 0.1) & (pit <= 0.9)).mean(),
        "pit_low_10pct": (pit < 0.1).mean(), "pit_high_10pct": (pit > 0.9).mean(),
        "RPS_sim": rps(lambda k: (pts <= k).mean(0)).mean(),
        "RPS_baseline": rps(lambda k: (baseline <= k).mean(1)).mean(),
    }
    for t in THRESHOLDS:
        p = (pts >= t).mean(0)
        out[f"P{t}+_pred"], out[f"P{t}+_real"] = p.mean(), (y >= t).mean()
        out[f"Brier{t}+_sim"] = ((p - (y >= t)) ** 2).mean()
        out[f"Brier{t}+_base"] = (((baseline >= t).mean(1) - (y >= t)) ** 2).mean()
    return out


def recent_scores(history: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    """Each player's last BASELINE_WINDOW scores (missed matches = 0),
    padded with 0 for players with fewer matches."""
    h = history.sort_values(["player_id", "gameweek_id"]).groupby("player_id").tail(BASELINE_WINDOW)
    groups = h.groupby("player_id")["total_points"].apply(list)
    return np.array([(groups.get(i, []) + [0] * BASELINE_WINDOW)[:BASELINE_WINDOW] for i in ids], dtype=float)


def team_scores(sim, fixtures_gw: pd.DataFrame, history_gw: pd.DataFrame) -> list[dict]:
    """Per team per match: simulated vs real goals, xG and clean sheet."""
    xg = team_matches(history_gw, fixtures_gw).set_index("id")[["xg_h", "xg_a"]]
    rows = []
    for fx in fixtures_gw.itertuples():
        gh, ga = sim.goals[fx.id]
        xh, xa = xg.loc[fx.id] if fx.id in xg.index else (np.nan, np.nan)
        for goals_for, conceded, real_for, real_against, real_xg in [
                (gh, ga, fx.team_h_score, fx.team_a_score, xh),
                (ga, gh, fx.team_a_score, fx.team_h_score, xa)]:
            rows.append({"pred_goals": goals_for.mean(), "real_goals": real_for, "real_xg": real_xg,
                         "pred_cs": (conceded == 0).mean(), "real_cs": float(real_against == 0)})
    return rows


def fetch_picks(entry: int, gw: int) -> dict | None:
    import requests  # only needed for --entry
    r = requests.get(f"{API}/entry/{entry}/event/{gw}/picks/", timeout=20,
                     headers={"User-Agent": "vantage-analytics backtest"})
    time.sleep(0.5)
    return r.json() if r.ok else None


def squad_check(sim, picks: dict) -> dict | None:
    if picks.get("active_chip") in ("bboost", "3xc"):
        return None  # bench boost and triple captain score differently; skip
    p = sorted(picks["picks"], key=lambda x: x["position"])
    ids = [x["element"] for x in p]
    if any(i not in set(sim.player_ids) for i in ids):
        return None
    cap = next(x["element"] for x in p if x["is_captain"])
    vice = next(x["element"] for x in p if x["is_vice_captain"])
    total = squad_points(sim, ids[:11], ids[11:], cap, vice)
    real = picks["entry_history"]["points"]
    return {"pred_mean": total.mean(), "p10": np.percentile(total, 10), "p90": np.percentile(total, 90),
            "real": real, "percentile": (total < real).mean() + 0.5 * (total == real).mean(), "sims": total}


def run(from_gw: int, to_gw: int, settings: Settings, n_sims: int, entries: list[int], quiet: bool = False):
    history, fixtures, teams, deadlines, done = load_data()
    per_gw, team_rows, squad_rows = [], [], []
    for gw in [g for g in done if from_gw <= g <= to_gw and g >= 2]:
        prep = prepare(gw, history, fixtures, teams, deadlines)
        if prep is None:
            print(f"GW{gw}: no snapshot saved before its deadline, skipped")
            continue
        players, past, as_of, features = prep
        sim = run_gameweek(players, features, past, as_of, gw, settings, n_sims=n_sims, seed=gw,
                           snapshots=snapshots_before(gw, deadlines, teams), team_priors=TEAM_PRIORS)
        actual = history[history["gameweek_id"] == gw].groupby("player_id")["total_points"].sum()
        minutes = history[history["gameweek_id"] == gw].groupby("player_id")["minutes"].sum()
        known = np.isin(sim.player_ids, actual.index)
        sub = type(sim)(sim.player_ids[known], sim.positions[known], sim.points[:, known],
                        sim.state[:, known], sim.lambdas, sim.goals)
        y = actual.reindex(sub.player_ids)
        scores = player_scores(sub, y, recent_scores(past, sub.player_ids))
        m = minutes.reindex(sub.player_ids).to_numpy()
        scores.update(plays_pred=(sub.state > NOT_PLAYED).mean(0).mean(), plays_real=(m > 0).mean(),
                      plays60_pred=(sub.state == 2).mean(0).mean(), plays60_real=(m >= 60).mean(),
                      sure_starters=((sub.state > NOT_PLAYED).mean(0) >= 0.97).sum())

        coef = xpts_v3.fit_attack_multiplier(past, as_of)
        f = features.set_index("id").reindex(sub.player_ids).reset_index()
        v1 = f.apply(xpts_v1.compute_xpts, axis=1)["xPts"].to_numpy()
        v3 = xpts_v3.predict(f, players, past, coef)["xPts"].to_numpy()
        scores.update(gameweek=gw, MAE_v1=np.abs(v1 - y.to_numpy()).mean(), MAE_v3=np.abs(v3 - y.to_numpy()).mean())
        per_gw.append(scores)
        team_rows += [dict(r, gameweek=gw) for r in team_scores(
            sim, fixtures[fixtures["gameweek_id"] == gw], history[history["gameweek_id"] == gw])]

        results = {}
        for e in entries:
            picks = fetch_picks(e, gw)
            res = squad_check(sim, picks) if picks else None
            if res:
                results[e] = res
                squad_rows.append({"gameweek": gw, "entry": f"team {entries.index(e) + 1}",
                                   **{k: v for k, v in res.items() if k != "sims"}})
        if len(results) == 2:
            a, b = (results[e]["sims"] for e in entries)
            squad_rows[-2]["p_beats_other"] = (a > b).mean() + 0.5 * (a == b).mean()
            squad_rows[-1]["p_beats_other"] = (b > a).mean() + 0.5 * (a == b).mean()
        if not quiet:
            print(f"GW{gw}: RPS sim {scores['RPS_sim']:.3f} vs baseline {scores['RPS_baseline']:.3f}, "
                  f"in 80% range {scores['in_80pct_range']:.1%}")
    return pd.DataFrame(per_gw), pd.DataFrame(team_rows), pd.DataFrame(squad_rows)


def report(per_gw, teams, squads):
    pd.set_option("display.width", 200)
    cols = ["gameweek", "players", "pred_mean", "real_mean", "MAE_sim", "MAE_v1", "MAE_v3",
            "RPS_sim", "RPS_baseline", "in_80pct_range", "pit_low_10pct", "pit_high_10pct"]
    print("\nPLAYERS, per gameweek (RPS and MAE: lower is better; 80% range should hold ~0.80, each tail ~0.10)")
    print(per_gw[cols].round(3).to_string(index=False))
    print("\nAverage:")
    print(per_gw[cols[1:]].mean().round(3).to_string())
    rel = pd.DataFrame([{"event": f"{t}+ points", "predicted": per_gw[f"P{t}+_pred"].mean(),
                         "real": per_gw[f"P{t}+_real"].mean(), "Brier_sim": per_gw[f"Brier{t}+_sim"].mean(),
                         "Brier_baseline": per_gw[f"Brier{t}+_base"].mean()} for t in THRESHOLDS])
    print("\nPlaying: predicted vs real share of players (average per gameweek)")
    print(f"  any minutes: predicted {per_gw['plays_pred'].mean():.1%}, real {per_gw['plays_real'].mean():.1%}")
    print(f"  60+ minutes: predicted {per_gw['plays60_pred'].mean():.1%}, real {per_gw['plays60_real'].mean():.1%}")
    print(f"  players given a 97%+ chance of playing: {per_gw['sure_starters'].mean():.0f} per gameweek")
    print("\nHow often players reach N points: predicted vs real (Brier: lower is better)")
    print(rel.round(3).to_string(index=False))

    print("\nTEAMS")
    print(f"  goals per team per match: predicted {teams['pred_goals'].mean():.2f}, real {teams['real_goals'].mean():.2f}")
    print(f"  clean sheets: predicted {teams['pred_cs'].mean():.1%}, real {teams['real_cs'].mean():.1%}")
    bins = pd.cut(teams["pred_cs"], [0, 0.2, 0.3, 0.4, 1])
    print("  clean sheets by predicted chance:")
    print(teams.groupby(bins, observed=True)[["pred_cs", "real_cs"]].agg(["mean", "size"]).round(2).to_string())
    corr = teams["pred_goals"].corr(teams["real_goals"])
    corr_xg = teams["pred_goals"].corr(teams["real_xg"])
    print(f"  correlation of predicted goals with real xG: {corr_xg:.2f}, with real goals: {corr:.2f}")
    print("  (single-match goals are very random: on GW11-16 even ratings fitted on the whole season,")
    print("   future included, reached only 0.33 with goals and 0.58 with xG)")

    if not squads.empty:
        print("\nSQUADS (real XI, bench order and captain; points before hits)")
        print(squads.round(2).to_string(index=False))
        inside = ((squads["real"] >= squads["p10"]) & (squads["real"] <= squads["p90"])).mean()
        print(f"  real score inside the 80% range: {inside:.0%} of {len(squads)} squad-weeks")


def grid(from_gw, to_gw, n_sims):
    """Tries the main settings on the tuning gameweeks; lower RPS is better."""
    rows = []
    options = [(False, 0)] + [(True, w) for w in (3, 6, 12)]
    for (calibrate, window), rates in itertools.product(options, ["v1", "v3"]):
        s = Settings(rates_model=rates, playing_calibration=calibrate, calibration_window=window or 6)
        per_gw, teams, _ = run(from_gw, to_gw, s, n_sims, [], quiet=True)
        rows.append({"calibration": f"{window} GWs" if calibrate else "off", "rates": rates,
                     "RPS": per_gw["RPS_sim"].mean(), "MAE": per_gw["MAE_sim"].mean(),
                     "in_80pct": per_gw["in_80pct_range"].mean()})
        print(rows[-1])
    print(pd.DataFrame(rows).sort_values("RPS").round(4).to_string(index=False))


def main() -> None:
    logging.getLogger().setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Backtest the Monte Carlo simulator.")
    parser.add_argument("--from-gameweek", type=int, default=11)
    parser.add_argument("--to-gameweek", type=int, default=38)
    parser.add_argument("--sims", type=int, default=5000)
    parser.add_argument("--grid", action="store_true", help="compare settings (use on GW4-10 only)")
    parser.add_argument("--entry", type=int, action="append", default=[],
                        help="FPL entry id whose real teams to score (not saved)")
    args = parser.parse_args()
    if args.grid:
        grid(args.from_gameweek, args.to_gameweek, args.sims)
        return
    report(*run(args.from_gameweek, args.to_gameweek, Settings(), args.sims, args.entry))


if __name__ == "__main__":
    main()
