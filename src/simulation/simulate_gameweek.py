"""
simulate_gameweek.py

Monte Carlo simulation of one gameweek. Instead of one expected-points number
per player, every match is played n_sims times and each player gets a full
distribution of points. Squads are scored on the same simulated matches, so
teammates rise and fall together (three Brighton defenders share one clean
sheet), and automatic substitutions and the vice-captain rule are applied.

How one simulated match works:
  1. Each team's expected goals (lambda) comes from team ratings: its own
     xG per match and the opponent's xG conceded per match, from finished
     matches only, pulled towards the league average, with a home/away
     split. Scaled so total goals match total xG in past matches.
  2. Each player's minutes are drawn: did not play, came on / went off
     before 60, or 60+. Two inputs are available: "v1" (V1's p_start and
     average minutes) and "v3" (V3's playing time, which counts missed
     matches and injury flags).
  3. Team goals ~ Poisson(lambda). Each goal goes to a player on the pitch
     in proportion to xG per 90 x minutes, with a small share for own goals
     and players with no data. Each goal is assisted with the league's
     assist rate, shared in proportion to xA per 90 x minutes.
  4. Clean sheets and goals conceded follow from the opponent's simulated
     goals. Saves, yellow cards and defensive contribution points are drawn
     from each player's recent rates, pulled towards the position average.
  5. Bonus is drawn from how often players with the same position, minutes,
     goals, assists and clean sheet got 0-3 bonus in past matches.

Everything is fitted on matches before the gameweek, so it can be backtested
without leakage (see backtest_simulation.py). Nothing here writes files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from configs.fpl_scoring import (
    ASSIST_POINTS,
    CLEAN_SHEET_POINTS,
    GOAL_POINTS,
    MINUTES_POINTS_60_PLUS,
    MINUTES_POINTS_UNDER_60,
)
from configs.fpl_scoring_extra import (
    DEFENSIVE_CONTRIBUTION_POINTS,
    GOALS_CONCEDED_PER_MINUS_POINT,
    GOALS_CONCEDED_POSITIONS,
    MAX_BONUS,
    MIN_STARTERS,
    SAVES_PER_POINT,
    YELLOW_CARD_POINTS,
)
from src.models import xpts_v3

POSITIONS = ["GK", "DEF", "MID", "FWD"]
NOT_PLAYED, SUB, PLAYED_60 = 0, 1, 2

DEFAULT_LEAGUE_XG = 1.4      # per team per match, used only with no history
DEFAULT_F60 = 85 / 90        # share of 90 minutes when a player plays 60+
DEFAULT_FSUB = 25 / 90       # share of 90 minutes when he plays 1-59
RATE_WINDOW = 8              # recent appearances used for saves and DC rates
BONUS_SMOOTHING = 5.0       # pseudo-matches mixed in from the parent cell
SAVES_BUCKETS = [3, 6]       # goalkeeper saves: 0-2, 3-5, 6+
FACTOR_PRIOR = 10.0          # pseudo-events pulling position factors towards 1


@dataclass
class Settings:
    """The few choices the simulator makes. Defaults were chosen on GW4-10
    with backtest_simulation.py and then tested on GW11-16."""
    minutes_model: str = "v3"        # "v1" or "v3"
    rates_model: str = "v3"          # "v1" (last-5 per 90) or "v3" (shrunk)
    team_prior_matches: float = 6.0  # league-average matches mixed into team ratings (no last season)
    use_last_season: bool = True     # start team ratings from last season (team_priors.py)
    last_season_matches: float = 20.0  # how many matches last season counts for
    last_season_regression: float = 0.9  # share of last season's gap to average kept
    rate_prior_apps: float = 4.0     # position-average appearances mixed into player rates
    match_dispersion: float = 0.0    # 0 = plain Poisson; k > 0 = gamma(k) noise on lambda
    playing_calibration: bool = True # map raw playing chances to real past rates (v3 minutes only)
    calibration_window: int = 6      # past gameweeks used to fit that map
    position_factors: bool = True    # share assists by how FPL credits each position


# ---------------------------------------------------------------- team strength

def team_matches(history: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """One row per finished match in `history`: home and away xG (summed over
    players) and the real score. Teams come from the fixture list, so a player
    who changed clubs is counted for the club he played for."""
    fx = fixtures[["id", "gameweek_id", "team_h", "team_a", "team_h_score", "team_a_score"]]
    h = history[["gameweek_id", "opponent_team", "was_home", "expected_goals"]]
    home = h[h["was_home"]].merge(fx, left_on=["gameweek_id", "opponent_team"],
                                  right_on=["gameweek_id", "team_a"])
    away = h[~h["was_home"]].merge(fx, left_on=["gameweek_id", "opponent_team"],
                                   right_on=["gameweek_id", "team_h"])
    xg_h = home.groupby("id")["expected_goals"].sum().rename("xg_h")
    xg_a = away.groupby("id")["expected_goals"].sum().rename("xg_a")
    played = fx[fx["id"].isin(xg_h.index.union(xg_a.index))].set_index("id")
    out = played.join(xg_h).join(xg_a).fillna({"xg_h": 0.0, "xg_a": 0.0})
    return out.dropna(subset=["team_h_score", "team_a_score"]).reset_index()


@dataclass
class TeamRatings:
    attack: dict          # team id -> xG per match, shrunk
    defence: dict         # team id -> xG conceded per match, shrunk
    league_xg: float
    home_xg: float
    away_xg: float
    goal_scale: float     # real goals per unit of xG


def fit_team_ratings(matches: pd.DataFrame, team_ids, prior_matches: float,
                     priors: tuple[dict, float] | None = None, prior_regression: float = 1.0) -> TeamRatings:
    """Attack and defence (xG for and against per match), shrunk towards a
    starting value by `prior_matches` pseudo-matches. Without `priors` the
    starting value is the league average. With `priors` = ({team id:
    (attack, defence) relative to the league}, last season's league xG) it is
    each team's last-season strength, pulled `1 - prior_regression` of the way
    back to average (see team_priors.py)."""
    if matches.empty and priors is None:
        flat = {t: DEFAULT_LEAGUE_XG for t in team_ids}
        return TeamRatings(flat, dict(flat), DEFAULT_LEAGUE_XG, DEFAULT_LEAGUE_XG,
                           DEFAULT_LEAGUE_XG, 1.0)
    if matches.empty:  # first gameweek: last season only
        league = home_xg = away_xg = priors[1]
        goal_scale = 1.0
    else:
        home_xg, away_xg = matches["xg_h"].mean(), matches["xg_a"].mean()
        league = (home_xg + away_xg) / 2
        goals = (matches["team_h_score"] + matches["team_a_score"]).sum()
        xg = (matches["xg_h"] + matches["xg_a"]).sum()
        goal_scale = float(goals / xg) if xg > 0 else 1.0
    rows = pd.concat([
        pd.DataFrame({"team": matches["team_h"], "xgf": matches["xg_h"], "xga": matches["xg_a"]}),
        pd.DataFrame({"team": matches["team_a"], "xgf": matches["xg_a"], "xga": matches["xg_h"]}),
    ]) if not matches.empty else pd.DataFrame(columns=["team", "xgf", "xga"])
    g = rows.groupby("team").agg(n=("xgf", "size"), xgf=("xgf", "sum"), xga=("xga", "sum"))
    g = g.reindex(list(team_ids)).fillna(0)
    if priors is None:
        start_att = start_def = pd.Series(1.0, index=g.index)
    else:
        rel = priors[0]
        start_att = pd.Series({t: 1 + prior_regression * (rel.get(t, (1.0, 1.0))[0] - 1) for t in g.index})
        start_def = pd.Series({t: 1 + prior_regression * (rel.get(t, (1.0, 1.0))[1] - 1) for t in g.index})
    shrink = lambda total, start: (total + prior_matches * league * start) / (g["n"] + prior_matches)
    return TeamRatings(shrink(g["xgf"], start_att).to_dict(), shrink(g["xga"], start_def).to_dict(),
                       league, home_xg, away_xg, goal_scale)


def fixture_lambdas(fixtures_gw: pd.DataFrame, r: TeamRatings) -> pd.DataFrame:
    """Expected goals for each side of each fixture this gameweek."""
    out = fixtures_gw[["id", "team_h", "team_a"]].copy()
    L = r.league_xg
    out["lambda_h"] = [r.home_xg * (r.attack[h] / L) * (r.defence[a] / L) * r.goal_scale
                       for h, a in zip(out["team_h"], out["team_a"])]
    out["lambda_a"] = [r.away_xg * (r.attack[a] / L) * (r.defence[h] / L) * r.goal_scale
                       for h, a in zip(out["team_h"], out["team_a"])]
    return out


# ---------------------------------------------------------------- player inputs

def _shrunk(count: pd.Series, n: pd.Series, prior_rate: pd.Series, prior_n: float) -> pd.Series:
    return (count + prior_n * prior_rate) / (n + prior_n)


def availability(info: pd.DataFrame) -> pd.Series:
    """FPL's chance of playing (0-1), as V3 reads it: 0 when injured,
    suspended, gone or ineligible, 1 when not flagged."""
    return (info["chance_of_playing_next_round"].fillna(100) / 100).where(
        ~info["status"].isin(xpts_v3.UNAVAILABLE), 0.0)


# ---------------------------------------------------------------- playing calibration
#
# V3's playing time is a recency-weighted share of recent matches. Taken as a
# probability it is too sure: on GW4-10, unflagged players at ~100% played 93%
# of the time, players at 0% still played 9.5%, and flagged players (25-75%)
# played more often than flag x share said. So each gameweek the raw values
# are mapped to how often players with similar values actually played in the
# past few gameweeks. Flagged players get their own, coarser map.

UNFLAGGED_BINS = [-0.01, 0.01, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.01]
FLAGGED_BINS = [-0.01, 0.3, 0.6, 1.01]
CALIBRATION_PRIOR = 10.0   # pseudo-players at the raw value mixed into each bin
MIN_CALIBRATION_ROWS = 500


def playing_samples(history: pd.DataFrame, snapshots: dict, gameweeks) -> pd.DataFrame:
    """One row per player per past gameweek g: raw playing shares from matches
    before g, FPL's flag in the snapshot saved before g's deadline, and whether
    he played at g. `snapshots` maps g -> players DataFrame (id, status,
    chance_of_playing_next_round); gameweeks without one are skipped."""
    rows = []
    for g in gameweeks:
        snap = snapshots.get(g)
        if snap is None:
            continue
        ids = snap["id"]
        time = xpts_v3.playing_time(history[history["gameweek_id"] < g]).reindex(ids).fillna(0)
        minutes = history[history["gameweek_id"] == g].groupby("player_id")["minutes"].sum().reindex(ids)
        rows.append(pd.DataFrame({
            "raw60": time["share_60"].to_numpy(), "rawany": (time["share_60"] + time["share_sub"]).to_numpy(),
            "avail": availability(snap.set_index("id").reindex(ids)).to_numpy(), "minutes": minutes.to_numpy(),
        }))
    if not rows:
        return pd.DataFrame(columns=["raw60", "rawany", "avail", "minutes"])
    return pd.concat(rows).dropna(subset=["minutes"]).reset_index(drop=True)


def _curve(x: pd.Series, y: pd.Series, bins) -> tuple[np.ndarray, np.ndarray] | None:
    """Points (raw value, real rate) through the bins, shrunk to the raw value
    and forced to rise with it. None if there is no data."""
    g = pd.DataFrame({"x": x, "y": y.astype(float)}).groupby(pd.cut(x, bins), observed=True)
    stats = g.agg(n=("y", "size"), x=("x", "mean"), y=("y", "sum"))
    if stats.empty:
        return None
    rate = (stats["y"] + CALIBRATION_PRIOR * stats["x"]) / (stats["n"] + CALIBRATION_PRIOR)
    return stats["x"].to_numpy(), np.maximum.accumulate(rate.to_numpy())


def fit_playing_calibration(samples: pd.DataFrame) -> dict | None:
    """Maps for P(60+) and P(any minutes), for unflagged and flagged players.
    None if there are too few samples to trust."""
    if len(samples) < MIN_CALIBRATION_ROWS:
        return None
    clear = samples[samples["avail"] >= 1]
    flagged = samples[(samples["avail"] > 0) & (samples["avail"] < 1)]
    cal = {}
    for key, part, bins, scale in [("clear", clear, UNFLAGGED_BINS, False), ("flagged", flagged, FLAGGED_BINS, True)]:
        x60 = part["raw60"] * (part["avail"] if scale else 1)
        xany = part["rawany"] * (part["avail"] if scale else 1)
        cal[key] = (_curve(x60, part["minutes"] >= 60, bins), _curve(xany, part["minutes"] > 0, bins))
    return cal


def apply_playing_calibration(cal: dict, raw60, rawany, available) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated P(60+) and P(any minutes). Players ruled out (available 0)
    stay at 0; flagged players use their own map if it could be fitted."""
    raw60, rawany, available = map(np.asarray, (raw60, rawany, available))
    p60, pany = available * raw60, available * rawany
    for key, mask, x60, xany in [
        ("clear", available >= 1, raw60, rawany),
        ("flagged", (available > 0) & (available < 1), available * raw60, available * rawany),
    ]:
        c60, cany = cal.get(key, (None, None))
        if c60 is not None:
            p60 = np.where(mask, np.interp(x60, *c60), p60)
        if cany is not None:
            pany = np.where(mask, np.interp(xany, *cany), pany)
    return p60, np.maximum(pany, p60)


def player_inputs(players: pd.DataFrame, features: pd.DataFrame, history: pd.DataFrame,
                  s: Settings, calibration: dict | None = None) -> pd.DataFrame:
    """Per-player inputs for the simulation. `players` is an FPL snapshot (id,
    team, position, status, chance columns), `features` the V1 features built
    from the same data, `history` only matches before the gameweek."""
    out = players[["id", "team", "position"]].reset_index(drop=True).copy()
    ids = out["id"]
    pos = out.set_index("id")["position"]
    feat = features.set_index("id").reindex(ids)

    # Minutes: P(60+), P(1-59).
    if s.minutes_model == "v1":
        p_start = feat["p_start"].fillna(0).to_numpy()
        share = (feat["avg_minutes_last_n"].fillna(0) / 90).clip(upper=1).to_numpy()
        p60, psub = p_start * share, p_start * (1 - share)
    elif s.minutes_model == "v3":
        time = xpts_v3.playing_time(history).reindex(ids).fillna(0)
        available = availability(players.set_index("id").reindex(ids)).to_numpy()
        raw60, rawany = time["share_60"].to_numpy(), (time["share_60"] + time["share_sub"]).to_numpy()
        if calibration is not None:
            p60, pany = apply_playing_calibration(calibration, raw60, rawany, available)
        else:
            p60, pany = available * raw60, available * rawany
        psub = np.maximum(pany - p60, 0.0)
    else:
        raise ValueError(f"Unknown minutes_model {s.minutes_model!r}")
    out["p60"], out["psub"] = p60, psub

    # Attacking rates per 90.
    if s.rates_model == "v1":
        out["xg90"] = feat["xG_per90_last_n"].fillna(0).to_numpy()
        out["xa90"] = feat["xA_per90_last_n"].fillna(0).to_numpy()
    elif s.rates_model == "v3":
        rates = xpts_v3.shrunk_rates(history, pos)
        out["xg90"] = rates["expected_goals"].to_numpy()
        out["xa90"] = rates["expected_assists"].to_numpy()
    else:
        raise ValueError(f"Unknown rates_model {s.rates_model!r}")

    played = history[history["minutes"] > 0].sort_values(["player_id", "gameweek_id"]).copy()
    played["position"] = played["player_id"].map(pos)
    played = played.dropna(subset=["position"])
    full = played[played["minutes"] >= 60]
    part = played[played["minutes"] < 60]

    # Share of 90 minutes when he plays 60+ / 1-59.
    out["f60"] = (full.groupby("player_id")["minutes"].mean() / 90).reindex(ids).fillna(DEFAULT_F60).to_numpy()
    out["fsub"] = (part.groupby("player_id")["minutes"].mean() / 90).reindex(ids).fillna(DEFAULT_FSUB).to_numpy()

    k = s.rate_prior_apps
    # Defensive contribution: points left after every other scoring rule.
    full = full.assign(dc=(_unexplained_points(full) >= DEFENSIVE_CONTRIBUTION_POINTS).astype(float))
    part = part.assign(dc=(_unexplained_points(part) >= DEFENSIVE_CONTRIBUTION_POINTS).astype(float))
    recent = full.groupby("player_id").tail(RATE_WINDOW).groupby("player_id")["dc"].agg(["sum", "size"])
    recent = recent.reindex(ids).fillna(0)
    pos_dc = full.groupby("position")["dc"].mean().reindex(POSITIONS).fillna(0)
    out["dc60"] = _shrunk(recent["sum"], recent["size"], ids.map(pos.map(pos_dc)).set_axis(ids), k).to_numpy()
    out["dcsub"] = out["position"].map(part.groupby("position")["dc"].mean()).fillna(0).to_numpy()

    # Yellow cards per appearance (season, rarer events, stronger prior).
    yc = played.groupby("player_id")["yellow_cards"].agg(["sum", "size"]).reindex(ids).fillna(0)
    pos_yc = played.groupby("position")["yellow_cards"].mean()
    out["yellow"] = _shrunk(yc["sum"], yc["size"], ids.map(pos.map(pos_yc)).set_axis(ids), 10.0).clip(0, 1).to_numpy()

    # Goalkeeper saves per 90.
    gk = played[played["position"] == "GK"]
    sv = gk.groupby("player_id").tail(RATE_WINDOW).groupby("player_id")[["saves", "minutes"]].sum()
    sv = sv.reindex(ids).fillna(0)
    league_sv = gk["saves"].sum() / (gk["minutes"].sum() / 90) if gk["minutes"].sum() else 3.0
    out["saves90"] = ((sv["saves"] + k * league_sv) / (sv["minutes"] / 90 + k)).to_numpy()
    out.loc[out["position"] != "GK", "saves90"] = 0.0

    if s.position_factors:
        factors = fit_position_factors(history, pos)
        out["assist_factor"] = out["position"].map(factors["assist_factor"]).to_numpy()
    else:
        out["assist_factor"] = 1.0
    # Goals are not adjusted by position: the goal factor moved from 0.79 to
    # 0.97 for forwards between GW4 and GW10, i.e. it was mostly finishing luck.
    out["goal_factor"] = 1.0
    return out


def _unexplained_points(h: pd.DataFrame) -> pd.Series:
    """FPL points not covered by goals, assists, clean sheets, minutes, saves,
    bonus, cards, own goals and penalties. This season that is exactly the
    defensive contribution award (0 or 2)."""
    p = h["position"]
    known = (np.where(h["minutes"] >= 60, MINUTES_POINTS_60_PLUS, MINUTES_POINTS_UNDER_60)
             + h["goals_scored"] * p.map(GOAL_POINTS) + h["assists"] * ASSIST_POINTS
             + h["clean_sheets"] * p.map(CLEAN_SHEET_POINTS)
             - np.where(p.isin(GOALS_CONCEDED_POSITIONS), h["goals_conceded"] // GOALS_CONCEDED_PER_MINUS_POINT, 0)
             + np.where(p == "GK", h["saves"] // SAVES_PER_POINT, 0)
             + h["bonus"] + YELLOW_CARD_POINTS * h["yellow_cards"] - 3 * h["red_cards"]
             - 2 * h["own_goals"] + 5 * h["penalties_saved"] - 2 * h["penalties_missed"])
    return h["total_points"] - known


# ---------------------------------------------------------------- bonus table

def saves_bucket(saves) -> np.ndarray:
    """0 for 0-2 saves, 1 for 3-5, 2 for 6+. Only used for goalkeepers."""
    return np.digitize(saves, SAVES_BUCKETS)


def fit_bonus_table(history: pd.DataFrame, positions: pd.Series) -> np.ndarray:
    """P(bonus = 0..3) by position x played 60+ x goals (0,1,2+) x assists
    (0,1,2+) x clean sheet x saves bucket (goalkeepers; 0 for others).

    Sparse cells borrow from coarser ones. Goals and assists drive bonus most,
    so a cell first borrows from the same goals and assists for any position,
    not from its position's average: borrowing from the position average
    pulled rare cells (a forward who scored) far too low, and on GW4-10 the
    table underestimated bonus for every position, forwards 0.44 vs 0.71."""
    h = history[history["minutes"] > 0].copy()
    h["pos"] = h["player_id"].map(positions).map({p: i for i, p in enumerate(POSITIONS)})
    h = h.dropna(subset=["pos"])
    keys = pd.DataFrame({
        "pos": h["pos"].astype(int), "m60": (h["minutes"] >= 60).astype(int),
        "g": h["goals_scored"].clip(upper=2), "a": h["assists"].clip(upper=2),
        "cs": h["clean_sheets"].clip(upper=1),
        "sv": np.where(h["pos"] == POSITIONS.index("GK"), saves_bucket(h["saves"]), 0),
        "b": h["bonus"].clip(0, MAX_BONUS),
    })
    counts = np.zeros((4, 2, 3, 3, 2, len(SAVES_BUCKETS) + 1, MAX_BONUS + 1))
    np.add.at(counts, tuple(keys[c].to_numpy() for c in ["pos", "m60", "g", "a", "cs", "sv", "b"]), 1)

    def smooth(c, parent):
        return (c + BONUS_SMOOTHING * parent) / (c.sum(-1, keepdims=True) + BONUS_SMOOTHING)

    top = counts.sum((0, 1, 2, 3, 4, 5))
    p0 = smooth(counts.sum((0, 2, 3, 4, 5)), (top + 1) / (top.sum() + MAX_BONUS + 1))  # minutes
    p1 = smooth(counts.sum((0, 4, 5)), p0[:, None, None])                               # + goals, assists
    p2 = smooth(counts.sum((4, 5)), p1[None])                                           # + position
    p3 = smooth(counts.sum(5), p2[..., None, :])                                        # + clean sheet
    return smooth(counts, p3[..., None, :])                                             # + saves


def fit_position_factors(history: pd.DataFrame, positions: pd.Series) -> pd.DataFrame:
    """How often FPL credits each position with goals and assists relative to
    its xG and xA, compared with the league as a whole. On GW1-10 forwards got
    2.8 FPL assists per unit of xA, defenders 1.2: FPL also gives assists for
    rebounds and won penalties, which xA does not count. Shrunk towards 1 with
    FACTOR_PRIOR events. Only shares within a team move: team goals still come
    from lambda. The simulator uses only the assist factor (see player_inputs)."""
    h = history[history["minutes"] > 0].copy()
    h["position"] = h["player_id"].map(positions)
    g = h.groupby("position")[["goals_scored", "expected_goals", "assists", "expected_assists"]].sum()
    g = g.reindex(POSITIONS).fillna(0)
    out = pd.DataFrame(index=POSITIONS)
    for real, expected, name in [("goals_scored", "expected_goals", "goal_factor"),
                                 ("assists", "expected_assists", "assist_factor")]:
        league = g[real].sum() / g[expected].sum() if g[expected].sum() > 0 else 1.0
        out[name] = (g[real] + FACTOR_PRIOR) / (g[expected] * league + FACTOR_PRIOR)
    return out


# ---------------------------------------------------------------- simulation

@dataclass
class Simulation:
    player_ids: np.ndarray
    positions: np.ndarray
    points: np.ndarray    # (n_sims, n_players) FPL points
    state: np.ndarray     # (n_sims, n_players) NOT_PLAYED / SUB / PLAYED_60
    lambdas: pd.DataFrame
    goals: dict           # fixture id -> (home goals, away goals), each (n_sims,)
    parts: dict | None = None  # with track_parts: event -> per-player average in 60+ games

    def column(self, player_id: int) -> int:
        return int(np.flatnonzero(self.player_ids == player_id)[0])

    def summary(self) -> pd.DataFrame:
        pts = self.points
        return pd.DataFrame({
            "id": self.player_ids, "position": self.positions,
            "mean": pts.mean(0), "p10": np.percentile(pts, 10, axis=0),
            "p50": np.percentile(pts, 50, axis=0), "p90": np.percentile(pts, 90, axis=0),
            "p_play": (self.state > NOT_PLAYED).mean(0),
            "p_6plus": (pts >= 6).mean(0), "p_10plus": (pts >= 10).mean(0),
        })


def _draw_categorical(weights: np.ndarray, n_draws: np.ndarray, rng) -> np.ndarray:
    """For each simulation (row), hand out n_draws[row] items to columns in
    proportion to weights[row]. Returns counts of the same shape as weights."""
    counts = np.zeros(weights.shape, dtype=np.int16)
    total = weights.sum(1, keepdims=True)
    cum = np.cumsum(weights, 1) / np.where(total > 0, total, 1)
    rows = np.arange(len(weights))
    for j in range(int(n_draws.max(initial=0))):
        active = n_draws > j
        u = rng.random(len(weights))
        col = (cum < u[:, None]).sum(1).clip(max=weights.shape[1] - 1)
        np.add.at(counts, (rows[active], col[active]), 1)
    return counts


def simulate(inputs: pd.DataFrame, lambdas: pd.DataFrame, bonus_table: np.ndarray,
             assist_rate: float, other_goal_share: float, settings: Settings,
             n_sims: int = 5000, seed: int = 0, track_parts: bool = False) -> Simulation:
    """Plays every fixture in `lambdas` n_sims times. Players whose team has
    no fixture score 0. A team with two fixtures plays both."""
    rng = np.random.default_rng(seed)
    n = len(inputs)
    points = np.zeros((n_sims, n), dtype=np.float32)
    state = np.zeros((n_sims, n), dtype=np.int8)
    team = inputs["team"].to_numpy()
    pos = inputs["position"].to_numpy()
    pos_idx = pd.Series(pos).map({p: i for i, p in enumerate(POSITIONS)}).to_numpy()
    goal_pts = pd.Series(pos).map(GOAL_POINTS).to_numpy()
    cs_pts = pd.Series(pos).map(CLEAN_SHEET_POINTS).to_numpy()
    gc_pos = np.isin(pos, GOALS_CONCEDED_POSITIONS)
    goals_record = {}
    part_sum, part_n = {}, np.zeros(n)
    mean_lambda = max(float(lambdas[["lambda_h", "lambda_a"]].to_numpy().mean()), 1e-9) if len(lambdas) else 1.0

    def play_side(cols, lam):
        """Draws one side's minutes and goals. Returns (cols, minutes state,
        share of 90, goals, assists, team goals)."""
        k = len(cols)
        u = rng.random((n_sims, k))
        p60, psub = inputs["p60"].to_numpy()[cols], inputs["psub"].to_numpy()[cols]
        st = np.where(u < p60, PLAYED_60, np.where(u < p60 + psub, SUB, NOT_PLAYED)).astype(np.int8)
        frac = np.where(st == PLAYED_60, inputs["f60"].to_numpy()[cols],
                        np.where(st == SUB, inputs["fsub"].to_numpy()[cols], 0.0))
        lam_s = np.full(n_sims, lam)
        if settings.match_dispersion > 0:
            lam_s = lam_s * rng.gamma(settings.match_dispersion, 1 / settings.match_dispersion, n_sims)
        team_goals = rng.poisson(lam_s)
        wg = frac * inputs["xg90"].to_numpy()[cols] * inputs["goal_factor"].to_numpy()[cols]
        other = wg.sum(1, keepdims=True) * other_goal_share / (1 - other_goal_share) + 1e-9
        scored = _draw_categorical(np.hstack([wg, other]), team_goals, rng)[:, :k]
        assisted = rng.binomial(scored.sum(1), assist_rate)
        wa = frac * inputs["xa90"].to_numpy()[cols] * inputs["assist_factor"].to_numpy()[cols]
        # The extra column is assists by players with no data, so an assist
        # never goes to someone who did not play.
        assists = _draw_categorical(np.hstack([wa, np.full((n_sims, 1), 1e-9)]), assisted, rng)[:, :k]
        return st, frac, scored, assists, team_goals

    for fx in lambdas.itertuples():
        sides = {}
        for side, t, lam in [("h", fx.team_h, fx.lambda_h), ("a", fx.team_a, fx.lambda_a)]:
            cols = np.flatnonzero(team == t)
            sides[side] = (cols, *play_side(cols, lam), lam)
        goals_record[fx.id] = (sides["h"][5], sides["a"][5])

        for side, opp in [("h", "a"), ("a", "h")]:
            cols, st, frac, scored, assists, _, _ = sides[side]
            conceded = sides[opp][5][:, None]
            opp_lam = sides[opp][6]
            full = st == PLAYED_60
            pts = (np.where(full, MINUTES_POINTS_60_PLUS, np.where(st == SUB, MINUTES_POINTS_UNDER_60, 0))
                   + scored * goal_pts[cols] + assists * ASSIST_POINTS)
            cs = full & (conceded == 0)
            pts = pts + cs * cs_pts[cols]
            pts = pts - (full & gc_pos[cols]) * (conceded // GOALS_CONCEDED_PER_MINUS_POINT)
            saves = rng.poisson(inputs["saves90"].to_numpy()[cols] * frac * opp_lam / mean_lambda)
            pts = pts + saves // SAVES_PER_POINT
            on = st > NOT_PLAYED
            pts = pts + YELLOW_CARD_POINTS * (on & (rng.random(st.shape) < inputs["yellow"].to_numpy()[cols]))
            dc_p = np.where(full, inputs["dc60"].to_numpy()[cols], np.where(st == SUB, inputs["dcsub"].to_numpy()[cols], 0))
            pts = pts + DEFENSIVE_CONTRIBUTION_POINTS * (rng.random(st.shape) < dc_p)
            sv = np.where(pos[cols] == "GK", saves_bucket(saves), 0)
            probs = bonus_table[pos_idx[cols][None, :], full.astype(int), np.minimum(scored, 2),
                                np.minimum(assists, 2), cs.astype(int), sv]
            bonus = (probs.cumsum(-1) < rng.random(st.shape)[..., None]).sum(-1).clip(max=MAX_BONUS)
            pts = pts + on * bonus
            points[:, cols] += pts
            if track_parts:
                events = {"goals": scored, "assists": assists, "clean_sheet": cs, "conceded": conceded + 0 * st,
                          "saves": saves, "bonus": bonus, "points": pts}
                for key, val in events.items():
                    part_sum.setdefault(key, np.zeros(n))[cols] += (val * full).sum(0)
                part_n[cols] += full.sum(0)
            state[:, cols] = np.maximum(state[:, cols], st)

    parts = None
    if track_parts:
        parts = {k: v / np.maximum(part_n, 1) for k, v in part_sum.items()}
        parts["n60"] = part_n
    return Simulation(inputs["id"].to_numpy(), pos, points, state, lambdas, goals_record, parts)


def league_rates(history: pd.DataFrame) -> tuple[float, float]:
    """(assists per goal, share of goals that are own goals) in past matches."""
    goals = history["goals_scored"].sum()
    own = history["own_goals"].sum()
    if goals == 0:
        return 0.9, 0.03
    return float(min(history["assists"].sum() / goals, 1.0)), float(own / (goals + own))


def run_gameweek(players: pd.DataFrame, features: pd.DataFrame, history: pd.DataFrame,
                 fixtures: pd.DataFrame, gameweek: int, settings: Settings | None = None,
                 n_sims: int = 5000, seed: int = 0, snapshots: dict | None = None,
                 team_priors: tuple[dict, float] | None = None) -> Simulation:
    """Fits everything on `history` (matches before `gameweek` only) and
    simulates `gameweek`'s fixtures. `snapshots` (gameweek -> FPL players as
    saved before that deadline) feeds the playing-chance calibration; without
    it, raw playing shares are used. `team_priors` (team_priors.priors_for)
    starts team ratings from last season; without it, from the league average.
    The last-season settings were chosen on 2024-25 (prior from 2023-24)."""
    s = settings or Settings()
    calibration = None
    if s.playing_calibration and s.minutes_model == "v3" and snapshots:
        window = range(max(2, gameweek - s.calibration_window), gameweek)
        calibration = fit_playing_calibration(playing_samples(history, snapshots, window))
    past_fx = fixtures[fixtures["gameweek_id"] < gameweek]
    if s.use_last_season and team_priors is not None:
        ratings = fit_team_ratings(team_matches(history, past_fx), players["team"].unique(),
                                   s.last_season_matches, team_priors, s.last_season_regression)
    else:
        ratings = fit_team_ratings(team_matches(history, past_fx), players["team"].unique(), s.team_prior_matches)
    lambdas = fixture_lambdas(fixtures[fixtures["gameweek_id"] == gameweek], ratings)
    inputs = player_inputs(players, features, history, s, calibration)
    bonus = fit_bonus_table(history, players.set_index("id")["position"])
    assist_rate, own_share = league_rates(history)
    return simulate(inputs, lambdas, bonus, assist_rate, own_share, s, n_sims=n_sims, seed=seed)


# ---------------------------------------------------------------- squads

def squad_points(sim: Simulation, starters: list[int], bench: list[int],
                 captain: int, vice: int) -> np.ndarray:
    """Points of a 15-man squad in every simulation, after FPL's automatic
    substitutions and the vice-captain rule. `starters` are the 11 player ids,
    `bench` the 4 in bench order with the goalkeeper first (as the FPL API
    lists them: positions 12-15)."""
    cols_xi = [sim.column(p) for p in starters]
    cols_b = [sim.column(p) for p in bench]
    pts, st, pos = sim.points, sim.state, sim.positions
    S = len(pts)
    lineup = np.tile(np.array(cols_xi), (S, 1))           # (S, 11) column per slot
    counts = {p: np.full(S, sum(pos[c] == p for c in cols_xi)) for p in MIN_STARTERS}
    replaced = np.zeros((S, 11), dtype=bool)
    rows = np.arange(S)

    # Goalkeeper: only the bench goalkeeper can replace the starting one.
    gk_slot = [i for i, c in enumerate(cols_xi) if pos[c] == "GK"][0]
    bench_gk = [c for c in cols_b if pos[c] == "GK"]
    if bench_gk:
        swap = (st[:, cols_xi[gk_slot]] == NOT_PLAYED) & (st[:, bench_gk[0]] > NOT_PLAYED)
        lineup[swap, gk_slot] = bench_gk[0]
        replaced[swap, gk_slot] = True

    # Outfield: each bench player in order replaces the first non-playing
    # starter he can replace without breaking the formation.
    for b in [c for c in cols_b if pos[c] != "GK"]:
        b_played = st[:, b] > NOT_PLAYED
        used = np.zeros(S, dtype=bool)
        for slot, c in enumerate(cols_xi):
            if pos[c] == "GK":
                continue
            out_pos, in_pos = pos[c], pos[b]
            valid = np.ones(S, dtype=bool)
            if out_pos != in_pos:
                valid = counts[out_pos] - 1 >= MIN_STARTERS[out_pos]
            go = (b_played & ~used & ~replaced[:, slot] & (st[:, c] == NOT_PLAYED) & valid)
            lineup[go, slot] = b
            replaced[go, slot] = True
            used |= go
            if out_pos != in_pos:
                counts[out_pos] = counts[out_pos] - go
                counts[in_pos] = counts[in_pos] + go

    total = pts[rows[:, None], lineup].sum(1)
    cap, vc = sim.column(captain), sim.column(vice)
    cap_played = st[:, cap] > NOT_PLAYED
    total = total + np.where(cap_played, pts[:, cap], np.where(st[:, vc] > NOT_PLAYED, pts[:, vc], 0))
    return total
