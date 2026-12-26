"""
Vantage Analytics: public, read-only app.

Run locally:  streamlit run app/streamlit_app.py
Reads only committed files (see app/data.py). Everything is experimental.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import data  # noqa: E402

AI_COLOR, HUMAN_COLOR = "#257de0", "#f47230"   # categorical slots 1 and 2
EXPERIMENTAL = ("Experimental project. These are one person's models, not advice, "
                "and they are often wrong. The misses are shown too.")

st.set_page_config(page_title="Vantage Analytics: AI vs Human FPL", layout="wide")


def squad_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["role"] = out.apply(lambda r: "C" if r.is_captain else ("VC" if r.is_vice_captain else ""), axis=1)
    return out[["web_name", "team_name", "position", "now_cost", "predicted_xPts", "role"]].rename(
        columns={"web_name": "Player", "team_name": "Club", "position": "Pos", "now_cost": "Price (£m)",
                 "predicted_xPts": "Predicted pts", "role": "Armband"})


def show_team(team: pd.DataFrame) -> None:
    """Armbands, formation, V1's predicted total, then the XI and bench tables."""
    order = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
    xi = team[team.squad_role == "starting"].sort_values("position", key=lambda s: s.map(order), kind="stable")
    bench = team[team.squad_role != "starting"]
    ordered = "bench_order" in bench
    bench = bench.sort_values("bench_order") if ordered else bench.sort_values(
        "position", key=lambda s: s.map(order), kind="stable")
    cap = xi[xi.is_captain.astype(bool)].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Captain", cap.web_name)
    c2.metric("Vice-captain", xi[xi.is_vice_captain.astype(bool)].iloc[0].web_name)
    c3.metric("Formation", data.formation(team))
    c4.metric("V1 predicted (XI + captain)", f"{xi.predicted_xPts.sum() + cap.predicted_xPts:.1f}")
    st.dataframe(squad_table(xi), hide_index=True, width="stretch")
    st.caption(("Bench, in order: " if ordered else "Bench (the lock sets no order): ")
               + ", ".join(bench.web_name))


def page_this_week():
    locks = data.lock_files()
    if not locks:
        st.info("No locked decision has been published yet.")
        return
    gw = max(locks)
    lock = data.load_lock(gw)
    stamp = pd.to_datetime(lock["decision_timestamp_utc"].iloc[0])
    played = data.account_team(gw)
    note = data.decision_note(gw)

    if played is not None:
        played = played.merge(lock[["player_id", "now_cost"]], on="player_id", how="left")
        st.header(f"Gameweek {gw}: the team the AI account played")
        if data.same_team(played, lock):
            st.caption("Exactly the V1 lock below.")
        else:
            st.caption("Different from the V1 lock: the owner changed it before the deadline. "
                       "Both are shown, and the week is not counted as a clean AI lock.")
        if note:
            st.info(note)
        show_team(played)
        st.subheader("V1's locked decision")
    else:
        st.header(f"Gameweek {gw}: the AI's locked team (V1)")
        if note:
            st.info(note)
    st.caption(f"Locked {stamp:%a %d %b %Y, %H:%M} UTC, before the deadline. Lock files are never edited.")
    show_team(lock)
    if played is None:
        st.caption("The team the account actually played appears here after the deadline. "
                   "In some weeks the owner overrode the lock; the track record says which.")


def page_track_record():
    st.header("Track record: AI account vs the owner's own team")
    h = data.head_to_head()
    last = h.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("AI total", int(last.ai_total))
    c2.metric("Human total", int(last.human_total))
    c3.metric("Weeks won", f"AI {(h.winner == 'AI').sum()} - {(h.winner == 'Human').sum()} Human")
    st.caption(f"Since GW{int(h.gameweek.min())}, when weekly locking began. Points are the FPL app "
               "totals, after transfer hits.")
    chart = h.set_index("gameweek")[["ai_total", "human_total"]].rename(
        columns={"ai_total": "AI", "human_total": "Human"})
    st.line_chart(chart, color=[AI_COLOR, HUMAN_COLOR], x_label="Gameweek", y_label="Running total")
    st.subheader("Every week, including the misses")
    st.write("A 'clean' week means the account played exactly what the AI locked before the deadline.")
    table = h[["gameweek", "ai_points", "human_points", "winner", "clean_ai_lock", "notes"]].rename(
        columns={"gameweek": "GW", "ai_points": "AI", "human_points": "Human", "winner": "Winner",
                 "clean_ai_lock": "Clean AI lock", "notes": "What happened"})
    st.dataframe(table, hide_index=True, width="stretch")


def page_models():
    st.header("Predicted vs actual")
    rec = data.prediction_record()
    if rec.empty:
        st.info("No reviewed gameweeks yet.")
    else:
        st.write("Predicted points are for the starting XI plus the doubled captain. Actual points are "
                 "scored the same way, before hits and without automatic substitutions.")
        st.dataframe(rec.rename(columns={"gameweek": "GW", "team": "Team", "predicted": "Predicted",
                                         "actual": "Actual", "error": "Actual - predicted"}).round(2),
                     hide_index=True, width="stretch")
        st.caption(f"Average error: {rec.error.mean():+.1f} points. V1 has predicted too high in most weeks.")
    st.subheader("Models")
    st.markdown(
        "- **V1** (rule-based) runs the account.\n"
        "- **V3** (experimental) runs beside it as a shadow; its pick is saved before each deadline.\n"
        "- **V2** (Ridge regression) has no live predictions this season after GW4, so it isn't "
        "compared here.")


def page_methodology():
    st.header("How it works")
    st.markdown("""
**The challenge.** An AI manages a real Fantasy Premier League team for the whole season,
against the owner's own human-managed team. The AI account started in Gameweek 4.

**Predictions.** Every player gets expected points (xPts) for the next gameweek:
- **V1, rule-based:** applies FPL's scoring table to the chance of starting, recent expected
  goals and assists per 90 minutes, and fixture difficulty. No training.
- **V2, Ridge regression:** trained on about 134,000 player-gameweeks from 2020-21 to
  2022-23, validated on 2023-24 and tested on 2024-25. Never a random split.
- **V3, experimental:** V1 plus this week's opponent, missed matches and injury flags.

**Picking the team.** An integer linear program picks the best squad under FPL's rules:
the budget, 2 goalkeepers, 5 defenders, 5 midfielders and 3 forwards, at most 3 per club,
and a valid formation. Transfers follow the real rules: one free transfer a week, up to
5 banked, and -4 points for each extra one.

**Staying honest.**
- Predictions only use data that existed before the deadline.
- Each week's decision is locked before the deadline, and lock files are never edited.
  A lock made after the deadline doesn't count.
- When the owner overrides the AI, the week is marked as not clean.

**Limits.** No chips, transfers are planned one week at a time, and the data comes from
FPL's unofficial public API. This app shows saved files only and never calls that API.
""")


def page_transfer_helper():
    st.header("Transfer helper")
    st.write("Pick your 15 players, your budget and free transfers. The optimizer suggests the "
             "transfers with the most predicted points, using the same code the AI uses.")
    models = {m: data.prediction_files(m) for m in ("v1", "v3", "v2")}
    models = {m: f for m, f in models.items() if f}
    if not models:
        st.info("No predictions have been published yet.")
        return
    model = st.radio("Model", list(models), horizontal=True, format_func=str.upper)
    gw = max(models[model])
    preds = pd.read_csv(models[model][gw])
    st.caption(f"{model.upper()} predictions for GW{gw}, generated "
               f"{preds.generated_at_utc.iloc[0][:16].replace('T', ' ')} UTC.")
    preds["label"] = preds.apply(lambda r: f"{r.web_name} ({r.team_name}, {r.position}, £{r.now_cost}m)", axis=1)
    labels = preds.sort_values(["position", "web_name"])["label"].tolist()
    picked = st.multiselect("Your 15 players", labels, max_selections=15)
    c1, c2 = st.columns(2)
    bank = c1.number_input("Money in the bank (£m)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
    free = c2.number_input("Free transfers", min_value=0, max_value=5, value=1)
    squad = preds[preds.label.isin(picked)]
    if not picked:
        st.info("Start typing a player's name to add him. You need 2 GK, 5 DEF, 5 MID and 3 FWD.")
        return
    problems = data.check_squad(squad)
    if problems:
        for p in problems:
            st.warning(p)
        return
    st.caption("Your players are costed at today's price, so the budget is their value plus the bank. "
               "Real sell prices in the app can be lower.")
    if not st.button("Suggest transfers", type="primary"):
        return
    from src.optimization.lineup_selector import select_starting_xi
    from src.optimization.transfer_selector import select_squad_with_transfers
    pool = preds.assign(key=preds.player_id.astype(str))
    budget = squad.now_cost.sum() + bank
    new, made, hits = select_squad_with_transfers(pool, set(squad.player_id.astype(str)), int(free),
                                                  budget=round(budget, 1), name_col="key")
    out = squad[~squad.player_id.isin(new.player_id)].sort_values("position")
    inn = new[~new.player_id.isin(squad.player_id)].sort_values("position")
    if made == 0:
        st.success("No transfer: your squad already scores best under this model.")
    else:
        st.subheader(f"{made} transfer(s), {hits} hit(s)" + (f" (-{4 * hits} pts)" if hits else ""))
        st.dataframe(pd.DataFrame({"Out": out.label.values, "Out pts": out.xPts.values,
                                   "In": inn.label.values, "In pts": inn.xPts.values}),
                     hide_index=True, width="stretch")
    xi, bench = select_starting_xi(new)
    st.subheader("Best starting XI")
    st.write(f"Captain **{xi.iloc[0].web_name}**, vice-captain **{xi.iloc[1].web_name}**. "
             f"Predicted {xi.xPts.sum() + xi.iloc[0].xPts:.1f} (XI + captain).")
    st.dataframe(xi[["web_name", "team_name", "position", "xPts", "next_opponent"]], hide_index=True,
                 width="stretch")
    st.caption("Bench: " + ", ".join(bench.web_name))


st.sidebar.title("Vantage Analytics")
st.sidebar.caption(EXPERIMENTAL)
pages = {"This week": page_this_week, "Track record": page_track_record,
         "Predicted vs actual": page_models, "How it works": page_methodology,
         "Transfer helper": page_transfer_helper}
choice = st.sidebar.radio("Page", list(pages))
if choice == "This week":
    st.warning(EXPERIMENTAL, icon="⚠️")
pages[choice]()
