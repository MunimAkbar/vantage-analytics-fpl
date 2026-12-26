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


SQUAD_SHAPE = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
POS_NAMES = {"GK": "Goalkeepers", "DEF": "Defenders", "MID": "Midfielders", "FWD": "Forwards"}


@st.cache_data(max_entries=20)
def load_predictions(path: str, modified: float) -> pd.DataFrame:
    """One model's export, read once per file version (modified time is the cache key)."""
    preds = pd.read_csv(path)
    preds["label"] = (preds.web_name + " · " + preds.team_name + " · £"
                      + preds.now_cost.map("{:.1f}".format) + "m")
    return preds


@st.cache_data(max_entries=500)
def suggest(path: str, modified: float, squad_ids: tuple[int, ...], bank: float, free: int):
    """The transfer ILP and XI selector for one squad. Identical requests are served
    from the cache, so repeated clicks don't rerun the optimizer."""
    from src.optimization.lineup_selector import select_starting_xi
    from src.optimization.transfer_selector import select_squad_with_transfers
    preds = load_predictions(path, modified)
    squad = preds[preds.player_id.isin(squad_ids)]
    pool = preds.assign(key=preds.player_id.astype(str))
    new, made, hits = select_squad_with_transfers(
        pool, set(map(str, squad_ids)), free, budget=round(squad.now_cost.sum() + bank, 1), name_col="key")
    xi, bench = select_starting_xi(new)
    return new, made, hits, xi, bench


def ai_squad_ids() -> list[int]:
    """The AI account's latest 15: the played team if saved, else the lock."""
    locks = data.lock_files()
    if not locks:
        return []
    gw = max(locks)
    team = data.account_team(gw)
    return (team if team is not None else data.load_lock(gw)).player_id.astype(int).tolist()


def fill_from_ai(preds: pd.DataFrame) -> None:
    ids = set(ai_squad_ids())
    for pos in SQUAD_SHAPE:
        st.session_state[f"pick_{pos}"] = preds[(preds.position == pos) & preds.player_id.isin(ids)].player_id.tolist()


def clear_picks() -> None:
    for pos in SQUAD_SHAPE:
        st.session_state[f"pick_{pos}"] = []


def page_transfer_helper():
    st.header("Transfer helper")
    st.write("Pick your 15 players, your money in the bank and your free transfers. The optimizer "
             "suggests the transfers with the most predicted points, using the same code the AI uses.")
    models = {m: data.prediction_files(m) for m in ("v1", "v3", "v2")}
    models = {m: f for m, f in models.items() if f}
    if not models:
        st.info("No predictions have been published yet.")
        return
    model = st.segmented_control("Model", list(models), default=list(models)[0], format_func=str.upper,
                                 key="helper_model", persist_state="session") or list(models)[0]
    gw = max(models[model])
    path = models[model][gw]
    modified = path.stat().st_mtime
    preds = load_predictions(str(path), modified)
    st.caption(f"{model.upper()} predictions for GW{gw}, generated "
               f"{preds.generated_at_utc.iloc[0][:16].replace('T', ' ')} UTC.")

    with st.container(horizontal=True):
        st.button("Start from the AI's team", icon=":material/smart_toy:", on_click=fill_from_ai, args=(preds,),
                  help="Fills in the AI account's 15 players, so you only change the ones that differ.")
        st.button("Clear", icon=":material/delete:", on_click=clear_picks)

    by_price = preds.sort_values(["now_cost", "web_name"], ascending=[False, True])
    labels = preds.set_index("player_id")["label"].to_dict()
    picked: list[int] = []
    for row in (("GK", "DEF"), ("MID", "FWD")):
        for col, pos in zip(st.columns(2), row):
            need = SQUAD_SHAPE[pos]
            options = by_price[by_price.position == pos].player_id.tolist()
            st.session_state.setdefault(f"pick_{pos}", [])
            # Keep only this position's players that this model knows: a player can
            # leave the game or change position between weeks, which would break the box.
            allowed = set(options)
            st.session_state[f"pick_{pos}"] = [int(p) for p in st.session_state[f"pick_{pos}"] if p in allowed][:need]
            with col:
                chosen = st.multiselect(
                    f"{POS_NAMES[pos]} ({len(st.session_state[f'pick_{pos}'])} of {need})", options,
                    format_func=labels.get, max_selections=need, key=f"pick_{pos}", persist_state="session",
                    placeholder="Type a name or club…")
            picked += chosen

    squad = preds[preds.player_id.isin(picked)]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        bank = st.number_input("Money in the bank (£m)", min_value=0.0, max_value=100.0, value=0.0, step=0.1,
                               key="helper_bank", persist_state="session")
        free = st.number_input("Free transfers", min_value=0, max_value=5, value=1, key="helper_free",
                               persist_state="session")
    if not picked:
        st.info("Type in each box to find players, or start from the AI's team and swap the ones that differ.")
        return
    problems = data.check_squad(squad)
    st.caption(f"{len(squad)} of 15 picked · squad value £{squad.now_cost.sum():.1f}m · "
               f"budget £{squad.now_cost.sum() + bank:.1f}m")
    if problems:
        for p in problems:
            st.warning(p)
        return
    st.caption("Your players are costed at today's price, so the budget is their value plus the bank. "
               "Real sell prices in the app can be lower.")
    if not st.button("Suggest transfers", type="primary", icon=":material/swap_horiz:"):
        return
    # Widget limits are only enforced in the browser, so check again before solving.
    bank = min(max(float(bank), 0.0), 100.0)
    free = min(max(int(free), 0), 5)
    with st.spinner("Finding the best transfers…"):
        new, made, hits, xi, bench = suggest(str(path), modified, tuple(sorted(int(p) for p in picked)), bank, free)
    out = squad[~squad.player_id.isin(new.player_id)].sort_values("position")
    inn = new[~new.player_id.isin(squad.player_id)].sort_values("position")
    if made == 0:
        st.success("No transfer: your squad already scores best under this model.")
    else:
        st.subheader(f"{made} transfer(s), {hits} hit(s)" + (f" (-{4 * hits} pts)" if hits else ""))
        st.dataframe(pd.DataFrame({"Out": out.label.values, "Out pts": out.xPts.values,
                                   "In": inn.label.values, "In pts": inn.xPts.values}),
                     hide_index=True, width="stretch")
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
