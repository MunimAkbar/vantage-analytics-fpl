# Vantage Analytics: context for Claude Code

Read this whole file before doing anything. It covers the project's history,
its rules, its current state, and what to do next. Last updated 1 Jan 2027,
after the GW19 lock, 2026-27 season.
GW19 deadline: Fri 1 Jan 18:30 UTC (23:30 Pakistan time). Then GW20 on
Tue 5 Jan 18:00 UTC and GW21 on Sat 16 Jan 11:00 UTC.

Repo: https://github.com/MunimAkbar/vantage-analytics-fpl (public)
Live app: https://vantage-analytics-fpl.streamlit.app/ (Streamlit Community
Cloud, deployed from `main`, `app/streamlit_app.py`, Python 3.13)
The owner works on Windows, in PowerShell, with a Python venv, at
`D:\WorkANDProjects\vantage-analytics`.

---

## 1. What this project is

An AI system that manages a Fantasy Premier League (FPL) team for a full
season. It predicts expected points (xPts) per player, picks a legal 15-man
squad with an integer linear program, picks the starting XI and captain, and
suggests weekly transfers under real FPL rules. The owner copies its decisions
into a real FPL account and runs it against his own human-managed team.

It is also a public portfolio project: GitHub, plus weekly YouTube and
Instagram shorts (squad reveal before a gameweek, predicted vs actual after)
and a longer architecture explainer video.

## 2. Rules that must never be broken

1. **No data leakage.** A prediction for gameweek N may only use data that
   existed before N's deadline. Rolling features use `.shift(1)` before the
   rolling window.
2. **Time-based validation only.** Never random splits. V2 trains on 2020-21
   to 2022-23, validates on 2023-24, tests on 2024-25.
3. **Locks are permanent.** `decision_log.py` refuses to overwrite
   `gw{N}_decision_{version}.csv`. Never delete, edit or regenerate a lock
   file, and never write code that does. A lock made after a deadline is not
   a valid AI decision.
4. **Squad selection is an ILP, not a sort.** Budget, 2/5/5/3 positions, max 3
   per club, valid formations.
5. **Don't change V1's logic mid-season.** The real account follows V1, so
   changing it changes what the scoreboard means. New models are added as new
   versions (v3, and so on) that run beside V1 and V2.
6. **Test against real data before claiming something works**, and report the
   real numbers. Several bugs in this project were only caught that way.
7. **Ask before deleting or overwriting anything in `data/`.** Much of it is
   the experiment's record.

## 3. Architecture

```
Live season:  FPL public API (bootstrap-static, fixtures, element-summary)
  -> src/ingestion/fetch_fpl_data.py          raw JSON, timestamped, in data/raw/
  -> src/cleaning/run_cleaning.py              players, teams, gameweeks, fixtures CSVs
  -> src/cleaning/clean_player_history.py      player_history.csv (per player per GW)
  -> src/features/build_features.py            features.csv
  -> src/models/xpts_v1.py | xpts_v2.py --predict   predictions_v1.csv / predictions_v2.csv
  -> the weekly decision tools (section 5)
  -> src/evaluation/gameweek_review.py, compare_models.py   after the gameweek

Historical:   vaastav/Fantasy-Premier-League GitHub archive, 5 seasons
  -> src/ingestion/fetch_historical_data.py
  -> src/cleaning/clean_historical_data.py     drops "AM" rows, maps GKP -> GK
  -> src/features/build_historical_features.py uses groupby().transform(), NOT .apply()
  -> src/models/xpts_v2.py --train             models/xpts_v2_ridge.joblib
  -> src/evaluation/backtest_v2.py, backtest_v2_transfers.py
```

Configs:
- `configs/fpl_scoring.py`: points by position.
- `configs/fpl_constraints.py`: budget 100.0, positions, formations, max 3 per
  club, 1 free transfer a week, up to 5 banked, -4 per extra transfer.
- `configs/manual_overrides.py`: planned, **does not exist yet** (see section
  7). Meant to force `p_start` for injured players the API hasn't flagged yet,
  applied inside `build_features.py`. Until then, check flagged players by eye.

Two data gotchas already handled:
- FPL's `finished` flag lags results by hours. Use `finished_provisional`.
- Several players share surnames (Davis, Mitchell). Match on player id, or on
  name plus club or price, never surname alone.

## 4. Models

- **V1, rule-based.** Applies the FPL scoring table to `p_start`, rolling
  per-90 xG/xA (last 5 played games), and `fixture_run_difficulty` (average
  FDR of the next 5 fixtures). No training. Known weak spots: the clean-sheet
  probability is a linear proxy off FDR, the bonus term is crude, and it
  over-extrapolates recent hot streaks.
- **V2, Ridge regression** on about 134k historical player-gameweek rows.
  Validation MAE 1.023, test MAE 1.061, against 1.503 for predicting the mean.
  Known gaps: no fixture or opponent features (the historical data has no
  FDR), no availability signal (it will rate an injured player highly), and a
  negative `avg_bonus_last_n` coefficient, likely from collinearity. In
  `--predict` it hard-codes `was_home = 0`.
- **Backtests on 2024-25, V2:** 2260 points when rebuilding the squad freely
  every week (unrealistic), and **1760 points** under real transfer rules (47
  transfers, 9 hits). That is below a good human manager's typical 2000-2200,
  mostly because transfer planning is greedy, one week at a time.
- **V1 ignores the opponent for attacking returns** (found 5 Dec). Goal and
  assist points are xG/xA per 90 × points, scaled only by minutes. Fixture
  difficulty only enters the clean-sheet term, through the 5-game average.
  This season's data (1,727 appearances of 60+ minutes up to GW13) shows
  xG+xA per 90, relative to the player's own average, of about +14% at FDR 2,
  +1% at FDR 3, -11% at FDR 4 and -36% at FDR 5. Don't fix this in V1 (rule 5).
- **V3, experimental, shadow only** (`src/models/xpts_v3.py`, added 5 Dec).
  V1's formula plus (a) an attack multiplier on goal, assist and bonus points
  for this week's opponent, fitted at run time from `player_history.csv`
  (finished matches only, so no leakage; first fit 1.427 - 0.140 × FDR,
  clamped to 0.6-1.4), and (b) clean-sheet odds from this week's fixture
  instead of the 5-game average. Rewritten 12 Dec, after the
  GW15 shadow pick: it also counts missed matches, uses injury flags and
  shrinks small samples. `backtest_v3.py`, GW11-14: MAE 1.070 vs V1's 1.315,
  mostly from judging who plays; among players who played it is no better, and
  its top-30 picks scored slightly less. Settings were chosen on GW4-10. Four
  weeks is a small sample, so the live shadow comparison still decides. The
  account played its pick once, in GW14, by the owner's choice.

## 5. The weekly tools and the routine

- `sync_squad.py` reads `data/processed/account_squad.txt` (one player per
  line: `name, price, club`, with plain ASCII spellings like `Gross` and
  `E.Le Fee`) and writes `decisions/current_squad.csv`. It's a snapshot of the
  real account, never a lock. Since 12 Dec it takes `--bank` (money in the
  bank) instead of `--budget`, and works out the budget as the sell prices in
  the file plus the bank. The optimizer then costs owned players at their sell
  price, as FPL does. Out-of-date sell prices make the budget wrong, so compare
  the printed sell value with the app.
- `suggest_transfers.py` starts from whichever is newer: the latest lock or
  the synced squad. Paid hits are capped at 2. Since 5 Dec it also prints
  (display only, the suggestion itself is unchanged):
  - **"How close was it?"**: for each player it sells, the best plan that keeps
    him, flagged `CLOSE CALL` if within 0.5 xPts. GW14 example: selling
    Tavernier beat selling Rogers by only 0.18.
  - **Starting XI + captain value** before and after the plan, and for hits a
    comparison with the free-transfers-only plan, with a warning when the
    hit doesn't pay off once bench cover is counted (the GW13 Pau case).
  - `--version v3` works too; a version with no locks starts from the sync.
  - If it runs before re-syncing and the latest lock is newer, it keeps
    the last sync's budget only if the 15 players are the same; otherwise it
    warns and assumes a flat 100.0. Always sync first.
- `shadow_pick.py` (added 5 Dec) records V3's own pick (transfers from the
  synced squad, XI, captain) to `data/records/gw{N}_shadow_pick_v3.csv`
  before the deadline. It uses the same deadline check as `lock_squad`, and
  never overwrites. Each week it starts from the real squad, so it compares
  one week's decisions, not a separate season-long team.
- `shadow_review.py --gameweek N [--v1-hits H]` (added 5 Dec) scores the
  shadow pick and V1's lock on the same results, using `gameweek_review`'s
  own scoring (XI + doubled captain, finished fixtures, minus hits; no
  autosubs). It writes `gw{N}_shadow_review_v3.csv` and
  `gw{N}_shadow_summary_v3.csv` to `data/processed/decisions/`. Tested on GW13
  with a copy of the V1 lock as the shadow: both rows came out identical and
  matched `gameweek_review` (actual 51, -4 hit, net 47).
  Since 26 Dec it also scores the team the account **actually played**
  ("Account (played)"), with `--account-entry ID` (the AI account's FPL entry
  id, typed on the command line only, never saved in the repo). After the
  deadline FPL publishes the picks, so it records the real XI, bench order,
  captain, vice-captain and hits once to `data/records/gw{N}_account_team.csv`
  (never overwritten; later runs read the file), says whether the played team
  matches the lock or the shadow, and prints FPL's own total (with autosubs)
  as a cross-check. Each team is optional (GW13 has no shadow); `--no-write`
  prints without saving. Checked on GW14 (account 46 = V3 shadow, app 46) and
  GW13 (51 / net 47 = V1 lock, app 51 / 47).
- `lock_squad.py` picks XI, captain and vice-captain from the synced squad and
  V1 predictions, prints the plan, and locks only after the user types `LOCK`.
  Every run ends with a `GW{N} LOCKED` or `GW{N} NOT LOCKED` box, read back from
  the file on disk. It checks the deadline again after `LOCK` is typed.
  It refuses if the gameweek isn't `is_next`, if the deadline has passed, or if
  a lock already exists.
- `show_squad.py` prints a lock. With no `--gameweek` it shows the latest.
- `src/simulation/simulate_squad.py` (added 25 Dec, display only, writes
  nothing) plays the next gameweek 10,000 times with the Monte Carlo
  simulator (`simulate_gameweek.py`) for the GW lock, or the synced squad if
  there is no lock. It prints each player's average and 80% range, the team
  total after automatic subs, captain options, bench orders, and a starting
  XI check (best XI and captain by simulated average). The simulator uses
  V3's playing time (calibrated against real past playing rates, see
  section 7, item 14) and rates, team strength from past xG, and fits
  everything on finished matches only. `backtest_simulation.py` (settings
  chosen on GW4-10, tested on GW11-16): player MAE 1.11 vs V1 1.33 and V3
  1.07; its ranges beat a last-8-scores baseline every week, and the 80%
  range held 79% of real scores. Team strength: season xG for and against,
  starting from last season's strength (`team_priors.py`, added 26 Dec):
  last season counts as 20 matches and keeps 90% of its gap to average;
  promoted teams start from the average of the relegated ones. Settings
  chosen on 2024-25 (prior from 2023-24): GW2-10 correlation with real team
  xG 0.31 -> 0.46. This season (prior from 2025-26): GW2-10 0.13 -> 0.27,
  GW11-16 0.39 -> 0.44 (ceiling 0.58 for ratings fitted on the whole season;
  goals are far more random, 0.24). Gains vary a lot week to week (20
  team-matches each). Tested on 25 Dec and not adopted: decay, opponent
  adjustment, FDR blends (FPL's own team strengths are empty this season).
  Last season's data lives in `data/raw/team_priors/` (git-ignored), NOT
  `data/raw/historical/`, so V2's training seasons don't change. **Each new
  season**, run `python -m src.simulation.team_priors --fetch 2026-27` (the
  season just finished) before GW1; without it the tools print a warning and
  fall back to league-average ratings. Note `fetch_historical_data.py`
  contains feature code, not the downloader (the original was never saved).
- `weekly_report.py` reviews the previous gameweek and prints next week's
  captain and transfers. It errors if the previous gameweek has no lock.
- `transfer_selector.py` holds the shared transfer ILP used by the suggester,
  the report and the transfers backtest.
- `src/export/export_predictions.py` (added 26 Dec) writes the prediction
  contract for the app (see section 8, item 1). Run it after the predictions.

The routine, the day before a deadline:

1. Fetch **with `--player-history`**, clean, `build_features`, `xpts_v1`.
   Without the flag, the per-player history files aren't refreshed and recent
   form stops at the last full fetch (this happened before GW11). The full
   fetch takes about 20 minutes. Then run `xpts_v3` and
   `python -m src.export.export_predictions`, and commit the new exports.
2. Check `gameweeks.csv` shows the right `is_next` gameweek, and that the
   maximum `gameweek_id` in `player_history.csv` is the gameweek just played.
3. Update `account_squad.txt` to match the app (`name, price, club`, sell
   prices from the app), save it, then run `sync_squad --bank B`. The sync reads only
   this file, so check its output lists the app's players.
4. Run `suggest_transfers` with the free-transfer count from the app, and read
   the close-call and hit-check lines. Then run `xpts_v3` and
   `shadow_pick --gameweek N --free-transfers F` **before** making any
   transfers, so V3 starts from the same squad as V1.
5. Make the transfers in the app, update `account_squad.txt`, run `sync_squad`
   again with the new bank amount.
6. Run `lock_squad`, check every name matches the app, type `LOCK`. Lock at
   least an hour before the deadline. It only counts if the last lines say
   `LOCKED` (GW15 was missed this way).
7. Set the same XI, captain and vice-captain in the app.

After the gameweek: fetch with `--player-history`, clean, then run
`shadow_review --gameweek N --account-entry ID` to score the V1 lock, the V3
shadow and the team the account played, and fill in `human_vs_ai.csv` (check
both scores against the FPL API).

## 6. The record so far

| GW | What happened |
|---|---|
| 3 | V1 locked, but no account played it (the AI account starts in GW4). Predicted 92.03, actual 56. Captain and VC (Fernandes, Mbeumo) flopped. |
| 4 | V1 and V2 locked. V1 predicted 75.26, actual 52. The same two players flopped again. The account matched the V1 lock exactly. |
| 5 | Nothing locked (international break). The account kept its GW4 team and scored 52. |
| 6 | **Not a valid lock:** saved 10 Oct 13:29 UTC, after the 10:00 UTC deadline (found 13 Dec). The real account also differed in 5 players. It scored 59. |
| 7-9 | Nothing locked. The account played the synced squad. Scores: 64 (after a -4 hit), 38, 58. |
| 10 | Not locked: the LOCK prompt was never confirmed. The owner made the 3 suggested transfers (Van Hecke, Tavernier, Gibbs-White in for Mitchell, Lewis-Potter, Gross) and played the suggested captain (Barry, 32 points). The real account scored 70. Treat it as AI-advised, not a locked AI decision. |
| 11 | V1 locked 20 Nov 18:29 UTC, about 16.5h before the deadline. Transfer: Thiago (suspended until 5 Dec) out, Evanilson in, 1 FT, no hit. Captain Barry, VC Evanilson, 3-4-3. Predicted 59.82 (XI + captain). The lock matches the real account squad. Budget 100.4, bank 3.6 after the transfer. **Actual 39** (review: Tavernier 8 best; Barry (C), Haaland, Gibbs-White, Rushworth 2 each). Human team scored 46 (recorded as 44 until 13 Dec). |
| 12 | V1 locked 27 Nov 18:05 UTC, only 25 min before the deadline (the routine was started late). Transfer: Mbeumo out, Barcola (Liverpool, 8.1) in, 1 FT, no hit. Captain Tavernier, VC Evanilson, 3-4-3. Predicted 62.56. Davis on the bench with a calf knock (75%). The lock matches the real account squad. Budget 100.4. **Actual 70** (Gibbs-White 13, Tavernier (C) 10, Haaland 9; Barcola 2). Human team scored 43. |
| 13 | Midweek round. V1 locked 1 Dec 18:18 UTC, only 12 min before the deadline (the routine was started late again). Transfers as the AI suggested: Bogle (suspended until 5 Dec) out, Pau (Aston Villa, 4.4) in; E.Le Fée (knee, back 13 Dec) out, Groß (Brighton, 6.4) in; one -4 hit. The owner followed both, although the hit was marginal: V1 ignores autosubs, so Pau's real gain over a bench defender was about 1.6 xPts. Captain Tavernier, VC Gibbs-White, 3-4-3. Predicted 60.45 before the hit. The lock matches the real account squad. **Actual 51 before the hit, 47 after** (all starters played, so no autosubs; Verbruggen 10; captain Tavernier 1 in 28 min; Pau 1, Groß 3, so the hit didn't pay). Human team scored 42 (no hit). |
| 14 | V1 locked 5 Dec 10:34 UTC, 26 min before the deadline. The AI suggested Tavernier → Barnes, but the lock was made from the pre-transfer squad and the owner didn't make the transfer, so the account matches the lock: no transfer. Captain Groß, VC De Cuyper, Tavernier on the bench. Predicted 58.88. The owner questioned selling Tavernier rather than Rogers; the suggestion was a 0.18 xPts near-tie, decided by V1 ignoring the opponent. This led to the close-call check, the hit check, V3 and `shadow_pick`. V3 shadow pick: Barcola → Barnes, captain Barnes, predicted 64.75. **Just before the deadline (15:5x Pakistan time) the owner switched the account to the V3 shadow pick:** Barcola → Barnes, captain Barnes, VC Groß. `account_squad.txt` was updated and re-synced at 10:59 UTC. So GW14 is **not a clean V1 week**: the V1 lock stays as the record of V1's decision, the account played V3, and `shadow_review` scores both. In `human_vs_ai.csv` it is `clean_ai_lock = no`. **Actual: V3 pick 46 (the account), V1 lock 44.** Human team scored 48. |
| 15 | **Not locked:** the deadline passed before `LOCK` was confirmed. V1 suggested Van Hecke → Saliba; the owner rejected it because Saliba had played 1 of the last 14 matches and V1 ignores missed matches. The account made no transfer and kept its GW14 team (captain Barnes, VC Groß). The V3 shadow pick (first version) is saved. **Actual 36** (captain Barnes 3; Rogers 10 on the bench). Human team scored 45. |
| 16 | **Not locked:** the routine wasn't run (only a fetch on 19 Dec). The account kept the same team, captain Barnes. **Actual 99** (Barnes (C) 18, doubled to 36; De Cuyper 14; Haaland 13). Human team scored 69. With no transfers in GW15 and GW16, the account should have 3 free transfers for GW17; check the app. |
| 17 | V1 locked 25 Dec 18:09 UTC, about 17h before the deadline. **Not a clean V1 week.** V1 suggested Evanilson → Calvert-Lewin, Van Hecke → Hume, Tavernier → B.Fernandes (3 FT, no hit). The owner made the first two but rejected Fernandes ("one game wonder") and made Davis → Silva (Bournemouth DEF, 5.3) instead, chosen as the best non-Fernandes third move by both models. Bank 4.3. The lock is V1's XI and captain for that squad: 5-3-2, captain Haaland, VC Barnes, predicted 67.1. **The account plays the Monte Carlo simulator's XI instead** (owner's choice, 25 Dec): 3-4-3 with Rushworth; De Cuyper, Hume, Silva; Gibbs-White, Barnes, Groß, Rogers; Haaland, Calvert-Lewin, Barry; captain Calvert-Lewin, VC Haaland (the owner first set Gibbs-White (C) / Calvert-Lewin (VC), then switched on 25 Dec after the simulator's forward fix ranked Calvert-Lewin and Haaland ahead; all three were within noise); bench Verbruggen, Mukiele, Tavernier, Pau. Simulated average 57.7 vs 55.7 for the locked XI (before the 25 Dec simulator fixes). V3 shadow pick (with Fernandes, captain Fernandes) is saved. After the gameweek, score all three: the played XI, the V1 lock and the V3 shadow. **Confirmed from FPL's public picks (26 Dec):** the app team is exactly this 3-4-3, captain Calvert-Lewin, VC Haaland, bench in that order, no hits, no chip; saved to `data/records/gw17_account_team.csv`. **Actual: account 48, V1 lock 63, V3 shadow 63.** The switch cost 15 points: captain Calvert-Lewin 2 vs Haaland 12, and Verbruggen 7 and Mukiele 6 on the bench. Human team scored 76. |
| 18 | Midweek round. **Not locked:** the routine wasn't run, and there is no V3 shadow pick or export. The account kept its GW17 team and XI, captain Calvert-Lewin (6, doubled to 12), no transfer. **Actual 74** (Rogers 16, Barnes 15, Silva 9, Gibbs-White 9). Human team scored 52. `gw18_account_team.csv` has no predictions, so its summary (predicted 0) is deliberately not in `data/records/`, where the app would show it. |
| 19 | V1 locked 1 Jan 07:18 UTC, about 11h before the deadline. Synced with bank 4.5 and sell prices worked out from FPL purchase prices (budget 101.0), 2 free transfers. V1 suggested Rogers → B.Fernandes and Tavernier → Szoboszlai (selling Barry instead of Rogers was only 0.05 worse). **The owner made only Tavernier → Szoboszlai**, which V1, V3 and the simulator all liked; bank 4.2, 1 free transfer saved. The lock is V1's XI for that squad: 4-4-2, captain Haaland, VC Calvert-Lewin, predicted 67.57. Simulated average 59.1 (V1's full plan 59.4, V3's plan 60.5, each with V1's XI). **Not a clean V1 week:** after the lock the owner started Verbruggen (MUN at home) instead of V1's Rushworth (LIV away); the rest of the XI and the captain are unchanged. V1 had them 3.12 vs 3.20 because its clean-sheet term uses the 5-game average FDR; V3 had 3.61 vs 2.80, the simulator 3.00 vs 2.95. After the deadline, confirm the played team with `--account-entry`. V3 shadow pick saved: Barry → Isak, Tavernier → Szoboszlai, captain Gibbs-White. |

Files in `data/processed/decisions/` as of 27 Nov: `current_squad.csv`
(synced 27 Nov, includes Barcola); `gw11_review_v1`, `gw11_summary_v1`;
`gw12_transfer_suggestion_v1`, `gw12_decision_v1`; `gw3_decision_v1`, `gw3_review_v1`,
`gw3_summary_v1`; `gw4_decision_v1`, `gw4_decision_v2`, with reviews and
summaries for both; `gw5_transfer_suggestion_v1`; `gw6_decision_v1`;
`gw7_transfer_suggestion_v1` (actually the GW10 suggestion, from the old naming
rule); `gw11_transfer_suggestion_v1`; `gw11_decision_v1`. There is also an
old, unversioned `gw3_review.csv`.

`data/records/` (committed) holds `gw10_ai_transfer_suggestion.csv`,
`gw10_synced_squad_pre_transfers.csv`, and `gw11_ai_transfer_suggestion.csv`.
`gw11_decision_v1.csv` is a copy of the GW11 lock. The GW11 suggestion copy is
the final run (after the GW10 player history was fetched); its xPts match the
lock. Added 27 Nov: `gw11_review_v1.csv`, `gw11_summary_v1.csv`,
`gw12_ai_transfer_suggestion.csv`, `gw12_decision_v1.csv`.

Added 1 Dec: `gw12_review_v1.csv`, `gw12_summary_v1.csv`,
`gw13_ai_transfer_suggestion.csv`, `gw13_decision_v1.csv`, and
**`human_vs_ai.csv`**. The head-to-head starts at GW11, when
weekly locking began (the GW4 lock was clean too).
Columns: `gameweek, ai_points, ai_hits, human_points, margin_ai_minus_human,
clean_ai_lock, notes`. After each gameweek, fill in the row with the owner's
numbers from the app. `ai_points` is the app total, which already includes
hits. Check both scores against the FPL API: the human GW11 score was wrong
until 13 Dec. Running total after GW18: AI 459, human 421 (AI won GW12, GW13,
GW16 and GW18; human won GW11, GW14, GW15 and GW17). From GW4, when the AI
account started, to GW18: AI 852, human 780. Added 5 Dec: `gw13_review_v1.csv`, `gw13_summary_v1.csv`.

Repo note: on 30 Nov the owner deleted and re-created the GitHub repo (same
name) to clear a cached "Claude" contributor entry. The history (about 50
commits) was pushed back unchanged.

The local venv was rebuilt on 20 Nov on Python 3.13 (the old Anaconda base was
removed), with the same package versions as before: pandas 3.0.5, numpy
2.5.2, scikit-learn 1.9.0 (the version `xpts_v2_ridge.joblib` was saved
with), pulp 3.3.2.

## 7. Known problems, roughly in priority order

Checked against the files on 20 Nov:

1. Done: `requirements.txt` pins `pulp>=2.7,<4` (PuLP 4.x breaks every
   optimizer).
2. Done: `suggest_transfers.py` names suggestion files from `is_next` in
   `gameweeks.csv`, falling back to last lock + 1 with a warning.
3. **Open:** `scripts/run_gameweek.py` predates the sync and lock workflow. It
   rebuilds a fresh squad and locks it, which is wrong now that a real squad
   exists. Update it to call the new workflow, or remove it. The README marks
   it as legacy.
4. Done: `lock_squad.py` prints the deadline in the PC's local time.
5. Done: `weekly_report.py` uses `load_current_squad()` and the synced budget.
6. Half done: `build_features.py` has `next_n_fixtures_difficulty`, but
   **`apply_manual_overrides` and `configs/manual_overrides.py` don't exist.**
   Build them before relying on overrides.
7. Mostly done (12 Dec): the live tools use the real sell prices, but these are
   typed in by hand from the app. The backtests still use market prices.
8. Chips (wildcard, free hit, bench boost, triple captain) aren't modelled.
9. Captain choice ignores correlated risk, such as captain and VC from one club.
10. Transfers are planned one week at a time.
11. The transfer ILP counts all 15 players' xPts equally, so improving a bench
    player counts as much as a starter. The new XI + captain check in
    `suggest_transfers` shows the real effect, but doesn't change the choice.
12. V1 ignores the opponent for goals and assists (see section 4). V3 tests
    the fix.
13. Done (5 Dec): `shadow_review.py` scores shadow picks.
14. Done (25 Dec): the simulator gave regulars a 98-100% chance of playing.
    Playing chances are now calibrated each gameweek against how often
    similar players actually played in the last 6 gameweeks (flagged players
    on their own map, ruled-out players stay at 0). GW11-16: 80% range held
    78.6% (was 75.6%), players playing predicted 45.4% vs real 45.6%, MAE
    1.11 (was 1.07; fringe players now get ~10% instead of 0%).
    Also done (25 Dec), forwards' points: the bonus table borrowed rare cells
    from a goal-blind average and underestimated bonus even given the real
    events (forwards 0.44 vs 0.71); it now borrows from the same goals and
    assists first, smoothing 5, plus a saves bucket for keepers. Assists are
    shared by how often FPL credits each position relative to xA (forwards
    ~1.5x: FPL counts rebounds and won penalties). GW11-16: forwards 4.30 per
    60+ game vs real 4.81 (was ~4.0), forward assists exact, average 1.33 vs
    real 1.35. Not changed on purpose: a goal factor by position (forwards
    swung 0.79 to 0.97 in six weeks, mostly luck) and goalkeepers (low on
    GW4-10, high on GW11-16, so noise). Forwards' remaining goal gap is mostly
    GW11-16 having more xG (1.63 per team per match vs ~1.48 before).
15. Done (26 Dec): `shadow_review --account-entry` scores the team the account
    actually played (GW17: the simulator's XI) next to the V1 lock and the V3
    shadow (see section 5).

Before trusting anything above, check which files actually exist and contain
these changes. Code given in chat has sometimes not been saved to disk.

## 8. What to do next

**First, the weekly routine.** GW19 is locked (see section 6). Next is GW20
(deadline Tue 5 Jan 18:00 UTC, 23:00 Pakistan time, 2 free transfers), so
start it the evening before. The plan is
for the account to follow V1, with V3 as the shadow and `simulate_squad` as a
second opinion on the XI and captain; any switch is the owner's call and must
be recorded.
Nothing below should get in its way.

**Content** (weekly shorts): a squad reveal before each deadline, using the
`lock_squad` output, and an "AI vs Me" result after each gameweek, using the
review and `human_vs_ai.csv`. Keep the owner's screenshots out of the repo.

**Then the public app**, in this order:

1. **Prediction contract.** One CSV per model per gameweek with these columns:
   `player_id, web_name, team_name, position, now_cost, xPts, p_start,
   next_opponent, next_fdr, fixture_run_difficulty, model_version, gameweek,
   generated_at_utc`. The app reads only this file, so models can change
   without touching the UI. **Done (26 Dec):** `src/export/export_predictions.py`
   writes `exports/predictions/gw{N}_{model}.csv` (committed; outside `data/`).
   It skips a model whose predictions are for another gameweek or were saved
   after the deadline, and never overwrites without `--force`.
   `generated_at_utc` is the predictions file's save time. GW17: V1 and V3
   exported (686 players each); V2 skipped, its predictions are still for GW3.
   To include V2, add `xpts_v2 --predict` to the routine.
2. **Streamlit MVP**, read-only: this week's AI squad and captain; the track
   record including the misses; V1 vs V2 vs human; a methodology page; and a
   transfer helper where a visitor types their 15 players, budget and free
   transfers. Label everything as experimental.
   **Built and run (26 Dec):** `app/streamlit_app.py`, run
   with `streamlit run app/streamlit_app.py`. `app/data.py` reads only
   committed files (`exports/predictions/`, `data/records/`), never
   `data/raw`, `data/processed` or the FPL API. Pages: this week (once
   `gw{N}_account_team.csv` exists it leads with the team the account
   played, then the V1 lock below; a note from `data/records/decision_notes.csv`
   (one row per gameweek, `gameweek,note`) explains overrides; add a row
   whenever the account doesn't play the lock), track
   record (`human_vs_ai.csv`, running totals, notes), predicted vs actual (the
   saved summaries; V2 isn't shown, it has no live predictions after GW4), how
   it works, and the transfer helper (the real transfer ILP and XI selector,
   players costed at today's price, so visitors' budgets ignore sell prices).
   Since 26 Dec the helper has one box per position (2/5/5/3, capped, labels
   "name · club · £price", searchable by name or club), a "Start from the
   AI's team" button (the played team if saved, else the lock) and Clear;
   picks are keyed by player id and kept across pages and models
   (`persist_state="session"`). Caching: `load_predictions` (by file and
   modified time) and `suggest` (`st.cache_data(max_entries=500)`, keyed by
   squad ids, bank, free transfers); bank and free transfers are re-clamped on
   the server. GW17 test: first solve 0.45 s, repeat 0.04 s, same plan as
   `suggest_transfers`.
   Tested outside Streamlit: on the pre-transfer GW17 squad the helper gives
   the same plan as `suggest_transfers` (68.09). Run in Streamlit 1.69 with
   its test runner (`streamlit.testing`, in a separate scratch venv): all five
   pages load with no errors, and the helper's GW17 plan matches. Streamlit
   1.69 accepts pandas <4, so `requirements.txt` now has `streamlit>=1.69,<2`
   and installing it keeps the pinned pandas 3.0.5 (V2's model file needs it).
   Use `width="stretch"`, not the removed `use_container_width`.
3. **Deploy to Streamlit Community Cloud** (free, public repo, about 1 GB of
   memory, sleeps after 12 idle hours). Commit only the small derived files the
   app needs, never `data/raw` or `data/processed`.
   **Done (26 Dec):** live at https://vantage-analytics-fpl.streamlit.app/.
   A fresh clone with no `data/raw` or `data/processed` ran all five pages
   with no errors before deploying. It redeploys on every push, but its data
   only changes when new records and exports are committed, so push after
   each routine step. `.streamlit/config.toml` hides tracebacks from visitors
   (`showErrorDetails = "type"`) and the developer menu (`toolbarMode =
   "viewer"`). This repo commits with the GitHub noreply email (set in
   `.git/config`, not globally); older commits keep the old address.
4. **Weekly GitHub Actions job** to refresh and publish the predictions file.
   Cache FPL responses: the API is unofficial and undocumented, so never call it
   per visitor. No Premier League logos.
5. **Team-ID import** (`/api/entry/{id}/...`) to replace the manual sync, but
   only after testing on the owner's machine which fields it returns.
6. **Model v3**, as a new version beside V1 and V2: fixture and opponent
   features, an availability or minutes model, gradient boosting, and
   evaluation by season points under transfer rules, not just MAE. Let the live
   scoreboard decide whether it's better.

## 9. How to work with the owner

- Give runnable PowerShell commands. Don't put `<placeholder>` text in
  commands, because PowerShell treats `<` as an operator.
- Before changing a file, show the plan and say which files will change.
- Never touch lock files, and never relock a past gameweek.
- Be honest about results, including bad ones. They are the content.
