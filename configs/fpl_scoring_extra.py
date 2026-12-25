"""
fpl_scoring_extra.py

FPL scoring rules that V1 leaves out but the Monte Carlo simulator needs to
score a whole match. Game constants, like fpl_scoring.py.
"""

GOALS_CONCEDED_PER_MINUS_POINT = 2   # GK and DEF lose 1 point per 2 conceded
GOALS_CONCEDED_POSITIONS = ("GK", "DEF")
SAVES_PER_POINT = 3                  # GK gets 1 point per 3 saves
YELLOW_CARD_POINTS = -1
DEFENSIVE_CONTRIBUTION_POINTS = 2    # awarded once per match when the threshold is reached
MAX_BONUS = 3

# Minimum starters per outfield position in any valid formation. Used for
# automatic substitutions; matches VALID_FORMATIONS in fpl_constraints.py.
MIN_STARTERS = {"DEF": 3, "MID": 2, "FWD": 1}
