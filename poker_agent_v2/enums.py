from enum import Enum


class Action(str, Enum):
    FOLD = "fold"
    CHECK_CALL = "check_call"
    RAISE_HALF_POT = "raise_half_pot"
    RAISE_FULL_POT = "raise_full_pot"


class Street(str, Enum):
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"
