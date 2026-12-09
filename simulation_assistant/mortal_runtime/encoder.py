"""Load the fixed Windows wheel or the locally built official Mortal encoder."""

try:
    from libriichi import consts, mjai, state
except ModuleNotFoundError as error:
    if error.name != "libriichi":
        raise
    from riichi import consts, mjai, state
