"""The one error that is meant for the user. Anything else is a bug, and keeps its traceback."""


class EvalError(Exception):
    """Something the user can put right. The message says what to do, and is shown as it is."""
