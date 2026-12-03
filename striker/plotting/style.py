"""The matplotlib style shared by striker's plots.

The style lives in striker/plotting/striker.mplstyle (STYLE). Every plotting
function in striker.plotting is wrapped with styled, so it draws inside
style_context(): it gets the style whether or not use_style() was called, and
the global rcParams are left as they were.

Which style is used, in order of precedence:
    1. the one given to set_style(path_or_name);
    2. the environment variable STRIKER_MPLSTYLE (a path or a style name);
    3. STYLE, the file shipped with striker.
"""
import contextlib
import functools
import os

import matplotlib
import matplotlib.pyplot as plt

STYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     'striker.mplstyle')
ENV_VAR = 'STRIKER_MPLSTYLE'

_override = None


def set_style(style=None):
    """Chooses the style that striker's plots (and use_style) use.

    Args:
        style: Anything matplotlib.style.use accepts: a path to a .mplstyle
            file, a matplotlib style name (e.g. 'ggplot'), a dict of
            rcParams, or a list of these. None goes back to the default
            (STRIKER_MPLSTYLE if set, otherwise STYLE).
    """
    global _override  # pylint: disable=global-statement
    if isinstance(style, os.PathLike):
        style = os.fspath(style)
    _override = style


def get_style():
    """Returns the style in effect.

    Returns:
        The style given to set_style, else the value of the environment
        variable STRIKER_MPLSTYLE, else STYLE.
    """
    if _override is not None:
        return _override
    return os.environ.get(ENV_VAR) or STYLE


def use_style():
    """Applies the style to matplotlib's global rcParams.

    Use this, e.g. at the top of a notebook, to give your own figures the same
    look as striker's. It changes the rcParams for the rest of the session;
    use style_context() for a temporary change.
    """
    plt.style.use(get_style())


@contextlib.contextmanager
def style_context():
    """A context manager that applies the style temporarily.

    Figures and artists made inside take the style; the rcParams are
    restored on exit. Settings read only when a figure is drawn or saved
    (e.g. savefig.*) apply only to saves done inside the block.

    Yields:
        None.
    """
    # plt.style.context restores every rcParam on exit, 'interactive'
    # included. Jupyter's inline backend turns it on when it first loads,
    # which can happen inside this block (the first figure of a session);
    # restoring the old value would switch it off again, and every later
    # figure in the notebook would stop being shown. Keep the value in
    # effect at the end of the block.
    state = {}
    try:
        with plt.style.context(get_style()):
            try:
                yield
            finally:
                state['interactive'] = matplotlib.is_interactive()
    finally:
        if state:
            matplotlib.interactive(state['interactive'])


def styled(func):
    """Decorates a plotting function so that it runs inside style_context().

    The wrapped function keeps its name, docstring and signature.

    Args:
        func: The plotting function.

    Returns:
        The wrapped function.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with style_context():
            return func(*args, **kwargs)

    return wrapper
