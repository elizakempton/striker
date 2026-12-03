"""Paths fit to record in metadata that may be shared."""
import os
import re

import numpy as np


def portable_path(path):
    """Returns a path fit to record in metadata that may be shared.

    A file inside the current working directory is given relative to it;
    anything else by its base name only, so saved results and tables do not
    carry where files sit on this machine. When the working directory is the
    file-system root (a launchd job, a container), every path is "inside" it,
    so the base name is used there too.

    Args:
        path: A path (str or os.PathLike).

    Returns:
        The relative path or base name, as a str.
    """
    full = os.path.abspath(os.fspath(path))
    base = os.path.basename(full.rstrip(os.sep)) or full
    cwd = os.getcwd()
    if os.path.dirname(cwd) == cwd:  # the root ('/', or a drive's root)
        return base
    try:
        rel = os.path.relpath(full, cwd)
    except ValueError:  # e.g. another drive on Windows
        rel = os.pardir
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return base
    return rel


def portable_meta(x):
    """Replaces absolute paths in (nested) metadata with portable_path's.

    Args:
        x: A metadata value. Dicts, lists, tuples, sets and str / object
            numpy arrays are walked (tuples, sets and arrays come back as
            lists; a set's items sorted by their text). os.PathLike objects
            are shortened, and so are strings that look like absolute paths
            (looks_like_path): '/home/me/t.npz', '/opt/gcm/run',
            '/Users/me/My Drive/a.npz', whether or not they exist here. Unit
            strings such as '/km/s', '/photons/s' or '/s' and single
            top-level names such as '/tmp' are kept. Anything else is kept.

    Returns:
        The cleaned value (a new dict / list where anything changed).
    """
    if isinstance(x, dict):
        return {k: portable_meta(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [portable_meta(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((portable_meta(v) for v in x), key=str)
    if isinstance(x, np.ndarray) and x.dtype.kind in 'USO':
        return portable_meta(x.tolist())
    if isinstance(x, os.PathLike):
        return portable_path(x)
    if isinstance(x, str) and looks_like_path(x):
        return portable_path(x)
    return x


def looks_like_path(text):
    """Whether a metadata string is an absolute path worth shortening.

    True for an absolute path with two or more levels (or one level that
    names a file, with an extension, or ends in a separator) unless every
    level is a unit symbol ('/km/s', '/m/s/K', '/erg/s/cm^2/A',
    '/photons/s'). Spaces are allowed ('My Drive'). Whether the path exists
    on this machine does not matter: a path from another machine is
    shortened too.

    Args:
        text: A str.

    Returns:
        bool.
    """
    if not isinstance(text, str) or not os.path.isabs(text):
        return False
    if '\0' in text or '\n' in text:
        return False
    parts = [p for p in re.split(r'[\\/]+', text) if p.strip()]
    if not parts:
        return False
    if all(_is_unit(p) for p in parts):
        return False
    if len(parts) >= 2 or text.rstrip().endswith(('/', '\\')):
        return True
    # One level: only a file name ('/x.npz') is worth cutting to its name.
    return bool(_EXTENSION.search(parts[0]))


def _is_unit(part):
    """Whether one slash-separated piece is a unit symbol."""
    m = _UNIT_PART.fullmatch(part.strip())
    return bool(m) and m.group(1) in _UNITS


# A unit symbol between slashes, with an optional exponent ('cm^2', 'm2',
# 'cm^-2', 's-1').
_UNIT_PART = re.compile(r'([A-Za-z]+)(\^?-?[0-9]+)?')
_UNITS = frozenset('''
    m s K km cm mm um nm pm A Angstrom g kg mg J W erg Hz kHz MHz GHz sr rad
    deg arcsec mas ppm ppb percent dex d day days yr year hr h min sec bar
    mbar ubar Pa hPa kPa MPa atm photons photon ph counts count e electrons
    Jy mJy N dyn mol L ly pc AU au Rsun Rjup Rearth Msun Mjup Mearth V eV
    keV C T G
'''.split())
_EXTENSION = re.compile(r'\.[A-Za-z0-9]{1,6}$')
