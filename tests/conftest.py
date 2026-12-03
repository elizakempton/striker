"""Shared fixtures for the test suite.

Provides the tutorial data (tests that need it are skipped without it) and
small opacity slices.
"""
import os

# These must be set before JAX (imported by striker) is loaded.
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('STRIKER_COMPILATION_CACHE', '0')

# pylint: disable=wrong-import-position
import pytest

from striker.atmosphere import gcm
from striker.utils import log
from striker import opacity
# pylint: enable=wrong-import-position

DATA = os.path.join(os.path.dirname(__file__), '..', 'tutorials',
                    'tutorial_data')
R_STAR, T_STAR, A_ORBIT = 0.701 * 6.957e8, 4650.0, 0.0384 * 1.496e11


@pytest.fixture(autouse=True)
def _show_once_only_warnings_again():
    """Makes each test see striker's once-per-session warnings afresh."""
    log.reset_once()


def _need(path):
    """Returns path, or skips the calling test if it doesn't exist."""
    if not os.path.exists(path):
        pytest.skip(f'needs the tutorial data ({path}; run '
                    'tutorials/download_tutorial_data.py)')
    return path


@pytest.fixture(scope='session')
def atm():
    """Loads the clear HAT-P-12b (1x solar) RM run.

    Returns:
        A gcm.Atmosphere with 40 levels.
    """
    return gcm.read_rm(_need(os.path.join(DATA, 'HAT-P-12b-1xsol-clear')),
                       n_levels=40)


@pytest.fixture(scope='session')
def cloudy_atm():
    """Loads the cloudy (KCl + ZnS) HAT-P-12b (1x solar) RM run.

    Returns:
        A gcm.Atmosphere with 40 levels, including its clouds.
    """
    return gcm.read_rm(_need(os.path.join(DATA, 'HAT-P-12b-1xsol-KCl+ZnS')),
                       n_levels=40,
                       clouds=True)


@pytest.fixture(scope='session')
def low():
    """Loads the R = 1000 table, cut to 1.0-1.15 um.

    Returns:
        An opacity.OpacityTable with ~140 wavelengths.
    """
    return opacity.OpacityTable.load(
        _need(os.path.join(
            DATA, 'opacity_lowres_R1000.npz'))).subset(wl_range_um=(1.0, 1.15))


@pytest.fixture(scope='session')
def high():
    """Loads the R = 1e6 table, cut to 2.3110-2.3112 um.

    Returns:
        An opacity.OpacityTable with ~200 wavelengths.
    """
    return opacity.OpacityTable.load(
        _need(os.path.join(
            DATA,
            'opacity_hires_R1e6.npz'))).subset(wl_range_um=(2.3110, 2.3112))
