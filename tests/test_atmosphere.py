"""Tests for gcm.Atmosphere.validate and the substellar-point check."""
import dataclasses
import logging

import numpy as np
import pytest

from striker.atmosphere import clouds
from striker.atmosphere import gcm
from striker.utils import log


def _atm(shift_deg=0.0):
    """A 5 x 12 x 16 atmosphere, hottest at longitude shift_deg."""
    lat = np.linspace(-60.0, 60.0, 5)
    lon = np.arange(0.0, 360.0, 30.0)
    z = np.linspace(7e5, 0.0, 16)
    p = 1e5 * np.exp(-z / 1e5)
    shape = (lat.size, lon.size, z.size)
    T = 1000.0 + 400.0 * np.cos(np.radians(lon - shift_deg))[None, :, None]
    return gcm.Atmosphere(lat, lon, z,
                          np.broadcast_to(p, shape).copy(),
                          np.broadcast_to(T, shape).copy(), np.zeros(shape),
                          np.zeros(shape))


def test_validate_accepts_a_good_atmosphere(caplog):
    """Checks a well-formed atmosphere passes quietly and returns itself."""
    atm = _atm(30.0)  # an eastward hot spot is normal
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert atm.validate() is atm
    assert not caplog.records
    assert abs(gcm.check_substellar(atm) - 30.0) < 1e-6


def test_check_substellar_warns_for_a_rolled_grid(caplog):
    """Checks a grid with the antistellar point at 0 warns, once."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        gcm.check_substellar(_atm(180.0))
        assert 'substellar' in caplog.text
        caplog.clear()
        _atm(180.0).validate()  # the same warning: not repeated
        assert not caplog.records
        log.reset_once()
        _atm(180.0).validate()
    assert 'substellar' in caplog.text


@pytest.mark.parametrize('change, match', [
    (lambda a: dict(lat=a.lat[::-1]), 'ascending'),
    (lambda a: dict(lat=a.lat * 2), r'\[-90, 90\]'),
    (lambda a: dict(lon=np.roll(a.lon, 3)), 'ascending'),
    (lambda a: dict(lon=a.lon * 1.2), 'less than 360'),
    (lambda a: dict(z=a.z + 1.0), 'must be 0'),
    (lambda a: dict(z=a.z[::-1]), 'descending'),
    (lambda a: dict(temperature=-a.temperature), 'positive'),
    (lambda a: dict(pressure=a.pressure[..., :-1]), 'shape'),
    (lambda a: dict(clouds=[clouds.Cloud(np.zeros((1, 1, 1)))]), 'shape'),
])
def test_validate_rejects(change, match):
    """Checks each validate check names its problem."""
    atm = _atm()
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(atm, **change(atm)).validate()
