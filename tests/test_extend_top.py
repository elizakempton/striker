"""Tests for Atmosphere.extend_top: levels added above the grid's top."""
import dataclasses
import logging
import os

import numpy as np
import pytest

import analytic_3d
import conftest
from striker import spectra
from striker.atmosphere import clouds
from striker.atmosphere import gcm
from striker.utils import log


def _atm(**kw):
    """The analytic day-night atmosphere, with winds on its top level."""
    atm = analytic_3d.atmosphere(4, 8, 30, dt=300.0, **kw)
    u = np.zeros_like(atm.temperature)
    u[..., 0] = 1500.0
    atm.vel_ew = u
    return atm


@pytest.mark.parametrize('kind', ['isothermal', 'barotropic'])
def test_extension_is_isothermal_and_hydrostatic(kind, caplog):
    """Checks the new levels: top T, P = P_top exp(-dz / H), the winds."""
    atm = _atm()
    with caplog.at_level(logging.WARNING, logger='striker'):
        ext = atm.extend_top(4.0, kind=kind)
    assert not caplog.records  # validate() finds it hydrostatic
    n = ext.meta['extend_top']['n_levels']
    assert ext.shape[2] == atm.shape[2] + n
    np.testing.assert_array_equal(ext.temperature[..., n:], atm.temperature)
    np.testing.assert_array_equal(ext.pressure[..., n:], atm.pressure)
    t_top = atm.temperature[..., :1]
    np.testing.assert_array_equal(ext.temperature[..., :n],
                                  np.broadcast_to(t_top, ext.shape[:2] + (n,)))
    h = analytic_3d.R_GAS * t_top / analytic_3d.GRAVITY
    dz = ext.z[:n, None] - atm.z[0]
    np.testing.assert_allclose(ext.pressure[..., :n],
                               atm.pressure[..., :1] * np.exp(-dz.T / h),
                               rtol=1e-12)
    # At least 4 scale heights everywhere.
    assert np.all(np.log(atm.pressure[..., 0] / ext.pressure[..., 0]) >= 4.0)
    winds = ext.vel_ew[..., :n]
    if kind == 'barotropic':
        assert np.all(winds == 1500.0)
    else:
        assert np.all(winds == 0.0)


def test_extension_pads_clouds_clear():
    """Checks array cloud fields get clear (zero) levels above the top."""
    atm = _atm()
    field = np.ones(atm.shape)
    atm.clouds = [clouds.Cloud(field, name='slab')]
    ext = atm.extend_top(3.0)
    n = ext.meta['extend_top']['n_levels']
    (c,) = ext.clouds
    assert c.field.shape == ext.shape
    assert np.all(c.field[..., :n] == 0) and np.all(c.field[..., n:] == 1)


def test_extension_clears_the_thick_top_warning(caplog):
    """Checks a grid too thin at its top stops warning once extended."""
    atm = _atm()
    opac = analytic_3d.opacity_table()
    thick = dataclasses.replace(opac, log10_kappa=opac.log10_kappa + 6.0)
    kw = dict(check_opacity_range=False, verbose=False)
    with caplog.at_level(logging.WARNING, logger='striker'):
        short = spectra.transmission(atm, thick, analytic_3d.R_STAR, **kw)
        assert 'optically thick near its top' in caplog.text
        caplog.clear()
        log.reset_once()
        tall = spectra.transmission(atm.extend_top(8.0), thick,
                                    analytic_3d.R_STAR, **kw)
        assert 'optically thick near its top' not in caplog.text
    assert np.all(tall.depth_ppm > short.depth_ppm)


def test_read_rm_extend_top(atm):
    """Checks read_rm(extend_top=) adds the levels."""
    ext = gcm.read_rm(os.path.join(conftest.DATA, 'HAT-P-12b-1xsol-clear'),
                      n_levels=40,
                      extend_top=3.0,
                      extend_top_kind='barotropic')
    assert ext.shape[2] > atm.shape[2]
    assert ext.meta['extend_top']['kind'] == 'barotropic'


def test_extend_top_rejects_bad_arguments():
    """Checks unknown kinds and non-positive heights raise."""
    atm = _atm()
    with pytest.raises(ValueError, match='kind'):
        atm.extend_top(3.0, kind='polytropic')
    with pytest.raises(ValueError, match='scale_heights'):
        atm.extend_top(0.0)
