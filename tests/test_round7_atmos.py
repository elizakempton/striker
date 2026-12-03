"""Round-7 red-team fixes in striker.atmosphere."""
import logging

import numpy as np
import pytest

import analytic_3d
from striker.atmosphere import clouds
from striker.atmosphere import gcm
from striker.atmosphere import rm_clouds
from striker.utils import log

import test_input_checks_gcm as tic


def _messages(caplog, level=logging.WARNING):
    return '\n'.join(
        r.getMessage() for r in caplog.records if r.levelno >= level)


# ------------------------------------------------------ AT-B1: fort.7 P0
def test_read_rm_reads_p0(tmp_path, caplog):
    """Checks every pressure scales with fort.7's P0 (surfp_bar=None)."""
    a = tic._read_rm(tic._rm_run(tmp_path / 'a', P0='1.0e7'))
    with caplog.at_level(logging.WARNING, logger='striker'):
        b = tic._read_rm(tic._rm_run(tmp_path / 'b', P0='1.0e8'))
    assert 'P0' not in _messages(caplog)
    assert a.meta['surfp_bar'] == 100.0 and b.meta['surfp_bar'] == 1000.0
    # sigma levels x P0: the top level (the highest column's top, at
    # sigma_0 P0) scales with P0.
    np.testing.assert_allclose(b.pressure.min() / a.pressure.min(),
                               10.0,
                               rtol=1e-9)


def test_read_rm_warns_on_a_surfp_bar_that_disagrees(tmp_path, caplog):
    """Checks a surfp_bar unlike fort.7's P0 is used, with a warning."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = tic._read_rm(tic._rm_run(tmp_path / 'run', P0='1.0e8'),
                           surfp_bar=100.0)
    assert 'P0 = 1e+08 Pa' in _messages(caplog)
    assert atm.meta['surfp_bar'] == 100.0


def test_read_rm_without_p0_uses_100_bar(tmp_path, caplog):
    """Checks a fort.7 without P0 falls back to 100 bar, with a warning."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = tic._read_rm(tic._rm_run(tmp_path / 'run', P0=None))
    assert 'has no P0' in _messages(caplog)
    assert atm.meta['surfp_bar'] == 100.0


def test_read_rm_matching_surfp_bar_is_quiet(tmp_path, caplog):
    """Checks passing the same value as P0 gives no P0 warning."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        tic._read_rm(tic._rm_run(tmp_path / 'run'), surfp_bar=100.0)
    assert 'P0' not in _messages(caplog)


# ------------------------------------------ AT-B2: cloud gravity per level
def test_rm_cloud_tau_takes_per_level_gravity():
    """Checks tau = dp / g per level: an array g, and 1 / g scaling."""
    T = np.full((1, 2, 8), 600.0)
    T[..., 3:] = 400.0  # condensing below
    p = np.geomspace(1e-4, 10.0, 8)
    kw = dict(gas_constant=3523.0,
              molef=[1e-6],
              mtlx=1.0,
              aerosol_layers=4,
              met_x_solar=1.0)
    tau = rm_clouds.rm_cloud_tau(T, p, gravity=6.0, **kw)
    assert tau.sum() > 0
    flat = rm_clouds.rm_cloud_tau(T, p, gravity=np.full((1, 2, 8), 6.0), **kw)
    np.testing.assert_array_equal(tau, flat)
    g = np.linspace(6.0, 3.0, 8)[None, None, :] * np.ones((1, 2, 1))
    varied = rm_clouds.rm_cloud_tau(T, p, gravity=g, **kw)
    np.testing.assert_allclose(varied, tau * 6.0 / g, rtol=1e-12)


def test_rm_cloud_tau_taper_is_at_the_cloud_top():
    """Checks the docstring: the taper hits the cloud's top three levels."""
    T = np.full((1, 1, 12), 300.0)  # condensing everywhere
    p = np.geomspace(1e-4, 10.0, 12)
    g = 6.0
    kw = dict(gas_constant=3523.0,
              molef=[1e-6],
              mtlx=1.0,
              aerosol_layers=5,
              met_x_solar=1.0)
    tau = rm_clouds.rm_cloud_tau(T, p, gravity=g, **kw)[0, 0, 0]
    # The deepest condensing level is the bottom (11); the cloud spans
    # levels 7-11, with 7, 8, 9 tapered by 0.03, 0.1, 0.3.
    assert np.all(tau[:7] == 0) and np.all(tau[7:] > 0)
    untapered = rm_clouds.rm_cloud_tau(T, p, gravity=g,
                                       **dict(kw, aerosol_layers=12))[0, 0, 0]
    np.testing.assert_allclose(tau[7:] / untapered[7:],
                               [0.03, 0.1, 0.3, 1.0, 1.0],
                               rtol=1e-12)


# ---------------------------------------------- AT-C8: deepest Mie row
def test_binned_clouds_use_the_deepest_mie_row(tmp_path):
    """Checks P beyond the table's deepest pressure takes its last row."""
    cdir = tmp_path / 'mie'
    cdir.mkdir()
    p_tab = np.logspace(-1, 5, 7)
    np.savetxt(cdir / 'pressure_array_for_cloud_scattering_data_in_pascals.txt',
               p_tab)
    np.savetxt(
        cdir / 'wavelength_array_for_cloud_scattering_data_in_microns.txt',
        np.logspace(-1, 1, 5))
    rows = np.arange(7.0)[:, None] * np.ones((1, 5))
    for q in ('qext', 'pi0', 'gg'):
        np.savetxt(cdir / f'KCl_wav_{q}.txt', 0.1 + 0.1 * rows)
    tau = np.zeros((len(rm_clouds.CLOUD_SPECIES), 1, 1, 4))
    tau[0] = 1.0
    z_nat = np.array([300.0, 200.0, 100.0, 0.0])[None, None]
    P = np.array([1e3, 3e5, 1e6])[None, None]  # the last two beyond 1e5
    out = rm_clouds.binned_clouds(tau, z_nat, np.array([250., 150., 50.]), P,
                                  str(cdir))
    c = out[0]
    ext = c.ext[c.bin[0, 0]][:, 0]
    np.testing.assert_allclose(ext, [0.1 + 0.1 * 4, 0.7, 0.7])


# -------------------------------- AT-B3: read_tp_table's constant g warning
def test_read_tp_table_mass_is_quiet_about_gravity(caplog):
    """Checks mass= (g = GM / r^2) gives no constant-gravity warning."""
    log.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        tic._read(tic._table(), gravity=None, mass=4e26)
    assert 'constant gravity' not in _messages(caplog)


# ------------------------------------------------------- AT-C1: floor
def test_extend_top_floors_cold_columns():
    """Checks a column whose extension would underflow P stays valid."""
    atm = analytic_3d.atmosphere(4, 8, 20)
    atm.pressure = atm.pressure * 1e-280  # tops near 1e-290 Pa
    ext = atm.extend_top(40.0)  # validate() inside: P > 0, increasing
    assert np.all(ext.pressure > 0)
    assert np.all(np.diff(ext.pressure, axis=-1) > 0)


# ------------------------------------------ AT-C3 / AT-C4: grid coverage
def test_latitude_band_warns(caplog):
    """Checks a grid within 40 deg of the equator is flagged."""
    log.reset_once()
    atm = analytic_3d.atmosphere(4, 8, 10)
    atm.lat = np.array([-35.0, -12.0, 12.0, 35.0])
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm.validate(check_substellar_point=False)
    assert 'stretch the outermost rows to the poles' in _messages(caplog)


def test_radian_longitudes_get_a_radians_hint(caplog):
    """Checks longitudes in radians get the radians hint, not 'gap'."""
    log.reset_once()
    atm = analytic_3d.atmosphere(4, 8, 10)
    atm.lon = np.radians(atm.lon)
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm.validate(check_substellar_point=False)
    text = _messages(caplog)
    assert 'in radians' in text and 'gap' not in text


# ------------------------------------------------- AT-C6: empty clouds
def test_gray_deck_in_pa_warns(caplog):
    """Checks gray_deck(1e3) (Pa given as bar) warns at once."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        clouds.gray_deck(1e3)
    assert 'is it in Pa' in _messages(caplog)


def test_empty_cloud_warns(caplog):
    """Checks a cloud with no cloudy cell on the atmosphere warns."""
    log.reset_once()
    atm = analytic_3d.atmosphere(4, 8, 10)
    deck = clouds.gray_deck(1e6)
    with caplog.at_level(logging.WARNING, logger='striker'):
        f = deck.field_on(atm.temperature, atm.pressure)
    assert not f.any()
    assert 'no cloudy cell' in _messages(caplog)


def test_reversed_haze_bounds_raise():
    """Checks p_min_bar >= p_max_bar is an error, not an empty haze."""
    with pytest.raises(ValueError, match='must be below'):
        clouds.power_law_haze(1e-31, p_min_bar=1.0, p_max_bar=1e-4)


# ------------------------------------------ AT-C10 / AT-C13: rebuilds
def test_rebuild_keeps_callable_clouds_and_copies_axes():
    """Checks gray_deck / haze survive a rebuild; lat / lon not shared."""
    atm = analytic_3d.atmosphere(4, 8, 20)
    atm.meta = dict(atm.meta,
                    gas_constant=analytic_3d.R_GAS,
                    gravity=analytic_3d.GRAVITY)
    deck = clouds.gray_deck(0.1)
    haze = clouds.power_law_haze(1e-31)
    atm.clouds = [deck, haze]
    hot = atm.with_temperature(lambda t: t + 100.0)
    assert hot.clouds == [deck, haze]
    assert not np.shares_memory(hot.lat, atm.lat)
    assert not np.shares_memory(hot.lon, atm.lon)
    ext = atm.extend_top(2.0)
    assert not np.shares_memory(ext.lat, atm.lat)


def test_rebuild_rejects_zero_levels():
    """Checks n_levels=0 is an error, not the default."""
    atm = analytic_3d.atmosphere(4, 8, 20)
    with pytest.raises(ValueError, match='n_levels'):
        gcm.rebuild_hydrostatic(atm, atm.temperature, n_levels=0)


def test_rebuild_drops_stale_meta():
    """Checks extend_top's level count and surface_gravity are dropped."""
    atm = analytic_3d.atmosphere(4, 8, 20)
    atm.meta = dict(atm.meta,
                    gas_constant=analytic_3d.R_GAS,
                    gravity=analytic_3d.GRAVITY,
                    surface_gravity=99.0)
    ext = atm.extend_top(2.0)
    hot = ext.with_temperature(lambda t: t + 100.0)
    assert 'n_levels' not in hot.meta['extend_top']
    assert hot.meta['extend_top']['kind'] == 'isothermal'
    assert 'surface_gravity' not in hot.meta
