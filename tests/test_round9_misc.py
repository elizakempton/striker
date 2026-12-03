"""Round-9 checks: the ray geometry helpers against hand-built 3D geometry
(independent of fast_transit), lon_step resampling of cloud fields, and
kappa_blend validation.
"""
import logging

import numpy as np
import pytest

import analytic_emission as ae
from striker import spectra
from striker.atmosphere import clouds as clouds_lib
from striker.rt import fast_transit
from striker.rt import transmission as transmission_lib
from striker.utils import log as log_lib


# ---------------------------------------------------------------- geometry
def _observer(phase):
    """Unit vector toward the observer in the planet frame (x toward lon 0,
    y toward lon 90, z the north pole): the observer sits over longitude
    180 - phase (the night side faces us at mid-transit)."""
    a = np.radians(180.0 - phase)
    return np.array([np.cos(a), np.sin(a), 0.0])


def _unit(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                     np.sin(la)])


@pytest.mark.parametrize('phase', [0.0, 30.0, 90.0, 200.0, 359.9, -45.0])
def test_limb_centers_are_perpendicular_to_the_line_of_sight(phase):
    """Both limb centres lie on the equator 90 deg from the sub-observer
    longitude (180 - phase): east (evening) at -90 from it, west at +90."""
    east, west = fast_transit.limb_centers(phase)
    o = _observer(phase)
    sub = 180.0 - phase
    for lon, want in ((east, sub - 90.0), (west, sub + 90.0)):
        assert 0.0 <= lon < 360.0
        assert abs(np.dot(_unit(0.0, lon), o)) < 1e-12
        diff = (lon - want + 180.0) % 360.0 - 180.0
        assert abs(diff) < 1e-9


def _hand_crossing(b, r, lat, phase=0.0):
    """Where the ray tangent at radius b, latitude lat (on the east limb)
    crosses radius r on the observer's side: (latitude, longitude offset
    from the limb centre) [deg], by walking along the ray in 3D."""
    east, _ = fast_transit.limb_centers(phase)
    p0 = b * _unit(lat, east)
    o = _observer(phase)
    assert abs(np.dot(p0, o)) < 1e-6 * b
    s = np.sqrt(r**2 - b**2)
    p = p0 + s * o
    assert np.isclose(np.linalg.norm(p), r, rtol=1e-12)
    lat_c = np.degrees(np.arcsin(p[2] / r))
    lon_c = np.degrees(np.arctan2(p[1], p[0]))
    dlon = (lon_c - east + 180.0) % 360.0 - 180.0
    return lat_c, abs(dlon)


def test_crossing_latitude_and_angle_match_3d_rays():
    r_planet = 7.0e7
    b = r_planet + np.array([0.0, 1e5, 2e6, 5e6])
    r = r_planet + np.array([0.0, 1e5, 2e6, 5e6, 8e6])
    lat = np.array([-80.0, -37.5, 0.0, 12.0, 67.5])
    got_lat = np.asarray(fast_transit.crossing_latitude(b, r, lat))
    # pylint: disable-next=protected-access
    got_phi = np.asarray(fast_transit._crossing_angle(b, r, lat))
    checked = 0
    for phase in (0.0, 37.0):
        for li, la in enumerate(lat):
            for j, bj in enumerate(b):
                for k, rk in enumerate(r):
                    if rk < bj:
                        continue
                    want_lat, want_phi = _hand_crossing(bj, rk, la, phase)
                    assert got_lat[li, j, k] == pytest.approx(want_lat,
                                                              abs=1e-9)
                    # (arccos near 1: ~1e-5 deg of rounding at r = b.)
                    assert got_phi[li, j, k] == pytest.approx(want_phi,
                                                              abs=2e-5)
                    checked += 1
    assert checked > 50


def _hand_bracket(lon, t):
    """The bracketing columns of t on the periodic grid lon, by trying
    every column pair and every 360-degree copy of t."""
    n = len(lon)
    for m in range(n):
        lo = lon[m]
        hi = lon[m + 1] if m + 1 < n else lon[0] + 360.0
        for shift in (-720.0, -360.0, 0.0, 360.0, 720.0):
            x = t + shift
            if lo <= x < hi:
                return m, (m + 1) % n, (x - lo) / (hi - lo)
    raise AssertionError('no bracket')


@pytest.mark.parametrize('lon', [
    np.arange(0.0, 360.0, 15.0) + 7.5,
    np.linspace(-178.6, 178.6, 24),
    np.array([0.0, 10.0, 40.0, 100.0, 200.0, 300.0]),
    np.array([-90.0, 90.0]),
])
def test_lon_bracket_matches_a_hand_search(lon):
    targets = np.array([0.0, 7.5, 89.9, 90.0, 179.0, 180.0, 181.0, 269.99,
                        359.999, -0.5, -179.0, 400.0, 725.0])
    m, mn, f = fast_transit.lon_bracket(lon, targets)
    for i, t in enumerate(targets):
        hm, hmn, hf = _hand_bracket(lon, t)
        assert (m[i], mn[i]) == (hm, hmn)
        assert f[i] == pytest.approx(hf, abs=1e-12)


# ---------------------------------------------------------- lon_step clouds
def _iso(lat, lon, z):
    del lat, lon
    return 1000.0 + 0.0 * z


@pytest.fixture(scope='module')
def blob_setup():
    atm = ae.atmosphere(8, 24, 20, _iso, 1.2e7)
    opac = ae.opacity_table(1e-36, np.array([2e-6, 3e-6]))
    return atm, opac


def _blob(atm, lon_index, k=8):
    field = np.zeros(np.shape(atm.temperature))
    field[3, lon_index, k] = 1e-9
    return clouds_lib.Cloud(field, name='blob')


def _depth(atm, opac, cloud, **kw):
    return spectra.transmission(atm,
                                opac,
                                ae.R_STAR,
                                verbose=False,
                                dtype=np.float64,
                                clouds=cloud,
                                **kw).depth_ppm


def test_lon_step_splits_array_clouds_without_bias(blob_setup):
    """A one-column cloud blob near the east limb gives the same depth on
    either side of the limb centre with lon_step (columns half-way between
    GCM columns take half of each), and about the native depth.

    At phase 7.5 the east limb centre is lon 82.5, half-way between the GCM
    columns 75 and 90 and on a lon_step=5 column: the old nearest-column map
    (ties to the lower column) gave that column to 75 only, so the two
    blobs differed (red-team NC-4).
    """
    atm, opac = blob_setup
    lon = np.asarray(atm.lon)
    lo, hi = int(np.searchsorted(lon, 75.0)), int(np.searchsorted(lon, 90.0))
    assert lon[lo] == 75.0 and lon[hi] == 90.0
    kw = dict(phase=7.5)
    clear = _depth(atm, opac, None, lon_step=5.0, **kw)
    d_lo = _depth(atm, opac, _blob(atm, lo), lon_step=5.0, **kw) - clear
    d_hi = _depth(atm, opac, _blob(atm, hi), lon_step=5.0, **kw) - clear
    assert np.all(d_lo > 0) and np.all(d_hi > 0)
    np.testing.assert_allclose(d_lo, d_hi, rtol=1e-3)
    clear = _depth(atm, opac, None, **kw)
    native = _depth(atm, opac, _blob(atm, lo), **kw) - clear
    np.testing.assert_allclose(d_lo, native, rtol=0.25)


def test_lon_step_coarser_than_the_grid_warns(blob_setup, caplog):
    atm, opac = blob_setup
    log_lib.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        _depth(atm, opac, None, lon_step=30.0)
    assert 'coarser than the GCM grid' in caplog.text


def test_lon_step_columns_keep_the_gcm_longitude_range(blob_setup):
    atm, opac = blob_setup
    model = transmission_lib.TransmissionModel(atm,
                                               opac,
                                               ae.R_STAR,
                                               lon_step=5.0)
    lon0 = float(np.asarray(atm.lon)[0])
    assert np.all(np.diff(model.lon) > 0)
    assert model.lon[0] >= lon0 and model.lon[-1] < lon0 + 360.0
    contrib = model.contribution(atm, by='lon')
    np.testing.assert_allclose(contrib.coordinate, model.lon)


# ----------------------------------------------------------- kappa_blend
@pytest.mark.parametrize('blend', ['bogus', 3, 'LOG'])
def test_kappa_blend_is_validated(blob_setup, blend):
    atm, opac = blob_setup
    with pytest.raises(ValueError, match='kappa_blend'):
        spectra.transmission(atm, opac, ae.R_STAR, kappa_blend=blend,
                             verbose=False)
    with pytest.raises(ValueError, match='kappa_blend'):
        spectra.transmission(atm, opac, ae.R_STAR, kappa_blend=blend,
                             backend='raystrike', verbose=False)
    with pytest.raises(ValueError, match='kappa_blend'):
        transmission_lib.TransmissionModel(atm, opac, ae.R_STAR,
                                           kappa_blend=blend)


def test_kappa_blend_with_raystrike_warns(blob_setup, caplog):
    atm, opac = blob_setup
    log_lib.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        spec = spectra.transmission(atm, opac, ae.R_STAR, kappa_blend='log',
                                    backend='raystrike', verbose=False)
    assert 'ignored by backend' in caplog.text
    assert spec.meta.get('kappa_blend') is None


def test_transmission_model_checks_convention(blob_setup):
    atm, opac = blob_setup
    with pytest.raises(ValueError, match='convention'):
        transmission_lib.TransmissionModel(atm, opac, ae.R_STAR,
                                           convention='C')
