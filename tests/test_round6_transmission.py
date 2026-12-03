"""Round-6 transmission checks: clamped lookups, limbs, limb maps, memory."""
import dataclasses
import logging

import jax.numpy as jnp
import numpy as np
import pytest

import conftest
from striker import results
from striker import spectra
from striker.atmosphere import clouds
from striker.opacity import lookup
from striker.rt import fast_transit


def test_lookup_clamps_outside_the_table(low):
    """Checks a lookup beyond the table's T, P or wavelength takes the edge.

    The C code extrapolated linearly (up to +40 dex at 10000 K).
    """
    args = (low.temperatures, low.pressures_log10, low.lambdas, low.log10_kappa)
    p = 1e3
    wl = low.lambdas[5]
    edge_hot = lookup.lookup_kappa(*args, low.temperatures[-1], p, wl)
    edge_cold = lookup.lookup_kappa(*args, low.temperatures[0], p, wl)
    for t in (5000.0, 2e4):
        assert float(lookup.lookup_kappa(*args, t, p, wl)) == float(edge_hot)
    assert float(lookup.lookup_kappa(*args, 1.0, p, wl)) == float(edge_cold)
    p_edge = lookup.lookup_kappa(*args, 1000.0, low.pressures[0], wl)
    assert float(lookup.lookup_kappa(*args, 1000.0, 1e-30,
                                     wl)) == pytest.approx(float(p_edge),
                                                           rel=1e-12)
    # The fast backend's provider too.
    tab = fast_transit.TableOpacity(low.log10_kappa,
                                    low.temperatures,
                                    low.pressures_log10,
                                    dtype=np.float64)
    arrs = tab.pad(0, low.lambdas.size)
    tav = jnp.array([[low.temperatures[-1], 1e4, 3e4]])
    ln_k = np.asarray(tab(tav, jnp.full(tav.shape, p), 0, 4, arrs=arrs))
    np.testing.assert_array_equal(ln_k[0, 1], ln_k[0, 0])
    np.testing.assert_array_equal(ln_k[0, 2], ln_k[0, 0])


@pytest.mark.parametrize('kw', [
    dict(dtype=np.float64),
    dict(dtype=np.float64, phase=[-5.0, 0.0, 5.0]),
    dict(backend='raystrike'),
    dict(dtype=np.float64, clouds=clouds.gray_deck(1e-2)),
])
def test_limb_depths_average_to_the_depth(atm, low, kw):
    """Checks depth = (evening + morning) / 2, and each is a real depth."""
    s = spectra.transmission(atm, low, conftest.R_STAR, verbose=False, **kw)
    e, m = s.depth_evening_ppm, s.depth_morning_ppm
    assert e.shape == m.shape == s.depth_ppm.shape
    np.testing.assert_allclose((e + m) / 2, s.depth_ppm, rtol=1e-12)
    # Different limbs, not a copy.
    assert np.abs(e - m).max() > 1.0


def test_limb_depths_round_trip(atm, low, tmp_path):
    """Checks the limb depths are saved and loaded."""
    s = spectra.transmission(atm, low, conftest.R_STAR, verbose=False)
    back = results.load(s.save(tmp_path / 's.h5'))
    np.testing.assert_array_equal(back.depth_evening_ppm, s.depth_evening_ppm)
    np.testing.assert_array_equal(back.depth_morning_ppm, s.depth_morning_ppm)


def test_limb_map_reproduces_the_depth(atm, low):
    """Checks LimbMap.depth_ppm() is the model's depth, deck included."""
    deck = [clouds.gray_deck(1e-2)]
    m = spectra.TransmissionModel(atm,
                                  low,
                                  conftest.R_STAR,
                                  phase=[-5.0, 5.0],
                                  dtype=np.float64)
    for cl in (None, deck):
        lm = m.limb_map(atm, clouds=cl)
        nq, nlimb, nlat, nt, nw = lm.transmittance.shape
        assert (nq, nlimb, nlat, nw) == (2, 2, atm.lat.size, low.lambdas.size)
        assert lm.radius_m.shape == (nt,) and lm.area_m2.shape == (nlat, nt)
        np.testing.assert_allclose(lm.depth_ppm(),
                                   m(atm, clouds=cl).depth_ppm,
                                   rtol=1e-12)
    # The morning (west) limb leads at ingress: position angle = latitude.
    np.testing.assert_allclose(lm.position_angle_rad[1], np.radians(atm.lat))


def test_raystrike_doppler_without_velocities_runs(atm, high):
    """Checks raystrike with doppler on but no wind or rotation term."""
    s = spectra.transmission(atm,
                             high,
                             conftest.R_STAR,
                             backend='raystrike',
                             doppler=True,
                             wind=False,
                             rotation=False,
                             verbose=False)
    assert np.all(np.isfinite(s.depth_ppm))


def test_unresolved_shear_warns(atm, high, caplog):
    """Checks winds reversing every level warn; the GCM's own don't."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        spectra.transmission(atm,
                             high,
                             conftest.R_STAR,
                             doppler=True,
                             verbose=False)
        assert 'jumps by more than' not in caplog.text
        u = np.array(atm.vel_ew)
        u[..., 1::2] *= -1
        spectra.transmission(dataclasses.replace(atm, vel_ew=u),
                             high,
                             conftest.R_STAR,
                             doppler=True,
                             vmax=12e3,
                             verbose=False)
    assert 'jumps by more than' in caplog.text


def test_cold_columns_stay_finite_in_float32(atm, low):
    """Checks pressures below float32's range (1e-43 Pa) don't break it."""
    P = np.array(atm.pressure, float)
    P[..., :3] = np.array([3e-43, 1e-40, 1e-37])
    cold = dataclasses.replace(atm, pressure=P)
    d = spectra.transmission(cold,
                             low,
                             conftest.R_STAR,
                             check_opacity_range=False,
                             verbose=False).depth_ppm
    assert np.all(np.isfinite(d))


def test_memory_budget_counts_construction(atm, low):
    """Checks a budget too small to build the crossing layout raises."""
    with pytest.raises(ValueError, match='the crossing layout needs'):
        spectra.TransmissionModel(atm, low, conftest.R_STAR, max_memory_gb=0.1)
