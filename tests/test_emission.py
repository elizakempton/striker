"""Tests for the emission spectrum and phase curve."""
import logging

import numpy as np
import pytest

import conftest
from striker.atmosphere import clouds
from striker.rt import emission
from striker import spectra


def test_pure_absorption_matches_full_solve(atm, low):
    """Checks the full solve matches the fast path without scattering.

    Without scattering the tridiagonal solves can't change the thermal
    intensity.
    """
    a = spectra.emission(atm,
                         low,
                         conftest.R_STAR,
                         conftest.T_STAR,
                         verbose=False).fp_fs_ppm
    b = spectra.emission(atm,
                         low,
                         conftest.R_STAR,
                         conftest.T_STAR,
                         full_solve=True,
                         verbose=False).fp_fs_ppm
    assert np.max(np.abs(a / b - 1)) < 1e-6


def test_block_and_point_kernels_agree(atm, low):
    """Checks the 'block' and 'point' kernels give the same numbers.

    The 'block' kernel handles the whole table and the 'point' kernel a
    subset of it.
    """
    st = emission.setup(atm, low, conftest.R_STAR, conftest.T_STAR)
    idx = np.arange(st.wl.size)
    assert emission.choose_kernel(
        st, idx) == 'block' and emission.choose_kernel(st, idx[::2]) == 'point'
    full = emission.solve(st, idx)[0]
    sub = emission.solve(st, idx[::2])[0]
    assert np.max(np.abs(full[::2] / sub - 1)) < 1e-6


def test_empty_cloud_matches_clear(atm, low, caplog):
    """Checks an all-zero cloud matches the clear full solve, with no light."""
    empty = clouds.Cloud(np.zeros(atm.shape), name='empty')
    a = spectra.emission(atm,
                         low,
                         conftest.R_STAR,
                         conftest.T_STAR,
                         orbital_distance=conftest.A_ORBIT,
                         clouds=empty,
                         verbose=False)
    with caplog.at_level(logging.WARNING, logger='striker'):
        b = spectra.emission(atm,
                             low,
                             conftest.R_STAR,
                             conftest.T_STAR,
                             orbital_distance=conftest.A_ORBIT,
                             full_solve=True,
                             verbose=False)
    assert 'reflected light is exactly 0' in caplog.text
    assert np.max(np.abs(a.fp_fs_ppm / b.fp_fs_ppm -
                         1)) < 1e-8 and np.all(a.reflected_flux == 0)


def test_spatial_albedo(atm, low):
    """Checks a deck's albedo_field.

    An albedo_field of ones changes nothing; an albedo_field of zero where
    the deck is makes it absorbing.
    """
    kw = dict(kappa=1e-3, albedo=0.9, asymmetry=0.3)
    deck = clouds.gray_deck(1e-2, **kw)
    ones = clouds.gray_deck(1e-2, **kw)
    ones.albedo_field = np.ones(atm.shape)
    dark = clouds.gray_deck(1e-2, kappa=1e-3, albedo=0.0)
    zero = clouds.gray_deck(1e-2, **kw)

    def zero_albedo(T, P):  # pylint: disable=unused-argument
        return np.zeros(np.shape(T))

    zero.albedo_field = zero_albedo

    def run(c):
        return spectra.emission(atm,
                                low,
                                conftest.R_STAR,
                                conftest.T_STAR,
                                orbital_distance=conftest.A_ORBIT,
                                clouds=c,
                                verbose=False)

    assert np.array_equal(run(deck).fp_fs_ppm, run(ones).fp_fs_ppm)
    assert np.max(np.abs(run(zero).fp_fs_ppm / run(dark).fp_fs_ppm - 1)) < 1e-12


def test_reflected_light_scales_with_incident_frac(atm, low):
    """Checks the reflected flux is proportional to incident_frac."""
    deck = clouds.gray_deck(1e-2, kappa=1e-2, albedo=0.99)
    r = [
        spectra.emission(atm,
                         low,
                         conftest.R_STAR,
                         conftest.T_STAR,
                         orbital_distance=conftest.A_ORBIT,
                         incident_frac=f,
                         clouds=deck,
                         verbose=False).reflected_flux for f in (0.3, 1.0)
    ]
    assert np.allclose(r[1] / r[0], 1 / 0.3, rtol=1e-9)


def test_shared_phase_curve_matches_per_phase(atm, low):
    """Checks phase_curve matches separate emission calls at each phase.

    The fluxes are identical; the emitting radii agree to float32 rounding
    (one transmission model for all phases sums the same optical depths in
    a different order).
    """
    phases = [0.0, 120.0, 240.0]
    pc = spectra.phase_curve(atm,
                             low,
                             conftest.R_STAR,
                             conftest.T_STAR,
                             phases=phases,
                             verbose=False)
    each = [
        spectra.emission(atm,
                         low,
                         conftest.R_STAR,
                         conftest.T_STAR,
                         phase=p,
                         verbose=False) for p in phases
    ]
    assert np.array_equal(pc.thermal_flux,
                          np.stack([e.thermal_flux for e in each]))
    np.testing.assert_allclose(pc.emitting_radius_m,
                               np.stack([e.emitting_radius_m for e in each]),
                               rtol=1e-6)
    np.testing.assert_allclose(pc.fp_fs_ppm,
                               np.stack([e.fp_fs_ppm for e in each]),
                               rtol=2e-6)


def test_doppler_emission_runs(atm, high):
    """Checks Doppler-shifted emission runs and gives finite values."""
    e = spectra.emission(atm,
                         high,
                         conftest.R_STAR,
                         conftest.T_STAR,
                         doppler=True,
                         verbose=False)
    assert np.all(np.isfinite(e.fp_fs_ppm))


def test_contribution_by_lat_and_lon_sums_to_the_baseline(atm, low):
    """Checks each lat / lon group's delta is its share of the disc's flux.

    The shares are non-negative and sum to the baseline minus the limb rays'
    emission (meta['limb_ppm']), which is not split into groups.
    """
    for by in ('lat', 'lon'):
        c = spectra.emission_contribution(atm,
                                          low,
                                          conftest.R_STAR,
                                          conftest.T_STAR,
                                          by=by,
                                          wavelength_stride=5,
                                          verbose=False)
        disc = c.baseline - np.asarray(c.meta['limb_ppm'])
        assert np.max(np.abs(c.delta.sum(axis=0) / disc - 1)) < 1e-10
        assert np.all(c.delta >= -1e-12 * c.baseline)


def test_contribution_by_level_is_bounded(atm, low):
    """Checks removing any level, the bottom one included, stays sensible.

    A transparent bottom layer used to blow the boundary seed up by ~1e7.
    """
    c = spectra.emission_contribution(atm,
                                      low,
                                      conftest.R_STAR,
                                      conftest.T_STAR,
                                      by='level',
                                      wavelength_stride=10,
                                      verbose=False)
    assert np.all(np.isfinite(c.delta))
    assert np.all(np.abs(c.delta) <= c.baseline)


def test_padding_does_not_change_results(atm, low):
    """Checks the fixed-size padding of the columns and wavelength chunks.

    The visible set has the same size at every phase, and a ragged last
    chunk (padded, then dropped) gives the same numbers as one chunk.
    """
    sizes = {
        emission.setup(atm, low, conftest.R_STAR, conftest.T_STAR,
                       phase=ph).vis.size for ph in (0.0, 15.0, 90.0, 33.3)
    }
    assert sizes == {emission.visible_size(atm.lon.size)}
    st = emission.setup(atm, low, conftest.R_STAR, conftest.T_STAR, phase=15.0)
    idx = np.arange(st.wl.size)[::2]
    one = emission.solve(st, idx, batch=idx.size)[0]
    ragged = emission.solve(st, idx, batch=idx.size // 3 + 1)[0]
    assert np.array_equal(one, ragged)


def test_bad_arguments_give_clear_errors(atm, low):
    """Checks the argument validation of emission / phase_curve."""
    args = (atm, low, conftest.R_STAR, conftest.T_STAR)
    with pytest.raises(TypeError, match='phases='):
        spectra.phase_curve(*args, phase=90.0, verbose=False)
    with pytest.raises(ValueError, match='single number'):
        spectra.emission(*args, phase=[0.0, 90.0], verbose=False)
    with pytest.raises(ValueError, match='wavelength_stride'):
        spectra.emission_contribution(*args, wavelength_stride=0)
    with pytest.raises(ValueError, match='wavelength_batch'):
        spectra.emission(*args, wavelength_batch=0, verbose=False)
    with pytest.raises(ValueError, match='batch'):
        spectra.emission(*args, batch=0, verbose=False)


def test_clear_atmosphere_with_a_star_warns(atm, low, caplog):
    """Checks the warning that a clear atmosphere reflects no light."""
    with caplog.at_level(logging.WARNING, logger='striker'):
        emission.setup(atm,
                       low,
                       conftest.R_STAR,
                       conftest.T_STAR,
                       orbital_distance=conftest.A_ORBIT)
    assert 'reflected light is exactly 0' in caplog.text
