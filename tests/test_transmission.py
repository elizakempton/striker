"""Tests for the transmission spectrum."""
import dataclasses
import logging

import numpy as np
import pytest

import analytic_3d
import conftest
from striker.atmosphere import clouds
from striker.rt import fast_transit as ft
from striker.rt import raystrike
from striker import spectra


def test_model_matches_one_off_call(atm, low):
    """Checks TransmissionModel matches a one-off spectra.transmission call."""
    a = spectra.transmission(atm, low, conftest.R_STAR, verbose=False).depth_ppm
    b = spectra.TransmissionModel(atm, low, conftest.R_STAR)(atm).depth_ppm
    assert np.array_equal(a, b)


def test_fast_matches_raystrike(atm, low):
    """Checks the fast and raystrike backends agree to well under a ppm.

    The two backends trace the same rays, so with the same (linear) shells
    they should agree closely. latitude_drift=False here and below: the
    raystrike backend reads each ray's tangent latitude row along its whole
    path, as the C code does.
    """
    f = spectra.transmission(atm,
                             low,
                             conftest.R_STAR,
                             dtype=np.float64,
                             latitude_drift=False,
                             verbose=False).depth_ppm
    r = spectra.transmission(atm,
                             low,
                             conftest.R_STAR,
                             backend='raystrike',
                             verbose=False).depth_ppm
    assert abs(np.mean(f - r)) < 0.5 and np.std(f - r) < 0.5


def test_latitude_contributions_add_up_without_drift(atm, low):
    """Checks the per-latitude contributions sum to the whole signal.

    Without the latitude drift every ray reads only its own row, so removing
    all opacity in one row removes exactly that row's absorption and the
    rows sum to the atmosphere's whole signal (baseline minus the opaque
    core).
    """
    m = spectra.TransmissionModel(atm,
                                  low,
                                  conftest.R_STAR,
                                  dtype=np.float64,
                                  latitude_drift=False)
    c = m.contribution(atm, by='lat')
    assert np.abs(c.delta.sum(0) -
                  (c.baseline - 1e6 * m.model.core)).max() < 1e-6


def test_latitude_contributions_with_drift(atm, low):
    """Checks the per-latitude contributions with the latitude drift.

    Rays now cross several rows, so the rows overlap like levels do: each
    delta is >= 0 and together they cannot exceed the whole signal
    (1 - exp(-tau) is concave in tau). The polar rows' share drops: rays
    tangent there pass mostly through lower latitudes.
    """
    m = spectra.TransmissionModel(atm, low, conftest.R_STAR, dtype=np.float64)
    c = m.contribution(atm, by='lat')
    signal = c.baseline - 1e6 * m.model.core
    assert np.all(c.delta > -1e-6)
    assert np.all(c.delta.sum(0) <= signal + 1e-6)
    share = c.delta.mean(1) / c.delta.mean(1).sum()
    nl = share.size
    assert share[[0, -1]].mean() < share[[nl // 2 - 1, nl // 2]].mean()


def test_one_bin_binned_cloud_matches_cloud(atm, low):
    """Checks a one-bin BinnedCloud matches the same field as a Cloud.

    (A thin field: a gray_deck optically thick within a level would be
    made a hard surface instead.)
    """
    f = clouds.gray_deck(1e-2, kappa=1e-7).field_on(atm.temperature,
                                                    atm.pressure)
    deck = clouds.Cloud(f, name='slab')
    w = low.wavelength_um
    binned = clouds.BinnedCloud(f, np.zeros(f.shape, int), np.ones((1, 2)),
                                np.zeros((1, 2)), np.zeros((1, 2)),
                                np.array([w.min() - 1, w.max() + 1]))
    a = spectra.transmission(atm,
                             low,
                             conftest.R_STAR,
                             clouds=deck,
                             dtype=np.float64,
                             verbose=False).depth_ppm
    b = spectra.transmission(atm,
                             low,
                             conftest.R_STAR,
                             clouds=binned,
                             dtype=np.float64,
                             verbose=False).depth_ppm
    assert np.abs(a - b).max() < 1e-9


def test_condensate_clouds_raise_the_depth(cloudy_atm, low):
    """Checks condensate clouds never lower the depth and raise it overall."""
    # (clouds=None would use the atmosphere's own: [] turns them off.)
    clear = spectra.transmission(cloudy_atm,
                                 low,
                                 conftest.R_STAR,
                                 clouds=[],
                                 verbose=False).depth_ppm
    cloudy = spectra.transmission(cloudy_atm,
                                  low,
                                  conftest.R_STAR,
                                  clouds=cloudy_atm.clouds,
                                  verbose=False).depth_ppm
    assert np.all(cloudy >= clear - 1e-3) and np.mean(cloudy - clear) > 10


def test_doppler_runs(atm, high):
    """Checks Doppler transmission runs, is finite and sees fast winds."""
    d = spectra.transmission(atm,
                             high,
                             conftest.R_STAR,
                             doppler=True,
                             verbose=False)
    assert np.all(np.isfinite(d.depth_ppm)) and d.meta['v_los_max'] > 1000


def _minus180(atmosphere):
    """Returns the atmosphere on a -180-based longitude grid."""
    lon = np.where(atmosphere.lon >= 180, atmosphere.lon - 360, atmosphere.lon)
    order = np.argsort(lon)
    fields = {
        k: getattr(atmosphere, k)[:, order]
        for k in ('pressure', 'temperature', 'vel_ew', 'vel_ns')
    }
    return dataclasses.replace(atmosphere, lon=lon[order], **fields)


def test_fast_matches_raystrike_shifted_grid(atm, low):
    """Checks fast vs raystrike on a -180-based grid away from phase 0.

    Measured: 0.05 ppm max at phase 15 (line rms ~450 ppm).
    """
    shifted = _minus180(atm)
    kw = dict(phase=15.0, verbose=False)
    f = spectra.transmission(shifted,
                             low,
                             conftest.R_STAR,
                             dtype=np.float64,
                             latitude_drift=False,
                             convention='c',
                             **kw).depth_ppm
    r = spectra.transmission(shifted,
                             low,
                             conftest.R_STAR,
                             backend='raystrike',
                             **kw).depth_ppm
    assert np.abs(f - r).max() < 0.2


def test_fast_matches_raystrike_doppler(atm, high):
    """Checks fast vs raystrike with Doppler, -180 grid, phase 15.

    Both backends shift each lookup by the local line-of-sight velocity
    (convention='c' in both, rotation at the level altitudes). Both drop
    the pixels within the largest shift of the window's edges (each from
    its own speed bound), so they are compared where both have pixels.
    Measured: 0.14 ppm max, residual rms 7.5e-4 of the line rms.
    """
    shifted = _minus180(atm)
    kw = dict(phase=15.0, doppler=True, verbose=False)
    f = spectra.transmission(shifted,
                             high,
                             conftest.R_STAR,
                             dtype=np.float64,
                             latitude_drift=False,
                             convention='c',
                             **kw)
    rs = spectra.transmission(shifted,
                              high,
                              conftest.R_STAR,
                              backend='raystrike',
                              **kw)
    for s in (f, rs):
        lo, hi = s.meta['doppler_edge_pixels_trimmed']
        assert lo > 0 and hi > 0
        assert s.wavelength_um.size == high.lambdas.size - lo - hi
    common = np.isin(rs.wavelength_um, f.wavelength_um)
    r = rs.depth_ppm[common]
    d = f.depth_ppm[np.isin(f.wavelength_um, rs.wavelength_um)] - r
    assert d.size > 20
    assert np.abs(d).max() < 0.5
    assert d.std() < 2e-3 * r.std()


def test_model_rejects_a_different_grid(atm, low):
    """Checks TransmissionModel refuses a same-shape atmosphere elsewhere."""
    m = spectra.TransmissionModel(atm, low, conftest.R_STAR)
    moved = dataclasses.replace(atm, z=atm.z * 1.01)
    with pytest.raises(ValueError, match='z grid differs'):
        m(moved)


def test_descending_latitude_raises(atm, low):
    """Checks a north-to-south latitude grid is refused, not mis-weighted."""
    flipped = dataclasses.replace(atm,
                                  lat=atm.lat[::-1],
                                  **{
                                      k: getattr(atm, k)[::-1]
                                      for k in ('pressure', 'temperature',
                                                'vel_ew', 'vel_ns')
                                  })
    for backend in ('fast', 'raystrike'):
        with pytest.raises(ValueError, match='strictly ascending'):
            spectra.transmission(flipped,
                                 low,
                                 conftest.R_STAR,
                                 backend=backend,
                                 verbose=False)


def test_raystrike_needs_rotation_period(atm, high):
    """Checks raystrike's Doppler rotation term refuses a missing period."""
    with pytest.raises(ValueError, match='p_rot'):
        raystrike.build_raystrike_tau(atm.pressure,
                                      atm.temperature,
                                      atm.vel_ew,
                                      atm.vel_ns,
                                      atm.lat,
                                      atm.lon,
                                      atm.meta['r_bottom'],
                                      ft.ds_from_alt(atm.z),
                                      high.lambdas,
                                      high,
                                      high.log10_kappa,
                                      90.0,
                                      270.0,
                                      doppler=True)


@pytest.mark.parametrize('doppler', [False, True])
def test_raystrike_batches_are_exact(atm, low, high, doppler):
    """Checks raystrike's wavelength batches don't change the result."""
    table = high if doppler else low
    args = (atm.pressure, atm.temperature, atm.vel_ew, atm.vel_ns, atm.lat,
            atm.lon, atm.meta['r_bottom'], ft.ds_from_alt(atm.z), table.lambdas,
            table, table.log10_kappa, 75.0, 255.0)
    kw = dict(p_rot=2 * np.pi / atm.meta['omega'] / 86400,
              doppler=doppler,
              shell='linear')
    whole = raystrike.build_raystrike_tau(*args, **kw)
    # About 30 wavelengths per batch (a ragged last one).
    ntemp, npres, _ = table.log10_kappa.shape
    nlat, _, ntau = atm.shape
    # pylint: disable-next=protected-access
    per_wl = raystrike._bytes_per_wavelength(ntemp, npres, nlat, ntau,
                                             64 if doppler else 0, doppler)
    batched = raystrike.build_raystrike_tau(*args,
                                            **kw,
                                            max_memory_gb=30 * per_wl / 1e9)
    for a, b in zip(whole, batched):
        assert np.array_equal(a, b)


def _transit3d(atm, table, **kw):
    """A Transit3D on the tutorial grid."""
    return ft.Transit3D(
        atm.lat, atm.lon, atm.z, atm.meta['r_bottom'], conftest.R_STAR, [0.0],
        table.wavelength_um,
        ft.TableOpacity(table.log10_kappa, table.temperatures,
                        table.pressures_log10), **kw)


def test_transit3d_guards(atm, high, caplog):
    """Checks Transit3D's guards on the rotation period, vmax and memory."""
    p_rot = 2 * np.pi / atm.meta['omega'] / 86400
    with pytest.raises(ValueError, match='p_rot'):
        _transit3d(atm, high, doppler=True)
    with pytest.raises(ValueError, match='p_rot_days'):
        ft.los_velocity(0.0, 0.0, 90.0, 0.0, 0.0, 7e7, None, 0.0)
    with pytest.raises(ValueError, match='crossing layout'):
        _transit3d(atm, high, max_memory_gb=1e-4)
    m = _transit3d(atm, high, doppler=True, p_rot=p_rot, vmax=100.0)
    with pytest.raises(ValueError, match='vmax'):
        m.depth(atm.temperature, atm.pressure, atm.vel_ew, atm.vel_ns)
    # A budget that leaves fewer wavelengths per batch than the padding.
    m = _transit3d(atm, high, doppler=True, p_rot=p_rot)
    # The batch budget is what's left after the crossing layout and the
    # padded table: leave room for ~10 wavelengths (and at least what
    # building the layout needs).
    per_wl = ft.batch_bytes_per_wavelength(m.nlat, m.npair, m.n_rows,
                                           m.width, 1, True, 4)
    # pylint: disable-next=protected-access
    fixed = ft._FIXED_GB + m.xing_gb + m.table_gb
    budget = max(fixed + 10 * per_wl / 1e9, m.build_gb)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        _transit3d(atm, high, doppler=True, p_rot=p_rot, max_memory_gb=budget)
    assert 'padding pixels' in caplog.text


def test_doppler_edges_are_trimmed(atm, high):
    """Checks Doppler spectra drop the pixels whose shifts leave the table.

    A sub-window must then agree with the full table at the same
    wavelengths (its outer pixels used to be wrong by up to ~140 ppm).
    """
    # Shifts of up to 3 km/s are allowed for (~10 pixels at R = 1e6; the
    # gas itself is still, so only the trimming is tested here).
    kw = dict(doppler=True,
              wind=False,
              rotation=False,
              dtype=np.float64,
              verbose=False,
              vmax=3e3)
    full = spectra.transmission(atm, high, conftest.R_STAR, **kw)
    sub = high.subset(wl_range_um=(high.wavelength_um[15],
                                   high.wavelength_um[-15]))
    part = spectra.transmission(atm, sub, conftest.R_STAR, **kw)
    lo, hi = part.meta['doppler_edge_pixels_trimmed']
    n = int(np.ceil(3e3 / 2.998e8 / np.log(high.lambdas[1] / high.lambdas[0])))
    assert abs(lo - n) <= 1 and abs(hi - n) <= 1
    i = np.searchsorted(full.wavelength_um, part.wavelength_um)
    np.testing.assert_allclose(part.depth_ppm, full.depth_ppm[i], atol=1e-6)


def test_traced_doppler_beyond_vmax_is_nan(atm, high):
    """Checks depth_ppm returns NaN, not clipped shifts, beyond vmax."""
    m = spectra.TransmissionModel(atm,
                                  high,
                                  conftest.R_STAR,
                                  doppler=True,
                                  rotation=False)
    T, P = np.asarray(atm.temperature), np.asarray(atm.pressure)
    u, v = np.asarray(atm.vel_ew), np.asarray(atm.vel_ns)
    assert np.all(np.isfinite(np.asarray(m.depth_ppm(T, P, u, v))))
    assert np.all(np.isnan(np.asarray(m.depth_ppm(T, P, 5 * u, v))))


def test_fast_backend_follows_ray_latitude():
    """Checks the fast backend against a brute-force 3D ray tracer.

    A hot equator and hot poles (+-300 K) give depths 9.2 ppm apart in the
    reference. Reading each ray's tangent latitude row along its whole path
    (latitude_drift=False, as raystrike and the C code do) gives them the
    same depth; following the ray's latitude splits them correctly. Both
    sit ~1.4 ppm above the reference: the 120-level spacing error
    (second order; 0.35 ppm at 240 levels).
    """
    opac = analytic_3d.opacity_table()
    depth = {}
    for lat_dt in (300.0, -300.0):
        atm = analytic_3d.atmosphere(32, 64, 120, lat_dt=lat_dt)
        for drift in (True, False):
            depth[lat_dt, drift] = float(
                np.asarray(
                    spectra.transmission(atm,
                                         opac,
                                         analytic_3d.R_STAR,
                                         dtype=np.float64,
                                         latitude_drift=drift,
                                         verbose=False).depth_ppm)[0])
        truth = analytic_3d.depth_ppm(lat_dt=lat_dt)
        assert 0.5 < depth[lat_dt, True] - truth < 2.5
    assert depth[300.0, False] == depth[-300.0, False]
    split = depth[300.0, True] - depth[-300.0, True]
    truth_split = analytic_3d.depth_ppm(lat_dt=300.0) - analytic_3d.depth_ppm(
        lat_dt=-300.0)
    assert abs(split - truth_split) < 0.6


def _transparent_table():
    """analytic_3d's table with the gas made transparent (deck only)."""
    t = analytic_3d.opacity_table()
    return dataclasses.replace(t, log10_kappa=t.log10_kappa - 15.0)


@pytest.mark.parametrize('drift', [True, False])
def test_opaque_deck_matches_exact_silhouette(drift):
    """Checks an opaque deck is a hard surface, not smeared extinction.

    Day-night atmosphere (400 K, hot spot 30 deg east), deck top at 10 mbar,
    transparent gas: the exact depth is the deck's silhouette. Interpolating
    the 0 / opaque extinction between columns put the deck at the highest
    neighbouring column's top: +63 ppm here, growing with the number of
    levels. As a surface it is within ~1 ppm (0.88 measured).
    """
    kw = dict(dt=400.0, hot_lon=30.0)
    atm = analytic_3d.atmosphere(16, 32, 120, **kw)
    depth = spectra.transmission(atm,
                                 _transparent_table(),
                                 analytic_3d.R_STAR,
                                 clouds=clouds.gray_deck(1e-2),
                                 dtype=np.float64,
                                 latitude_drift=drift,
                                 check_opacity_range=False,
                                 verbose=False).depth_ppm
    exact = analytic_3d.deck_depth_ppm(1e3, **kw)
    assert np.abs(depth - exact).max() < 1.5


def test_opaque_deck_depth_is_continuous_in_its_height():
    """Checks a 1D deck's depth follows its top within a level (no steps)."""
    atm = analytic_3d.atmosphere(4, 8, 60)
    h = analytic_3d.R_GAS * 1000.0 / analytic_3d.GRAVITY
    for p_top in np.logspace(2.5, 3.5, 7):
        depth = spectra.transmission(atm,
                                     _transparent_table(),
                                     analytic_3d.R_STAR,
                                     clouds=clouds.gray_deck(p_top / 1e5),
                                     dtype=np.float64,
                                     check_opacity_range=False,
                                     verbose=False).depth_ppm
        r = analytic_3d.R0 + h * np.log(analytic_3d.P_BOTTOM / p_top)
        assert np.allclose(depth, 1e6 * (r / analytic_3d.R_STAR)**2, rtol=1e-9)


def test_lon_step_reevaluates_cloud_functions():
    """Checks lon_step evaluates a cloud function on the resampled columns.

    The same as resampling the atmosphere first and running it as is
    (before, the 0 / kappa field itself was interpolated between columns).
    """
    atm = analytic_3d.atmosphere(8, 16, 40, dt=400.0)
    deck = clouds.gray_deck(1e-2, kappa=1e-3)
    kw = dict(dtype=np.float64, check_opacity_range=False, verbose=False)
    a = spectra.transmission(atm,
                             analytic_3d.opacity_table(),
                             analytic_3d.R_STAR,
                             clouds=deck,
                             lon_step=5.0,
                             **kw).depth_ppm
    lon = ft.fine_lon(5.0)
    fine = dataclasses.replace(atm,
                               lon=lon,
                               temperature=np.asarray(
                                   ft.resample_lon(atm.temperature, atm.lon,
                                                   lon)),
                               pressure=np.asarray(
                                   ft.resample_lon(atm.pressure,
                                                   atm.lon,
                                                   lon,
                                                   log=True)),
                               vel_ew=np.zeros((8, lon.size, 40)),
                               vel_ns=np.zeros((8, lon.size, 40)))
    b = spectra.transmission(fine,
                             analytic_3d.opacity_table(),
                             analytic_3d.R_STAR,
                             clouds=deck,
                             **kw).depth_ppm
    np.testing.assert_allclose(a, b, rtol=1e-12)


def test_thick_top_warns(caplog):
    """Checks an atmosphere optically thick at its top warns."""
    atm = analytic_3d.atmosphere(4, 8, 40)
    thick = analytic_3d.opacity_table()
    thick = dataclasses.replace(thick, log10_kappa=thick.log10_kappa + 10.0)
    with caplog.at_level(logging.WARNING, logger='striker'):
        spectra.transmission(atm,
                             analytic_3d.opacity_table(),
                             analytic_3d.R_STAR,
                             check_opacity_range=False,
                             verbose=False)
        assert 'optically thick near its top' not in caplog.text
        spectra.transmission(atm,
                             thick,
                             analytic_3d.R_STAR,
                             check_opacity_range=False,
                             verbose=False)
    assert 'optically thick near its top' in caplog.text


def test_huge_cloud_extinction_float32_raises(atm, low):
    """Checks extinction that overflows float32 names the cause."""
    huge = clouds.Cloud(np.full(atm.temperature.shape, 1e39), name='huge')
    with pytest.raises(ValueError, match='overflows float32'):
        spectra.transmission(atm,
                             low,
                             conftest.R_STAR,
                             clouds=huge,
                             verbose=False)


def test_opaque_deck_with_doppler_phases_and_contributions(atm, low):
    """Checks the hard deck runs with several phases and contributions.

    The leave-one-out baseline equals the depth, and every delta is >= 0
    (the deck stays in place: it is a surface, not cells).
    """
    deck = clouds.gray_deck(1e-2)
    m = spectra.TransmissionModel(atm,
                                  low,
                                  conftest.R_STAR,
                                  phase=[-5.0, 0.0, 5.0],
                                  dtype=np.float64)
    d = m(atm, clouds=deck).depth_ppm
    clear = m(atm).depth_ppm
    assert np.all(d >= clear - 1e-9)
    c = m.contribution(atm, by='level', clouds=deck)
    np.testing.assert_allclose(c.baseline, d, rtol=1e-12)
    assert np.all(c.delta > -1e-6)


def test_thinner_opaque_deck_is_a_hard_surface():
    """Checks a deck opaque within a level is a surface, whatever its kappa.

    A gray deck with kappa well below OPAQUE_KAPPA, but optically thick
    across one level, used to be extinction (biased high by up to ~100 ppm,
    growing with the number of levels).
    """
    atm = analytic_3d.atmosphere(8, 16, 60, dt=300.0)
    opac = analytic_3d.opacity_table()
    depth = {
        kappa:
            spectra.transmission(atm,
                                 opac,
                                 analytic_3d.R_STAR,
                                 clouds=clouds.gray_deck(1e-2, kappa=kappa),
                                 dtype=np.float64,
                                 verbose=False).depth_ppm
        for kappa in (clouds.OPAQUE_KAPPA, 1e-2)
    }
    np.testing.assert_array_equal(depth[1e-2], depth[clouds.OPAQUE_KAPPA])


def test_raystrike_warns_about_a_thick_top(caplog):
    """Checks the raystrike backend also warns when the top is opaque."""
    atm = analytic_3d.atmosphere(4, 8, 40)
    thick = analytic_3d.opacity_table()
    thick = dataclasses.replace(thick, log10_kappa=thick.log10_kappa + 10.0)
    with caplog.at_level(logging.WARNING, logger='striker'):
        spectra.transmission(atm,
                             thick,
                             analytic_3d.R_STAR,
                             backend='raystrike',
                             check_opacity_range=False,
                             verbose=False)
    assert 'optically thick near its top' in caplog.text


def test_construction_memory_is_budgeted(atm, low):
    """Checks max_memory_gb covers the crossing layout and its build.

    (The former path matrix's entries used to be built, and held with it,
    before any check: ~2.7 GB peak at max_memory_gb=1.)
    """
    with pytest.raises(ValueError, match='crossing layout'):
        spectra.TransmissionModel(atm,
                                  low,
                                  conftest.R_STAR,
                                  phase=[-10.0, 0.0, 10.0],
                                  max_memory_gb=0.05)
