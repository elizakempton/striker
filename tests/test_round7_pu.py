"""Round-7 red-team fixes in plotting, utils, results and the top-level API."""
import dataclasses
import importlib
import logging
import os
import pathlib
import subprocess
import sys

import matplotlib

matplotlib.use('Agg')

# pylint: disable=wrong-import-position
import h5py
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

import striker
from striker import plotting
from striker import results
from striker.atmosphere import gcm
from striker.utils import checks
from striker.utils import constants
from striker.utils import interp
from striker.utils import log
from striker.utils import spectral
# pylint: enable=wrong-import-position

_trapz = getattr(np, 'trapezoid', None) or np.trapz
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


def _atm(nlat=4, lat=None, winds=0.0, p_top_bar=1e-4, p_bottom_bar=10.0):
    """A small Atmosphere whose columns span p_top_bar to p_bottom_bar."""
    lat = np.linspace(-60.0, 60.0, nlat) if lat is None else np.asarray(lat)
    lon = np.arange(0.0, 360.0, 45.0)
    z = np.linspace(4e6, 0.0, 6)
    shape = (lat.size, lon.size, z.size)
    pressure = np.broadcast_to(
        np.geomspace(p_top_bar, p_bottom_bar, z.size) * 1e5, shape).copy()
    temperature = 1000.0 + 200.0 * np.cos(np.radians(lon))[None, :, None] * \
        np.ones(shape)
    wind = winds * np.ones(shape)
    return gcm.Atmosphere(lat=lat,
                          lon=lon,
                          z=z,
                          pressure=pressure,
                          temperature=temperature,
                          vel_ew=wind,
                          vel_ns=np.zeros(shape),
                          meta=dict(r_bottom=7e7, omega=2e-5)).validate()


# ------------------------------------------------------------ PU-B1, PU-B2
@pytest.mark.parametrize('bad', [0.0, -1.0, np.nan, np.inf, [1e-3, 1e-2]])
def test_isobar_maps_reject_bad_pressures(bad):
    atm = _atm()
    with pytest.raises(ValueError, match='pressure_bar'):
        plotting.field_on_pressure(atm, 'temperature', bad)
    with pytest.raises(ValueError, match='pressure_bar'):
        plotting.map_at_pressure(atm, bad)


def test_isobar_outside_columns_is_blank_and_warned(caplog):
    atm = _atm()
    with caplog.at_level(logging.WARNING, logger='striker'):
        above = plotting.field_on_pressure(atm, 'temperature', 1e-6)
    assert np.isnan(above).all()
    assert '100%' in caplog.text and 'clamp' in caplog.text
    clamped = plotting.field_on_pressure(atm,
                                         'temperature',
                                         1e-6,
                                         outside='clamp')
    assert np.array_equal(clamped, atm.temperature[..., 0])
    # The grid's own top and bottom isobars are inside.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger='striker'):
        top = plotting.field_on_pressure(atm, 'temperature', 1e-4)
        bottom = plotting.field_on_pressure(atm, 'temperature', 10.0)
    assert caplog.text == ''
    assert np.allclose(top, atm.temperature[..., 0])
    assert np.allclose(bottom, atm.temperature[..., -1])


def test_isobar_partially_covered_warns_with_fraction(caplog):
    atm = _atm()
    pressure = atm.pressure.copy()
    pressure[:2] *= 1e3  # the first two rows start 1000x deeper
    atm = dataclasses.replace(atm, pressure=pressure)
    with caplog.at_level(logging.WARNING, logger='striker'):
        values = plotting.field_on_pressure(atm, 'temperature', 1e-3)
    assert np.isnan(values[:2]).all() and np.isfinite(values[2:]).all()
    assert '50%' in caplog.text


def test_nan_column_keeps_diverging_scale():
    atm = _atm(winds=3000.0)
    u = atm.vel_ew.copy()
    u[0, 0] = np.nan
    u[1, 1] = -3106.0
    atm = dataclasses.replace(atm, vel_ew=u)
    _, ax = plotting.map_at_pressure(atm, 1e-2, field='vel_ew')
    clim = ax.collections[0].get_clim()
    assert clim == pytest.approx((-3106.0, 3106.0))


def test_map_without_winds_or_on_missing_isobar_is_quiet():
    import warnings  # pylint: disable=import-outside-toplevel
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        plotting.map_at_pressure(_atm(), 1e-2)
        with log.at_level('ERROR'):
            plotting.map_at_pressure(_atm(winds=100.0), 1e-7)


# ------------------------------------------------------------------- PU-C7
def test_single_latitude_and_array_phase():
    one = _atm(lat=[0.0])
    plotting.map_at_pressure(one, 1e-2)
    plotting.limb_velocity(one)
    east, west = plotting.limb_velocities(one)
    assert east.shape == (1, 6) and west.shape == (1, 6)
    with pytest.raises(ValueError, match='phase'):
        plotting.map_at_pressure(_atm(), 1e-2, phase=np.array([0.0, 10.0]))
    with pytest.raises(ValueError, match='phase'):
        plotting.limb_velocity(_atm(), np.array([0.0, 10.0]))


# ------------------------------------------------------------------- PU-C5
def _contribution(by, coordinate, nphase=None, pressure=None):
    g, nw = len(coordinate), 5
    shape = (g, nw) if nphase is None else (g, nphase, nw)
    meta = dict(by=by)
    if nphase:
        meta['phase'] = list(np.linspace(0.0, 90.0, nphase))
    return results.Contribution(
        np.linspace(1, 2, nw), np.asarray(coordinate, float),
        np.full(g, np.nan) if pressure is None else np.asarray(pressure),
        np.arange(np.prod(shape), dtype=float).reshape(shape) + 1.0,
        np.ones(nw), meta)


def test_contribution_lon_axis_is_centred_on_substellar():
    c = _contribution('lon', np.arange(0.0, 360.0, 45.0))
    _, ax = plotting.contribution(c)
    lo, hi = ax.get_ylim()
    assert lo < -100 and hi < 200 and 'substellar' in ax.get_ylabel()


def test_contribution_errors_and_title():
    with pytest.raises(ValueError, match='no groups'):
        plotting.contribution(_contribution('lat', []))
    with pytest.raises(ValueError, match='phase_index 5'):
        plotting.contribution(_contribution('lat', [0.0, 10.0], nphase=2),
                              phase_index=5)
    _, ax = plotting.contribution(_contribution('lat', [0.0, 10.0], nphase=2),
                                  phase_index=1)
    assert ax.get_title() == 'phase 90 deg'
    # Levels with no pressure are left out instead of crashing.
    c = _contribution('level', [3.0, 2.0, 1.0],
                      pressure=[np.nan, 1e-3, 1e-1])
    plotting.contribution(c)
    with pytest.raises(ValueError, match='finite'):
        plotting.contribution(
            _contribution('level', [1.0, 2.0], pressure=[np.nan, np.nan]))


# --------------------------------------------------------------- PU-C1/C2/C3
def _run(code, env_extra=None):
    env = dict(os.environ, JAX_PLATFORMS='cpu', **(env_extra or {}))
    env.pop('STRIKER_COMPILATION_CACHE', None)
    out = subprocess.run([sys.executable, '-c', code],
                         cwd=REPO,
                         env=env,
                         capture_output=True,
                         text=True,
                         check=True,
                         timeout=120)
    return out.stdout.strip()


def test_import_keeps_user_cache_settings(tmp_path):
    code = ('import jax\n'
            "jax.config.update('jax_persistent_cache_min_compile_time_secs', "
            '5.0)\n'
            "jax.config.update('jax_compilation_cache_max_size', 123)\n"
            'import striker\n'
            'print(jax.config.jax_persistent_cache_min_compile_time_secs, '
            'jax.config.jax_compilation_cache_max_size)\n')
    assert _run(code,
                dict(STRIKER_COMPILATION_CACHE_DIR=str(tmp_path))) == '5.0 123'


def test_lazy_submodules_and_exports():
    out = _run('import striker\n'
               "print(type(striker.spectra).__name__, "
               "'LimbMap' in striker.spectra.__all__, "
               'hasattr(striker.plotting, "map_at_pressure"), '
               'hasattr(striker.opacity, "OpacityTable"))\n',
               dict(STRIKER_COMPILATION_CACHE='0'))
    assert out == 'module True True True'
    with pytest.raises(AttributeError, match='nope'):
        getattr(striker, 'nope')


def test_version_matches_pyproject():
    with open(os.path.join(REPO, 'pyproject.toml'), encoding='utf-8') as f:
        assert f'version = "{striker.__version__}"' in f.read()


# ------------------------------------------------------------------- PU-C4
def test_save_is_atomic_and_encodes_meta_first(tmp_path):
    path = tmp_path / 's.h5'
    bad = results.Spectrum(np.arange(3.0), np.ones(3), {('a', 'b'): 1})
    with pytest.raises(TypeError, match='JSON'):
        bad.save(path)
    assert not path.exists() and not list(tmp_path.iterdir())
    good = results.Spectrum(np.arange(3.0), np.ones(3), dict(a=1))
    good.save(path)
    with pytest.raises(TypeError):
        bad.save(path, overwrite=True)
    # The old file is intact and no temporary file is left.
    assert results.load(path).meta == dict(a=1)
    assert [p.name for p in tmp_path.iterdir()] == ['s.h5']


def test_save_meta_values(tmp_path):
    meta = dict(jax=jnp.arange(3.0),
                scalar=jnp.float64(2.5),
                path='/abs/dir/p.npz',
                units='/s',
                pathobj=pathlib.Path('/abs/dir/q.npz'))
    r = results.Spectrum(np.arange(3.0), np.ones(3), meta)
    back = results.load(r.save(tmp_path / 'm.h5'))
    assert back.meta['jax'] == [0.0, 1.0, 2.0]
    assert back.meta['scalar'] == 2.5
    assert back.meta['units'] == '/s'
    assert back.meta['path'] == 'p.npz' and back.meta['pathobj'] == 'q.npz'


def test_save_warns_on_non_hdf5_suffix(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='striker'):
        results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path / 'x.npz')
    assert 'HDF5' in caplog.text
    with h5py.File(tmp_path / 'x.npz') as f:
        assert f.attrs['class'] == 'Spectrum'


# ------------------------------------------------------------------- PU-C6
def test_spectrum_phase_deg():
    s = results.Spectrum(np.arange(3.0), np.ones((2, 3)),
                         dict(phase=[-5.0, 5.0]))
    assert np.array_equal(s.phase_deg, [-5.0, 5.0])
    assert results.Spectrum(np.arange(3.0), np.ones(3)).phase_deg is None


def _phase_curve(nw=40):
    wl = np.linspace(1.0, 2.0, nw)
    fp = np.vstack([np.full(nw, 10.0), np.linspace(0.0, 20.0, nw)])
    return results.PhaseCurve(np.array([0.0, 180.0]), wl, fp,
                              np.zeros_like(fp), np.zeros_like(fp),
                              dict(t_star=5000.0))


def test_phase_curve_spectra_follow_reassignment():
    pc = _phase_curve()
    first = pc.spectra
    assert pc.spectra is first  # cached
    pc.fp_fs_ppm = pc.fp_fs_ppm * 2
    assert pc.spectra is not first
    assert np.array_equal(pc.spectra[1].fp_fs_ppm, pc.fp_fs_ppm[1])


def test_band_trapezoid_and_checks():
    pc = _phase_curve()
    # A constant spectrum integrates to itself.
    assert pc.band(1.0, 2.0)[0] == pytest.approx(10.0)
    # Few samples: the trapezoid rule on a linear spectrum with flat
    # weights is exact; np.gradient's edge weights were not.
    flat = dataclasses.replace(pc, meta={})
    wl = pc.wavelength_um
    sel = (wl >= 1.2) & (wl <= 1.3)
    ref = _trapz(pc.fp_fs_ppm[1, sel] / wl[sel] *
                   spectral.planck_nu(constants.C / (wl[sel] * 1e-6), 5000.0),
                   wl[sel]) / _trapz(
                       spectral.planck_nu(constants.C /
                                          (wl[sel] * 1e-6), 5000.0) / wl[sel],
                       wl[sel])
    assert flat.band(1.2, 1.3, t_star=5000.0)[1] == pytest.approx(ref,
                                                                  rel=1e-12)
    with pytest.raises(ValueError, match='shape'):
        pc.band(1.0, 2.0, throughput=np.ones(3))
    with pytest.raises(ValueError, match='zero'):
        pc.band(1.0, 2.0, throughput=np.zeros(40))
    with pytest.raises(ValueError, match='>= 0'):
        pc.band(1.0, 2.0, throughput=-np.ones(40))
    assert pc.band(1.0, 2.0, throughput=lambda w: 0.5)[0] == pytest.approx(
        10.0)


def test_normalized_contribution_ignores_nan():
    delta = np.array([[1.0, np.nan], [3.0, 2.0], [np.nan, 2.0]])
    c = results.Contribution(np.arange(2.0), np.arange(3.0),
                             np.full(3, np.nan), delta, np.ones(2), {})
    n = c.normalized
    assert n[:2, 0] == pytest.approx([0.25, 0.75])
    assert n[1:, 1] == pytest.approx([0.5, 0.5])
    assert np.isnan(n[2, 0]) and np.isnan(n[0, 1])


# --------------------------------------------------------- PU-C8, PU-C10
def test_get_logger_empty_name():
    assert log.get_logger('').name == 'striker'


def test_interp_helpers_reject_descending():
    with pytest.raises(ValueError, match='ascending'):
        interp.interp_columns(np.array([[3.0, 2.0, 1.0]]), [1.5],
                              np.ones((1, 3)))
    with pytest.raises(ValueError, match='ascending'):
        interp.bracket_clamped(np.array([3.0, 2.0, 1.0]), [1.5])
    with pytest.raises(ValueError, match='empty'):
        checks.check_ascending('x', [])


def test_nan_rotation_rate_warns(caplog):
    log.reset_once()
    with caplog.at_level(logging.WARNING, logger='striker'):
        checks.warn_if_omega_implausible(float('nan'))
    assert 'not finite' in caplog.text


# ----------------------------------------------------------------- PU-C9b
def test_convolve_uneven_grid_and_rows():
    wl_u = np.geomspace(1.0, 2.0, 2000)
    line = 1.0 - 0.5 * np.exp(-0.5 * ((wl_u - 1.5) / 2e-3)**2)
    ref = spectral.convolve_to_resolution(wl_u, line, 300.0)
    # The same spectrum on an uneven grid gives the same smoothed curve.
    x = np.linspace(0.0, 1.0, 1800)
    wl_n = 1.0 + x + 0.05 * np.sin(2 * np.pi * x)
    line_n = np.interp(wl_n, wl_u, line)
    out = spectral.convolve_to_resolution(wl_n, line_n, 300.0)
    # (1% of the smoothed line's depth: the line is sampled coarsely here.)
    assert np.max(np.abs(out - np.interp(wl_n, wl_u, ref))) < 4e-3
    rows = spectral.convolve_to_resolution(wl_u, np.vstack([line, line]),
                                           300.0)
    assert rows.shape == (2, 2000) and np.array_equal(rows[1], ref)


def test_style_file_turns_some_settings_on():
    params = matplotlib.rc_params_from_file(plotting.STYLE,
                                            use_default_template=False)
    assert params['savefig.bbox'] == 'tight'


def test_spectra_module_reload_keeps_all():
    spectra = importlib.import_module('striker.spectra')
    for name in spectra.__all__:
        assert hasattr(spectra, name), name
