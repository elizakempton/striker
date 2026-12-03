"""Red team round 8: results, utils and top-level checks (FL-3, FL-5-FL-8)."""
import json
import logging
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

import striker
from striker import results
from striker.utils import spectral

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pc(nphase=2, nw=5, **kw):
    wl = np.linspace(1.0, 2.0, nw)
    fp = np.ones((nphase, nw))
    return results.PhaseCurve(np.linspace(0.0, 180.0, nphase), wl, fp, fp,
                              0 * fp, **kw)


# --------------------------------------------------------------- FL-3: meta
def test_result_meta_is_a_private_copy():
    shared = dict(phase=[0.0, 1.0], opacity=dict(name='tab'))
    a = results.Spectrum(np.arange(3.0), np.ones((2, 3)), shared)
    b = results.Spectrum(np.arange(3.0), np.ones((2, 3)), shared)
    a.meta['phase'][0] = 45.0
    a.meta['opacity']['name'] = 'changed'
    assert b.meta['phase'] == [0.0, 1.0] and shared['phase'] == [0.0, 1.0]
    assert shared['opacity']['name'] == 'tab'
    np.testing.assert_array_equal(b.phase_deg, [0.0, 1.0])


def test_phase_curve_spectra_share_no_meta():
    pc = _pc(meta=dict(grid=[1, 2, 3], per_phase=[dict(n=1), dict(n=2)],
                       t_star=4650.0))
    s0, s1 = pc.spectra
    s0.meta['grid'][0] = 99
    assert s1.meta['grid'] == [1, 2, 3] and pc.meta['grid'] == [1, 2, 3]
    assert (s0.meta['n'], s1.meta['n']) == (1, 2)
    assert s1.meta['phase'] == 180.0


# ------------------------------------------------------- FL-5: PhaseCurve
def test_phase_curve_checks_shapes():
    wl = np.linspace(1.0, 2.0, 5)
    with pytest.raises(ValueError, match='fp_fs_ppm'):
        results.PhaseCurve(np.array([0.0, 90.0]), wl, np.ones((3, 5)),
                           np.ones((3, 5)), np.ones((3, 5)))
    with pytest.raises(ValueError, match='per_phase'):
        _pc(meta=dict(per_phase=[{}]))
    with pytest.raises(ValueError, match='emitting_radius_m'):
        _pc(emitting_radius_m=np.ones((2, 4)))


@pytest.mark.parametrize('t_star', [0.0, -100.0, np.nan, 'hot'])
def test_band_rejects_bad_t_star(t_star):
    with pytest.raises(ValueError, match='t_star'):
        _pc().band(1.0, 2.0, t_star=t_star)


def test_band_t_star_from_meta_string_and_ascending():
    pc = _pc(meta=dict(t_star='4650'))
    np.testing.assert_allclose(pc.band(1.0, 2.0), 1.0)
    desc = results.PhaseCurve(np.array([0.0]), np.linspace(2.0, 1.0, 5),
                              np.ones((1, 5)), np.ones((1, 5)),
                              np.ones((1, 5)))
    with pytest.raises(ValueError, match='ascending'):
        desc.band(1.0, 2.0, t_star=4650.0)


# -------------------------------------------------------- FL-6: save / load
def test_save_refuses_inconsistent_shapes(tmp_path):
    # Round 9: inconsistent shapes are refused at construction already.
    with pytest.raises(ValueError, match='depth_ppm'):
        results.Spectrum(np.arange(2.0), np.ones(1))
    with pytest.raises(ValueError, match='pressure_bar'):
        results.Contribution(np.arange(2.0), np.arange(3.0), np.ones(2),
                             np.ones((3, 2)), np.ones(2))
    assert not list(tmp_path.iterdir())


def test_save_refuses_string_arrays(tmp_path):
    # Round 11: non-numeric fields are refused at construction already.
    with pytest.raises(ValueError, match='real numbers'):
        results.Spectrum(np.array(['a', 'b']), np.ones(2))
    assert not list(tmp_path.iterdir())


def test_save_expands_user_and_keeps_symlinks(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    s = results.Spectrum(np.arange(3.0), np.ones(3))
    s.save('~/home.h5')
    assert (tmp_path / 'home.h5').exists()
    assert results.load('~/home.h5').depth_ppm.shape == (3,)
    target = tmp_path / 'real.h5'
    s.save(target)
    link = tmp_path / 'link.h5'
    link.symlink_to(target)
    results.Spectrum(np.arange(3.0), 2 * np.ones(3)).save(link,
                                                          overwrite=True)
    assert link.is_symlink()
    np.testing.assert_array_equal(results.load(target).depth_ppm, 2.0)


def test_load_errors_are_value_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        results.load(tmp_path / 'missing.h5')
    text = tmp_path / 'not.h5'
    text.write_text('hello')
    with pytest.raises(ValueError, match='HDF5'):
        results.load(text)
    good = results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path /
                                                             'g.h5')
    with h5py.File(good, 'a') as f:
        f.attrs['meta'] = json.dumps([1, 2])
    with pytest.raises(ValueError, match='not a dict'):
        results.load(good)
    grp = results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path /
                                                            'grp.h5')
    with h5py.File(grp, 'a') as f:
        del f['depth_ppm']
        f.create_group('depth_ppm')
    with pytest.raises(ValueError, match='group'):
        results.load(grp)


# ------------------------------------------------- FL-7: convolve_to_resolution
@pytest.mark.parametrize('resolution', [True, [100.0], 'R', 0.0, np.inf])
def test_convolve_rejects_bad_resolution(resolution):
    wl = np.linspace(1.0, 2.0, 50)
    with pytest.raises(ValueError, match='resolution'):
        spectral.convolve_to_resolution(wl, np.ones(50), resolution)


def test_convolve_refuses_profile_wider_than_grid():
    wl = np.exp(np.linspace(0.0, 0.1, 11215))
    with pytest.raises(ValueError, match='too low'):
        spectral.convolve_to_resolution(wl, np.ones(wl.size), 1e-3)
    with pytest.raises(ValueError, match='too low'):
        spectral.convolve_to_resolution(wl, np.ones(wl.size), 1e-6)


def test_convolve_warns_when_edges_dominate(caplog):
    wl = np.exp(np.linspace(0.0, 1.0, 200))
    with caplog.at_level(logging.WARNING, logger='striker'):
        out = spectral.convolve_to_resolution(wl, np.ones(200), 3.0)
    assert 'edge padding' in caplog.text
    np.testing.assert_allclose(out, 1.0)


# ----------------------------------------------------------- FL-8: import
def test_all_lists_lazy_modules_but_not_plotting():
    assert 'plotting' not in striker.__all__
    assert {'results', 'rt', 'spectra', 'opacity'} <= set(striker.__all__)
    assert striker.plotting.__name__ == 'striker.plotting'


def test_star_import_does_not_import_matplotlib():
    code = ('from striker import *; import sys; '
            "print('matplotlib' in sys.modules, results.__name__, "
            'rt.__name__)')
    env = dict(os.environ, JAX_PLATFORMS='cpu', STRIKER_COMPILATION_CACHE='0',
               PYTHONPATH=REPO)
    out = subprocess.run([sys.executable, '-c', code],
                         capture_output=True,
                         text=True,
                         env=env,
                         cwd=REPO,
                         check=True).stdout.split()
    assert out == ['False', 'striker.results', 'striker.rt']


@pytest.mark.parametrize('value', ['', 'none', 'Disable', 'disabled'])
def test_more_cache_off_values(monkeypatch, value):
    calls = []
    monkeypatch.setattr(striker, 'enable_compilation_cache', calls.append)
    monkeypatch.setenv('STRIKER_COMPILATION_CACHE', value)
    striker._cache_at_import()  # pylint: disable=protected-access
    assert not calls
