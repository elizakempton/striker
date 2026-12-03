"""Tests for saving and loading result objects."""
import dataclasses
import logging
import os

import h5py
import numpy as np
import pytest

from striker import results
from striker.utils import paths


def test_save_and_load_round_trip(tmp_path):
    """Checks each result type survives a save and load unchanged."""
    for i, r in enumerate(
        (results.Spectrum(np.arange(3.0), np.ones(3), dict(a=1)),
         results.EmissionSpectrum(np.arange(3.0),
                                  np.ones(3),
                                  np.ones(3),
                                  np.zeros(3),
                                  dict(t_star=4650.0),
                                  emitting_radius_m=np.full(3, 7e7)),
         results.EmissionSpectrum(np.arange(3.0), np.ones(3), np.ones(3),
                                  np.zeros(3), dict(t_star=4650.0)),
         results.PhaseCurve(np.array([0.0, 90.0]),
                            np.arange(3.0),
                            np.ones((2, 3)),
                            np.ones((2, 3)),
                            np.zeros((2, 3)),
                            dict(t_star=4650.0),
                            emitting_radius_m=np.full((2, 3), 7e7)),
         results.Contribution(np.arange(3.0), np.arange(2.0),
                              np.full(2, np.nan), np.ones((2, 3)), np.ones(3),
                              dict(by='lat')))):
        p = tmp_path / f'{type(r).__name__}{i}.h5'
        r.save(p)
        back = results.load(p)
        assert type(back) is type(r) and back.meta == r.meta
        for field in dataclasses.fields(r):
            if getattr(r, field.name) is None:
                # An optional field left unset comes back unset.
                assert getattr(back, field.name) is None, field.name
            elif field.name != 'meta':
                assert np.array_equal(getattr(back, field.name),
                                      getattr(r, field.name),
                                      equal_nan=True), field.name


def test_portable_path(tmp_path, monkeypatch):
    """Checks paths are made relative to the working directory, or cut."""
    monkeypatch.chdir(tmp_path)
    assert paths.portable_path(tmp_path / 'a' / 'b.npz') == os.path.join(
        'a', 'b.npz')
    assert paths.portable_path('/elsewhere/dir/c.dat') == 'c.dat'
    assert paths.portable_meta(dict(x=['/elsewhere/d/'], y='plain',
                                      n=1)) == dict(x=['d'], y='plain', n=1)


def test_save_strips_absolute_paths(tmp_path):
    """Checks saved metadata carries no absolute paths."""
    r = results.Spectrum(np.arange(3.0), np.ones(3),
                         dict(opacity=dict(loaded_from='/home/me/t.npz')))
    back = results.load(r.save(tmp_path / 's.h5'))
    assert back.meta == dict(opacity=dict(loaded_from='t.npz'))


def test_load_checks_version_class_and_extras(tmp_path, caplog):
    """Checks load's errors and its warning for unknown datasets."""
    p = results.Spectrum(np.arange(3.0), np.ones(3)).save(tmp_path / 's.h5')
    with h5py.File(p, 'a') as f:
        f.create_dataset('from_the_future', data=np.ones(2))
    with caplog.at_level(logging.WARNING, logger='striker'):
        assert isinstance(results.load(p), results.Spectrum)
    assert 'from_the_future' in caplog.text
    with h5py.File(p, 'a') as f:
        f.attrs['format_version'] = results.FORMAT_VERSION + 1
    with pytest.raises(ValueError, match='format version'):
        results.load(p)
    with h5py.File(p, 'a') as f:
        f.attrs['format_version'] = results.FORMAT_VERSION
        f.attrs['class'] = 'Nonsense'
    with pytest.raises(ValueError, match='not a striker result'):
        results.load(p)


def test_convolve_to_resolution_checks_its_grid():
    """Checks convolve_to_resolution wants >= 2 ln-uniform wavelengths."""
    from striker import spectra  # pylint: disable=import-outside-toplevel
    w = np.exp(np.linspace(0.0, 0.01, 200))
    out = spectra.convolve_to_resolution(w, np.ones(200), 5000.0)
    assert np.allclose(out, 1.0)
    # A grid that isn't ln-uniform is resampled (constant stays constant).
    assert np.allclose(
        spectra.convolve_to_resolution(np.linspace(1.0, 2.0, 200),
                                       np.ones(200), 100.0), 1.0)
    with pytest.raises(ValueError, match='ascending'):
        spectra.convolve_to_resolution(np.linspace(2.0, 1.0, 200),
                                       np.ones(200), 100.0)
    with pytest.raises(ValueError, match='at least 2'):
        spectra.convolve_to_resolution(np.ones(1), np.ones(1), 100.0)
