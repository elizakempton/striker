"""Round 10 (new code): PhaseCurve.spectra cache, model-cache fingerprint,
meta's blends, P = 0, result shapes."""
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import analytic_emission as ae
from striker import results
from striker import spectra
from striker.rt import emission as emission_lib
from striker.rt import transmission


def _pc(n=2, nw=3, **meta):
    return results.PhaseCurve(phase_deg=np.linspace(0.0, 90.0, n),
                              wavelength_um=np.arange(1.0, nw + 1.0),
                              fp_fs_ppm=np.ones((n, nw)),
                              thermal_flux=np.ones((n, nw)),
                              reflected_flux=np.zeros((n, nw)),
                              meta=dict(meta))


# ------------------------------------------------- NC-1: spectra cache
def test_spectra_follow_an_in_place_phase_edit():
    pc = _pc()
    assert pc.spectra[1].meta['phase'] == 90.0
    pc.phase_deg[1] = 45.0
    assert pc.spectra[1].meta['phase'] == 45.0


def test_spectra_follow_reassigned_arrays_even_if_ids_are_reused():
    pc = _pc()
    for value in (45.0, 30.0, 45.0, 30.0) * 25:
        pc.phase_deg = np.array([0.0, value])
        assert pc.spectra[1].meta['phase'] == value


def test_spectra_follow_an_edit_inside_a_large_meta_array():
    pc = _pc(big=np.zeros(5000))
    assert pc.spectra[0].meta['big'][2500] == 0.0
    pc.meta['big'][2500] = 1.0
    assert pc.spectra[0].meta['big'][2500] == 1.0


def test_spectra_are_reused_when_nothing_changed():
    pc = _pc()
    assert pc.spectra is pc.spectra


# ------------------------------------------------- NC-9: result shapes
@pytest.mark.parametrize('kw, match', [
    (dict(wavelength_um=np.ones((1, 5)), depth_ppm=np.ones(5)),
     'wavelength_um'),
    (dict(wavelength_um=np.ones(5), depth_ppm=np.ones((2, 5)),
          meta=dict(phase=[0.0, 1.0, 2.0])), "meta\\['phase'\\]"),
    (dict(wavelength_um=np.ones(5), depth_ppm=np.ones(5),
          depth_evening_ppm=np.ones((2, 5))), 'depth_evening_ppm'),
])
def test_spectrum_checks_its_shapes(kw, match):
    with pytest.raises(ValueError, match=match):
        results.Spectrum(**kw)


def test_a_consistent_multi_phase_spectrum_is_fine():
    results.Spectrum(np.ones(5), np.ones((2, 5)), dict(phase=[0.0, 10.0]))


# -------------------------------------------- NC-2 / NC-3: fingerprint
@pytest.fixture(scope='module')
def small():
    lam = np.logspace(np.log10(1e-6), np.log10(5e-6), 12)
    return (ae.atmosphere(8, 16, 20, lambda la, lo, z: 1200.0 + 0 * la, 4e6),
            ae.opacity_table(8.7e-30, lam))


def test_strided_tables_hash_like_their_contiguous_copy():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(9, 7, 50))
    for view in (a[::2], a[:, ::3], a[..., ::4], a[::-1]):
        h1, h2 = hashlib.blake2b(), hashlib.blake2b()
        emission_lib._hash_array(h1, view, block_bytes=500)  # pylint: disable=protected-access
        h2.update(np.ascontiguousarray(view).tobytes())
        assert h1.digest() == h2.digest()


def test_a_table_edited_during_the_build_is_not_cached(small, monkeypatch):
    """NC-2: the model isn't cached under a fingerprint that went stale."""
    atm, opac = small
    emission_lib.clear_model_cache()
    calls = iter(range(1000))
    real = emission_lib._table_fingerprint  # pylint: disable=protected-access
    # Each call sees a "different" table, as if edited mid-build.
    monkeypatch.setattr(emission_lib, '_table_fingerprint',
                        lambda o: f'{real(o)}-{next(calls)}')
    spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False)
    assert not emission_lib._MODEL_CACHE  # pylint: disable=protected-access
    monkeypatch.setattr(emission_lib, '_table_fingerprint', real)
    spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False)
    assert emission_lib._MODEL_CACHE  # pylint: disable=protected-access
    emission_lib.clear_model_cache()


# ------------------------------------------------- NC-6: meta's blends
def test_meta_names_the_reflected_lights_radii_blend(small):
    atm, opac = small
    plain = spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False)
    assert plain.meta['kappa_blend'] == 'log'
    assert 'radii_kappa_blend' not in plain.meta
    refl = spectra.emission(atm, opac, ae.R_STAR, 5000.0, verbose=False,
                            orbital_distance=0.04 * 1.496e11)
    assert refl.meta['kappa_blend'] == 'log'
    assert refl.meta['radii_kappa_blend'] == 'state'


# ------------------------------------------------------ NC-8: P = 0
@pytest.mark.parametrize('blend', ['log', 'linear', 'state'])
def test_a_zero_top_pressure_stays_finite(small, blend):
    atm, opac = small
    T = jnp.asarray(atm.temperature, float)
    P = np.asarray(atm.pressure, float).copy()
    P[..., np.argmin(P[0, 0])] = 0.0
    P = jnp.asarray(P)
    m = transmission.TransmissionModel(atm, opac, ae.R_STAR, kappa_blend=blend,
                                       dtype=np.float64).model
    assert np.all(np.isfinite(m.depth(T, P)))
    grad = jax.grad(lambda p: m.depth(T, p).sum())(P)
    assert np.all(np.isfinite(grad))
    assert np.all(np.isfinite(m.limb_emission(T, P)))


# ------------------------------------------ OL-7: units kept in metadata
def test_portable_meta_keeps_units_and_shortens_real_paths(tmp_path):
    from striker.utils import paths  # pylint: disable=import-outside-toplevel
    real = tmp_path / 'sub' / 'table.npz'
    real.parent.mkdir()
    real.write_text('x')
    meta = dict(units='/km/s', other='m/s', file=str(real), obj=real,
                gone='/nowhere/at/all/x.dat', nested=[{'u': '/s'}])
    out = paths.portable_meta(meta)
    assert out['units'] == '/km/s' and out['other'] == 'm/s'
    assert out['nested'][0]['u'] == '/s'
    assert out['file'] == 'table.npz' and out['obj'] == 'table.npz'
    # A path from another machine is shortened too.
    assert out['gone'] == 'x.dat'
