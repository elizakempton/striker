"""Round-9 emission fixes: the model cache follows the opacity table's
contents and keeps a phase curve's groups together, the thick-top warning
sees the low-pressure extrapolation, input checks on the Doppler and star
inputs, and the result classes' gaps.
"""
import logging
import os
import stat

import numpy as np
import pytest

import analytic_emission as ae
from striker import results
from striker import spectra
from striker.opacity import table
from striker.rt import doppler
from striker.rt import emission as emission_lib


def _warm(lat, lon, z):
    del lat
    return 900.0 + 900.0 * np.exp(-z / 2e6) + 100.0 * np.cos(np.radians(lon))


LAM = np.array([2e-6, 3e-6, 4.5e-6])


@pytest.fixture(scope='module')
def atm():
    return ae.atmosphere(8, 16, 20, _warm, 1.2e7)


def _opac():
    return ae.opacity_table(8.7e-30, LAM)


def _emission(atm_, opac, **kw):
    kw.setdefault('verbose', False)
    return spectra.emission(atm_, opac, ae.R_STAR, ae.T_STAR, **kw)


@pytest.fixture(autouse=True)
def _fresh_cache():
    emission_lib.clear_model_cache()
    yield
    emission_lib.clear_model_cache()


# ---------------- TT-1 / LM-1: stale cache ----------------


@pytest.mark.parametrize('radius', ['limb', 'tau=2/3'])
@pytest.mark.parametrize('how', ['reassign', 'in_place'])
def test_cache_follows_in_place_table_edits(atm, radius, how):
    """Editing the table (same object) gives the fresh-cache result."""
    opac = _opac()
    kw = dict(phase=0.0, emitting_radius=radius)
    if radius == 'tau=2/3':
        kw['orbital_distance'] = ae.ORBIT
    before = _emission(atm, opac, **kw).fp_fs_ppm
    if how == 'reassign':
        opac.log10_kappa = opac.log10_kappa + 1.0
    else:
        opac.log10_kappa[...] += 1.0
    edited = _emission(atm, opac, **kw).fp_fs_ppm
    emission_lib.clear_model_cache()
    fresh = _emission(atm, opac, **kw).fp_fs_ppm
    np.testing.assert_array_equal(edited, fresh)
    assert np.max(np.abs(edited / before - 1)) > 1e-3


def test_equal_tables_share_a_model(atm):
    _emission(atm, _opac(), phase=0.0)
    _emission(atm, _opac(), phase=0.0)
    assert len(emission_lib._MODEL_CACHE) == 1  # pylint: disable=protected-access


# ---------------- LM-2: a phase curve's groups together ----------------


def _count_models(monkeypatch):
    built = []
    real = emission_lib.transmission.TransmissionModel

    def counting(*args, **kw):
        built.append(1)
        return real(*args, **kw)

    monkeypatch.setattr(emission_lib.transmission, 'TransmissionModel',
                        counting)
    return built


def _one_phase_groups(monkeypatch):
    """Splits every call into one group per phase (as a small budget does
    on a large grid)."""
    monkeypatch.setattr(
        emission_lib, '_phase_groups',
        lambda atm_, r_planet, phases, *a, **k: [
            np.array([i]) for i in range(np.size(phases))
        ])


def test_repeated_phase_curve_reuses_every_group(atm, monkeypatch):
    phases = np.linspace(0, 360, 5, endpoint=False)
    _one_phase_groups(monkeypatch)
    groups = phases.size
    built = _count_models(monkeypatch)
    opac = _opac()
    kw = dict(verbose=False)
    first = spectra.phase_curve(atm, opac, ae.R_STAR, ae.T_STAR, phases, **kw)
    assert len(built) == groups
    second = spectra.phase_curve(atm, opac, ae.R_STAR, ae.T_STAR, phases, **kw)
    assert len(built) == groups  # nothing rebuilt
    np.testing.assert_array_equal(first.fp_fs_ppm, second.fp_fs_ppm)
    # An unrelated call: the phase curve's models are dropped.
    _emission(atm, opac, phase=33.0)
    assert len(emission_lib._MODEL_CACHE) == 1  # pylint: disable=protected-access


def test_the_cache_stays_under_its_cap(atm, monkeypatch):
    phases = np.linspace(0, 360, 4, endpoint=False)
    _one_phase_groups(monkeypatch)
    opac = _opac()
    one = emission_lib._model_gb(atm, opac, [0.0], {}, np.float32)  # pylint: disable=protected-access
    monkeypatch.setattr(emission_lib, 'MODEL_CACHE_MAX_GB', 2.5 * one)
    spectra.phase_curve(atm,
                        opac,
                        ae.R_STAR,
                        ae.T_STAR,
                        phases,
                        verbose=False)
    assert len(emission_lib._MODEL_CACHE) == 2  # pylint: disable=protected-access


# ---------------- OP-1: thick-top warning below P_min ----------------


def test_thick_top_warning_extrapolates_below_the_table(caplog):
    """kappa(P_min = 1 Pa) = 1e-6 /m, top at ~1e-4 Pa: transparent above."""
    temp = 1200.0
    h = ae.R_GAS * temp / ae.GRAVITY
    atm_ = ae.atmosphere(6, 12, 30, lambda la, lo, z: temp + 0 * z,
                         np.log(1e7 / 1e-4) * h)
    full = ae.opacity_table(1e-6 * ae.K_B * temp, LAM)
    keep = full.pressures >= 1.0
    opac = table.OpacityTable(full.temperatures, full.pressures[keep],
                              full.lambdas, full.log10_kappa[:, keep])
    with caplog.at_level(logging.WARNING, logger='striker'):
        _emission(atm_, opac, phase=180.0, emitting_radius='top')
    assert 'above the grid' not in caplog.text


# ---------------- OP-3: input checks ----------------


@pytest.mark.parametrize('bad', ['3', [3.0], np.array([1.0, 2.0]), True])
def test_rotation_period_must_be_a_number(bad):
    with pytest.raises(ValueError, match='rotation_period_days'):
        doppler.resolve_rotation_period(bad, {}, True)


@pytest.mark.parametrize('bad', ['2e-5', [2e-5], True])
def test_meta_omega_must_be_a_number(bad):
    with pytest.raises(ValueError, match='omega'):
        doppler.resolve_rotation_period(None, {'omega': bad}, True)


def test_numpy_scalars_still_work():
    assert doppler.resolve_rotation_period(np.float32(3.0), {}, True) == 3.0
    assert np.isclose(
        doppler.resolve_rotation_period(None, {'omega': np.array(2e-5)},
                                        True), 2 * np.pi / 2e-5 / 86400)


@pytest.mark.parametrize('bad', ['4.88e8', [4.88e8], True])
def test_r_star_must_be_a_number(atm, bad):
    with pytest.raises(ValueError, match='r_star'):
        spectra.transmission(atm, _opac(), bad, verbose=False)


# ---------------- OP-4: results ----------------


def _pc(nphase=3, nw=4):
    rng = np.random.default_rng(0)
    return results.PhaseCurve(np.linspace(0, 240, nphase),
                              np.linspace(1.0, 2.0, nw),
                              rng.random((nphase, nw)),
                              rng.random((nphase, nw)),
                              np.zeros((nphase, nw)),
                              dict(t_star=4650.0, note='a'))


def test_band_rejects_a_bool_t_star():
    with pytest.raises(ValueError, match='t_star'):
        _pc().band(1.0, 2.0, t_star=True)


def test_band_says_when_the_stellar_weight_vanishes():
    with pytest.raises(ValueError, match='stellar weighting'):
        _pc().band(1.0, 2.0, t_star=1.0)


def test_band_rejects_nan_wavelengths():
    pc = _pc()
    pc.wavelength_um = np.array([1.0, np.nan, 1.5, 2.0])
    with pytest.raises(ValueError, match='finite'):
        pc.band(1.0, 2.0)


def test_spectra_are_checked_at_construction():
    with pytest.raises(ValueError, match='inconsistent Spectrum'):
        results.Spectrum(np.linspace(1, 2, 30), np.zeros(29))
    with pytest.raises(ValueError, match='inconsistent EmissionSpectrum'):
        results.EmissionSpectrum(np.linspace(1, 2, 30), np.zeros(30),
                                 np.zeros(29), np.zeros(30))


def test_phase_curve_spectra_follow_meta_edits():
    pc = _pc()
    assert pc.spectra[0].meta['note'] == 'a'
    pc.meta['note'] = 'b'
    assert pc.spectra[0].meta['note'] == 'b'
    assert pc.spectra is pc.spectra  # kept while nothing changes


def test_phase_curve_spectra_are_read_only_views():
    pc = _pc()
    s = pc.spectra[1]
    with pytest.raises(ValueError):
        s.fp_fs_ppm[0] = 5.0
    pc.fp_fs_ppm[1, 0] = 7.0
    assert pc.spectra[1].fp_fs_ppm[0] == 7.0
    assert pc.fp_fs_ppm.flags.writeable


def test_save_keeps_permissions(tmp_path):
    path = tmp_path / 'pc.h5'
    _pc().save(path)
    os.chmod(path, 0o600)
    _pc().save(path, overwrite=True)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    np.testing.assert_array_equal(results.load(path).fp_fs_ppm,
                                  _pc().fp_fs_ppm)


# ---------------- TT-9 / TT-7: meta ----------------


def test_meta_records_the_blend_and_the_limb_time(atm):
    opac = _opac()
    e = _emission(atm, opac, phase=90.0)
    # 'limb' (the default radius): the limb kernel blends ln kappa under
    # the default 'state'.
    assert e.meta['kappa_blend'] == 'log'
    assert _emission(atm, opac, phase=90.0, emitting_radius='tau=2/3'
                     ).meta['kappa_blend'] == 'state'
    assert _emission(atm, opac, phase=90.0,
                     emitting_radius='top').meta['kappa_blend'] is None
    for kw in (dict(), dict(slant_sampling=False)):
        pc = spectra.phase_curve(atm,
                                 opac,
                                 ae.R_STAR,
                                 ae.T_STAR, [0.0, 180.0],
                                 verbose=False,
                                 **kw)
        assert pc.meta['kappa_blend'] == e.meta['kappa_blend']
        assert 0 < pc.meta['emitting_radius_seconds'] <= pc.meta['seconds']
