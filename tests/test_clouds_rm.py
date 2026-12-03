"""Tests for the Roman & Rauscher condensate clouds (rm_clouds)."""
import logging
import os

import numpy as np
import pytest

from striker.atmosphere import clouds
from striker.atmosphere import rm_clouds


def test_rm_cloud_tau_matches_the_post_processing():
    """Checks rm_cloud_tau against the GCM post-processing's cloud depths.

    The reference is the per-layer cloud optical depth for HAT-P-12b, 1x
    solar, KCl + ZnS: a few latitude rows of its output, to its 5 printed
    digits.
    """
    ref = np.load(
        os.path.join(os.path.dirname(__file__), 'data',
                     'rm_clouds_reference.npz'))
    # The run's fort.7.
    molef = [1.23e-07, 4.06e-08] + [0.0] * 11
    tau = rm_clouds.rm_cloud_tau(ref['T'], ref['p_bar'], 6.03, 3523.0, molef,
                                 0.1, 65, 1.0)
    for c, key in ((0, 'tau_KCl'), (1, 'tau_ZnS')):
        r = ref[key]
        assert np.array_equal(tau[c] > 0, r > 0)
        big = r > 1e-10
        assert np.max(np.abs(tau[c][big] / r[big] - 1)) < 1e-4


def test_read_rm_clouds_conserve_column_tau(cloudy_atm):
    """Checks read_rm's clouds keep the native column optical depth.

    Regridding to the uniform altitude grid should conserve each column's
    cloud optical depth to within a few percent (40 levels here), in total
    and column by column.
    """
    assert [c.name for c in cloudy_atm.clouds] == ['KCl', 'ZnS']
    z_up = cloudy_atm.z[::-1]
    for c in cloudy_atm.clouds:
        assert c.field.shape == cloudy_atm.shape and np.all(c.field >= 0)
        assert c.bin.max() < c.ext.shape[0]
        column = np.trapezoid(c.field[..., ::-1], z_up, axis=-1)
        native = c.column_tau_native
        assert abs(column.sum() / native.sum() - 1) < 0.05
        cloudy = native > 1e-3 * native.max()
        assert abs(np.median(column[cloudy] / native[cloudy]) - 1) < 0.05


def test_table_path_reads_legacy_ca2sio4_names(tmp_path):
    """Checks Ca2SiO4 tables are found under their older CaSiO4 name too."""
    (tmp_path / 'CaSiO4_wav_qext.txt').write_text('1\n', encoding='utf-8')
    assert rm_clouds.table_path(str(tmp_path), 'Ca2SiO4',
                                'qext').endswith('CaSiO4_wav_qext.txt')
    (tmp_path / 'Ca2SiO4_wav_qext.txt').write_text('1\n', encoding='utf-8')
    assert rm_clouds.table_path(str(tmp_path), 'Ca2SiO4',
                                'qext').endswith('Ca2SiO4_wav_qext.txt')


def _mie_dir(cdir):
    """Writes tiny KCl Mie tables (0.1-20 um) into cdir; returns cdir."""
    cdir.mkdir()
    np.savetxt(cdir / 'pressure_array_for_cloud_scattering_data_in_pascals.txt',
               np.logspace(-1, 8, 20))
    np.savetxt(
        cdir / 'wavelength_array_for_cloud_scattering_data_in_microns.txt',
        np.logspace(-1, np.log10(20.0), 15))
    for q in ('qext', 'pi0', 'gg'):
        np.savetxt(cdir / f'KCl_wav_{q}.txt', np.full((20, 15), 0.5))
    return str(cdir)


def test_binned_clouds_skips_a_cloud_below_the_grid(tmp_path, caplog):
    """Checks a species with no cloud on the grid is left out, warned."""
    tau = np.zeros((len(rm_clouds.CLOUD_SPECIES), 1, 1, 4))
    tau[0, ..., -1] = 1.0  # only at the deepest native level
    z_nat = np.array([300.0, 200.0, 100.0, 0.0])[None, None]
    with caplog.at_level(logging.WARNING, logger='striker'):
        out = rm_clouds.binned_clouds(tau, z_nat, np.array([300., 250., 200.]),
                                      np.full((1, 1, 3), 1e3),
                                      _mie_dir(tmp_path / 'mie'))
    assert 'KCl' in caplog.text
    assert not out
    # And clouds.prepare tolerates empty input.
    assert clouds.prepare([], np.ones((1, 1, 3)), np.ones((1, 1, 3)),
                          np.ones(2)) is None


def test_prepare_drops_empty_binned_clouds():
    """Checks a BinnedCloud with no table rows is left out by prepare."""
    empty = clouds.BinnedCloud(np.zeros((1, 1, 3)), np.zeros((1, 1, 3), int),
                               np.zeros((0, 4)), np.zeros((0, 4)),
                               np.zeros((0, 4)), np.arange(1.0, 5.0), 'e')
    assert clouds.prepare([empty], np.ones((1, 1, 3)), np.ones((1, 1, 3)),
                          np.ones(2)) is None


def test_binned_cloud_input_checks(caplog):
    """Checks BinnedCloud rejects bad fields and warns off its tables."""
    c = clouds.BinnedCloud(np.ones((1, 1, 3)), np.zeros((1, 1, 3), int),
                           np.ones((1, 4)), np.ones((1, 4)), np.ones((1, 4)),
                           np.array([0.1, 1.0, 10.0, 20.0]), 'test cloud')
    c.field[0, 0, 1] = np.nan
    with pytest.raises(ValueError, match='finite'):
        c.field_on(np.ones((1, 1, 3)), None)
    with caplog.at_level(logging.WARNING, logger='striker'):
        c.tables_on(np.array([5.0, 25.0]))
        assert '20 um' in caplog.text
        caplog.clear()
        c.tables_on(np.array([5.0, 25.0]))  # warned once only
    assert not caplog.records


def test_rm_cloud_tau_input_checks():
    """Checks rm_cloud_tau rejects descending or single-level pressures."""
    molef = [1e-7]
    with pytest.raises(ValueError, match='ascending'):
        rm_clouds.rm_cloud_tau(np.full((1, 1, 3), 500.), [1., 0.1, 0.01], 6.,
                               3523., molef, 0.1, 2, 1.0)
    with pytest.raises(ValueError, match='2 levels'):
        rm_clouds.rm_cloud_tau(np.full((1, 1, 1), 500.), [1.], 6., 3523., molef,
                               0.1, 2, 1.0)
