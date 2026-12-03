"""Tests for reading petitRADTRANS opacity files (prt, OpacityTable.from_prt).

The pRT files here are tiny synthetic ones, written in pRT 3's layout (as
its __file_conversion writers do).
"""
import h5py
import numpy as np
import pytest

from striker.utils import constants
from striker import opacity
from striker.opacity import prt

T_NODES = np.array([500.0, 1000.0, 1500.0])
P_NODES_BAR = np.array([1e-2, 1e-1, 1.0])
# A grid uniform in ln wavelength, R = 1e4, around 2 um, as wavenumbers.
WN = np.sort(1e4 / (2.0 * np.exp(np.arange(400) / 1e4)))


def _sigma(seed, n_p=3, n_t=3):
    """(nP, nT, nwn) cross sections [cm^2 / molecule], per seed."""
    rng = np.random.default_rng(seed)
    return 10.0**rng.uniform(-24, -20, (n_p, n_t, WN.size))


def _write_line(path, sigma, name='H2O', p_bar=P_NODES_BAR, t=T_NODES, wn=WN):
    """Writes a pRT 3 line-by-line file."""
    with h5py.File(path, 'w') as f:
        f.create_dataset('DOI', data=[b'none'])
        f.create_dataset('bin_edges', data=wn)
        f.create_dataset('xsecarr', data=sigma)
        f.create_dataset('mol_mass', data=[18.0])
        f.create_dataset('mol_name', data=[name.encode()])
        f.create_dataset('p', data=p_bar)
        f.create_dataset('t', data=t)
        f.create_dataset('temperature_grid_type', data=[b'regular'])
    return str(path)


def _write_cia(path, alpha, partners=('H2', 'He'), t=T_NODES, wn=WN):
    """Writes a pRT 3 CIA file."""
    with h5py.File(path, 'w') as f:
        f.create_dataset('alpha', data=alpha)
        f.create_dataset('wavenumbers', data=wn)
        f.create_dataset('t', data=t)
        f.create_dataset('mol_name', data=[p.encode() for p in partners])
        f.create_dataset('mol_mass', data=[2.0, 4.0])
    return str(path)


def _write_chem(path):
    """Writes a chemistry table on the nodes (P in Pa, as the C code)."""
    lines = ['T(k) #P(bar) mu H2O1 C1O1 H2 He']
    for t in T_NODES:
        for p in P_NODES_BAR * 1e5:
            x = 1e-4 * t / 1e3 * (p / 1e4)**0.3
            lines.append(f'{t} {p} 2.3 {x} 3e-4 0.85 0.15')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def _mixing_ratio(chem_path, column):
    """Returns a column of the chemistry table as (nT, nP)."""
    rows = np.loadtxt(chem_path, skiprows=1)
    col = {'H2O1': 3, 'C1O1': 4, 'H2': 5, 'He': 6}[column]
    return rows[:, col].reshape(T_NODES.size, P_NODES_BAR.size)


def _build(tmp_path, **kw):
    """Builds a table from one H2O file, no CIA, Rayleigh or extra P."""
    sigma = _sigma(1)
    files = dict(H2O=_write_line(tmp_path / 'h2o.h5', sigma))
    kw = dict(dict(cia={}, rayleigh=False, extra_low_p_bar=(), verbose=False),
              **kw)
    chem = _write_chem(tmp_path / 'chem.dat')
    return sigma, chem, opacity.OpacityTable.from_prt(files, (1.9, 2.2), chem,
                                                      **kw)


def test_from_prt_matches_sigma_x_abundance_x_density(tmp_path):
    """Checks kappa = sigma x mixing ratio x n, in SI, on the nodes."""
    sigma, chem, table = _build(tmp_path)
    T, P = np.meshgrid(T_NODES, P_NODES_BAR * 1e5, indexing='ij')
    n = P / (constants.K_B * T)
    x = _mixing_ratio(chem, 'H2O1')
    # pRT's (P, T, wavenumber) -> (T, P, ascending wavelength); cm^2 -> m^2.
    expected = (sigma.transpose(1, 0, 2)[:, :, ::-1] * 1e-4 *
                (x * n)[:, :, None])
    assert np.allclose(table.lambdas, (1e-2 / WN)[::-1], rtol=1e-14)
    assert np.allclose(table.log10_kappa, np.log10(expected), atol=1e-10)
    assert table.meta['source'] == 'prt' and table.meta['stride'] == 1


def test_from_prt_resolution_samples_native_points(tmp_path):
    """Checks resolution= keeps every Nth native point, unaveraged."""
    _, _, full = _build(tmp_path)
    _, _, low = _build(tmp_path, resolution=2500)
    assert low.meta['stride'] == 4
    assert low.meta['resolution'] == pytest.approx(2500, rel=1e-3)
    # The kept points are native points: the same values as the full
    # table there (sampled from the red end, in wavenumber order).
    keep = np.isin(full.lambdas, low.lambdas)
    assert keep.sum() == low.lambdas.size
    assert np.array_equal(full.log10_kappa[:, :, keep], low.log10_kappa)


def test_from_prt_blocks_do_not_change_the_result(tmp_path):
    """Checks a tiny block size (many reads) gives the same table."""
    _, _, one = _build(tmp_path)
    _, _, many = _build(tmp_path, max_memory_gb=3e-6)
    assert np.array_equal(one.log10_kappa, many.log10_kappa)


def test_from_prt_interpolates_species_on_other_grids(tmp_path):
    """Checks a species on other (T, P) nodes is interpolated in log."""
    chem = _write_chem(tmp_path / 'chem.dat')
    # CO: constant in P, log-linear in T, on nodes the output lacks.
    t_co = np.array([400.0, 900.0, 1600.0])
    log_sigma_t = -22.0 + t_co / 1e3
    sigma = np.broadcast_to(10.0**log_sigma_t[None, :, None],
                            (2, 3, WN.size)).copy()
    files = dict(H2O=_write_line(tmp_path / 'h2o.h5', _sigma(1)),
                 CO=_write_line(tmp_path / 'co.h5',
                                sigma,
                                name='CO',
                                p_bar=np.array([1e-3, 10.0]),
                                t=t_co))
    both = opacity.OpacityTable.from_prt(files, (1.9, 2.2),
                                         chem,
                                         cia={},
                                         rayleigh=False,
                                         extra_low_p_bar=(),
                                         verbose=False)
    h2o = opacity.OpacityTable.from_prt(dict(H2O=files['H2O']), (1.9, 2.2),
                                        chem,
                                        cia={},
                                        rayleigh=False,
                                        extra_low_p_bar=(),
                                        verbose=False)
    co = 10.0**both.log10_kappa - 10.0**h2o.log10_kappa
    T, P = np.meshgrid(T_NODES, P_NODES_BAR * 1e5, indexing='ij')
    expected_sigma = 10.0**np.interp(T_NODES, t_co, log_sigma_t)[:, None]
    expected = expected_sigma * 1e-4 * 3e-4 * P / (constants.K_B * T)
    assert np.allclose(co, expected[:, :, None], rtol=1e-8)


def test_from_prt_cia_uses_amagat_units(tmp_path):
    """Checks CIA kappa = 100 alpha (n_H2 / L0) (n_He / L0) [1/m]."""
    chem = _write_chem(tmp_path / 'chem.dat')
    alpha = np.full((T_NODES.size, WN.size), 3e-8)  # cm^-1 amagat^-2
    files = dict(H2O=_write_line(tmp_path / 'h2o.h5', _sigma(1)))
    cia = {'H2-He': _write_cia(tmp_path / 'cia.h5', alpha)}
    kw = dict(rayleigh=False, extra_low_p_bar=(), verbose=False)
    with_cia = opacity.OpacityTable.from_prt(files, (1.9, 2.2),
                                             chem,
                                             cia=cia,
                                             **kw)
    without = opacity.OpacityTable.from_prt(files, (1.9, 2.2),
                                            chem,
                                            cia={},
                                            **kw)
    T, P = np.meshgrid(T_NODES, P_NODES_BAR * 1e5, indexing='ij')
    n = P / (constants.K_B * T)
    expected = (100 * 3e-8 * (0.85 * n / prt.LOSCHMIDT_M3) *
                (0.15 * n / prt.LOSCHMIDT_M3))
    got = 10.0**with_cia.log10_kappa - 10.0**without.log10_kappa
    assert np.allclose(got, expected[:, :, None], rtol=1e-8)


def test_from_prt_extra_pressures_hold_the_top_cross_sections(tmp_path):
    """Checks extra low-P nodes use the top cross sections, n follows P."""
    sigma, _, table = _build(tmp_path, extra_low_p_bar=(1e-4,))
    assert table.pressures[0] == pytest.approx(10.0)  # 1e-4 bar in Pa
    # kappa / (x n) at the extra node = sigma at the top node.
    T = T_NODES[:, None]
    n_extra = table.pressures[0] / (constants.K_B * T)
    x_top = 1e-4 * T / 1e3 * (1e3 / 1e4)**0.3  # chem clamped to its top
    ratio = 10.0**table.log10_kappa[:, 0, :] / (x_top * n_extra * 1e-4)
    assert np.allclose(ratio, sigma[0][:, ::-1], rtol=1e-8)


def test_from_prt_rejects_mismatched_wavenumber_grids(tmp_path):
    """Checks species on different wavenumber grids are refused."""
    chem = _write_chem(tmp_path / 'chem.dat')
    files = dict(H2O=_write_line(tmp_path / 'h2o.h5', _sigma(1)),
                 CO=_write_line(tmp_path / 'co.h5',
                                _sigma(2),
                                name='CO',
                                wn=WN * (1 + 1e-6)))
    with pytest.raises(ValueError, match='wavenumber grid differs'):
        opacity.OpacityTable.from_prt(files, (1.9, 2.2),
                                      chem,
                                      cia={},
                                      verbose=False)


def test_truncated_file_says_so(tmp_path):
    """Checks a cut-off download gets a clear error."""
    path = _write_line(tmp_path / 'h2o.h5', _sigma(1))
    with open(path, 'rb') as f:
        head = f.read(4096)
    with open(path, 'wb') as f:
        f.write(head)
    with pytest.raises(OSError, match='truncated'):
        prt.LineFile.open(path)


def test_line_file_reads_only_the_window(tmp_path):
    """Checks LineFile.read's strided window equals slicing the array."""
    sigma = _sigma(3)
    line = prt.LineFile.open(_write_line(tmp_path / 'h2o.h5', sigma))
    start, stop = line.window((2.0, 2.02))
    assert np.array_equal(line.read(start, stop, 3), sigma[:, :, start:stop:3])
    assert line.resolution == pytest.approx(1e4, rel=1e-3)


def test_find_file_uses_the_prt_configuration(tmp_path):
    """Checks names resolve through pRT's config and input-data folder."""
    data = tmp_path / 'input_data'
    folder = data / 'opacities' / 'lines' / 'line_by_line' / 'H2O' / '1H2-16O'
    folder.mkdir(parents=True)
    path = _write_line(folder / '1H2-16O__TEST.R1e4.xsec.petitRADTRANS.h5',
                       _sigma(1))
    config = tmp_path / 'config.ini'
    config.write_text(
        '[Default files]\n'
        'opacities/lines/line_by_line/h2o/1h2-16o = '
        '1H2-16O__TEST.R1e4.xsec.petitRADTRANS.h5\n'
        f'[Paths]\nprt_input_data_path = {data}\n',
        encoding='utf-8')
    assert prt.find_file('H2O', config_file=str(config)) == path
    with pytest.raises(FileNotFoundError, match='CO'):
        prt.find_file('CO', config_file=str(config))


def test_hdf5_table_round_trip_and_window(tmp_path):
    """Checks the .h5 format saves, loads, and loads a window lazily."""
    _, _, table = _build(tmp_path)
    path = tmp_path / 'table.h5'
    table.save(path, dtype=np.float64)
    back = opacity.OpacityTable.load(path)
    assert np.array_equal(back.log10_kappa, table.log10_kappa)
    window = opacity.OpacityTable.load(path, wl_range_um=(2.0, 2.01), stride=2)
    expected = table.subset(wl_range_um=(2.0, 2.01), stride=2)
    assert np.array_equal(window.lambdas, expected.lambdas)
    assert np.array_equal(window.log10_kappa, expected.log10_kappa)
    with pytest.raises(ValueError, match='no wavelengths'):
        opacity.OpacityTable.load(path, wl_range_um=(5.0, 6.0))


def test_prt_to_file_matches_from_prt(tmp_path):
    """Checks building straight to disk gives the in-memory table."""
    _, chem, table = _build(tmp_path)
    files = dict(H2O=str(tmp_path / 'h2o.h5'))
    path = opacity.prt_to_file(tmp_path / 'built.h5',
                               files, (1.9, 2.2),
                               chem,
                               cia={},
                               rayleigh=False,
                               extra_low_p_bar=(),
                               dtype=np.float64,
                               max_memory_gb=3e-6,
                               verbose=False)
    back = opacity.OpacityTable.load(path)
    assert np.array_equal(back.log10_kappa, table.log10_kappa)
    assert back.meta['source'] == 'prt'
