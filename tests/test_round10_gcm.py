"""Red team round 10, GCM loader items (GC-1 to GC-9).

GC-1: with_temperature / rebuild_hydrostatic anchor every column at a
reference pressure (read_rm: the GCM's surface at RADEA, with the native
levels below the grid kept in meta; read_tp_table: its p_ref_bar at
r_planet), so a rebuilt atmosphere matches re-reading a GCM with the same
temperature change and does not depend on p_bottom_bar. The rest: parsing
and argument checks of the fort files and text tables.
"""
import logging

import numpy as np
import pytest

from striker.atmosphere import gcm
from striker.utils import log

import test_input_checks_gcm as tc


@pytest.fixture(autouse=True)
def _fresh_warnings():
    log.reset_once()
    yield
    log.reset_once()


def _radius_at(atm, p_pa):
    """(nlat, nlon) radius [m] of the p_pa isobar (ln P linear in z)."""
    r = atm.meta['r_bottom'] + np.asarray(atm.z, float)
    lnp = np.log(np.asarray(atm.pressure, float))
    out = np.empty(lnp.shape[:2])
    for i in range(lnp.shape[0]):
        for j in range(lnp.shape[1]):
            out[i, j] = np.interp(np.log(p_pa), lnp[i, j], r)
    return out


# ------------------------------------------------------------------ GC-1
@pytest.mark.parametrize('vary_gravity', [False, True])
@pytest.mark.parametrize('dT', [300.0, -200.0])
def test_rebuild_matches_a_reread_gcm(tmp_path, vary_gravity, dT):
    """with_temperature(T + dT) puts the isobars where re-reading a GCM run
    with T + dT does (before round 10 the grid's bottom stayed put: the
    tutorial's transit depths were 240-470 ppm off)."""
    T = tc._rm_temperature()
    kw = dict(vary_gravity=vary_gravity, n_levels=40)
    base = tc._read_rm(tc._rm_run(tmp_path / 'a', T=T), **kw)
    again = tc._read_rm(tc._rm_run(tmp_path / 'b', T=T + dT), **kw)
    rebuilt = base.with_temperature(lambda t: t + dT)
    # Within the native levels (2 Pa - 45 bar on the fake run).
    for p in (1e1, 1e2, 1e4, 1e5):
        dr = _radius_at(rebuilt, p) - _radius_at(again, p)
        shift = _radius_at(again, p) - _radius_at(base, p)
        # What is left is the regrid's interpolation (0.1% at 40 levels,
        # 1% at 12), not the anchor.
        assert np.abs(dr).max() < 0.004 * np.abs(shift).min()


def test_rebuild_does_not_depend_on_the_grid_bottom(tmp_path):
    """The red team's +232 / -150 ppm between p_bottom_bar 10 and 1."""
    run = tc._rm_run(tmp_path / 'a')
    deep = tc._read_rm(run, p_bottom_bar=10.0).with_temperature(
        lambda t: t + 300.0)
    shallow = tc._read_rm(run, p_bottom_bar=1.0).with_temperature(
        lambda t: t + 300.0)
    for p in (1e-1, 1e2, 1e4):
        dr = _radius_at(deep, p) - _radius_at(shallow, p)
        assert np.abs(dr).max() < 2e-3 * (deep.z[0] - deep.z[-1])


def test_rebuild_with_an_unchanged_temperature_is_nearly_the_same(tmp_path):
    atm = tc._read_rm(tc._rm_run(tmp_path / 'a'))
    same = atm.with_temperature(atm.temperature)
    assert same.meta['r_bottom'] == pytest.approx(atm.meta['r_bottom'],
                                                  abs=2e-4 * atm.z[0])
    for p in (1e-1, 1e2, 1e4):
        dr = _radius_at(same, p) - _radius_at(atm, p)
        assert np.abs(dr).max() < 2e-3 * atm.z[0]


def test_read_rm_keeps_the_anchor_and_deep_levels(tmp_path):
    atm = tc._read_rm(tc._rm_run(tmp_path / 'a'))
    assert atm.meta['p_ref_bar'] == pytest.approx(100.0)
    assert atm.meta['r_ref'] == pytest.approx(6.483e7)
    assert atm.meta['anchor_gcm_surface'] is True
    deep = atm.meta['deep_columns']
    # The levels below the grid's 10-bar bottom, plus the one above it.
    assert np.all(np.diff(deep['pressure']) > 0)
    assert deep['pressure'][1] > 1e6 >= deep['pressure'][0]
    assert deep['temperature'].shape[:2] == atm.shape[:2]
    assert deep['surface_temperature'] == 1500.0
    # Chained rebuilds carry the deep levels' new temperatures.
    hot = atm.with_temperature(lambda t: t + 100.0)
    np.testing.assert_allclose(hot.meta['deep_columns']['temperature'],
                               deep['temperature'] + 100.0)
    hotter = hot.with_temperature(lambda t: t + 100.0)
    both = atm.with_temperature(lambda t: t + 200.0)
    np.testing.assert_allclose(_radius_at(hotter, 1e2),
                               _radius_at(both, 1e2),
                               rtol=0,
                               atol=2e-3 * both.z[0])


def test_an_array_temperature_shifts_the_deep_levels_by_the_bottom_change(
        tmp_path):
    atm = tc._read_rm(tc._rm_run(tmp_path / 'a'))
    hot = atm.with_temperature(atm.temperature + 300.0)
    np.testing.assert_allclose(
        hot.meta['deep_columns']['temperature'],
        atm.meta['deep_columns']['temperature'] + 300.0)
    by_function = atm.with_temperature(lambda t: t + 300.0)
    np.testing.assert_allclose(hot.meta['r_bottom'],
                               by_function.meta['r_bottom'])


def test_explicit_reference_pressure_and_radius(tmp_path):
    """r(p_ref) = r_ref for every column; r_ref defaults to the mean
    radius of p_ref."""
    atm = tc._read_rm(tc._rm_run(tmp_path / 'a'))
    out = atm.with_temperature(lambda t: t + 100.0,
                               p_ref_bar=1e-1,
                               r_ref=7.0e7)
    # Exact on the columns; the regrid's interpolation moves it slightly.
    np.testing.assert_allclose(_radius_at(out, 1e4),
                               7.0e7,
                               rtol=0,
                               atol=2e-3 * out.z[0])
    assert out.meta['p_ref_bar'] == 0.1 and out.meta['r_ref'] == 7.0e7
    same = atm.with_temperature(atm.temperature, p_ref_bar=1e-1)
    assert same.meta['r_ref'] == pytest.approx(
        np.mean(_radius_at(atm, 1e4)), rel=1e-4)
    with pytest.raises(ValueError, match='r_ref'):
        atm.with_temperature(atm.temperature, r_ref=-1.0)
    with pytest.raises(ValueError, match='p_ref_bar'):
        atm.with_temperature(atm.temperature, p_ref_bar=0.0)


def test_table_anchor_is_its_reference_pressure():
    """A table anchored below the grid's bottom: the table's deeper levels
    respond to the new temperature too."""
    kw = dict(p_ref_bar=100.0, p_bottom_bar=10.0)
    atm = tc._read(tc._table(), **kw)
    assert atm.meta['p_ref_bar'] == 100.0
    assert atm.meta['r_ref'] == tc._PLANET['r_planet']
    assert atm.meta['deep_columns']['pressure'][..., -1].min() == 1e7
    hot = atm.with_temperature(lambda t: t + 300.0)
    # Re-reading the table with T + 300 puts the isobars at the same radii.
    table = tc._table()
    reread = tc._read(dict(table, T=table['T'] + 300.0), **kw)
    for p in (1e0, 1e3, 1e5, 1e6):
        dr = _radius_at(hot, p) - _radius_at(reread, p)
        assert np.abs(dr).max() < 2e-3 * reread.z[0]


def test_a_reference_below_the_data_is_isothermal_with_a_note(caplog):
    atm = tc._read(tc._table())
    with caplog.at_level(logging.INFO, logger='striker'):
        deep = atm.with_temperature(atm.temperature, p_ref_bar=1e3)
    assert any('isothermal' in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='striker'):
        atm.with_temperature(atm.temperature, p_ref_bar=1e3, verbose=False)
    assert not caplog.records
    # Isothermal below the deepest level: the radius of p_ref is r_ref.
    assert np.isfinite(deep.meta['r_bottom'])


def test_hand_built_atmosphere_keeps_its_bottom(tmp_path):
    """No anchor in meta: each column's bottom cell stays at r_bottom (the
    old behaviour)."""
    atm = tc._read_rm(tc._rm_run(tmp_path / 'a'))
    meta = {
        k: v for k, v in atm.meta.items()
        if k not in ('p_ref_bar', 'r_ref', 'anchor_gcm_surface',
                     'deep_columns')
    }
    import dataclasses
    bare = dataclasses.replace(atm, meta=meta)
    hot = bare.with_temperature(lambda t: t + 300.0)
    assert hot.meta['r_bottom'] == pytest.approx(atm.meta['r_bottom'])
    assert 'p_ref_bar' not in hot.meta


# ------------------------------------------------------- GC-2, GC-5
def _fort26(run, edit):
    path = run / 'fort.26'
    path.write_text(edit(path.read_text(encoding='utf-8')), encoding='utf-8')


def test_short_header_is_rejected(tmp_path):
    run = tc._rm_run(tmp_path / 'a')
    _fort26(run, lambda t: t.replace('   10\n', '    8\n', 1))
    with pytest.raises(ValueError, match='more numbers follow'):
        tc._read_rm(run)


def test_level_lists_of_fort7_are_cross_checked(tmp_path, caplog):
    run = tc._rm_run(tmp_path / 'a', T0='12*1700.')
    with caplog.at_level(logging.WARNING, logger='striker'):
        tc._read_rm(run)
    assert any("T0 lists 12" in r.getMessage() for r in caplog.records)


def test_fortran_exponents_and_overflow_fields(tmp_path):
    run = tc._rm_run(tmp_path / 'a')
    _fort26(run, lambda t: t.replace('e+01', 'D+01'))
    plain = tc._read_rm(tc._rm_run(tmp_path / 'b'))
    np.testing.assert_allclose(tc._read_rm(run).vel_ew, plain.vel_ew)
    bad = tc._rm_run(tmp_path / 'c')
    _fort26(bad, lambda t: t.replace('1.0e+01', '*******', 1))
    with pytest.raises(ValueError, match='Fortran overflow'):
        tc._read_rm(bad)


def test_nan_and_bad_header_messages(tmp_path):
    run = tc._rm_run(tmp_path / 'a')
    _fort26(run, lambda t: t.replace('-5.0e+00', 'nan', 1))
    with pytest.raises(ValueError, match='non-finite'):
        tc._read_rm(run)
    extra = tc._rm_run(tmp_path / 'b')
    _fort26(extra, lambda t: '   2' + t)
    with pytest.raises(ValueError, match='three integers'):
        tc._read_rm(extra)


# ------------------------------------------------------------------ GC-6
def test_fort7_lists_last_wins_and_indexed(tmp_path):
    path = tmp_path / 'fort.7'
    path.write_text(' &INPPL\n MOLEF = 1.0, 2.0, 3.0,\n'
                    ' MOLEF = 13*0.0,\n'
                    ' X(1) = 1.5, X(3) = 2.5,\n'
                    ' Y = 1.0, 2.0, Y(2) = 7.0,\n /\n',
                    encoding='utf-8')
    assert gcm.read_fort7_list(path, 'MOLEF') == [0.0] * 13
    assert gcm.read_fort7_list(path, 'X') == [1.5, 0.0, 2.5]
    assert gcm.read_fort7_list(path, 'Y') == [1.0, 7.0]


# ------------------------------------------------------------ GC-7 to 9
def test_missing_tgr_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='striker'):
        atm = tc._read_rm(tc._rm_run(tmp_path / 'a', TGR=None))
    assert any('no TGR' in r.getMessage() for r in caplog.records)
    assert atm.meta['t_ground'] == 1500.0


def test_dp_in_percent_warns(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger='striker'):
        tc._read_rm(tc._rm_run(tmp_path / 'a', dp=0.15))
    # Match the dp check's own text: the run path (pytest's tmp_path holds
    # 'percent') appears in other warnings.
    assert any('|dp| reaches' in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize('kw, match', [(dict(n_levels=0), 'n_levels'),
                                       (dict(n_levels=2.5), 'n_levels'),
                                       (dict(n_levels=True), 'n_levels'),
                                       (dict(clouds='yes'), 'clouds')])
def test_read_rm_arguments(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        tc._read_rm(tc._rm_run(tmp_path / 'a'), **kw)


def test_read_rm_info_respects_verbose(tmp_path, caplog):
    run = tc._rm_run(tmp_path / 'a', trailer=tc._trailer(lon=180.0))
    with caplog.at_level(logging.INFO, logger='striker'):
        tc._read_rm(run, verbose=False)
    assert not [r for r in caplog.records if r.levelno == logging.INFO]
    with caplog.at_level(logging.INFO, logger='striker'):
        tc._read_rm(run)
    assert any('shifted' in r.getMessage() for r in caplog.records)


# ------------------------------------------------------------ GC-3, GC-4
def test_commented_header_names_the_columns(tmp_path):
    table = tc._table()
    order = ['lat', 'lon', 'p_bar', 'T', 'v', 'u']
    data = np.column_stack([table[k] for k in order])
    path = tmp_path / 't.txt'
    np.savetxt(path, data, header=' '.join(order))
    atm = gcm.read_tp_table(str(path), **tc._PLANET)
    ref = tc._read(table)
    np.testing.assert_allclose(atm.vel_ew, ref.vel_ew)
    np.testing.assert_allclose(atm.vel_ns, ref.vel_ns)


def test_inline_comments_are_ignored(tmp_path):
    table = tc._table()
    order = ['lat', 'lon', 'p_bar', 'T', 'u', 'v']
    lines = ['lat lon p_bar T u v   # written by hand']
    lines += [' '.join(f'{table[k][i]:.8g}' for k in order) + ' # row'
              for i in range(table['lat'].size)]
    path = tmp_path / 't.txt'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    atm = gcm.read_tp_table(str(path), **tc._PLANET)
    np.testing.assert_allclose(atm.temperature,
                               tc._read(table).temperature,
                               rtol=1e-6)


def test_shallow_mbar_table_warns(caplog):
    table = tc._table()
    keep = table['p_bar'] >= 1e-3
    mbar = tc._rows(table, keep)
    # Kept as 1e-3 ... 100 'bar' with no unit: what an mbar table looks like.
    with caplog.at_level(logging.WARNING, logger='striker'):
        gcm.read_tp_table(mbar, **tc._PLANET)
    assert any('mbar' in r.getMessage() for r in caplog.records)
