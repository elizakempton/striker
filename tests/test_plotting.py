"""Tests for striker.plotting and its shared matplotlib style."""
import dataclasses
import inspect
import re
import warnings

import matplotlib

matplotlib.use('Agg')

# pylint: disable=wrong-import-position
import matplotlib.pyplot as plt
import numpy as np
import pytest

from striker.atmosphere import gcm
from striker import plotting
from striker import results
from striker.opacity import chimera
from striker.plotting import style
# pylint: enable=wrong-import-position

# A commented-out example setting in the style file: '#key: value'.
_EXAMPLE = re.compile(r'^#([A-Za-z][\w.\-]*\s*:.*)$')


@pytest.fixture(autouse=True)
def _default_style(monkeypatch):
    """Runs each test with the default style and closes its figures."""
    monkeypatch.delenv(style.ENV_VAR, raising=False)
    plotting.set_style(None)
    yield
    plotting.set_style(None)
    plt.close('all')


@pytest.fixture(name='atm')
def _atm():
    """Builds a tiny synthetic Atmosphere, hottest at longitude 0.

    Returns:
        A validated gcm.Atmosphere on a (2, 4, 5) grid.
    """
    lat = np.array([-45.0, 45.0])
    lon = np.array([0.0, 90.0, 180.0, 270.0])
    z = np.linspace(4e6, 0.0, 5)
    shape = (lat.size, lon.size, z.size)
    pressure = np.broadcast_to(np.logspace(-4, 1, z.size) * 1e5, shape).copy()
    temperature = (
        1000.0 +
        200.0 * np.cos(np.radians(lon))[None, :, None] * np.ones(shape))
    return gcm.Atmosphere(lat=lat,
                          lon=lon,
                          z=z,
                          pressure=pressure,
                          temperature=temperature,
                          vel_ew=np.zeros(shape),
                          vel_ns=np.zeros(shape)).validate()


@pytest.fixture(name='contrib')
def _contrib():
    """Builds a small synthetic level-by-level Contribution.

    Returns:
        A results.Contribution with 5 levels and 6 wavelengths.
    """
    rng = np.random.default_rng(0)
    return results.Contribution(wavelength_um=np.linspace(1.0, 2.0, 6),
                                coordinate=np.linspace(4e6, 0.0, 5),
                                pressure_bar=np.logspace(-4, 1, 5),
                                delta=rng.normal(size=(5, 6)),
                                baseline=np.ones(6),
                                meta={'by': 'level'})


@pytest.fixture(name='test_style')
def _test_style(tmp_path):
    """Writes a style file with distinctive settings.

    Returns:
        The file's path, as a str.
    """
    path = tmp_path / 'test.mplstyle'
    path.write_text('lines.linewidth: 3.25\n'
                    'axes.titlesize: 21\n'
                    'font.size: 17\n')
    return str(path)


def _plot_all(atm, contrib):
    """Calls each plotting function once.

    Args:
        atm: A gcm.Atmosphere.
        contrib: A results.Contribution.

    Returns:
        The Axes of map_at_pressure, tp_profiles and contribution.
    """
    _, map_ax = plotting.map_at_pressure(atm, 1e-2)
    _, tp_ax = plotting.tp_profiles(atm)
    _, contrib_ax = plotting.contribution(contrib)
    return map_ax, tp_ax, contrib_ax


def test_style_file_parses_without_warnings():
    """The shipped style file applies cleanly."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with matplotlib.style.context(plotting.STYLE):
            pass
        with plotting.style_context():
            pass


def test_style_file_examples_are_valid(tmp_path):
    """Every commented-out example in the style file is a valid setting."""
    with open(plotting.STYLE, encoding='utf-8') as f:
        lines = f.read().splitlines()
    examples = [m.group(1) for m in map(_EXAMPLE.match, lines) if m]
    assert len(examples) > 10
    path = tmp_path / 'uncommented.mplstyle'
    path.write_text('\n'.join(examples) + '\n')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        params = matplotlib.rc_params_from_file(str(path),
                                                use_default_template=False)
    assert len(params) == len(examples)


def test_plots_run_and_leave_rcparams_unchanged(atm, contrib):
    """Each plotting function runs and leaves the global rcParams alone."""
    before = dict(matplotlib.rcParams)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        axes = _plot_all(atm, contrib)
    # Matplotlib's quiver autoscaling divides by zero when every wind is 0.
    with np.errstate(divide='ignore', invalid='ignore'):
        for ax in axes:
            ax.figure.canvas.draw()
    assert dict(matplotlib.rcParams) == before


def test_wrappers_keep_signature_and_docstring():
    """The styled wrappers look like the functions they wrap."""
    for func in (plotting.map_at_pressure, plotting.tp_profiles,
                 plotting.contribution):
        assert func.__doc__ and func.__wrapped__.__doc__ == func.__doc__
        assert 'ax' in inspect.signature(func).parameters


def test_set_style_applies_to_plots(atm, contrib, test_style):
    """set_style changes striker's plots, but not the global rcParams."""
    before = dict(matplotlib.rcParams)
    plotting.set_style(test_style)
    assert plotting.get_style() == test_style
    map_ax, tp_ax, _ = _plot_all(atm, contrib)
    assert map_ax.title.get_fontsize() == 21
    assert tp_ax.get_lines()[0].get_linewidth() == 3.25
    assert dict(matplotlib.rcParams) == before


def test_style_applies_on_existing_axes(atm, test_style):
    """Artists are styled even on an Axes made outside the style."""
    _, ax = plt.subplots()
    plotting.set_style(test_style)
    plotting.tp_profiles(atm, ax=ax)
    assert ax.get_lines()[0].get_linewidth() == 3.25


def test_env_var_selects_style(monkeypatch, test_style):
    """STRIKER_MPLSTYLE is used unless set_style overrides it."""
    assert plotting.get_style() == plotting.STYLE
    monkeypatch.setenv(style.ENV_VAR, test_style)
    assert plotting.get_style() == test_style
    with plotting.style_context():
        assert matplotlib.rcParams['font.size'] == 17
    plotting.set_style('default')
    assert plotting.get_style() == 'default'
    plotting.set_style(None)
    assert plotting.get_style() == test_style


def test_use_style_sets_global_rcparams(test_style):
    """use_style applies the chosen style globally."""
    plotting.set_style(test_style)
    with matplotlib.rc_context():
        plotting.use_style()
        assert matplotlib.rcParams['font.size'] == 17
    assert matplotlib.rcParams['font.size'] != 17


def _write_chem(path):
    """Writes a tiny chemistry table: log10 X(H2O) = -4 + T / 1000."""
    lines = ['T(k) #P(bar) mu H2O1 H2 He']
    for t in (500.0, 1000.0, 1500.0):
        for p in (1e1, 1e3, 1e5, 1e7):  # Pa, as the C code
            lines.append(f'{t} {p} 2.3 {10**(-4 + t / 1000)} 0.85 0.15')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return str(path)


def test_abundance_at_interpolates_log_abundance(tmp_path):
    """Checks abundance_at: exact on nodes, log-linear in T between them."""
    chem = chimera.Chem(_write_chem(tmp_path / 'chem.dat'))
    T = np.array([[500.0, 750.0], [1500.0, 3000.0]])
    P = np.full(T.shape, 1e4)
    x = chimera.abundance_at(chem, 'H2O', T, P)
    # 3000 K is held at the table's 1500 K edge.
    expected = 10**(-4 + np.minimum(T, 1500.0) / 1000)
    assert np.allclose(x, expected, rtol=1e-12)


def test_abundance_map_draws_log_mixing_ratio(atm, tmp_path):
    """Checks abundance_map maps log10 X on the isobar, with its label."""
    fig, ax = plotting.abundance_map(atm,
                                     _write_chem(tmp_path / 'chem.dat'),
                                     'H2O',
                                     pressure_bar=1e-2)
    mesh = ax.collections[0]
    # T = 1000 + 200 cos(lon): log10 X = -4 + T / 1000 is -3 +- 0.2.
    assert np.nanmax(mesh.get_array()) == pytest.approx(-2.8, abs=1e-9)
    assert np.nanmin(mesh.get_array()) == pytest.approx(-3.2, abs=1e-9)
    assert 'H2O mixing ratio' in fig.axes[-1].get_ylabel()


def test_limb_velocities_signs(atm):
    """Checks an eastward jet is blueshifted at the east limb, red at west."""
    jet = dataclasses.replace(atm,
                              vel_ew=np.full(atm.pressure.shape, 3000.0),
                              meta=dict(atm.meta, r_bottom=7e7))
    east, west = plotting.limb_velocities(jet, phase=0.0, rotation=False)
    lat = np.radians(atm.lat)[:, None]
    # At mid-transit the jet points at the observer at the east limb.
    assert np.allclose(east, -3000.0 * np.ones_like(lat), atol=1e-9)
    assert np.allclose(west, 3000.0 * np.ones_like(lat), atol=1e-9)


def test_limb_velocity_needs_polar_axes(atm):
    """Checks limb_velocity draws on polar Axes and refuses others."""
    still = dataclasses.replace(atm, meta=dict(atm.meta, r_bottom=7e7))
    fig, ax = plotting.limb_velocity(still, rotation=False)
    assert ax.name == 'polar' and len(fig.axes) == 2  # plot + colorbar
    _, flat = plt.subplots()
    with pytest.raises(ValueError, match='polar'):
        plotting.limb_velocity(still, ax=flat, rotation=False)


def test_styled_plots_keep_matplotlib_interactive():
    """Checks a striker plot leaves matplotlib's interactive mode alone.

    plt.style.context restores rcParams['interactive'] on exit, which turned
    off Jupyter's inline display of every later figure.
    """
    was = matplotlib.is_interactive()
    try:
        matplotlib.interactive(True)
        with style.style_context():
            pass
        assert matplotlib.is_interactive()
        # The inline backend switches it on when it first loads, which can
        # happen inside the block.
        matplotlib.interactive(False)
        with style.style_context():
            matplotlib.interactive(True)
        assert matplotlib.is_interactive()
    finally:
        matplotlib.interactive(was)
